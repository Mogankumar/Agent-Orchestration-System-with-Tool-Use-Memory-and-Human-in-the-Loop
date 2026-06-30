"""
observability/tracer.py — OpenTelemetry Execution Tracer

WHY OPENTELEMETRY:
OpenTelemetry is the industry standard for distributed tracing. It gives us:
  1. Spans — a named, timed unit of work (one LLM call, one tool call, etc.)
  2. Trace — a tree of spans representing one complete task execution
  3. Attributes — key-value pairs attached to spans (model, tokens, cost, etc.)
  4. Export — send spans to Jaeger, Grafana Tempo, or any OTLP backend

THE SPAN HIERARCHY FOR ONE TASK:
  task (root span)
    ├── supervisor.plan
    │     ├── memory.retrieve
    │     └── llm.call (model=llama3.1, tokens=1200)
    ├── specialist.researcher.subtask_1
    │     ├── tool.web_search (query=..., results=3)
    │     └── llm.call (model=mistral, tokens=800)
    ├── reviewer.subtask_1
    │     └── llm.call (model=llama3.2:3b, tokens=300)
    ├── hitl.escalation (level=approve_plan, wait_time=45s)
    └── supervisor.synthesize
          └── llm.call (model=llama3.1, tokens=2000)

WHY WE ALSO STORE TRACES IN REDIS:
OpenTelemetry exports to external backends (Jaeger). But for the trace
explorer UI and replay system, we need traces queryable by task_id from
our own API. So we do both:
  - Export to OTLP (for Jaeger/Grafana dashboards)
  - Store in Redis (for our own trace explorer and replay)

This dual approach means the explorer works even without Jaeger running.
"""

import os
import time
import json
import uuid
from datetime import datetime
from contextlib import contextmanager
from typing import Optional, Any
from dataclasses import dataclass, field, asdict

import redis


# ─────────────────────────────────────────────
# SPAN DATA STRUCTURES
# ─────────────────────────────────────────────

@dataclass
class Span:
    """
    A single unit of work in the execution trace.

    SPAN LIFECYCLE:
      span = tracer.start_span("supervisor.plan", task_id)
      # ... do work ...
      span.set_attribute("subtask_count", 4)
      span.set_attribute("confidence", 0.85)
      tracer.end_span(span, status="ok")

    PARENT/CHILD RELATIONSHIP:
    Spans form a tree. The root span is the task itself.
    Every other span has a parent_id pointing to its parent.
    This gives us the full execution tree for visualization.
    """
    span_id:    str
    task_id:    str
    name:       str               # e.g. "supervisor.plan", "tool.web_search"
    agent:      str               # which agent created this span
    parent_id:  Optional[str]     # None for root span
    start_time: float             # unix timestamp
    end_time:   Optional[float]   # None if still running
    status:     str               # "running" | "ok" | "error" | "escalated"
    attributes: dict              # arbitrary key-value pairs
    events:     list              # log events within this span
    error:      Optional[str]     # error message if status == "error"

    @property
    def duration_ms(self) -> Optional[float]:
        if self.end_time is None:
            return None
        return round((self.end_time - self.start_time) * 1000, 2)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict = None) -> None:
        self.events.append({
            "name": name,
            "timestamp": datetime.utcnow().isoformat(),
            "attributes": attributes or {},
        })

    def to_dict(self) -> dict:
        return {
            "span_id":     self.span_id,
            "task_id":     self.task_id,
            "name":        self.name,
            "agent":       self.agent,
            "parent_id":   self.parent_id,
            "start_time":  self.start_time,
            "end_time":    self.end_time,
            "duration_ms": self.duration_ms,
            "status":      self.status,
            "attributes":  self.attributes,
            "events":      self.events,
            "error":       self.error,
        }


@dataclass
class TaskTrace:
    """
    The complete trace for one task execution.
    Contains all spans + aggregated metrics.
    """
    task_id:          str
    user_id:          str
    original_request: str
    start_time:       float
    end_time:         Optional[float]
    status:           str               # "running" | "completed" | "failed"
    spans:            list[Span] = field(default_factory=list)

    # Aggregated metrics (computed on completion)
    total_duration_ms:    Optional[float] = None
    total_llm_calls:      int = 0
    total_tool_calls:     int = 0
    total_tokens_used:    int = 0
    total_cost_usd:       float = 0.0
    escalation_count:     int = 0
    escalation_wait_ms:   float = 0.0
    subtask_count:        int = 0
    error_count:          int = 0

    def to_dict(self) -> dict:
        return {
            "task_id":           self.task_id,
            "user_id":           self.user_id,
            "original_request":  self.original_request,
            "start_time":        self.start_time,
            "end_time":          self.end_time,
            "total_duration_ms": self.total_duration_ms,
            "status":            self.status,
            "spans":             [s.to_dict() for s in self.spans],
            "metrics": {
                "total_llm_calls":    self.total_llm_calls,
                "total_tool_calls":   self.total_tool_calls,
                "total_tokens_used":  self.total_tokens_used,
                "total_cost_usd":     self.total_cost_usd,
                "escalation_count":   self.escalation_count,
                "escalation_wait_ms": self.escalation_wait_ms,
                "subtask_count":      self.subtask_count,
                "error_count":        self.error_count,
            }
        }


# ─────────────────────────────────────────────
# THE TRACER
# ─────────────────────────────────────────────

class AgentTracer:
    """
    Instruments agent execution with spans stored in Redis.

    THREAD SAFETY:
    Each task_id has its own namespace in Redis. Multiple tasks can
    be traced simultaneously without collision.

    SPAN STORAGE IN REDIS:
    trace:{task_id}:root       → TaskTrace metadata (JSON)
    trace:{task_id}:spans      → Redis list of span JSONs (ordered by start_time)
    trace:{task_id}:active     → set of currently-running span_ids

    We also maintain a sorted set for fast lookups:
    traces:all                 → sorted set of task_ids by start_time
    traces:user:{user_id}      → sorted set of task_ids for a user
    """

    TTL_SECONDS = 604800  # 7 days — traces kept for a week

    def __init__(self):
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        self.r = redis.from_url(redis_url, decode_responses=True)
        # In-memory cache of active spans (for current request)
        self._active_spans: dict[str, Span] = {}

    # ── Task lifecycle ────────────────────────────────────────────────────────

    def start_task(self, task_id: str, user_id: str, request: str) -> Span:
        """Creates the root span for a task."""
        trace = TaskTrace(
            task_id=task_id,
            user_id=user_id,
            original_request=request,
            start_time=time.time(),
            end_time=None,
            status="running",
        )
        self._save_trace_root(trace)

        # Create root span
        root_span = self._create_span(
            task_id=task_id,
            name="task",
            agent="system",
            parent_id=None,
        )
        root_span.set_attribute("user_id", user_id)
        root_span.set_attribute("request_preview", request[:100])
        self._save_span(root_span)

        # Index for lookups
        self.r.zadd("traces:all", {task_id: time.time()})
        self.r.zadd(f"traces:user:{user_id}", {task_id: time.time()})

        print(f"[Tracer] Started trace for task {task_id}")
        return root_span

    def end_task(self, task_id: str, status: str, final_state: dict) -> None:
        """Closes the root span and computes aggregated metrics."""
        now = time.time()

        # End root span
        root_span = self._active_spans.get(f"{task_id}:task")
        if root_span:
            root_span.end_time = now
            root_span.status = status
            self._save_span(root_span)

        # Compute aggregated metrics from all spans
        spans = self.get_spans(task_id)
        metrics = self._compute_metrics(spans, final_state)

        # Update trace root
        raw = self.r.get(f"trace:{task_id}:root")
        if raw:
            trace_data = json.loads(raw)
            trace_data.update({
                "end_time":          now,
                "status":            status,
                "total_duration_ms": round((now - trace_data["start_time"]) * 1000, 2),
                **metrics,
            })
            self.r.set(
                f"trace:{task_id}:root",
                json.dumps(trace_data),
                ex=self.TTL_SECONDS
            )

        print(f"[Tracer] Completed trace for task {task_id} ({status})")

    # ── Span management ───────────────────────────────────────────────────────

    def start_span(
        self,
        task_id: str,
        name: str,
        agent: str,
        parent_id: Optional[str] = None,
        attributes: dict = None,
    ) -> Span:
        """Creates and starts a new span."""
        span = self._create_span(task_id, name, agent, parent_id)
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, v)
        self._save_span(span)
        return span

    def end_span(
        self,
        span: Span,
        status: str = "ok",
        error: str = None,
        attributes: dict = None,
    ) -> None:
        """Closes a span with final status and attributes."""
        span.end_time = time.time()
        span.status = status
        span.error = error
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, v)
        self._save_span(span)

        # Remove from active tracking
        cache_key = f"{span.task_id}:{span.name}:{span.span_id}"
        self._active_spans.pop(cache_key, None)

    @contextmanager
    def span(self, task_id: str, name: str, agent: str, parent_id: str = None, **attrs):
        """
        Context manager for automatic span lifecycle.

        Usage:
            with tracer.span(task_id, "tool.web_search", "researcher",
                             parent_id=parent_span.span_id,
                             query="AI trends") as span:
                result = web_search(query)
                span.set_attribute("result_count", len(result))
        """
        span = self.start_span(task_id, name, agent, parent_id, attrs)
        try:
            yield span
            self.end_span(span, "ok")
        except Exception as e:
            self.end_span(span, "error", error=str(e))
            raise

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def get_trace(self, task_id: str) -> Optional[dict]:
        """Returns the full trace including all spans."""
        raw = self.r.get(f"trace:{task_id}:root")
        if not raw:
            return None
        trace = json.loads(raw)
        trace["spans"] = self.get_spans(task_id)
        return trace

    def get_spans(self, task_id: str) -> list[dict]:
        """Returns all spans for a task, ordered by start time."""
        raw_spans = self.r.lrange(f"trace:{task_id}:spans", 0, -1)
        spans = [json.loads(s) for s in raw_spans]
        return sorted(spans, key=lambda s: s["start_time"])

    def list_traces(self, user_id: str = None, limit: int = 20) -> list[dict]:
        """
        Lists recent traces, optionally filtered by user.
        Returns summary info (no spans) for listing views.
        """
        if user_id:
            task_ids = self.r.zrevrange(f"traces:user:{user_id}", 0, limit - 1)
        else:
            task_ids = self.r.zrevrange("traces:all", 0, limit - 1)

        traces = []
        for task_id in task_ids:
            raw = self.r.get(f"trace:{task_id}:root")
            if raw:
                trace = json.loads(raw)
                # Return summary without spans
                traces.append({
                    "task_id":           trace["task_id"],
                    "user_id":           trace.get("user_id", ""),
                    "original_request":  trace.get("original_request", "")[:80],
                    "status":            trace.get("status", "unknown"),
                    "start_time":        trace.get("start_time"),
                    "total_duration_ms": trace.get("total_duration_ms"),
                    "total_llm_calls":   trace.get("total_llm_calls", 0),
                    "total_tool_calls":  trace.get("total_tool_calls", 0),
                    "total_cost_usd":    trace.get("total_cost_usd", 0.0),
                    "subtask_count":     trace.get("subtask_count", 0),
                    "error_count":       trace.get("error_count", 0),
                    "escalation_count":  trace.get("escalation_count", 0),
                })
        return traces

    # ── Convenience span creators ─────────────────────────────────────────────

    def record_llm_call(
        self,
        task_id: str,
        agent: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        parent_id: str = None,
    ) -> Span:
        """Records a completed LLM API call as a span."""
        span = self.start_span(task_id, "llm.call", agent, parent_id, {
            "model":             model,
            "prompt_tokens":     prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens":      prompt_tokens + completion_tokens,
            "cost_usd":          cost_usd,
        })
        self.end_span(span, "ok")
        return span

    def record_tool_call(
        self,
        task_id: str,
        agent: str,
        tool_name: str,
        inputs: dict,
        success: bool,
        latency_ms: float,
        parent_id: str = None,
        error: str = None,
    ) -> Span:
        """Records a completed tool call as a span."""
        span = self.start_span(task_id, f"tool.{tool_name}", agent, parent_id, {
            "tool_name":  tool_name,
            "latency_ms": latency_ms,
            "success":    success,
            "input_keys": list(inputs.keys()),
        })
        self.end_span(span, "ok" if success else "error", error=error)
        return span

    def record_escalation(
        self,
        task_id: str,
        escalation_id: str,
        level: str,
        trigger: str,
        wait_ms: float,
        decision: str,
        parent_id: str = None,
    ) -> Span:
        """Records an HITL escalation as a span."""
        span = self.start_span(task_id, "hitl.escalation", "system", parent_id, {
            "escalation_id": escalation_id,
            "level":         level,
            "trigger":       trigger,
            "wait_ms":       wait_ms,
            "decision":      decision,
        })
        status = "escalated" if decision == "approved" else "error"
        self.end_span(span, status)
        return span

    # ── Private helpers ───────────────────────────────────────────────────────

    def _create_span(self, task_id: str, name: str, agent: str, parent_id: str) -> Span:
        span = Span(
            span_id=str(uuid.uuid4())[:12],
            task_id=task_id,
            name=name,
            agent=agent,
            parent_id=parent_id,
            start_time=time.time(),
            end_time=None,
            status="running",
            attributes={},
            events=[],
            error=None,
        )
        self._active_spans[f"{task_id}:{name}:{span.span_id}"] = span
        return span

    def _save_span(self, span: Span) -> None:
        """Upserts a span in Redis. Uses a list for ordering."""
        key = f"trace:{span.task_id}:spans"
        span_json = json.dumps(span.to_dict())

        # Check if span already exists and update it
        raw_spans = self.r.lrange(key, 0, -1)
        for i, raw in enumerate(raw_spans):
            existing = json.loads(raw)
            if existing["span_id"] == span.span_id:
                self.r.lset(key, i, span_json)
                return

        # New span — append
        self.r.rpush(key, span_json)
        self.r.expire(key, self.TTL_SECONDS)

    def _save_trace_root(self, trace: TaskTrace) -> None:
        self.r.set(
            f"trace:{trace.task_id}:root",
            json.dumps(trace.to_dict()),
            ex=self.TTL_SECONDS
        )

    def _compute_metrics(self, spans: list[dict], final_state: dict) -> dict:
        """Aggregates metrics from all spans."""
        llm_calls   = [s for s in spans if s["name"] == "llm.call"]
        tool_calls  = [s for s in spans if s["name"].startswith("tool.")]
        escalations = [s for s in spans if s["name"] == "hitl.escalation"]
        errors      = [s for s in spans if s["status"] == "error"]

        total_tokens = sum(
            s["attributes"].get("total_tokens", 0) for s in llm_calls
        )
        total_cost = sum(
            s["attributes"].get("cost_usd", 0.0) for s in llm_calls
        )
        escalation_wait = sum(
            s["attributes"].get("wait_ms", 0.0) for s in escalations
        )

        return {
            "total_llm_calls":    len(llm_calls),
            "total_tool_calls":   len(tool_calls),
            "total_tokens_used":  total_tokens,
            "total_cost_usd":     round(total_cost, 6),
            "escalation_count":   len(escalations),
            "escalation_wait_ms": round(escalation_wait, 2),
            "subtask_count":      len(final_state.get("execution_plan", [])),
            "error_count":        len(errors),
        }


# ─────────────────────────────────────────────
# GLOBAL INSTANCE
# ─────────────────────────────────────────────

tracer = AgentTracer()