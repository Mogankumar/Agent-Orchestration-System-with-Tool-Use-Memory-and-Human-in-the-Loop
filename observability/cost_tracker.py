"""
observability/cost_tracker.py — Cost and Performance Tracking

WHAT WE TRACK PER TASK:
  - LLM tokens (input + output, per model, per agent)
  - Tool calls (per tool, per agent, latency)
  - Wall-clock time (total, per subtask, per agent)
  - Escalation time (how long the human took to decide)
  - Derived cost in USD

WHY COST TRACKING MATTERS:
Without it you're flying blind. A task that takes 20 LLM calls when
5 would do costs 4x more and runs 4x slower. Cost tracking lets you:
  - Identify which agents are most expensive
  - Catch runaway loops (agent making 50 tool calls)
  - Compare Ollama (free) vs Anthropic (paid) per task
  - Show stakeholders real cost numbers

MODEL PRICING (approximate, update as needed):
  claude-sonnet-4-6:    $3.00 / 1M input,  $15.00 / 1M output
  claude-haiku-4-5:     $0.25 / 1M input,   $1.25 / 1M output
  llama3.1 (Ollama):    $0.00 (local)
  mistral (Ollama):     $0.00 (local)
"""

import os
import json
import time
from datetime import datetime
from typing import Optional
import redis


# Pricing per 1M tokens in USD
MODEL_PRICING = {
    # Anthropic
    "claude-sonnet-4-6":      {"input": 3.00,  "output": 15.00},
    "claude-haiku-4-5-20251001": {"input": 0.25,  "output": 1.25},
    "claude-opus-4-6":        {"input": 15.00, "output": 75.00},
    # Ollama (free)
    "llama3.1":    {"input": 0.0, "output": 0.0},
    "mistral":     {"input": 0.0, "output": 0.0},
    "llama3.2:3b": {"input": 0.0, "output": 0.0},
}


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Calculates USD cost for an LLM call."""
    pricing = MODEL_PRICING.get(model, {"input": 0.0, "output": 0.0})
    input_cost  = (input_tokens  / 1_000_000) * pricing["input"]
    output_cost = (output_tokens / 1_000_000) * pricing["output"]
    return round(input_cost + output_cost, 8)


class CostTracker:
    """
    Tracks cost and performance metrics per task in Redis.

    STORAGE STRUCTURE:
    cost:{task_id}:summary    → aggregated metrics
    cost:{task_id}:llm_calls  → list of individual LLM call records
    cost:{task_id}:tool_calls → list of individual tool call records

    AGGREGATION STRATEGY:
    We store both raw records (for detailed analysis) and a running
    summary (for fast dashboard reads). The summary is updated on
    every record_* call so dashboards never need to re-aggregate.
    """

    TTL_SECONDS = 604800  # 7 days

    def __init__(self):
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        self.r = redis.from_url(redis_url, decode_responses=True)

    # ── Recording ─────────────────────────────────────────────────────────────

    def record_llm_call(
        self,
        task_id: str,
        agent: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
    ) -> float:
        """Records an LLM call and returns its cost in USD."""
        cost = calculate_cost(model, input_tokens, output_tokens)

        record = {
            "agent":         agent,
            "model":         model,
            "input_tokens":  input_tokens,
            "output_tokens": output_tokens,
            "total_tokens":  input_tokens + output_tokens,
            "cost_usd":      cost,
            "latency_ms":    latency_ms,
            "timestamp":     datetime.utcnow().isoformat(),
        }

        self.r.rpush(f"cost:{task_id}:llm_calls", json.dumps(record))
        self.r.expire(f"cost:{task_id}:llm_calls", self.TTL_SECONDS)
        self._update_summary(task_id, llm_cost=cost,
                             tokens=input_tokens + output_tokens)
        return cost

    def record_tool_call(
        self,
        task_id: str,
        agent: str,
        tool_name: str,
        latency_ms: float,
        success: bool,
    ) -> None:
        """Records a tool call."""
        record = {
            "agent":      agent,
            "tool_name":  tool_name,
            "latency_ms": latency_ms,
            "success":    success,
            "timestamp":  datetime.utcnow().isoformat(),
        }
        self.r.rpush(f"cost:{task_id}:tool_calls", json.dumps(record))
        self.r.expire(f"cost:{task_id}:tool_calls", self.TTL_SECONDS)
        self._update_summary(task_id, tool_call=True)

    def record_escalation_wait(self, task_id: str, wait_ms: float) -> None:
        """Records how long a human took to make a decision."""
        self._update_summary(task_id, escalation_wait_ms=wait_ms)

    def record_task_complete(self, task_id: str, total_ms: float) -> None:
        """Records task completion with wall-clock time."""
        self._update_summary(task_id, total_ms=total_ms)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def get_task_summary(self, task_id: str) -> Optional[dict]:
        """Returns aggregated cost/performance metrics for a task."""
        raw = self.r.get(f"cost:{task_id}:summary")
        return json.loads(raw) if raw else None

    def get_task_detail(self, task_id: str) -> dict:
        """Returns full detail including every LLM and tool call."""
        llm_calls = [
            json.loads(r)
            for r in self.r.lrange(f"cost:{task_id}:llm_calls", 0, -1)
        ]
        tool_calls = [
            json.loads(r)
            for r in self.r.lrange(f"cost:{task_id}:tool_calls", 0, -1)
        ]

        # Cost by agent
        cost_by_agent = {}
        for call in llm_calls:
            agent = call["agent"]
            cost_by_agent[agent] = cost_by_agent.get(agent, 0) + call["cost_usd"]

        # Cost by model
        cost_by_model = {}
        for call in llm_calls:
            model = call["model"]
            cost_by_model[model] = cost_by_model.get(model, 0) + call["cost_usd"]

        # Tool usage
        tool_usage = {}
        for call in tool_calls:
            tool = call["tool_name"]
            tool_usage[tool] = tool_usage.get(tool, 0) + 1

        return {
            "task_id":     task_id,
            "summary":     self.get_task_summary(task_id),
            "llm_calls":   llm_calls,
            "tool_calls":  tool_calls,
            "cost_by_agent": cost_by_agent,
            "cost_by_model": cost_by_model,
            "tool_usage":    tool_usage,
        }

    def get_global_stats(self) -> dict:
        """
        Aggregates stats across ALL tasks.
        Used by the observability dashboard for system-wide insights.
        """
        task_ids = self.r.smembers("cost:all_tasks")
        if not task_ids:
            return {"total_tasks": 0, "message": "No tasks tracked yet"}

        total_cost = 0.0
        total_tokens = 0
        total_llm_calls = 0
        total_tool_calls = 0
        agent_costs = {}
        tool_usage = {}
        model_usage = {}

        for task_id in task_ids:
            summary = self.get_task_summary(task_id)
            if not summary:
                continue
            total_cost       += summary.get("total_cost_usd", 0)
            total_tokens     += summary.get("total_tokens", 0)
            total_llm_calls  += summary.get("llm_call_count", 0)
            total_tool_calls += summary.get("tool_call_count", 0)

            for agent, cost in summary.get("cost_by_agent", {}).items():
                agent_costs[agent] = agent_costs.get(agent, 0) + cost

            for tool, count in summary.get("tool_usage", {}).items():
                tool_usage[tool] = tool_usage.get(tool, 0) + count

        return {
            "total_tasks":       len(task_ids),
            "total_cost_usd":    round(total_cost, 6),
            "total_tokens":      total_tokens,
            "total_llm_calls":   total_llm_calls,
            "total_tool_calls":  total_tool_calls,
            "cost_by_agent":     dict(sorted(agent_costs.items(),
                                  key=lambda x: x[1], reverse=True)),
            "tool_usage":        dict(sorted(tool_usage.items(),
                                  key=lambda x: x[1], reverse=True)),
            "avg_cost_per_task": round(total_cost / len(task_ids), 6) if task_ids else 0,
        }

    # ── Private ───────────────────────────────────────────────────────────────

    def _update_summary(
        self,
        task_id: str,
        llm_cost: float = 0,
        tokens: int = 0,
        tool_call: bool = False,
        escalation_wait_ms: float = 0,
        total_ms: float = None,
    ) -> None:
        key = f"cost:{task_id}:summary"
        raw = self.r.get(key)
        summary = json.loads(raw) if raw else {
            "task_id":            task_id,
            "total_cost_usd":     0.0,
            "total_tokens":       0,
            "llm_call_count":     0,
            "tool_call_count":    0,
            "escalation_wait_ms": 0.0,
            "total_duration_ms":  None,
            "cost_by_agent":      {},
            "tool_usage":         {},
            "created_at":         datetime.utcnow().isoformat(),
        }

        summary["total_cost_usd"]     = round(summary["total_cost_usd"] + llm_cost, 8)
        summary["total_tokens"]       += tokens
        if tokens > 0:                          # ← changed from "if llm_cost > 0"
            summary["llm_call_count"] += 1
        if tool_call:
            summary["tool_call_count"] += 1
        summary["escalation_wait_ms"] += escalation_wait_ms
        if total_ms is not None:
            summary["total_duration_ms"] = total_ms

        self.r.set(key, json.dumps(summary), ex=self.TTL_SECONDS)
        self.r.sadd("cost:all_tasks", task_id)


# Global instance
cost_tracker = CostTracker()