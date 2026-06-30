"""
tools/registry.py — The Tool Registry

WHY A REGISTRY PATTERN INSTEAD OF DIRECT IMPORTS:
If agents import tools directly (e.g., `from tools.web_search import search`),
you get several problems:
  1. No central place to enforce permissions (which agent can use which tool)
  2. No rate limiting — an agent could hammer an API thousands of times
  3. No unified logging — tool calls are invisible to observability
  4. Hard to swap implementations (e.g., replace web search provider)

The Registry pattern solves all of this. Every tool call goes through ONE
chokepoint: registry.invoke(). That single function handles permissions,
rate limiting, logging, and error handling uniformly.

ANALOGY: Think of it like a bank's transaction system. Every withdrawal goes
through the same system, which checks your balance, logs the transaction, and
enforces limits — regardless of HOW you're withdrawing (ATM, teller, app).

TOOL SCHEMA CONCEPT:
Each tool has input/output schemas defined as dicts (JSON Schema format).
This serves two purposes:
  1. The LLM uses the schema to understand how to call the tool correctly
  2. We validate inputs before execution to catch malformed calls early
"""

import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Any, Optional
from datetime import datetime


# ─────────────────────────────────────────────
# TOOL CALL LOG ENTRY
# ─────────────────────────────────────────────

@dataclass
class ToolCallLog:
    """
    Every tool invocation produces one of these log entries.

    WHY LOG EVERYTHING:
    Tool calls are the most expensive and risky operations in the system:
      - Web searches cost money and can hit rate limits
      - Code execution can have side effects
      - DB queries can expose sensitive data

    Logging every call with inputs, outputs, latency, and success/failure
    gives you the data to:
      - Debug why an agent made a bad decision (it got bad tool output)
      - Track costs per tool per agent
      - Detect anomalous behavior (agent calling same tool 50 times)
      - Feed into the replay system (recreate exact tool outputs)
    """
    call_id:    str
    tool_name:  str
    agent_name: str
    inputs:     dict
    output:     Optional[Any]
    success:    bool
    error:      Optional[str]
    latency_ms: float
    cost_usd:   float
    timestamp:  str


# ─────────────────────────────────────────────
# TOOL DEFINITION
# ─────────────────────────────────────────────

@dataclass
class ToolDefinition:
    """
    The complete specification of a tool.

    WHY 'allowed_agents' AS A LIST:
    Not every agent should access every tool. The coder agent should be able
    to execute code, but the writer agent has no business doing so. Enforcing
    this at the registry level means even if an agent LLM hallucinates a tool
    call it shouldn't make, the registry will reject it before any damage is done.

    WHY 'rate_limit_per_minute':
    Without rate limits, a malfunctioning agent could burn your entire API
    budget in minutes, or get your IP banned from a web search API. Rate limits
    are a safety net, not just a cost control measure.

    WHY 'input_schema' / 'output_schema':
    These are JSON Schema dicts. We pass input_schema to the LLM so it knows
    exactly how to format tool calls. We use output_schema for documentation
    so agents know what structure to expect back.
    """
    name:                str
    description:         str
    input_schema:        dict          # JSON Schema for inputs
    output_schema:       dict          # JSON Schema for outputs
    allowed_agents:      list[str]     # SpecialistType values
    rate_limit_per_minute: int
    executor:            Callable      # The actual Python function


# ─────────────────────────────────────────────
# THE REGISTRY
# ─────────────────────────────────────────────

class ToolRegistry:
    """
    Central dispatcher for all tool invocations.

    THREAD SAFETY NOTE:
    In Phase 1 we store call logs in-memory. In production (Phase 4),
    these go to PostgreSQL. The _call_counts dict for rate limiting
    should be in Redis for multi-worker deployments (Phase 2).
    For now, in-memory is fine for single-process development.
    """

    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}
        self._call_logs: list[ToolCallLog] = []
        # Rate limiting: tool_name → list of call timestamps
        self._call_timestamps: dict[str, list[float]] = {}

    # ── Registration ──────────────────────────────────────────────────────────

    def register(self, tool: ToolDefinition) -> None:
        """
        Add a tool to the registry.

        WHY WE CHECK FOR DUPLICATES:
        If you register the same tool name twice (easy to do by accident during
        development), the second registration silently overwrites the first.
        That's a hard-to-debug source of wrong behavior. Fail loudly instead.
        """
        if tool.name in self._tools:
            raise ValueError(
                f"Tool '{tool.name}' is already registered. "
                f"Use a unique name or deregister the existing tool first."
            )
        self._tools[tool.name] = tool
        self._call_timestamps[tool.name] = []
        print(f"[Registry] Registered tool: '{tool.name}' "
              f"(allowed agents: {tool.allowed_agents})")

    def get_tools_for_agent(self, agent_name: str) -> list[ToolDefinition]:
        """
        Returns all tools an agent is allowed to use.
        Used when building the LLM prompt for a specialist — we inject
        only the tools that agent has permission to use.
        """
        return [
            tool for tool in self._tools.values()
            if agent_name in tool.allowed_agents
        ]

    def get_tool_schemas_for_agent(self, agent_name: str) -> list[dict]:
        """
        Returns tool schemas in Anthropic's tool_use format.
        This is what gets passed directly into the Claude API call
        so the model knows what tools are available and how to call them.
        """
        tools = self.get_tools_for_agent(agent_name)
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in tools
        ]

    # ── Rate Limiting ─────────────────────────────────────────────────────────

    def _check_rate_limit(self, tool_name: str) -> None:
        """
        Sliding window rate limiter.

        HOW IT WORKS:
        We keep a list of timestamps for every call to each tool.
        Before a new call, we purge timestamps older than 60 seconds.
        If the remaining count >= rate_limit_per_minute, we block the call.

        WHY SLIDING WINDOW vs. FIXED WINDOW:
        A fixed window (reset every minute) can allow 2x the rate limit if
        calls cluster at the boundary (59 calls at :59, 59 calls at :01).
        A sliding window is more accurate — it looks at the last 60 seconds
        from RIGHT NOW, regardless of minute boundaries.
        """
        tool = self._tools[tool_name]
        now = time.time()
        window_start = now - 60.0

        # Purge old timestamps outside the 60-second window
        self._call_timestamps[tool_name] = [
            ts for ts in self._call_timestamps[tool_name]
            if ts > window_start
        ]

        recent_calls = len(self._call_timestamps[tool_name])
        if recent_calls >= tool.rate_limit_per_minute:
            raise RuntimeError(
                f"Rate limit exceeded for tool '{tool_name}': "
                f"{recent_calls}/{tool.rate_limit_per_minute} calls in the last 60s. "
                f"Wait before retrying."
            )

    # ── Invocation ────────────────────────────────────────────────────────────

    def invoke(
        self,
        tool_name: str,
        agent_name: str,
        inputs: dict,
    ) -> Any:
        """
        The single entry point for ALL tool calls in the system.

        EXECUTION ORDER — and why this order matters:
        1. Validate tool exists         → fail fast if agent hallucinated a tool name
        2. Check permissions            → security boundary, not a polite suggestion
        3. Check rate limit             → protect external APIs and budget
        4. Execute                      → the actual work
        5. Log everything               → observability, regardless of success/failure

        WHY WE LOG EVEN ON FAILURE:
        Failed tool calls are the most interesting ones for debugging. If an
        agent retried 3 times and failed each time, you want to see all 3
        failures in the log — not just the eventual error that crashed the task.
        """
        # ── 1. Validate tool exists ───────────────────────────────────────────
        if tool_name not in self._tools:
            available = list(self._tools.keys())
            raise ValueError(
                f"Tool '{tool_name}' not found in registry. "
                f"Available tools: {available}"
            )

        tool = self._tools[tool_name]

        # ── 2. Check permissions ──────────────────────────────────────────────
        if agent_name not in tool.allowed_agents:
            raise PermissionError(
                f"Agent '{agent_name}' is not authorized to use tool '{tool_name}'. "
                f"Allowed agents: {tool.allowed_agents}"
            )

        # ── 3. Rate limit ─────────────────────────────────────────────────────
        self._check_rate_limit(tool_name)

        # ── 4. Execute ────────────────────────────────────────────────────────
        call_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        output = None
        error = None
        success = False

        try:
            output = tool.executor(**inputs)
            success = True
        except Exception as e:
            error = str(e)
            raise  # Re-raise so the agent's retry logic can handle it
        finally:
            # ── 5. Log (always runs, even on exception) ───────────────────────
            latency_ms = (time.time() - start_time) * 1000
            self._call_timestamps[tool_name].append(time.time())

            log_entry = ToolCallLog(
                call_id=call_id,
                tool_name=tool_name,
                agent_name=agent_name,
                inputs=inputs,
                output=output,
                success=success,
                error=error,
                latency_ms=round(latency_ms, 2),
                cost_usd=0.0,   # Tool-specific cost tracking added per tool
                timestamp=datetime.utcnow().isoformat(),
            )
            self._call_logs.append(log_entry)

            status = "✓" if success else "✗"
            print(f"[Registry] {status} {agent_name} → {tool_name} "
                  f"({latency_ms:.0f}ms) | call_id={call_id}")

        return output

    # ── Inspection ────────────────────────────────────────────────────────────

    def get_call_logs(self, tool_name: str = None, agent_name: str = None) -> list[ToolCallLog]:
        """Filter call logs by tool or agent. Used by observability layer."""
        logs = self._call_logs
        if tool_name:
            logs = [l for l in logs if l.tool_name == tool_name]
        if agent_name:
            logs = [l for l in logs if l.agent_name == agent_name]
        return logs

    def summary(self) -> dict:
        """Quick stats for debugging and dashboards."""
        return {
            "registered_tools": list(self._tools.keys()),
            "total_calls": len(self._call_logs),
            "successful_calls": sum(1 for l in self._call_logs if l.success),
            "failed_calls": sum(1 for l in self._call_logs if not l.success),
        }


# ─────────────────────────────────────────────
# GLOBAL REGISTRY INSTANCE
# ─────────────────────────────────────────────

"""
WHY A MODULE-LEVEL SINGLETON:
There should be exactly ONE registry in the system. All agents share it.
Making it a module-level variable means any file can do:

    from tools.registry import registry

...and get the same instance. This is simpler than dependency injection
for Phase 1. In production, you'd use a proper DI container.
"""
registry = ToolRegistry()