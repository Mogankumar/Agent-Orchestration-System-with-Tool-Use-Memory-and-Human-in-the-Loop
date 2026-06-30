"""
graph/state.py — The Shared State Schema

WHY THIS EXISTS:
In a multi-agent system, every agent is a function that reads from and writes
to a shared state object. This file defines the EXACT shape of that object.

Think of AgentState as a shared whiteboard in a war room:
  - Supervisor writes the execution plan
  - Specialists write their outputs
  - Reviewer writes quality scores
  - HITL system writes human decisions
  - Observability layer reads everything

By defining this as a TypedDict (not a plain dict), we get:
  1. Type safety — agents can't accidentally write to wrong fields
  2. LangGraph compatibility — LangGraph serializes TypedDicts to PostgreSQL
     for the checkpoint system that enables pause/resume (HITL)
  3. Self-documentation — anyone reading this file knows the full system state

LANGGRAPH STATE MANAGEMENT CONCEPT:
LangGraph treats state as IMMUTABLE per node. Each node receives the current
state, returns a PARTIAL update (only the fields it changed), and LangGraph
merges that update into the new state. This prevents race conditions when
specialists run in parallel — they write to different keys.
"""

from typing import TypedDict, Optional, Annotated
from enum import Enum
import operator


# ─────────────────────────────────────────────
# ENUMS — Named constants prevent typo bugs
# ─────────────────────────────────────────────

class SubTaskStatus(str, Enum):


    """
    Lifecycle of a single subtask.
    Using str Enum means these serialize cleanly to JSON/PostgreSQL.
    """


    PENDING   = "pending"    # Created but not yet started
    RUNNING   = "running"    # A specialist is working on it
    DONE      = "done"       # Completed successfully
    FAILED    = "failed"     # Failed after max retries


class EscalationLevel(str, Enum):


    """
    Not all human reviews are equal. These levels let us match
    the severity of a situation to the depth of review required.

    NOTIFY         → Just inform the human, proceed automatically
    APPROVE_ACTION → Human must approve the NEXT SINGLE action
    APPROVE_PLAN   → Human must review the FULL PLAN before any work
    TAKE_OVER      → Human provides the output directly; agents stand down
    """


    NOTIFY         = "notify"
    APPROVE_ACTION = "approve_action"
    APPROVE_PLAN   = "approve_plan"
    TAKE_OVER      = "take_over"


class SpecialistType(str, Enum):


    """
    The four specialist agents available for task assignment.
    The Supervisor must assign subtasks to one of these exact values.
    Having an enum prevents the LLM from hallucinating agent names.
    """


    RESEARCHER = "researcher"
    ANALYST    = "analyst"
    WRITER     = "writer"
    CODER      = "coder"


# ─────────────────────────────────────────────
# SUB-SCHEMAS — Building blocks of AgentState
# ─────────────────────────────────────────────

class SubTask(TypedDict):


    """
    Represents a single unit of work within an execution plan.

    WHY 'depends_on' EXISTS:
    Complex tasks have dependencies — you can't write the summary (subtask C)
    until you've done the research (subtask A) and analysis (subtask B).
    The 'depends_on' field is a list of subtask IDs that must be DONE before
    this subtask can start. LangGraph uses this to determine which subtasks
    can run in parallel vs. must run sequentially.

    WHY 'retry_count' EXISTS:
    Agents fail. Web searches time out. Code has bugs. Rather than crashing
    the whole system on first failure, we retry up to 2 times. After 2 failures
    on the same subtask, we escalate to a human. retry_count tracks where we are.
    """


    id:                    str               # Unique ID, e.g. "subtask_1"
    description:           str               # What needs to be done
    assigned_to:           SpecialistType    # Which specialist handles this
    depends_on:            list[str]         # IDs of subtasks that must finish first
    expected_output_format: str             # e.g. "JSON with keys: summary, sources"
    complexity:            str               # "low" | "medium" | "high"
    status:                SubTaskStatus
    output:                Optional[dict]    # Populated when status = DONE
    retry_count:           int               # 0, 1, or 2 — escalate at 2


class ReviewResult(TypedDict):


    """
    The Reviewer agent's assessment of a specialist's output.

    WHY 'quality_score' AS A FLOAT:
    A binary pass/fail is too coarse. A quality score (0.0-1.0) lets us:
      - Set configurable thresholds (e.g., escalate if score < 0.7)
      - Track quality trends over time in observability dashboards
      - Give the specialist calibrated feedback for retries
    """


    subtask_id:    str
    quality_score: float           # 0.0 (terrible) to 1.0 (perfect)
    passed:        bool            # True if quality_score >= threshold
    feedback:      str             # Specific feedback for retry if failed
    reviewed_at:   str             # ISO timestamp


class TraceEvent(TypedDict):


    """
    A single event in the execution trace.

    WHY WE EMBED TRACES IN STATE:
    We could send traces directly to an external system (Jaeger, etc.), but
    embedding them in AgentState means:
      1. The full trace is part of the checkpoint — it survives system restarts
      2. Human reviewers in the HITL interface can see the full decision history
      3. The replay system can reconstruct exactly what happened at each step

    In production you'd ALSO export to OpenTelemetry, but this in-state trace
    is the source of truth for the replay system.
    """


    event_type:  str    # "plan_created" | "subtask_started" | "tool_called" | etc.
    agent:       str    # Which agent generated this event
    timestamp:   str    # ISO timestamp
    data:        dict   # Event-specific payload
    cost_usd:    float  # LLM/tool cost for this event


# ─────────────────────────────────────────────
# THE MAIN STATE — The shared whiteboard
# ─────────────────────────────────────────────

class AgentState(TypedDict):


    """
    The complete shared state for one task execution.

    LANGGRAPH PARALLEL EXECUTION NOTE:
    When specialists run in parallel, they each return partial state updates.
    LangGraph merges these updates. To prevent conflicts:
      - Each specialist writes to its OWN KEY in 'completed_outputs' (subtask_id → output)
      - They never overwrite each other because their subtask IDs are unique
      - The Annotated[list, operator.add] on trace_events means parallel
        specialists can APPEND to it without clobbering each other

    FIELD GROUPINGS:
      [Task Identity]     task_id, user_id, original_request
      [Planning]          execution_plan, supervisor_confidence, memory_context
      [Execution]         completed_outputs, current_subtask_id, review_results
      [HITL]              escalation_required, escalation_level, escalation_context, human_decision
      [Observability]     trace_events, error_log, total_cost_usd
    """

    # ── Task Identity ──────────────────────────────────────────────────────────
    task_id:          str
    user_id:          str           # For memory scoping and GDPR deletion
    original_request: str           # The raw user input, never modified

    # ── Planning ───────────────────────────────────────────────────────────────
    execution_plan:        list[SubTask]    # Ordered list of subtasks
    supervisor_confidence: float            # 0.0–1.0; low triggers HITL
    memory_context:        list[dict]       # Retrieved long-term memories (Phase 2)

    # ── Execution ──────────────────────────────────────────────────────────────
    completed_outputs:  dict                  # subtask_id → output dict
    current_subtask_id: Optional[str]         # Which subtask is running RIGHT NOW
    review_results:     dict                  # subtask_id → ReviewResult

    # ── Human-in-the-Loop ─────────────────────────────────────────────────────
    escalation_required: bool
    escalation_level:    Optional[EscalationLevel]
    escalation_context:  Optional[dict]       # Full context packaged for human reviewer
    human_decision:      Optional[dict]       # What the human decided (approve/modify/reject)

    # ── Observability ──────────────────────────────────────────────────────────
    # Annotated with operator.add means parallel agents can APPEND without conflict
    trace_events: Annotated[list[TraceEvent], operator.add]
    error_log:    Annotated[list[dict], operator.add]
    total_cost_usd: float


def initial_state(task_id: str, user_id: str, request: str) -> AgentState:


    """
    Factory function to create a clean initial state for a new task.

    WHY A FACTORY FUNCTION:
    Directly constructing AgentState dicts is error-prone — you might forget
    a required field. This function guarantees every new task starts with
    a valid, complete state. It's the single source of truth for defaults.
    """

    
    return AgentState(
        task_id=task_id,
        user_id=user_id,
        original_request=request,
        execution_plan=[],
        supervisor_confidence=0.0,
        memory_context=[],
        completed_outputs={},
        current_subtask_id=None,
        review_results={},
        escalation_required=False,
        escalation_level=None,
        escalation_context=None,
        human_decision=None,
        trace_events=[],
        error_log=[],
        total_cost_usd=0.0,
    )