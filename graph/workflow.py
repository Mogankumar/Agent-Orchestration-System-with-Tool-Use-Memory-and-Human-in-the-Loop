"""
graph/workflow.py — LangGraph Workflow (Phase 4: Full Observability)

CHANGES FROM PHASE 3:
  - Every node now saves a checkpoint to the replay system
  - tracer.start_task() / end_task() wrap the full execution
  - cost_tracker.record_task_complete() called on finish
"""

import time
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from graph.state import AgentState, SubTaskStatus, EscalationLevel, TraceEvent
from agents.supervisor_phase2 import SupervisorAgent
from agents.specialists import get_specialist
from agents.reviewer import ReviewerAgent
from hitl.triggers import evaluate_triggers, TriggerResult
from hitl.queue import approval_queue
from hitl.approval import process_decision
from observability.tracer import tracer
from observability.cost_tracker import cost_tracker
from observability.replay import replay_system

supervisor   = SupervisorAgent()
reviewer     = ReviewerAgent()
checkpointer = MemorySaver()


# ─────────────────────────────────────────────
# CHECKPOINT HELPER
# ─────────────────────────────────────────────

def _checkpoint(node_name: str, state: AgentState) -> None:
    """Saves state snapshot after every node for the replay system."""
    try:
        replay_system.save_checkpoint(state["task_id"], node_name, dict(state))
    except Exception as e:
        pass  # Non-critical — never crash the main flow for observability


# ─────────────────────────────────────────────
# NODE FUNCTIONS
# ─────────────────────────────────────────────

def supervisor_plan_node(state: AgentState) -> dict:
    span = tracer.start_span(state["task_id"], "supervisor.plan", "supervisor")
    result = supervisor.plan(state)
    tracer.end_span(span, "ok", attributes={
        "subtask_count":  len(result.get("execution_plan", [])),
        "confidence":     result.get("supervisor_confidence", 0),
        "memories_used":  len(result.get("memory_context", [])),
    })
    updated = {**state, **result}
    _checkpoint("supervisor_plan", updated)
    return result


def route_next_subtask_node(state: AgentState) -> dict:
    plan = state.get("execution_plan", [])
    completed_ids = {
        st["id"] for st in plan
        if st["status"] == SubTaskStatus.DONE.value
    }
    eligible = [
        st for st in plan
        if st["status"] == SubTaskStatus.PENDING.value
        and all(dep_id in completed_ids for dep_id in st["depends_on"])
    ]

    if not eligible:
        print("[Scheduler] All subtasks complete — proceeding to synthesis")
        return {"current_subtask_id": None}

    next_subtask = eligible[0]
    print(f"[Scheduler] Next subtask: {next_subtask['id']} → {next_subtask['assigned_to']}")

    updated_plan = [
        {**st, "status": SubTaskStatus.RUNNING.value}
        if st["id"] == next_subtask["id"] else st
        for st in plan
    ]
    return {
        "current_subtask_id": next_subtask["id"],
        "execution_plan":     updated_plan,
    }


def run_specialist_node(state: AgentState) -> dict:
    subtask_id = state.get("current_subtask_id")
    if not subtask_id:
        return {}

    subtask = next(
        (st for st in state["execution_plan"] if st["id"] == subtask_id),
        None
    )
    if not subtask:
        return {"error_log": [{"error": f"Subtask {subtask_id} not found"}]}

    span = tracer.start_span(
        state["task_id"], f"specialist.{subtask['assigned_to']}",
        subtask["assigned_to"],
        attributes={"subtask_id": subtask_id, "description": subtask["description"][:80]}
    )

    specialist = get_specialist(subtask["assigned_to"])
    result = specialist.execute_subtask(state)

    status = "ok" if subtask_id in result.get("completed_outputs", {}) else "error"
    tracer.end_span(span, status)

    updated = {**state, **result}
    _checkpoint(f"specialist_{subtask['assigned_to']}", updated)
    return result


def reviewer_node(state: AgentState) -> dict:
    span = tracer.start_span(
        state["task_id"], "reviewer",
        "reviewer",
        attributes={"subtask_id": state.get("current_subtask_id", "")}
    )
    result = reviewer.review(state)

    review = result.get("review_results", {}).get(
        state.get("current_subtask_id", ""), {}
    )
    tracer.end_span(span, "ok", attributes={
        "quality_score": review.get("quality_score", 0),
        "passed":        review.get("passed", False),
    })

    updated = {**state, **result}
    _checkpoint("reviewer", updated)
    return result


def synthesize_node(state: AgentState) -> dict:
    span = tracer.start_span(state["task_id"], "supervisor.synthesize", "supervisor")
    result = supervisor.synthesize(state)
    output_len = len(
        result.get("completed_outputs", {})
              .get("final_output", {})
              .get("content", "")
    )
    tracer.end_span(span, "ok", attributes={"output_length": output_len})

    # End the task trace
    updated = {**state, **result}
    _checkpoint("synthesize", updated)
    tracer.end_task(state["task_id"], "completed", updated)

    # Record wall-clock time
    trace = tracer.get_trace(state["task_id"])
    if trace and trace.get("total_duration_ms"):
        cost_tracker.record_task_complete(
            state["task_id"],
            trace["total_duration_ms"]
        )

    return result


def escalation_node(state: AgentState) -> dict:
    level   = state.get("escalation_level")
    context = state.get("escalation_context", {})

    print(f"\n[HITL] 🔴 ESCALATION — Level: {level}")

    trigger_result = TriggerResult(
        should_escalate=True,
        level=level if isinstance(level, EscalationLevel)
              else EscalationLevel(level) if level
              else EscalationLevel.APPROVE_ACTION,
        reason=context.get("reason", "Escalation triggered") if context else "Escalation triggered",
        trigger_name=context.get("trigger_name", "unknown") if context else "unknown",
        context=context or {},
    )

    escalation_id = approval_queue.push_escalation(
        task_id=state["task_id"],
        state=dict(state),
        trigger_result=trigger_result,
    )

    print(f"[HITL] Escalation ID: {escalation_id}")
    print(f"[HITL] → Submit via: POST /hitl/escalations/{escalation_id}/decide")
    print(f"[HITL] → Review UI:  http://localhost:8000/review")

    start_wait = time.time()
    timeout_seconds = 300
    poll_interval   = 2
    elapsed         = 0

    while elapsed < timeout_seconds:
        decision = approval_queue.get_decision(escalation_id)
        if decision:
            wait_ms = (time.time() - start_wait) * 1000
            cost_tracker.record_escalation_wait(state["task_id"], wait_ms)
            tracer.record_escalation(
                task_id=state["task_id"],
                escalation_id=escalation_id,
                level=str(level),
                trigger=trigger_result.trigger_name or "unknown",
                wait_ms=wait_ms,
                decision=decision["action"],
            )
            print(f"\n[HITL] ✅ Decision: {decision['action']} ({wait_ms:.0f}ms wait)")
            approval_queue.mark_resolved(escalation_id)
            result = process_decision(state, decision)
            updated = {**state, **result}
            _checkpoint("escalation", updated)
            return result

        time.sleep(poll_interval)
        elapsed += poll_interval
        if elapsed % 30 == 0:
            print(f"[HITL] Still waiting... ({elapsed}s elapsed)")

    # Timeout
    print(f"[HITL] ⏱️  Timeout — auto-approving")
    wait_ms = timeout_seconds * 1000
    cost_tracker.record_escalation_wait(state["task_id"], wait_ms)
    return {
        "escalation_required": False,
        "escalation_level":    None,
        "escalation_context":  None,
        "human_decision": {
            "action":  "approved",
            "note":    "Auto-approved after timeout",
        },
    }


# ─────────────────────────────────────────────
# CONDITIONAL EDGES
# ─────────────────────────────────────────────

def should_escalate_plan(state: AgentState) -> str:
    if state.get("escalation_required"):
        return "escalate"
    trigger_result = evaluate_triggers(state)
    if trigger_result.should_escalate:
        return "escalate"
    return "schedule"


def should_continue_or_synthesize(state: AgentState) -> str:
    return "run" if state.get("current_subtask_id") else "synthesize"


def after_review(state: AgentState) -> str:
    if state.get("escalation_required"):
        return "escalate"
    current_id = state.get("current_subtask_id")
    if not current_id:
        return "schedule"
    review = state.get("review_results", {}).get(current_id)
    if review and not review["passed"]:
        subtask = next(
            (st for st in state["execution_plan"] if st["id"] == current_id),
            None
        )
        if subtask and subtask["retry_count"] < 2:
            return "retry"
    return "schedule"


# ─────────────────────────────────────────────
# GRAPH CONSTRUCTION
# ─────────────────────────────────────────────

def build_workflow():
    graph = StateGraph(AgentState)

    graph.add_node("supervisor_plan",    supervisor_plan_node)
    graph.add_node("route_next_subtask", route_next_subtask_node)
    graph.add_node("run_specialist",     run_specialist_node)
    graph.add_node("reviewer",           reviewer_node)
    graph.add_node("synthesize",         synthesize_node)
    graph.add_node("escalation",         escalation_node)

    graph.set_entry_point("supervisor_plan")

    graph.add_conditional_edges(
        "supervisor_plan",
        should_escalate_plan,
        {"escalate": "escalation", "schedule": "route_next_subtask"}
    )
    graph.add_conditional_edges(
        "route_next_subtask",
        should_continue_or_synthesize,
        {"run": "run_specialist", "synthesize": "synthesize"}
    )
    graph.add_edge("run_specialist", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        after_review,
        {"retry": "run_specialist", "schedule": "route_next_subtask", "escalate": "escalation"}
    )
    graph.add_edge("escalation", "route_next_subtask")
    graph.add_edge("synthesize", END)

    compiled = graph.compile(checkpointer=checkpointer)
    print("[Workflow] Graph compiled (Phase 4 — Full Observability)")
    return compiled


def invoke_with_tracing(request: str, user_id: str, task_id: str) -> dict:
    """
    Wraps workflow.invoke() with full tracing.
    Use this instead of workflow.invoke() directly from the API.
    """
    state = initial_state(task_id, user_id, request)

    # Start the root trace
    tracer.start_task(task_id, user_id, request)

    try:
        final_state = workflow.invoke(
            state,
            config={"configurable": {"thread_id": task_id}},
        )
        return final_state
    except Exception as e:
        tracer.end_task(task_id, "failed", {})
        raise


from graph.state import initial_state
workflow = build_workflow()