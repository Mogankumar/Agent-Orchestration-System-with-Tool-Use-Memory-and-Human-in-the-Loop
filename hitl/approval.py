"""
hitl/approval.py — Approval Handler

WHAT THIS FILE DOES:
Translates a human reviewer's decision into a concrete state update
that the LangGraph workflow can use to resume execution correctly.

THE FOUR DECISION PATHS:

APPROVED → State unchanged, graph continues from checkpoint
  - Simplest case — human agreed with the agent's plan
  - No state modification needed
  - Graph resumes from where it paused

MODIFIED → State updated with human's changes, graph continues
  - Human changed the execution plan
  - We update execution_plan in state with the modified version
  - Graph continues with the new plan

REJECTED → Current subtask marked as failed, human provides reason
  - Human said "don't do this subtask"
  - We mark the subtask as FAILED so scheduler skips it
  - Escalation context updated with rejection reason

TAKEN OVER → Human provides the output directly
  - Human said "I'll do this one myself"
  - We store human's output in completed_outputs as if a specialist did it
  - Mark subtask as DONE
  - Graph continues to next subtask

WHY THIS IS SEPARATE FROM queue.py:
queue.py handles the mechanics of storing/retrieving escalations.
approval.py handles the semantics of what each decision MEANS for the
graph state. These are different concerns and should be testable independently.
"""

import json
from datetime import datetime
from typing import Optional

from graph.state import AgentState, SubTaskStatus, EscalationLevel, TraceEvent


def process_decision(state: AgentState, decision: dict) -> dict:
    """
    Converts a human decision into a LangGraph state update.

    This is the bridge between the human review UI and the agent workflow.
    Every decision type produces a different state update that causes
    the graph to behave differently when it resumes.

    Returns a partial state update dict (same pattern as all LangGraph nodes).
    """
    action = decision.get("action")
    reviewer_id = decision.get("reviewer_id", "human")
    note = decision.get("note", "")

    print(f"\n[Approval] Processing decision: {action}")
    print(f"[Approval] Reviewer: {reviewer_id}")
    if note:
        print(f"[Approval] Note: {note[:100]}")

    # Create a trace event for this human decision
    decision_event = TraceEvent(
        event_type="human_decision",
        agent="human_reviewer",
        timestamp=datetime.utcnow().isoformat(),
        data={
            "action":      action,
            "reviewer_id": reviewer_id,
            "note":        note,
            "escalation_level": state.get("escalation_level"),
        },
        cost_usd=0.0,
    )

    if action == "approved":
        return _handle_approved(state, decision, decision_event)
    elif action == "modified":
        return _handle_modified(state, decision, decision_event)
    elif action == "rejected":
        return _handle_rejected(state, decision, decision_event)
    elif action == "taken_over":
        return _handle_taken_over(state, decision, decision_event)
    else:
        return {
            "error_log": [{"error": f"Unknown decision action: {action}"}],
            "trace_events": [decision_event],
            "escalation_required": False,
        }


def _handle_approved(state: AgentState, decision: dict, trace_event: TraceEvent) -> dict:
    """
    Human approved — clear escalation flags and continue.

    State changes:
      - escalation_required = False (allow graph to continue)
      - escalation_level = None
      - escalation_context = None
      - human_decision = the approval record
    """
    print("[Approval] ✓ Approved — resuming execution as planned")

    return {
        "escalation_required": False,
        "escalation_level":    None,
        "escalation_context":  None,
        "human_decision": {
            "action":      "approved",
            "reviewer_id": decision.get("reviewer_id"),
            "note":        decision.get("note", ""),
            "decided_at":  decision.get("decided_at"),
        },
        "trace_events": [trace_event],
    }


def _handle_modified(state: AgentState, decision: dict, trace_event: TraceEvent) -> dict:
    """
    Human modified the plan — update execution_plan and continue.

    The reviewer can:
      - Remove subtasks they don't want executed
      - Change which specialist is assigned
      - Change the description to guide the specialist differently
      - Reorder subtasks (though dependencies must still be valid)

    State changes:
      - execution_plan = human's modified version
      - escalation flags cleared
    """
    modified_plan = decision.get("modified_plan", [])

    if not modified_plan:
        # No actual modifications — treat as approved
        print("[Approval] Modified action but no plan provided — treating as approved")
        return _handle_approved(state, decision, trace_event)

    print(f"[Approval] ✏️  Plan modified — {len(modified_plan)} subtasks in new plan")

    # Ensure all subtasks in modified plan have required fields
    validated_plan = []
    for subtask in modified_plan:
        validated_plan.append({
            "id":                    subtask.get("id", ""),
            "description":           subtask.get("description", ""),
            "assigned_to":           subtask.get("assigned_to", "researcher"),
            "depends_on":            subtask.get("depends_on", []),
            "expected_output_format": subtask.get("expected_output_format", "text"),
            "complexity":            subtask.get("complexity", "medium"),
            "status":                SubTaskStatus.PENDING.value,
            "output":                None,
            "retry_count":           0,
        })

    return {
        "execution_plan":      validated_plan,
        "escalation_required": False,
        "escalation_level":    None,
        "escalation_context":  None,
        "human_decision": {
            "action":        "modified",
            "reviewer_id":   decision.get("reviewer_id"),
            "note":          decision.get("note", ""),
            "decided_at":    decision.get("decided_at"),
            "subtask_count": len(validated_plan),
        },
        "trace_events": [trace_event],
    }


def _handle_rejected(state: AgentState, decision: dict, trace_event: TraceEvent) -> dict:
    """
    Human rejected the current action — mark subtask as failed and move on.

    WHY MARK AS FAILED INSTEAD OF REMOVING:
    Keeping the subtask in the plan with FAILED status gives us a complete
    audit trail. We can see exactly what was planned, what was rejected,
    and why. Removing it would lose that information.

    State changes:
      - current subtask marked as FAILED in execution_plan
      - escalation flags cleared (scheduler will move to next subtask)
    """
    current_id = state.get("current_subtask_id")
    print(f"[Approval] ✗ Rejected — marking subtask '{current_id}' as failed")

    updated_plan = [
        {**st, "status": SubTaskStatus.FAILED.value}
        if st["id"] == current_id else st
        for st in state.get("execution_plan", [])
    ]

    return {
        "execution_plan":      updated_plan,
        "escalation_required": False,
        "escalation_level":    None,
        "escalation_context":  None,
        "human_decision": {
            "action":      "rejected",
            "reviewer_id": decision.get("reviewer_id"),
            "note":        decision.get("note", ""),
            "decided_at":  decision.get("decided_at"),
            "subtask_id":  current_id,
            "reason":      decision.get("note", "Rejected by human reviewer"),
        },
        "error_log": [{
            "agent":      "human_reviewer",
            "error":      f"Subtask '{current_id}' rejected: {decision.get('note', '')}",
            "subtask_id": current_id,
        }],
        "trace_events": [trace_event],
    }


def _handle_taken_over(state: AgentState, decision: dict, trace_event: TraceEvent) -> dict:
    """
    Human took over — store their output and mark subtask as done.

    This is the most powerful escalation outcome. The human says
    "I'll do this one myself" and provides the output directly.
    The agent system treats this exactly like a successful specialist output.

    State changes:
      - completed_outputs updated with human's output
      - current subtask marked as DONE
      - escalation flags cleared
      - graph continues to reviewer (who should pass human output at high score)
    """
    current_id = state.get("current_subtask_id")
    human_output_text = decision.get("human_output", "")

    print(f"[Approval] 👤 Taken over — human provided output for '{current_id}'")

    # Package human output in same format as specialist output
    human_output = {
        "content":     human_output_text,
        "specialist":  "human_reviewer",
        "provided_by": decision.get("reviewer_id", "human"),
        "provided_at": decision.get("decided_at", datetime.utcnow().isoformat()),
    }

    # Mark the subtask as done in the plan
    updated_plan = [
        {**st, "status": SubTaskStatus.DONE.value, "output": human_output}
        if st["id"] == current_id else st
        for st in state.get("execution_plan", [])
    ]

    # Store in completed_outputs
    updated_outputs = {
        **state.get("completed_outputs", {}),
        current_id: human_output,
    }

    return {
        "execution_plan":      updated_plan,
        "completed_outputs":   updated_outputs,
        "escalation_required": False,
        "escalation_level":    None,
        "escalation_context":  None,
        "human_decision": {
            "action":      "taken_over",
            "reviewer_id": decision.get("reviewer_id"),
            "note":        decision.get("note", ""),
            "decided_at":  decision.get("decided_at"),
            "subtask_id":  current_id,
            "output_length": len(human_output_text),
        },
        "trace_events": [trace_event],
    }