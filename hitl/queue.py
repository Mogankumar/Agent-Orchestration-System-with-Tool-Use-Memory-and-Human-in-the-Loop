"""
hitl/queue.py — The Approval Queue

WHAT THE APPROVAL QUEUE DOES:
When escalation triggers, the system needs to:
  1. Package all context the human needs to make a decision
  2. Store it somewhere persistent (survives server restarts)
  3. Notify that a review is pending
  4. Wait for the human's decision
  5. Return that decision to the graph so execution can resume

WHY REDIS FOR THE QUEUE:
  - Fast — human reviewer sees the escalation immediately
  - Persistent — survives server restarts (unlike in-memory queues)
  - TTL support — stale pending reviews auto-expire after 24h
  - List operations — rpush/lpop gives us a proper FIFO queue
  - Hash operations — store full context per escalation_id

QUEUE STRUCTURE IN REDIS:
  hitl:queue              → Redis list of escalation_ids (FIFO order)
  hitl:escalation:{id}    → Redis hash with full context
  hitl:decision:{id}      → Redis string with human decision (set when decided)

THE PAUSE/RESUME MECHANISM:
When an escalation is pushed to the queue, the LangGraph workflow
is configured with interrupt_before=["escalation"] which pauses
the graph at that node and serializes full state to PostgreSQL.

The graph stays paused until resume_after_decision() is called,
which updates the state with the human's decision and invokes
the graph to continue from the checkpoint.

In Phase 3 we implement this with a polling mechanism — the
escalation node checks Redis for a decision. In production you'd
use WebSockets for real-time notification.
"""

import json
import os
import uuid
from datetime import datetime
from typing import Optional

import redis

from graph.state import EscalationLevel


def get_redis_client() -> redis.Redis:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
    return redis.from_url(redis_url, decode_responses=True)


class ApprovalQueue:
    """
    Manages the queue of pending human review requests.

    ESCALATION LIFECYCLE:
    1. push_escalation()    → creates escalation, adds to queue
    2. get_pending()        → reviewer UI fetches pending escalations
    3. get_escalation()     → reviewer UI fetches full context for one
    4. submit_decision()    → human submits their decision
    5. get_decision()       → graph checks if decision is ready
    6. mark_resolved()      → escalation removed from queue

    DECISION TYPES:
    "approved"   → proceed as planned
    "modified"   → proceed with human's modifications
    "rejected"   → don't proceed, human provides reason
    "taken_over" → human provides the output directly
    """

    TTL_SECONDS = 86400  # 24 hours

    def __init__(self, redis_client: Optional[redis.Redis] = None):
        self.r = redis_client or get_redis_client()

    # ── Queue keys ────────────────────────────────────────────────────────────

    def _queue_key(self) -> str:
        return "hitl:queue"

    def _escalation_key(self, escalation_id: str) -> str:
        return f"hitl:escalation:{escalation_id}"

    def _decision_key(self, escalation_id: str) -> str:
        return f"hitl:decision:{escalation_id}"

    # ── Pushing escalations ───────────────────────────────────────────────────

    def push_escalation(
        self,
        task_id: str,
        state: dict,
        trigger_result,
    ) -> str:
        """
        Packages and stores an escalation for human review.

        WHAT WE PACKAGE:
        Everything the human needs to make an informed decision:
          - Original request (what the user asked for)
          - Full execution plan (what the supervisor planned)
          - Completed steps so far (what's already done)
          - Current decision point (what needs approval)
          - Agent's reasoning (why it planned this way)
          - Relevant memories (what worked in similar past tasks)
          - Escalation trigger details (why we're escalating)

        WHY SO MUCH CONTEXT:
        The human reviewer is making a consequential decision. They need
        enough context to understand what's happening without having to
        dig through logs. The package should be self-contained.
        """
        escalation_id = str(uuid.uuid4())[:12]

        # Extract completed subtask summaries
        completed_steps = []
        for subtask in state.get("execution_plan", []):
            if subtask.get("status") == "done":
                completed_steps.append({
                    "id": subtask["id"],
                    "description": subtask["description"],
                    "assigned_to": subtask["assigned_to"],
                })

        # Find current/pending subtask
        current_subtask = None
        current_id = state.get("current_subtask_id")
        if current_id:
            current_subtask = next(
                (st for st in state.get("execution_plan", [])
                 if st["id"] == current_id),
                None
            )

        # Package everything the reviewer needs
        escalation_data = {
            "escalation_id":   escalation_id,
            "task_id":         task_id,
            "user_id":         state.get("user_id", "unknown"),
            "status":          "pending",
            "created_at":      datetime.utcnow().isoformat(),

            # What happened
            "original_request":    state.get("original_request", ""),
            "execution_plan":      json.dumps(state.get("execution_plan", [])),
            "completed_steps":     json.dumps(completed_steps),
            "current_subtask":     json.dumps(current_subtask),
            "completed_outputs":   json.dumps(
                {k: v for k, v in state.get("completed_outputs", {}).items()
                 if k != "final_output"}  # Exclude final output (not done yet)
            ),

            # Why we're escalating
            "escalation_level":  trigger_result.level.value if trigger_result.level else "unknown",
            "trigger_name":      trigger_result.trigger_name or "unknown",
            "trigger_reason":    trigger_result.reason,
            "trigger_context":   json.dumps(trigger_result.context),

            # Supervisor's reasoning
            "supervisor_confidence": state.get("supervisor_confidence", 0.0),
            "memory_context":        json.dumps(state.get("memory_context", [])),
        }

        # Store the full escalation context
        self.r.hset(self._escalation_key(escalation_id), mapping=escalation_data)
        self.r.expire(self._escalation_key(escalation_id), self.TTL_SECONDS)

        # Add to the pending queue (FIFO)
        self.r.rpush(self._queue_key(), escalation_id)

        print(f"[ApprovalQueue] 📋 Escalation queued: {escalation_id}")
        print(f"[ApprovalQueue] Task: {task_id} | Level: {trigger_result.level}")
        print(f"[ApprovalQueue] Reason: {trigger_result.reason[:80]}...")

        return escalation_id

    # ── Reading the queue ─────────────────────────────────────────────────────

    def get_pending_escalations(self) -> list[dict]:
        """
        Returns all pending escalations for the review UI.
        Ordered by creation time (oldest first — FIFO).
        """
        # Get all escalation IDs in queue order
        escalation_ids = self.r.lrange(self._queue_key(), 0, -1)

        pending = []
        for esc_id in escalation_ids:
            data = self.r.hgetall(self._escalation_key(esc_id))
            if data and data.get("status") == "pending":
                pending.append({
                    "escalation_id":     data["escalation_id"],
                    "task_id":           data["task_id"],
                    "user_id":           data.get("user_id", ""),
                    "escalation_level":  data["escalation_level"],
                    "trigger_name":      data["trigger_name"],
                    "trigger_reason":    data["trigger_reason"],
                    "original_request":  data["original_request"][:100],
                    "created_at":        data["created_at"],
                    "supervisor_confidence": float(data.get("supervisor_confidence", 0)),
                })

        return pending

    def get_escalation(self, escalation_id: str) -> Optional[dict]:
        """
        Returns the full context for a specific escalation.
        Called when the reviewer clicks into a specific review.
        """
        data = self.r.hgetall(self._escalation_key(escalation_id))
        if not data:
            return None

        # Deserialize JSON fields
        return {
            **data,
            "execution_plan":    json.loads(data.get("execution_plan", "[]")),
            "completed_steps":   json.loads(data.get("completed_steps", "[]")),
            "current_subtask":   json.loads(data.get("current_subtask", "null")),
            "completed_outputs": json.loads(data.get("completed_outputs", "{}")),
            "trigger_context":   json.loads(data.get("trigger_context", "{}")),
            "memory_context":    json.loads(data.get("memory_context", "[]")),
            "supervisor_confidence": float(data.get("supervisor_confidence", 0)),
        }

    def get_queue_depth(self) -> int:
        """Returns how many escalations are pending. Used for monitoring."""
        return self.r.llen(self._queue_key())

    # ── Submitting decisions ──────────────────────────────────────────────────

    def submit_decision(
        self,
        escalation_id: str,
        action: str,
        reviewer_id: str,
        note: str = "",
        modified_plan: Optional[list] = None,
        human_output: Optional[str] = None,
    ) -> dict:
        """
        Records a human reviewer's decision.

        ACTIONS:
        "approved"   → agent continues as planned
        "modified"   → agent uses modified_plan instead of original
        "rejected"   → agent stops this subtask, logs rejection
        "taken_over" → human_output is used directly as subtask output

        WHY WE STORE THE DECISION SEPARATELY:
        The escalation context and the decision are written at different times
        by different parties (system vs. human). Keeping them separate means:
          - The decision can be written atomically without locking the escalation
          - The graph can poll just the decision key without fetching all context
          - We have a clean audit trail: what was presented vs. what was decided
        """
        if action not in ("approved", "modified", "rejected", "taken_over"):
            raise ValueError(
                f"Invalid action '{action}'. "
                f"Must be: approved, modified, rejected, taken_over"
            )

        decision = {
            "escalation_id": escalation_id,
            "action":        action,
            "reviewer_id":   reviewer_id,
            "note":          note,
            "decided_at":    datetime.utcnow().isoformat(),
            "modified_plan": json.dumps(modified_plan or []),
            "human_output":  human_output or "",
        }

        # Store the decision (graph polls this key)
        self.r.set(
            self._decision_key(escalation_id),
            json.dumps(decision),
            ex=self.TTL_SECONDS
        )

        # Update escalation status
        self.r.hset(
            self._escalation_key(escalation_id),
            mapping={"status": "decided", "decided_at": datetime.utcnow().isoformat()}
        )

        # Remove from pending queue
        self.r.lrem(self._queue_key(), 0, escalation_id)

        print(f"[ApprovalQueue] ✅ Decision recorded: {escalation_id}")
        print(f"[ApprovalQueue] Action: {action} | Reviewer: {reviewer_id}")

        return decision

    def get_decision(self, escalation_id: str) -> Optional[dict]:
        """
        Checks if a decision has been made for an escalation.
        Called by the graph while waiting for human input.
        Returns None if no decision yet (still pending).
        """
        raw = self.r.get(self._decision_key(escalation_id))
        if raw is None:
            return None

        decision = json.loads(raw)
        decision["modified_plan"] = json.loads(decision.get("modified_plan", "[]"))
        return decision

    def mark_resolved(self, escalation_id: str) -> None:
        """Marks an escalation as fully resolved after the graph has processed it."""
        self.r.hset(
            self._escalation_key(escalation_id),
            mapping={"status": "resolved"}
        )


# ─────────────────────────────────────────────
# GLOBAL INSTANCE
# ─────────────────────────────────────────────

approval_queue = ApprovalQueue()