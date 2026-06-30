"""
observability/replay.py — Task Replay System

WHAT THE REPLAY SYSTEM DOES:
Loads a past task execution and lets you step through it decision by decision.
You can modify any input at any step and see how the execution would have
differed — invaluable for debugging failures and testing improvements.

THREE REPLAY MODES:

1. FULL REPLAY
   Re-run the entire task from scratch with the original inputs.
   Useful for: "Did the bug fix work? Does the same task succeed now?"

2. STEP THROUGH
   Load the state snapshots at each node boundary and inspect them.
   Doesn't re-run agents — just replays the recorded state transitions.
   Useful for: "What exactly was in state when the reviewer rejected?"

3. COUNTERFACTUAL (the most powerful)
   Load state up to step N, modify something, then re-run from step N.
   Useful for: "What if the supervisor had planned it differently?"
              "What if the reviewer had passed instead of failed?"

HOW IT WORKS:
The LangGraph MemorySaver checkpointer saves the full AgentState at every
node boundary automatically. We can retrieve these checkpoints by task_id
and replay or branch from any of them.

For full replays, we use the original state from our Redis trace store
and invoke the workflow fresh with that state.
"""

import json
import os
from datetime import datetime
from typing import Optional

import redis

from graph.state import initial_state


class ReplaySystem:
    """
    Loads and replays past task executions for debugging.
    """

    def __init__(self):
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        self.r = redis.from_url(redis_url, decode_responses=True)

    # ── State snapshot storage ────────────────────────────────────────────────

    def save_checkpoint(self, task_id: str, node_name: str, state: dict) -> str:
        """
        Saves a state snapshot at a specific node boundary.
        Called automatically by the workflow after each node completes.

        WHY WE SAVE AT EVERY NODE:
        This is what enables step-through replay. Without per-node snapshots
        you can only replay the whole task. With them you can jump to any
        point in the execution and inspect or branch from there.

        STORAGE:
        replay:{task_id}:checkpoints   → list of checkpoint metadata (ordered)
        replay:{task_id}:state:{step}  → full state at that step
        """
        step = self.r.llen(f"replay:{task_id}:checkpoints")

        checkpoint_meta = {
            "step":       step,
            "node_name":  node_name,
            "task_id":    task_id,
            "saved_at":   datetime.utcnow().isoformat(),
            "state_key":  f"replay:{task_id}:state:{step}",
        }

        # Save full state
        serializable_state = self._make_serializable(state)
        self.r.set(
            f"replay:{task_id}:state:{step}",
            json.dumps(serializable_state),
            ex=604800  # 7 days
        )

        # Save checkpoint metadata
        self.r.rpush(
            f"replay:{task_id}:checkpoints",
            json.dumps(checkpoint_meta)
        )
        self.r.expire(f"replay:{task_id}:checkpoints", 604800)

        return f"step_{step}"

    def get_checkpoints(self, task_id: str) -> list[dict]:
        """Returns all checkpoints for a task in execution order."""
        raw = self.r.lrange(f"replay:{task_id}:checkpoints", 0, -1)
        return [json.loads(c) for c in raw]

    def get_state_at_step(self, task_id: str, step: int) -> Optional[dict]:
        """Returns the full AgentState at a specific execution step."""
        raw = self.r.get(f"replay:{task_id}:state:{step}")
        return json.loads(raw) if raw else None

    # ── Replay modes ──────────────────────────────────────────────────────────

    def get_replay_summary(self, task_id: str) -> dict:
        """
        Returns a summary of all execution steps for the step-through UI.
        Doesn't re-run anything — just loads recorded state snapshots.
        """
        checkpoints = self.get_checkpoints(task_id)
        if not checkpoints:
            return {"error": f"No checkpoints found for task {task_id}"}

        steps = []
        for cp in checkpoints:
            state = self.get_state_at_step(task_id, cp["step"])
            if not state:
                continue

            steps.append({
                "step":               cp["step"],
                "node_name":          cp["node_name"],
                "saved_at":           cp["saved_at"],
                "subtasks_complete":  sum(
                    1 for st in state.get("execution_plan", [])
                    if st.get("status") == "done"
                ),
                "subtasks_total":     len(state.get("execution_plan", [])),
                "error_count":        len(state.get("error_log", [])),
                "escalation_required": state.get("escalation_required", False),
                "current_subtask_id": state.get("current_subtask_id"),
                "trace_events_so_far": len(state.get("trace_events", [])),
            })

        return {
            "task_id":     task_id,
            "total_steps": len(steps),
            "steps":       steps,
        }

    def replay_from_step(
        self,
        task_id: str,
        from_step: int,
        state_modifications: dict = None,
    ) -> dict:
        """
        Re-runs execution from a specific checkpoint, with optional modifications.

        THIS IS THE COUNTERFACTUAL MODE:
        Load state at step N → modify something → re-run from step N.

        Example use cases:
          - "What if supervisor_confidence was 0.4 instead of 0.85?"
            → set state_modifications={"supervisor_confidence": 0.4}
            → escalation would trigger and human review would run

          - "What if this subtask had different output?"
            → set state_modifications={"completed_outputs": {...new output...}}
            → downstream specialists would work with different inputs

        IMPORTANT: This creates a NEW task execution — it doesn't modify
        the original. The original trace is preserved for comparison.
        """
        from graph.workflow import workflow
        import uuid

        # Load state at the specified step
        state = self.get_state_at_step(task_id, from_step)
        if not state:
            return {"error": f"No checkpoint found at step {from_step} for task {task_id}"}

        # Apply modifications if provided
        if state_modifications:
            state.update(state_modifications)
            print(f"[Replay] Applied {len(state_modifications)} state modifications")

        # Create new task_id for this replay run
        replay_task_id = f"replay_{task_id}_{from_step}_{str(uuid.uuid4())[:6]}"
        state["task_id"] = replay_task_id

        print(f"[Replay] Starting counterfactual from step {from_step}")
        print(f"[Replay] Original task: {task_id}")
        print(f"[Replay] Replay task:   {replay_task_id}")

        try:
            final_state = workflow.invoke(
                state,
                config={"configurable": {"thread_id": replay_task_id}},
            )
            return {
                "replay_task_id":    replay_task_id,
                "original_task_id":  task_id,
                "from_step":         from_step,
                "modifications":     state_modifications or {},
                "status":            "completed",
                "final_output":      final_state.get("completed_outputs", {})
                                                .get("final_output", {})
                                                .get("content", ""),
                "subtask_count":     len(final_state.get("execution_plan", [])),
                "error_count":       len(final_state.get("error_log", [])),
            }
        except Exception as e:
            return {
                "replay_task_id":   replay_task_id,
                "original_task_id": task_id,
                "from_step":        from_step,
                "status":           "failed",
                "error":            str(e),
            }

    def full_replay(self, task_id: str) -> dict:
        """
        Re-runs the entire task from scratch with the original inputs.
        Uses the state at step 0 (initial state) as the starting point.
        """
        return self.replay_from_step(task_id, from_step=0)

    def compare_traces(self, task_id_a: str, task_id_b: str) -> dict:
        """
        Compares two task executions step by step.
        Useful for: original vs replay, or two different approaches.
        """
        checkpoints_a = self.get_checkpoints(task_id_a)
        checkpoints_b = self.get_checkpoints(task_id_b)

        comparison = {
            "task_a": task_id_a,
            "task_b": task_id_b,
            "steps_a": len(checkpoints_a),
            "steps_b": len(checkpoints_b),
            "differences": [],
        }

        # Compare step by step
        max_steps = max(len(checkpoints_a), len(checkpoints_b))
        for i in range(max_steps):
            state_a = self.get_state_at_step(task_id_a, i) if i < len(checkpoints_a) else None
            state_b = self.get_state_at_step(task_id_b, i) if i < len(checkpoints_b) else None

            if state_a is None or state_b is None:
                comparison["differences"].append({
                    "step": i,
                    "type": "missing_step",
                    "detail": f"Task {'A' if state_a is None else 'B'} has no step {i}",
                })
                continue

            node_a = checkpoints_a[i]["node_name"] if i < len(checkpoints_a) else "N/A"
            node_b = checkpoints_b[i]["node_name"] if i < len(checkpoints_b) else "N/A"

            if node_a != node_b:
                comparison["differences"].append({
                    "step":   i,
                    "type":   "different_node",
                    "node_a": node_a,
                    "node_b": node_b,
                })

            errors_a = len(state_a.get("error_log", []))
            errors_b = len(state_b.get("error_log", []))
            if errors_a != errors_b:
                comparison["differences"].append({
                    "step":     i,
                    "type":     "different_error_count",
                    "errors_a": errors_a,
                    "errors_b": errors_b,
                })

        return comparison

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _make_serializable(self, obj):
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(i) for i in obj]
        elif hasattr(obj, 'value'):
            return obj.value
        return obj


# Global instance
replay_system = ReplaySystem()