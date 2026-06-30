"""
memory/working.py — Short-Term Working Memory (Redis)

WHAT IS WORKING MEMORY:
Working memory is everything the system needs to know RIGHT NOW to complete
the current task. It's fast, temporary, and task-scoped.

Think of it like a physical desk:
  - Long-term memory = your filing cabinet (slow to access, persists forever)
  - Working memory   = your desk surface (instant access, cleared when done)

WHY REDIS FOR WORKING MEMORY:
  1. Speed — Redis is in-memory, sub-millisecond reads/writes
  2. TTL support — Redis can auto-expire keys after N seconds
     (so if a task crashes, its memory doesn't stay forever)
  3. Atomic operations — safe for parallel specialist writes
  4. Simple — just key-value, perfect for task state

WHAT GETS STORED HERE:
  - The full AgentState snapshot (so any agent can read it at any time)
  - Subtask outputs keyed by subtask_id (safe for parallel writes)
  - Intermediate results agents want to share
  - Error logs for the current task

SCOPING:
  All keys are prefixed with the task_id:
    task:{task_id}:state
    task:{task_id}:outputs
    task:{task_id}:errors
  This means multiple tasks can run simultaneously without colliding.

TTL (Time To Live):
  Every key expires after 24 hours. If a task is still running after 24
  hours something is very wrong. This prevents memory leaks from
  abandoned or crashed tasks.
"""

import json
import os
from datetime import datetime
from typing import Any, Optional

import redis


# ─────────────────────────────────────────────
# REDIS CLIENT FACTORY
# ─────────────────────────────────────────────

def get_redis_client() -> redis.Redis:
    """
    Creates a Redis client from the REDIS_URL environment variable.

    WHY A FACTORY FUNCTION INSTEAD OF A MODULE-LEVEL CLIENT:
    A module-level client would connect at import time. If Redis isn't
    running (e.g., during unit tests that don't need Redis), the import
    would crash. The factory function only connects when called, so tests
    can mock it or skip it without breaking.
    """
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
    return redis.from_url(redis_url, decode_responses=True)


# ─────────────────────────────────────────────
# WORKING MEMORY CLASS
# ─────────────────────────────────────────────

class WorkingMemory:
    """
    Redis-backed working memory scoped to a single task execution.

    DESIGN PRINCIPLE — FLAT KEY STRUCTURE:
    We use separate Redis keys for different data types rather than
    storing everything in one big JSON blob. This is important because:

    1. Parallel safety: Two specialists can write to
       task:{id}:outputs simultaneously using Redis hash operations
       (hset is atomic per key). If we stored everything in one blob,
       we'd need a read-modify-write cycle which has race conditions.

    2. Efficiency: Reading just the outputs doesn't require deserializing
       the entire state. Agents only fetch what they need.

    3. Partial updates: The supervisor can update just the execution plan
       without touching outputs or errors.
    """

    TTL_SECONDS = 86400  # 24 hours

    def __init__(self, task_id: str, redis_client: Optional[redis.Redis] = None):
        self.task_id = task_id
        # Allow injection for testing — use real client in production
        self.r = redis_client or get_redis_client()

    # ── Key helpers ───────────────────────────────────────────────────────────

    def _key(self, suffix: str) -> str:
        """Generates a namespaced Redis key for this task."""
        return f"task:{self.task_id}:{suffix}"

    # ── State storage ─────────────────────────────────────────────────────────

    def save_state_snapshot(self, state: dict) -> None:
        """
        Saves a snapshot of the full AgentState.

        WHY SNAPSHOTS:
        This gives us a complete picture of the system at any point in time.
        The replay system (Phase 4) uses these snapshots to reconstruct
        exactly what happened at each step of execution.

        We store as JSON string because Redis is a string store.
        The state contains TypedDict objects which aren't JSON-serializable
        by default, so we convert enums to their .value strings first.
        """
        # Convert any non-serializable values (enums, etc.)
        serializable_state = self._make_serializable(state)
        self.r.set(
            self._key("state"),
            json.dumps(serializable_state),
            ex=self.TTL_SECONDS
        )

    def get_state_snapshot(self) -> Optional[dict]:
        """Retrieves the last saved state snapshot."""
        raw = self.r.get(self._key("state"))
        if raw is None:
            return None
        return json.loads(raw)

    # ── Subtask outputs ───────────────────────────────────────────────────────

    def save_subtask_output(self, subtask_id: str, output: dict) -> None:
        """
        Saves a specialist's output for a specific subtask.

        WHY REDIS HASH (hset) INSTEAD OF A PLAIN KEY:
        Redis hashes let multiple fields live under one key. Using hset
        means two specialists can write their outputs simultaneously:
          hset task:123:outputs subtask_1 {...}   ← Researcher writes
          hset task:123:outputs subtask_2 {...}   ← Analyst writes (same time)
        These are atomic operations on different fields — no conflict.

        If we used separate keys (task:123:output:subtask_1), we'd need
        to scan all keys to retrieve all outputs, which is slow.
        """
        self.r.hset(
            self._key("outputs"),
            subtask_id,
            json.dumps(output)
        )
        self.r.expire(self._key("outputs"), self.TTL_SECONDS)

    def get_subtask_output(self, subtask_id: str) -> Optional[dict]:
        """Retrieves the output for a specific subtask."""
        raw = self.r.hget(self._key("outputs"), subtask_id)
        if raw is None:
            return None
        return json.loads(raw)

    def get_all_outputs(self) -> dict:
        """
        Retrieves all subtask outputs for this task.
        Used by the supervisor during synthesis to collect all specialist work.
        """
        raw_outputs = self.r.hgetall(self._key("outputs"))
        return {
            subtask_id: json.loads(output)
            for subtask_id, output in raw_outputs.items()
        }

    def get_dependency_outputs(self, depends_on: list[str]) -> dict:
        """
        Retrieves outputs only for the specified dependency subtask IDs.
        Used by specialists to get context from prerequisite subtasks.
        More efficient than get_all_outputs when you only need a few.
        """
        if not depends_on:
            return {}

        outputs = {}
        for subtask_id in depends_on:
            output = self.get_subtask_output(subtask_id)
            if output is not None:
                outputs[subtask_id] = output
        return outputs

    # ── Error logging ─────────────────────────────────────────────────────────

    def log_error(self, agent: str, error: str, subtask_id: Optional[str] = None) -> None:
        """
        Appends an error to the task's error log.

        WHY rpush (list append) FOR ERRORS:
        Errors are time-ordered. We want to see them in the sequence they
        occurred, not overwrite each other. Redis lists preserve insertion
        order and rpush (append to right) maintains chronological order.
        """
        error_entry = json.dumps({
            "agent": agent,
            "error": error,
            "subtask_id": subtask_id,
            "timestamp": datetime.utcnow().isoformat(),
        })
        self.r.rpush(self._key("errors"), error_entry)
        self.r.expire(self._key("errors"), self.TTL_SECONDS)

    def get_errors(self) -> list[dict]:
        """Retrieves all errors for this task in chronological order."""
        raw_errors = self.r.lrange(self._key("errors"), 0, -1)
        return [json.loads(e) for e in raw_errors]

    # ── Intermediate results ──────────────────────────────────────────────────

    def save_intermediate(self, key: str, value: Any) -> None:
        """
        Saves an intermediate result an agent wants to share.

        USE CASE EXAMPLE:
        The researcher finds a list of competitor URLs during web search.
        It saves them as an intermediate result. The analyst can then
        read those URLs without needing them passed through the state machine.
        This is for data that's too large or too granular for AgentState.
        """
        self.r.set(
            self._key(f"intermediate:{key}"),
            json.dumps(value),
            ex=self.TTL_SECONDS
        )

    def get_intermediate(self, key: str) -> Optional[Any]:
        """Retrieves an intermediate result."""
        raw = self.r.get(self._key(f"intermediate:{key}"))
        if raw is None:
            return None
        return json.loads(raw)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def clear(self) -> None:
        """
        Deletes all working memory for this task.

        WHEN TO CALL THIS:
        Call after the task completes and long-term memories have been
        extracted. Keeps Redis clean and prevents memory accumulation.

        HOW IT WORKS:
        Redis SCAN finds all keys matching our task prefix without
        blocking (unlike KEYS which blocks the entire Redis server).
        Then we delete them in one pipeline call for efficiency.
        """
        pattern = f"task:{self.task_id}:*"
        keys_to_delete = []

        # SCAN is non-blocking — safe for production
        for key in self.r.scan_iter(match=pattern):
            keys_to_delete.append(key)

        if keys_to_delete:
            self.r.delete(*keys_to_delete)
            print(f"[WorkingMemory] Cleared {len(keys_to_delete)} keys for task {self.task_id}")

    def get_summary(self) -> dict:
        """Quick stats about current working memory state."""
        return {
            "task_id": self.task_id,
            "has_state_snapshot": self.r.exists(self._key("state")) == 1,
            "completed_subtasks": len(self.r.hkeys(self._key("outputs"))),
            "error_count": self.r.llen(self._key("errors")),
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _make_serializable(self, obj: Any) -> Any:
        """
        Recursively converts non-JSON-serializable objects.
        Handles enums (converts to .value) and nested dicts/lists.
        """
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(i) for i in obj]
        elif hasattr(obj, 'value'):  # Enum
            return obj.value
        return obj