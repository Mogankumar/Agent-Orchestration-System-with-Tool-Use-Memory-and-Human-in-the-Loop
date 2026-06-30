"""
memory/manager.py — The Memory Manager

WHY A MANAGER CLASS:
The Supervisor and other agents shouldn't need to know about Redis or ChromaDB
directly. They should just call clean, high-level methods:
  - "give me relevant past memories for this query"
  - "save this task's outputs"
  - "this task is done, persist what we learned"

The Memory Manager is the single interface for all memory operations.
It knows which layer to use for what, and handles the lifecycle of both.

MEMORY LIFECYCLE:
  Task starts     → create WorkingMemory for this task_id
  During task     → specialists read/write working memory
  Task completes  → extract learnings → store in LongTermMemory
                  → clear WorkingMemory (no longer needed)
  Future task     → query LongTermMemory to inform planning
"""

import os
from typing import Optional

from memory.working import WorkingMemory
from memory.longterm import LongTermMemory


class MemoryManager:
    """
    Single interface for all memory operations.

    SINGLETON PATTERN:
    One MemoryManager instance serves the whole application.
    It holds one LongTermMemory instance (ChromaDB connection, shared)
    but creates a new WorkingMemory per task_id (Redis, scoped).

    WHY LONG-TERM IS SHARED BUT WORKING IS PER-TASK:
    Long-term memory is global — all tasks read from and write to the same
    ChromaDB collection. Working memory is task-local — each task gets its
    own Redis namespace. The manager handles this transparently.
    """

    def __init__(self):
        self.long_term = LongTermMemory()
        # working_memories: task_id → WorkingMemory instance
        # We cache them so we don't recreate Redis connections for each call
        self._working_memories: dict[str, WorkingMemory] = {}

    # ── Working memory access ─────────────────────────────────────────────────

    def get_working_memory(self, task_id: str) -> WorkingMemory:
        """
        Returns (or creates) the WorkingMemory for a task.
        Cached so we reuse the same Redis connection.
        """
        if task_id not in self._working_memories:
            self._working_memories[task_id] = WorkingMemory(task_id)
        return self._working_memories[task_id]

    def save_subtask_output(self, task_id: str, subtask_id: str, output: dict) -> None:
        """Saves a specialist's output to working memory."""
        wm = self.get_working_memory(task_id)
        wm.save_subtask_output(subtask_id, output)

    def get_dependency_outputs(self, task_id: str, depends_on: list[str]) -> dict:
        """Gets outputs from prerequisite subtasks for a specialist."""
        wm = self.get_working_memory(task_id)
        return wm.get_dependency_outputs(depends_on)

    def log_error(self, task_id: str, agent: str, error: str,
                  subtask_id: Optional[str] = None) -> None:
        """Logs an error to working memory."""
        wm = self.get_working_memory(task_id)
        wm.log_error(agent, error, subtask_id)

    # ── Long-term memory access ───────────────────────────────────────────────

    def retrieve_relevant_memories(self, query: str, user_id: str) -> list[dict]:
        """
        Queries long-term memory for memories relevant to the current task.
        Called by the supervisor before planning to inject past experience.
        """
        return self.long_term.retrieve_relevant(query, user_id)

    def format_memories_for_prompt(self, memories: list[dict]) -> str:
        """
        Converts retrieved memories into a string for injection into
        the supervisor's planning prompt.

        FORMAT DESIGN:
        We want the supervisor to extract two things from each memory:
          1. What kind of task it was (for similarity recognition)
          2. What approach worked (for plan inspiration)

        We also show outcome so the supervisor knows which approaches
        actually succeeded vs. failed — it shouldn't repeat failed approaches.
        """
        if not memories:
            return ""

        lines = ["\nRELEVANT PAST EXPERIENCE (use to inform your plan):"]
        for i, m in enumerate(memories, 1):
            outcome_emoji = "✓" if m["outcome"] == "success" else "✗"
            lines.append(
                f"{i}. {outcome_emoji} Task: {m['task_summary'][:150]}\n"
                f"   Approach: {m['approach_used'][:200]}\n"
                f"   Specialists used: {', '.join(m.get('specialists_used', []))}\n"
                f"   Outcome: {m['outcome']}"
            )

        return "\n".join(lines) + "\n"

    # ── Task lifecycle ────────────────────────────────────────────────────────

    def on_task_complete(self, task_id: str, state: dict) -> None:
        """
        Called when a task finishes. Does two things:
          1. Extracts learnings and stores in long-term memory
          2. Clears working memory (no longer needed)

        WHEN TO CALL THIS:
        Call from the LangGraph workflow's final node (after synthesis).
        This ensures we only store memories for COMPLETED tasks, not
        failed or partial ones (though we do store failures — knowing
        what didn't work is valuable too).

        ORDER MATTERS:
        We store long-term BEFORE clearing working memory. If long-term
        storage fails, working memory is still intact for debugging.
        """
        print(f"\n[MemoryManager] Task {task_id} complete — persisting memories")

        # 1. Store in long-term memory
        try:
            self.long_term.store_task_memory(task_id, state)
        except Exception as e:
            print(f"[MemoryManager] Failed to store long-term memory: {e}")

        # 2. Clear working memory
        try:
            wm = self.get_working_memory(task_id)
            wm.clear()
            # Remove from cache
            del self._working_memories[task_id]
        except Exception as e:
            print(f"[MemoryManager] Failed to clear working memory: {e}")

    # ── User data management ──────────────────────────────────────────────────

    def delete_user_data(self, user_id: str) -> dict:
        """
        Deletes all memory data for a user.
        Called by DELETE /users/{user_id}/memories API endpoint.
        Returns counts of what was deleted for the API response.
        """
        lt_count = self.long_term.delete_user_memories(user_id)
        return {
            "user_id": user_id,
            "long_term_memories_deleted": lt_count,
            "message": f"All memory data deleted for user '{user_id}'",
        }

    def get_user_memory_dashboard(self, user_id: str) -> dict:
        """
        Returns all memory data for a user — for the memory dashboard.
        Shows users exactly what the system remembers about them.
        """
        memories = self.long_term.get_user_memories(user_id)
        stats = self.long_term.get_stats()

        return {
            "user_id": user_id,
            "total_memories": len(memories),
            "memories": memories,
            "system_stats": stats,
        }

    # ── Memory maintenance ────────────────────────────────────────────────────

    def run_maintenance(self, stale_days: int = 90) -> dict:
        """
        Runs memory maintenance tasks.
        In production, call this from a nightly Celery task.

        WHAT MAINTENANCE DOES:
          1. Deletes memories not accessed in stale_days days
             (outdated information that's never being used)
          2. (Future) Consolidation: merges similar memories into summaries
             to prevent the collection from growing indefinitely

        WHY NIGHTLY:
        Maintenance is expensive (reads all memories, does comparisons).
        Running it nightly during low-traffic hours avoids impacting
        real-time performance.
        """
        print(f"\n[MemoryManager] Running memory maintenance (stale threshold: {stale_days} days)")

        stale_deleted = self.long_term.delete_stale_memories(stale_days)

        return {
            "stale_memories_deleted": stale_deleted,
            "maintenance_completed_at": __import__("datetime").datetime.utcnow().isoformat(),
        }


# ─────────────────────────────────────────────
# GLOBAL INSTANCE
# ─────────────────────────────────────────────

"""
One MemoryManager for the whole application.
All agents and the API import this single instance.
"""
memory_manager = MemoryManager()