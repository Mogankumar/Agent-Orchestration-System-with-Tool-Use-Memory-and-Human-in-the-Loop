"""
memory/longterm.py — Long-Term Semantic Memory (ChromaDB)

WHAT IS LONG-TERM MEMORY:
Long-term memory is what the system learns from completed tasks. After every
task finishes, we extract key information and store it in ChromaDB. Future
tasks query this memory to make better plans.

This is how the system gets smarter over time — the more tasks it completes,
the richer its memory becomes, and the better its plans get.

WHY CHROMADB FOR LONG-TERM MEMORY:
ChromaDB is a vector database. Instead of exact keyword matching (like SQL),
it finds semantically similar content. This means:

  Past task: "Analyze sales data for Q3"
  New query:  "Review revenue figures for last quarter"

These are different words but the same concept. ChromaDB finds the past task
as relevant even though no words match, because it compares meaning not text.

HOW VECTOR SEARCH WORKS:
1. We convert text → a vector (list of ~1500 numbers) using an embedding model
2. Semantically similar texts produce similar vectors
3. When querying, we convert the query to a vector and find stored vectors
   with the smallest "distance" (most similar meaning)
4. ChromaDB handles steps 2-3 internally

WHAT WE STORE (Memory Document):
Each completed task produces one memory document containing:
  - What the user asked for (task summary)
  - How the supervisor broke it down (approach used)
  - Which tools were used and whether they worked
  - The outcome (success / partial failure)
  - User ID (for user-scoped retrieval)
  - Importance score (how useful this memory has been)

MEMORY SCOPING:
Memories are scoped to users. When the supervisor queries memory, it only
retrieves memories for THAT user. This means:
  - User A's past tasks inform User A's future tasks
  - User B doesn't see User A's data
  - Critical for privacy and GDPR compliance

GDPR / DATA DELETION:
We expose a delete_user_memories() method that removes ALL memory for a user.
This satisfies "right to be forgotten" requirements. The API exposes this
as DELETE /users/{user_id}/memories.
"""

import json
import os
import uuid
from datetime import datetime, timedelta
from typing import Optional

import chromadb
from chromadb.config import Settings


# ─────────────────────────────────────────────
# CHROMADB CLIENT FACTORY
# ─────────────────────────────────────────────

def get_chroma_client() -> chromadb.Client:
    """
    Creates a ChromaDB client.

    TWO MODES:
    1. Persistent (production): stores embeddings on disk at CHROMA_PATH
       Data survives restarts. Use in production and for demos.

    2. In-memory (testing): data lives only in RAM, gone on restart.
       Use in tests to avoid touching the disk.

    WHY NOT chromadb.HttpClient():
    That requires a separate ChromaDB server process. The embedded client
    (PersistentClient) runs inside our Python process — simpler for Phase 2.
    In production at scale you'd use HttpClient with a dedicated ChromaDB pod.
    """
    chroma_path = os.getenv("CHROMA_PATH", "./chroma_data")
    use_memory = os.getenv("CHROMA_IN_MEMORY", "false").lower() == "true"

    if use_memory:
        return chromadb.EphemeralClient()
    else:
        return chromadb.PersistentClient(path=chroma_path)


# ─────────────────────────────────────────────
# LONG-TERM MEMORY CLASS
# ─────────────────────────────────────────────

class LongTermMemory:
    """
    ChromaDB-backed semantic memory that persists across all task executions.

    COLLECTION STRUCTURE:
    We use a single ChromaDB collection called "task_memories".
    Each document in the collection represents one completed task.

    ChromaDB stores three things per document:
      1. document (str): The text that gets embedded for semantic search
      2. metadata (dict): Structured fields for filtering (user_id, outcome, etc.)
      3. id (str): Unique identifier (we use task_id)

    The document text is what ChromaDB embeds and searches.
    The metadata is what we filter on (e.g., "only show memories for user_123").
    """

    COLLECTION_NAME = "task_memories"
    # How many past memories to inject into planning prompts
    MAX_RETRIEVAL_RESULTS = 5

    def __init__(self, chroma_client: Optional[chromadb.Client] = None):
        self.client = chroma_client or get_chroma_client()
        # get_or_create_collection: safe to call multiple times
        # Creates the collection on first run, retrieves it on subsequent runs
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # cosine similarity for semantic search
        )
        print(f"[LongTermMemory] Collection '{self.COLLECTION_NAME}' ready. "
              f"Documents: {self.collection.count()}")

    # ── Storing memories ──────────────────────────────────────────────────────

    def store_task_memory(self, task_id: str, state: dict) -> None:
        """
        Extracts and stores a memory from a completed task.

        WHAT WE EXTRACT AND WHY:
        We don't store the raw AgentState — it's too large and full of
        implementation details that aren't useful for future planning.
        Instead we extract a structured summary of what matters:

          task_summary:   What did the user want? (for semantic similarity)
          approach_used:  How did the supervisor break it down? (for planning)
          tools_used:     Which tools were called? (for specialist assignment)
          outcome:        Did it succeed? (don't repeat failed approaches)
          specialists:    Which specialists were involved? (for routing)

        The document text (what gets embedded) combines task_summary and
        approach_used because those are the most semantically meaningful
        parts for finding similar past tasks.
        """
        # Extract what's worth remembering
        execution_plan = state.get("execution_plan", [])
        completed_outputs = state.get("completed_outputs", {})
        error_log = state.get("error_log", [])
        trace_events = state.get("trace_events", [])

        # Summarize the approach
        approach_parts = []
        for subtask in execution_plan:
            approach_parts.append(
                f"{subtask.get('assigned_to', 'unknown')} handled: {subtask.get('description', '')}"
            )
        approach_used = " | ".join(approach_parts) if approach_parts else "No subtasks"

        # Identify which tools were actually used
        tools_used = list({
            event["data"].get("tool_name", "")
            for event in trace_events
            if event.get("event_type") == "tool_called"
            and event.get("data", {}).get("tool_name")
        })

        # Determine outcome
        outcome = "success" if not error_log and completed_outputs else "partial_failure"

        # The specialists involved
        specialists_used = list({
            st.get("assigned_to", "") for st in execution_plan
        })

        # Build the memory document
        memory_doc = {
            "task_summary": state.get("original_request", "")[:300],
            "approach_used": approach_used[:500],
            "tools_used": tools_used,
            "specialists_used": specialists_used,
            "outcome": outcome,
            "subtask_count": len(execution_plan),
            "supervisor_confidence": state.get("supervisor_confidence", 0.0),
        }

        # The text that gets embedded for semantic search
        # Combining task + approach gives the richest semantic representation
        document_text = (
            f"Task: {memory_doc['task_summary']} "
            f"Approach: {memory_doc['approach_used']}"
        )

        # Metadata for filtering (ChromaDB metadata must be str/int/float/bool)
        metadata = {
            "user_id":              state.get("user_id", "unknown"),
            "task_id":              task_id,
            "outcome":              outcome,
            "subtask_count":        len(execution_plan),
            "supervisor_confidence": state.get("supervisor_confidence", 0.0),
            "specialists_used":     json.dumps(specialists_used),
            "tools_used":           json.dumps(tools_used),
            "task_summary":         memory_doc["task_summary"],
            "approach_used":        memory_doc["approach_used"],
            "stored_at":            datetime.utcnow().isoformat(),
            "last_accessed_at":     datetime.utcnow().isoformat(),
            "access_count":         0,      # For importance scoring
            "importance_score":     0.5,    # Default, updated over time
        }

        try:
            self.collection.upsert(
                ids=[task_id],
                documents=[document_text],
                metadatas=[metadata],
            )
            print(f"[LongTermMemory] Stored memory for task {task_id} "
                  f"(outcome={outcome}, subtasks={len(execution_plan)})")
        except Exception as e:
            print(f"[LongTermMemory] Failed to store memory for task {task_id}: {e}")

    # ── Retrieving memories ───────────────────────────────────────────────────

    def retrieve_relevant(
        self,
        query: str,
        user_id: str,
        n_results: int = None,
    ) -> list[dict]:
        """
        Finds the most semantically similar past tasks for a given query.

        HOW RETRIEVAL WORKS:
        1. ChromaDB embeds the query text into a vector
        2. It compares that vector against all stored memory vectors
        3. Returns the N most similar memories (by cosine distance)
        4. We filter to only return memories for this specific user

        WHAT THE SUPERVISOR DOES WITH THESE:
        The retrieved memories are injected into the supervisor's planning
        prompt. The supervisor sees:
          "Past similar task: [description] — Approach that worked: [approach]"
        This directly informs how it plans the current task.

        WHY WE UPDATE access_count AND last_accessed_at:
        This is the foundation of importance scoring. Memories that get
        retrieved frequently are more useful than ones that are never retrieved.
        We track access patterns to identify which memories are most valuable.
        """
        if self.collection.count() == 0:
            return []

        n = n_results or self.MAX_RETRIEVAL_RESULTS

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=min(n, self.collection.count()),
                where={"user_id": user_id},  # user-scoped
            )
        except Exception as e:
            print(f"[LongTermMemory] Retrieval failed: {e}")
            return []

        if not results or not results["metadatas"] or not results["metadatas"][0]:
            return []

        memories = []
        for i, metadata in enumerate(results["metadatas"][0]):
            distance = results["distances"][0][i] if results.get("distances") else None

            memory = {
                "task_summary":   metadata.get("task_summary", ""),
                "approach_used":  metadata.get("approach_used", ""),
                "outcome":        metadata.get("outcome", "unknown"),
                "tools_used":     json.loads(metadata.get("tools_used", "[]")),
                "specialists_used": json.loads(metadata.get("specialists_used", "[]")),
                "subtask_count":  metadata.get("subtask_count", 0),
                "similarity_score": round(1 - distance, 3) if distance else None,
                "task_id":        metadata.get("task_id", ""),
            }
            memories.append(memory)

            # Update access tracking for importance scoring
            self._update_access_count(metadata.get("task_id", ""))

        print(f"[LongTermMemory] Retrieved {len(memories)} memories for user '{user_id}'")
        return memories

    def _update_access_count(self, task_id: str) -> None:
        """
        Increments access_count and updates last_accessed_at for a memory.

        WHY THIS MATTERS:
        Access count is the input to importance scoring. A memory retrieved
        100 times is clearly more useful than one retrieved once.
        We use this in memory_management.py to score and prioritize memories.
        """
        try:
            result = self.collection.get(ids=[task_id])
            if not result["metadatas"]:
                return

            metadata = result["metadatas"][0]
            current_count = metadata.get("access_count", 0)
            current_importance = metadata.get("importance_score", 0.5)

            # Importance score increases with access but approaches 1.0 asymptotically
            # Formula: importance = 1 - (1 / (1 + access_count * 0.1))
            new_count = current_count + 1
            new_importance = round(1 - (1 / (1 + new_count * 0.1)), 3)

            self.collection.update(
                ids=[task_id],
                metadatas=[{
                    **metadata,
                    "access_count":     new_count,
                    "last_accessed_at": datetime.utcnow().isoformat(),
                    "importance_score": new_importance,
                }]
            )
        except Exception as e:
            # Non-critical — don't crash the main flow for a tracking update
            print(f"[LongTermMemory] Failed to update access count for {task_id}: {e}")

    # ── Memory management ─────────────────────────────────────────────────────

    def get_stale_memories(self, days_threshold: int = 90) -> list[str]:
        """
        Returns IDs of memories not accessed in the last N days.

        WHY MEMORY EXPIRATION:
        Stale memories are often outdated or irrelevant. A memory about
        "how to use library X" from 2 years ago may be wrong today because
        the library's API changed. Regular expiration keeps the memory
        store fresh and relevant.

        We don't auto-delete — we return IDs for human review or a
        scheduled job to decide what to actually remove.
        """
        threshold_date = datetime.utcnow() - timedelta(days=days_threshold)
        threshold_str = threshold_date.isoformat()

        try:
            all_memories = self.collection.get()
            stale_ids = []

            for i, metadata in enumerate(all_memories["metadatas"]):
                last_accessed = metadata.get("last_accessed_at", "")
                if last_accessed < threshold_str:
                    stale_ids.append(all_memories["ids"][i])

            return stale_ids
        except Exception as e:
            print(f"[LongTermMemory] Failed to get stale memories: {e}")
            return []

    def delete_stale_memories(self, days_threshold: int = 90) -> int:
        """Deletes memories not accessed in the last N days. Returns count deleted."""
        stale_ids = self.get_stale_memories(days_threshold)
        if stale_ids:
            self.collection.delete(ids=stale_ids)
            print(f"[LongTermMemory] Deleted {len(stale_ids)} stale memories")
        return len(stale_ids)

    def delete_user_memories(self, user_id: str) -> int:
        """
        Deletes ALL memories for a specific user.

        WHY THIS EXISTS — GDPR / RIGHT TO BE FORGOTTEN:
        Under GDPR, users have the right to request deletion of their data.
        This method is the backend for DELETE /users/{user_id}/memories.
        It must delete ALL memories for that user, completely and immediately.

        We use ChromaDB's where filter to find all documents for the user,
        then delete them by their IDs.
        """
        try:
            results = self.collection.get(where={"user_id": user_id})
            if not results["ids"]:
                print(f"[LongTermMemory] No memories found for user '{user_id}'")
                return 0

            self.collection.delete(ids=results["ids"])
            count = len(results["ids"])
            print(f"[LongTermMemory] Deleted {count} memories for user '{user_id}'")
            return count
        except Exception as e:
            print(f"[LongTermMemory] Failed to delete memories for user '{user_id}': {e}")
            return 0

    # ── Dashboard / inspection ────────────────────────────────────────────────

    def get_user_memories(self, user_id: str) -> list[dict]:
        """
        Returns all memories for a user — used by the memory dashboard.
        Shows the user (or admin) what the system remembers about them.
        """
        try:
            results = self.collection.get(
                where={"user_id": user_id},
            )
            memories = []
            for i, metadata in enumerate(results["metadatas"]):
                memories.append({
                    "task_id":          metadata.get("task_id"),
                    "task_summary":     metadata.get("task_summary"),
                    "outcome":          metadata.get("outcome"),
                    "stored_at":        metadata.get("stored_at"),
                    "last_accessed_at": metadata.get("last_accessed_at"),
                    "access_count":     metadata.get("access_count", 0),
                    "importance_score": metadata.get("importance_score", 0.5),
                })
            return sorted(memories, key=lambda m: m["importance_score"], reverse=True)
        except Exception as e:
            print(f"[LongTermMemory] Failed to get memories for user '{user_id}': {e}")
            return []

    def get_stats(self) -> dict:
        """System-wide memory stats for monitoring."""
        total = self.collection.count()
        return {
            "total_memories": total,
            "collection_name": self.COLLECTION_NAME,
        }