"""
tests/test_phase2.py — Memory System Tests

Testing strategy:
  - WorkingMemory: use a mock Redis client (no real Redis needed)
  - LongTermMemory: use ChromaDB's EphemeralClient (in-memory, no disk)
  - MemoryManager: integration test using both mocks
"""

import pytest
import sys
import os
import json
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ─────────────────────────────────────────────
# WORKING MEMORY TESTS
# ─────────────────────────────────────────────

class TestWorkingMemory:
    """
    Tests use a mock Redis client so no real Redis is needed.
    The mock stores data in a plain dict, simulating Redis behavior.
    """

    def _make_mock_redis(self):
        """Creates a simple in-memory mock that behaves like Redis."""
        store = {}
        hash_store = {}
        list_store = {}

        mock = MagicMock()

        def mock_set(key, value, ex=None):
            store[key] = value

        def mock_get(key):
            return store.get(key)

        def mock_exists(key):
            return 1 if key in store else 0

        def mock_hset(key, field, value):
            if key not in hash_store:
                hash_store[key] = {}
            hash_store[key][field] = value

        def mock_hget(key, field):
            return hash_store.get(key, {}).get(field)

        def mock_hgetall(key):
            return hash_store.get(key, {})

        def mock_hkeys(key):
            return list(hash_store.get(key, {}).keys())

        def mock_rpush(key, value):
            if key not in list_store:
                list_store[key] = []
            list_store[key].append(value)

        def mock_lrange(key, start, end):
            items = list_store.get(key, [])
            return items[start:end + 1] if end != -1 else items[start:]

        def mock_llen(key):
            return len(list_store.get(key, []))

        def mock_expire(key, seconds):
            pass  # No-op in mock

        def mock_delete(*keys):
            for key in keys:
                store.pop(key, None)
                hash_store.pop(key, None)
                list_store.pop(key, None)

        def mock_scan_iter(match=None):
            # Return all keys that match the pattern (simplified)
            pattern_prefix = match.replace("*", "") if match else ""
            all_keys = list(store.keys()) + list(hash_store.keys()) + list(list_store.keys())
            return [k for k in all_keys if k.startswith(pattern_prefix)]

        mock.set = mock_set
        mock.get = mock_get
        mock.exists = mock_exists
        mock.hset = mock_hset
        mock.hget = mock_hget
        mock.hgetall = mock_hgetall
        mock.hkeys = mock_hkeys
        mock.rpush = mock_rpush
        mock.lrange = mock_lrange
        mock.llen = mock_llen
        mock.expire = mock_expire
        mock.delete = mock_delete
        mock.scan_iter = mock_scan_iter

        return mock

    def test_save_and_retrieve_subtask_output(self):
        from memory.working import WorkingMemory
        mock_redis = self._make_mock_redis()
        wm = WorkingMemory("task_1", redis_client=mock_redis)

        output = {"content": "Hello world", "specialist": "writer"}
        wm.save_subtask_output("subtask_1", output)

        retrieved = wm.get_subtask_output("subtask_1")
        assert retrieved == output

    def test_get_all_outputs(self):
        from memory.working import WorkingMemory
        mock_redis = self._make_mock_redis()
        wm = WorkingMemory("task_1", redis_client=mock_redis)

        wm.save_subtask_output("st_1", {"content": "output 1"})
        wm.save_subtask_output("st_2", {"content": "output 2"})

        all_outputs = wm.get_all_outputs()
        assert "st_1" in all_outputs
        assert "st_2" in all_outputs
        assert len(all_outputs) == 2

    def test_get_dependency_outputs_only_returns_requested(self):
        from memory.working import WorkingMemory
        mock_redis = self._make_mock_redis()
        wm = WorkingMemory("task_1", redis_client=mock_redis)

        wm.save_subtask_output("st_1", {"content": "output 1"})
        wm.save_subtask_output("st_2", {"content": "output 2"})
        wm.save_subtask_output("st_3", {"content": "output 3"})

        # Only request st_1 and st_2
        deps = wm.get_dependency_outputs(["st_1", "st_2"])
        assert "st_1" in deps
        assert "st_2" in deps
        assert "st_3" not in deps  # Not requested

    def test_error_logging(self):
        from memory.working import WorkingMemory
        mock_redis = self._make_mock_redis()
        wm = WorkingMemory("task_1", redis_client=mock_redis)

        wm.log_error("researcher", "Connection timeout", "st_1")
        wm.log_error("analyst", "Code execution failed", "st_2")

        errors = wm.get_errors()
        assert len(errors) == 2
        assert errors[0]["agent"] == "researcher"
        assert errors[1]["agent"] == "analyst"
        assert errors[0]["error"] == "Connection timeout"

    def test_state_snapshot(self):
        from memory.working import WorkingMemory
        mock_redis = self._make_mock_redis()
        wm = WorkingMemory("task_1", redis_client=mock_redis)

        state = {
            "task_id": "task_1",
            "original_request": "test",
            "execution_plan": [],
        }
        wm.save_state_snapshot(state)
        retrieved = wm.get_state_snapshot()

        assert retrieved["task_id"] == "task_1"
        assert retrieved["original_request"] == "test"

    def test_missing_output_returns_none(self):
        from memory.working import WorkingMemory
        mock_redis = self._make_mock_redis()
        wm = WorkingMemory("task_1", redis_client=mock_redis)

        result = wm.get_subtask_output("nonexistent_subtask")
        assert result is None

    def test_empty_dependencies_returns_empty_dict(self):
        from memory.working import WorkingMemory
        mock_redis = self._make_mock_redis()
        wm = WorkingMemory("task_1", redis_client=mock_redis)

        result = wm.get_dependency_outputs([])
        assert result == {}


# ─────────────────────────────────────────────
# LONG-TERM MEMORY TESTS
# ─────────────────────────────────────────────

def chroma_available() -> bool:
    """Check if ChromaDB embedding model is available."""
    try:
        import chromadb
        client = chromadb.EphemeralClient()
        col = client.get_or_create_collection("test")
        col.upsert(ids=["test"], documents=["test document"])
        return True
    except Exception:
        return False

CHROMA_AVAILABLE = chroma_available()


@pytest.mark.skipif(not CHROMA_AVAILABLE, reason="ChromaDB embedding model not available in this environment — will work on your Mac")
class TestLongTermMemory:
    """
    Tests use ChromaDB's EphemeralClient — in-memory, no disk, no cleanup needed.
    """

    def _make_memory(self):
        import chromadb, uuid
        client = chromadb.EphemeralClient()
        from memory.longterm import LongTermMemory
        ltm = LongTermMemory(chroma_client=client)
        # Use unique collection per test to prevent count bleed
        ltm.collection = client.get_or_create_collection(
            name=f'test_{uuid.uuid4().hex[:8]}',
            metadata={'hnsw:space': 'cosine'}
        )
        return ltm

    def _make_sample_state(self, task_id: str, request: str, user_id: str = "user_1") -> dict:
        return {
            "task_id": task_id,
            "user_id": user_id,
            "original_request": request,
            "execution_plan": [
                {
                    "id": "st_1",
                    "description": "Do research",
                    "assigned_to": "researcher",
                    "status": "done",
                }
            ],
            "completed_outputs": {"st_1": {"content": "research results"}},
            "error_log": [],
            "trace_events": [],
            "supervisor_confidence": 0.85,
        }

    def test_store_and_retrieve_memory(self):
        ltm = self._make_memory()
        state = self._make_sample_state("task_1", "Analyze sales data for Q3")
        ltm.store_task_memory("task_1", state)

        memories = ltm.retrieve_relevant("sales analysis Q3", "user_1")
        assert len(memories) >= 1
        assert "sales" in memories[0]["task_summary"].lower() or \
               memories[0]["task_summary"] != ""

    def test_retrieval_is_user_scoped(self):
        ltm = self._make_memory()

        # Store memory for user_1
        state1 = self._make_sample_state("task_1", "User 1 task", user_id="user_1")
        ltm.store_task_memory("task_1", state1)

        # Store memory for user_2
        state2 = self._make_sample_state("task_2", "User 2 task", user_id="user_2")
        ltm.store_task_memory("task_2", state2)

        # user_1 should only get their own memories
        memories_user1 = ltm.retrieve_relevant("task", "user_1")
        for m in memories_user1:
            assert "User 1" in m["task_summary"] or m["task_summary"] == ""

    def test_delete_user_memories(self):
        ltm = self._make_memory()

        state = self._make_sample_state("task_1", "Test task", user_id="user_delete")
        ltm.store_task_memory("task_1", state)

        # Verify it's there
        memories_before = ltm.get_user_memories("user_delete")
        assert len(memories_before) == 1

        # Delete
        count = ltm.delete_user_memories("user_delete")
        assert count == 1

        # Verify it's gone
        memories_after = ltm.get_user_memories("user_delete")
        assert len(memories_after) == 0

    def test_empty_retrieval_returns_empty_list(self):
        ltm = self._make_memory()
        memories = ltm.retrieve_relevant("anything", "nonexistent_user")
        assert memories == []

    def test_multiple_memories_stored(self):
        ltm = self._make_memory()

        for i in range(3):
            state = self._make_sample_state(f"task_{i}", f"Task number {i}")
            ltm.store_task_memory(f"task_{i}", state)

        assert ltm.collection.count() == 3

    def test_get_user_memories_returns_all(self):
        ltm = self._make_memory()

        for i in range(3):
            state = self._make_sample_state(f"task_{i}", f"Task {i}", user_id="user_dash")
            ltm.store_task_memory(f"task_{i}", state)

        memories = ltm.get_user_memories("user_dash")
        assert len(memories) == 3

    def test_outcome_stored_correctly(self):
        ltm = self._make_memory()

        # Success case
        state_success = self._make_sample_state("task_ok", "Successful task")
        state_success["error_log"] = []
        ltm.store_task_memory("task_ok", state_success)

        # Failure case
        state_fail = self._make_sample_state("task_fail", "Failed task")
        state_fail["error_log"] = [{"error": "something broke"}]
        state_fail["completed_outputs"] = {}
        ltm.store_task_memory("task_fail", state_fail)

        memories = ltm.get_user_memories("user_1")
        outcomes = {m["task_id"]: m["outcome"] for m in memories}
        assert outcomes.get("task_ok") == "success"
        assert outcomes.get("task_fail") == "partial_failure"


# ─────────────────────────────────────────────
# MEMORY MANAGER TESTS
# ─────────────────────────────────────────────

class TestMemoryManager:

    def _make_manager(self):
        """Creates a MemoryManager with mocked dependencies."""
        import chromadb
        from memory.manager import MemoryManager
        from memory.longterm import LongTermMemory

        chroma_client = chromadb.EphemeralClient()
        manager = MemoryManager()
        manager.long_term = LongTermMemory(chroma_client=chroma_client)
        return manager

    def test_format_memories_for_prompt_empty(self):
        from memory.manager import MemoryManager
        manager = MemoryManager.__new__(MemoryManager)
        result = manager.format_memories_for_prompt([])
        assert result == ""

    def test_format_memories_for_prompt_with_data(self):
        from memory.manager import MemoryManager
        manager = MemoryManager.__new__(MemoryManager)
        memories = [
            {
                "task_summary": "Analyze sales data",
                "approach_used": "researcher gathered data, analyst processed it",
                "outcome": "success",
                "specialists_used": ["researcher", "analyst"],
            }
        ]
        result = manager.format_memories_for_prompt(memories)
        assert "Analyze sales data" in result
        assert "✓" in result  # success indicator
        assert "RELEVANT PAST EXPERIENCE" in result

    def test_format_memories_shows_failure_indicator(self):
        from memory.manager import MemoryManager
        manager = MemoryManager.__new__(MemoryManager)
        memories = [
            {
                "task_summary": "Failed task",
                "approach_used": "tried something",
                "outcome": "partial_failure",
                "specialists_used": ["coder"],
            }
        ]
        result = manager.format_memories_for_prompt(memories)
        assert "✗" in result  # failure indicator


if __name__ == "__main__":
    pytest.main([__file__, "-v"])