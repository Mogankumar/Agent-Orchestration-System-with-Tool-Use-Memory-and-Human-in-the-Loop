"""
tests/test_phase4.py — Observability System Tests
"""

import pytest
import sys
import os
import time
import json
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ─────────────────────────────────────────────
# TRACER TESTS
# ─────────────────────────────────────────────

class TestAgentTracer:

    def _make_tracer(self):
        from observability.tracer import AgentTracer
        tracer = AgentTracer.__new__(AgentTracer)

        store = {}
        list_store = {}
        zset_store = {}
        set_store = {}
        mock = MagicMock()

        def mock_set(key, value, ex=None): store[key] = value
        def mock_get(key): return store.get(key)
        def mock_exists(key): return 1 if key in store else 0
        def mock_rpush(key, value):
            if key not in list_store: list_store[key] = []
            list_store[key].append(value)
        def mock_lrange(key, start, end):
            items = list_store.get(key, [])
            return items[start:] if end == -1 else items[start:end+1]
        def mock_llen(key): return len(list_store.get(key, []))
        def mock_lset(key, index, value):
            if key in list_store and index < len(list_store[key]):
                list_store[key][index] = value
        def mock_zadd(key, mapping): zset_store.setdefault(key, {}); zset_store[key].update(mapping)
        def mock_zrevrange(key, start, stop):
            items = list(zset_store.get(key, {}).keys())
            return items[start:stop+1] if stop != -1 else items[start:]
        def mock_expire(key, seconds): pass
        def mock_sadd(key, *values): set_store.setdefault(key, set()); set_store[key].update(values)
        def mock_smembers(key): return set_store.get(key, set())

        mock.set = mock_set; mock.get = mock_get; mock.exists = mock_exists
        mock.rpush = mock_rpush; mock.lrange = mock_lrange; mock.llen = mock_llen
        mock.lset = mock_lset; mock.zadd = mock_zadd; mock.zrevrange = mock_zrevrange
        mock.expire = mock_expire; mock.sadd = mock_sadd; mock.smembers = mock_smembers

        tracer.r = mock
        tracer._active_spans = {}
        return tracer

    def test_start_and_end_span(self):
        tracer = self._make_tracer()
        span = tracer.start_span("task_1", "supervisor.plan", "supervisor")
        assert span.span_id is not None
        assert span.status == "running"
        assert span.end_time is None

        tracer.end_span(span, "ok", attributes={"subtask_count": 3})
        assert span.status == "ok"
        assert span.end_time is not None
        assert span.duration_ms is not None
        assert span.duration_ms >= 0
        assert span.attributes["subtask_count"] == 3

    def test_span_with_error(self):
        tracer = self._make_tracer()
        span = tracer.start_span("task_1", "specialist.researcher", "researcher")
        tracer.end_span(span, "error", error="Connection timeout")
        assert span.status == "error"
        assert span.error == "Connection timeout"

    def test_span_duration_calculated(self):
        tracer = self._make_tracer()
        span = tracer.start_span("task_1", "test.span", "test")
        time.sleep(0.01)
        tracer.end_span(span, "ok")
        assert span.duration_ms >= 10  # At least 10ms

    def test_record_llm_call(self):
        tracer = self._make_tracer()
        span = tracer.record_llm_call(
            task_id="task_1",
            agent="supervisor",
            model="llama3.1",
            prompt_tokens=500,
            completion_tokens=200,
            cost_usd=0.0,
        )
        assert span.attributes["model"] == "llama3.1"
        assert span.attributes["total_tokens"] == 700
        assert span.status == "ok"

    def test_record_tool_call(self):
        tracer = self._make_tracer()
        span = tracer.record_tool_call(
            task_id="task_1",
            agent="researcher",
            tool_name="web_search",
            inputs={"query": "AI trends"},
            success=True,
            latency_ms=250.0,
        )
        assert span.name == "tool.web_search"
        assert span.attributes["tool_name"] == "web_search"
        assert span.attributes["success"] == True
        assert span.status == "ok"

    def test_failed_tool_call_status(self):
        tracer = self._make_tracer()
        span = tracer.record_tool_call(
            task_id="task_1",
            agent="researcher",
            tool_name="web_search",
            inputs={},
            success=False,
            latency_ms=50.0,
            error="Rate limit exceeded",
        )
        assert span.status == "error"

    def test_span_to_dict(self):
        tracer = self._make_tracer()
        span = tracer.start_span("task_1", "test", "agent",
                                  attributes={"key": "value"})
        tracer.end_span(span, "ok")
        d = span.to_dict()
        assert d["name"] == "test"
        assert d["status"] == "ok"
        assert d["attributes"]["key"] == "value"
        assert d["duration_ms"] is not None

    def test_context_manager_span(self):
        tracer = self._make_tracer()
        with tracer.span("task_1", "test.span", "agent") as span:
            span.set_attribute("inside", True)
        assert span.status == "ok"
        assert span.attributes["inside"] == True

    def test_context_manager_catches_exception(self):
        tracer = self._make_tracer()
        with pytest.raises(ValueError):
            with tracer.span("task_1", "test.span", "agent") as span:
                raise ValueError("test error")
        assert span.status == "error"
        assert "test error" in span.error


# ─────────────────────────────────────────────
# COST TRACKER TESTS
# ─────────────────────────────────────────────

class TestCostTracker:

    def _make_tracker(self):
        from observability.cost_tracker import CostTracker
        tracker = CostTracker.__new__(CostTracker)

        # Single shared store for both get and set
        store = {}
        list_store = {}
        set_store = {}
        mock = MagicMock()

        def mock_set(key, value, ex=None):
            store[key] = value

        def mock_get(key):
            return store.get(key)

        def mock_rpush(key, value):
            if key not in list_store:
                list_store[key] = []
            list_store[key].append(value)

        def mock_lrange(key, start, end):
            items = list_store.get(key, [])
            return items[start:] if end == -1 else items[start:end+1]

        def mock_expire(key, s):
            pass

        def mock_sadd(key, *vals):
            set_store.setdefault(key, set())
            set_store[key].update(vals)

        def mock_smembers(key):
            return set_store.get(key, set())

        mock.set = mock_set
        mock.get = mock_get
        mock.rpush = mock_rpush
        mock.lrange = mock_lrange
        mock.expire = mock_expire
        mock.sadd = mock_sadd
        mock.smembers = mock_smembers

        tracker.r = mock
        return tracker

    def test_record_llm_call_free_model(self):
        tracker = self._make_tracker()
        cost = tracker.record_llm_call("t1", "supervisor", "llama3.1", 500, 200, 1500)
        assert cost == 0.0  # Ollama is free

    def test_record_llm_call_paid_model(self):
        from observability.cost_tracker import calculate_cost
        cost = calculate_cost("claude-sonnet-4-6", 1000, 500)
        expected = (1000 / 1_000_000 * 3.00) + (500 / 1_000_000 * 15.00)
        assert abs(cost - expected) < 0.0001

    def test_haiku_cheaper_than_sonnet(self):
        from observability.cost_tracker import calculate_cost
        haiku_cost  = calculate_cost("claude-haiku-4-5-20251001", 1000, 500)
        sonnet_cost = calculate_cost("claude-sonnet-4-6", 1000, 500)
        assert haiku_cost < sonnet_cost

    def test_record_tool_call(self):
        tracker = self._make_tracker()
        tracker.record_tool_call("t1", "researcher", "web_search", 250.0, True)
        summary = tracker.get_task_summary("t1")
        assert summary["tool_call_count"] == 1

    def test_summary_accumulates(self):
        tracker = self._make_tracker()

        tracker.record_llm_call("t1", "supervisor", "llama3.1", 100, 50, 500)
        summary = tracker.get_task_summary("t1")
        assert summary["llm_call_count"] == 1
        assert summary["total_tokens"] == 150

        tracker.record_tool_call("t1", "researcher", "web_search", 200, True)
        summary = tracker.get_task_summary("t1")
        assert summary["tool_call_count"] == 1

    def test_escalation_wait_recorded(self):
        tracker = self._make_tracker()
        tracker.record_escalation_wait("t1", 45000.0)
        summary = tracker.get_task_summary("t1")
        assert summary["escalation_wait_ms"] == 45000.0


# ─────────────────────────────────────────────
# REPLAY SYSTEM TESTS
# ─────────────────────────────────────────────

class TestReplaySystem:

    def _make_replay(self):
        from observability.replay import ReplaySystem
        replay = ReplaySystem.__new__(ReplaySystem)
        store = {}
        list_store = {}
        mock = MagicMock()

        def mock_set(key, value, ex=None): store[key] = value
        def mock_get(key): return store.get(key)
        def mock_rpush(key, value):
            if key not in list_store: list_store[key] = []
            list_store[key].append(value)
        def mock_lrange(key, start, end):
            items = list_store.get(key, [])
            return items[start:] if end == -1 else items[start:end+1]
        def mock_llen(key): return len(list_store.get(key, []))
        def mock_expire(key, s): pass

        mock.set = mock_set; mock.get = mock_get
        mock.rpush = mock_rpush; mock.lrange = mock_lrange
        mock.llen = mock_llen; mock.expire = mock_expire

        replay.r = mock
        return replay

    def test_save_and_retrieve_checkpoint(self):
        replay = self._make_replay()
        state = {"task_id": "t1", "original_request": "test", "execution_plan": []}
        checkpoint_id = replay.save_checkpoint("t1", "supervisor_plan", state)
        assert checkpoint_id == "step_0"

        checkpoints = replay.get_checkpoints("t1")
        assert len(checkpoints) == 1
        assert checkpoints[0]["node_name"] == "supervisor_plan"

    def test_multiple_checkpoints_ordered(self):
        replay = self._make_replay()
        state = {"task_id": "t1", "execution_plan": []}
        replay.save_checkpoint("t1", "supervisor_plan", state)
        replay.save_checkpoint("t1", "run_specialist", state)
        replay.save_checkpoint("t1", "reviewer", state)

        checkpoints = replay.get_checkpoints("t1")
        assert len(checkpoints) == 3
        assert checkpoints[0]["node_name"] == "supervisor_plan"
        assert checkpoints[1]["node_name"] == "run_specialist"
        assert checkpoints[2]["node_name"] == "reviewer"

    def test_get_state_at_step(self):
        replay = self._make_replay()
        state = {
            "task_id": "t1",
            "original_request": "test request",
            "execution_plan": [],
            "supervisor_confidence": 0.85,
        }
        replay.save_checkpoint("t1", "supervisor_plan", state)
        retrieved = replay.get_state_at_step("t1", 0)
        assert retrieved["original_request"] == "test request"
        assert retrieved["supervisor_confidence"] == 0.85

    def test_missing_task_returns_empty(self):
        replay = self._make_replay()
        checkpoints = replay.get_checkpoints("nonexistent_task")
        assert checkpoints == []

    def test_missing_step_returns_none(self):
        replay = self._make_replay()
        result = replay.get_state_at_step("nonexistent_task", 0)
        assert result is None

    def test_replay_summary_structure(self):
        replay = self._make_replay()
        state = {
            "task_id": "t1",
            "execution_plan": [{"id": "st1", "status": "done"}],
            "error_log": [],
            "escalation_required": False,
            "current_subtask_id": None,
            "trace_events": [],
        }
        replay.save_checkpoint("t1", "supervisor_plan", state)
        replay.save_checkpoint("t1", "run_specialist", state)

        summary = replay.get_replay_summary("t1")
        assert summary["task_id"] == "t1"
        assert summary["total_steps"] == 2
        assert len(summary["steps"]) == 2
        assert summary["steps"][0]["node_name"] == "supervisor_plan"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])