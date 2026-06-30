"""
tests/test_phase3.py — HITL System Tests
"""

import pytest
import sys
import os
import json
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph.state import initial_state, EscalationLevel, SubTaskStatus
from hitl.triggers import (
    evaluate_triggers, check_low_confidence, check_sensitive_operation,
    check_user_requested_review, check_repeated_failure, TriggerResult
)
from hitl.approval import process_decision


# ─────────────────────────────────────────────
# TRIGGER TESTS
# ─────────────────────────────────────────────

class TestEscalationTriggers:

    def _base_state(self, request="Do some analysis"):
        state = initial_state("t1", "user1", request)
        state["supervisor_confidence"] = 0.85
        return state

    def test_low_confidence_triggers(self):
        state = self._base_state()
        state["supervisor_confidence"] = 0.4
        result = check_low_confidence(state)
        assert result is not None
        assert result.should_escalate
        assert result.level == EscalationLevel.APPROVE_PLAN
        assert result.trigger_name == "low_confidence"

    def test_high_confidence_does_not_trigger(self):
        state = self._base_state()
        state["supervisor_confidence"] = 0.9
        result = check_low_confidence(state)
        assert result is None

    def test_confidence_at_threshold_does_not_trigger(self):
        state = self._base_state()
        state["supervisor_confidence"] = 0.6
        result = check_low_confidence(state)
        assert result is None

    def test_sensitive_keyword_payment_triggers(self):
        state = self._base_state("Process payment for order #123")
        result = check_sensitive_operation(state)
        assert result is not None
        assert result.should_escalate
        assert result.trigger_name == "sensitive_operation"
        assert "payment" in result.context["matched_keywords"]

    def test_sensitive_keyword_delete_triggers(self):
        state = self._base_state("Delete all user records from the database")
        result = check_sensitive_operation(state)
        assert result is not None
        assert result.should_escalate

    def test_normal_request_no_sensitive_trigger(self):
        state = self._base_state("Write a Python function to sort a list")
        result = check_sensitive_operation(state)
        assert result is None

    def test_user_requested_review_triggers(self):
        state = self._base_state("Please review before running this analysis")
        result = check_user_requested_review(state)
        assert result is not None
        assert result.should_escalate
        assert result.level == EscalationLevel.APPROVE_PLAN

    def test_no_review_request_no_trigger(self):
        state = self._base_state("Analyze sales data")
        result = check_user_requested_review(state)
        assert result is None

    def test_repeated_failure_triggers(self):
        state = self._base_state()
        state["current_subtask_id"] = "st_1"
        state["execution_plan"] = [{
            "id": "st_1",
            "description": "Research competitors",
            "assigned_to": "researcher",
            "depends_on": [],
            "status": "pending",
            "retry_count": 2,
            "output": None,
            "expected_output_format": "text",
            "complexity": "low",
        }]
        result = check_repeated_failure(state)
        assert result is not None
        assert result.should_escalate
        assert result.trigger_name == "repeated_failure"

    def test_first_failure_does_not_trigger(self):
        state = self._base_state()
        state["current_subtask_id"] = "st_1"
        state["execution_plan"] = [{
            "id": "st_1",
            "description": "Research competitors",
            "assigned_to": "researcher",
            "depends_on": [],
            "status": "pending",
            "retry_count": 1,  # Only 1 retry — not enough to escalate
            "output": None,
            "expected_output_format": "text",
            "complexity": "low",
        }]
        result = check_repeated_failure(state)
        assert result is None

    def test_evaluate_triggers_priority_order(self):
        """User-requested review should take priority over low confidence."""
        state = self._base_state("Please review before running this")
        state["supervisor_confidence"] = 0.3  # Also low confidence

        result = evaluate_triggers(state)
        assert result.should_escalate
        # User-requested-review is highest priority
        assert result.trigger_name == "user_requested_review"

    def test_evaluate_triggers_no_escalation(self):
        state = self._base_state("Write a Python function")
        state["supervisor_confidence"] = 0.9
        result = evaluate_triggers(state)
        assert not result.should_escalate


# ─────────────────────────────────────────────
# APPROVAL HANDLER TESTS
# ─────────────────────────────────────────────

class TestApprovalHandler:

    def _base_state(self):
        state = initial_state("t1", "user1", "Analyze data")
        state["supervisor_confidence"] = 0.85
        state["current_subtask_id"] = "st_1"
        state["execution_plan"] = [{
            "id": "st_1",
            "description": "Research",
            "assigned_to": "researcher",
            "depends_on": [],
            "status": "running",
            "retry_count": 0,
            "output": None,
            "expected_output_format": "text",
            "complexity": "low",
        }]
        state["completed_outputs"] = {}
        return state

    def _base_decision(self, action="approved"):
        return {
            "action": action,
            "reviewer_id": "test_reviewer",
            "note": "Test note",
            "decided_at": "2024-01-01T00:00:00",
            "modified_plan": [],
            "human_output": "",
        }

    def test_approved_clears_escalation_flags(self):
        state = self._base_state()
        state["escalation_required"] = True
        state["escalation_level"] = EscalationLevel.APPROVE_ACTION

        decision = self._base_decision("approved")
        update = process_decision(state, decision)

        assert update["escalation_required"] == False
        assert update["escalation_level"] is None
        assert update["human_decision"]["action"] == "approved"

    def test_rejected_marks_subtask_failed(self):
        state = self._base_state()
        decision = self._base_decision("rejected")
        update = process_decision(state, decision)

        # Find the updated subtask
        failed_subtask = next(
            (st for st in update["execution_plan"] if st["id"] == "st_1"),
            None
        )
        assert failed_subtask is not None
        assert failed_subtask["status"] == SubTaskStatus.FAILED.value
        assert update["escalation_required"] == False

    def test_taken_over_stores_human_output(self):
        state = self._base_state()
        decision = self._base_decision("taken_over")
        decision["human_output"] = "My manually written output"
        update = process_decision(state, decision)

        # Subtask should be DONE
        done_subtask = next(
            (st for st in update["execution_plan"] if st["id"] == "st_1"),
            None
        )
        assert done_subtask["status"] == SubTaskStatus.DONE.value

        # Output should be stored
        assert "st_1" in update["completed_outputs"]
        assert update["completed_outputs"]["st_1"]["content"] == "My manually written output"
        assert update["completed_outputs"]["st_1"]["specialist"] == "human_reviewer"

    def test_modified_updates_plan(self):
        state = self._base_state()
        decision = self._base_decision("modified")
        decision["modified_plan"] = [
            {
                "id": "st_new",
                "description": "New approach",
                "assigned_to": "analyst",
                "depends_on": [],
                "expected_output_format": "JSON",
                "complexity": "medium",
            }
        ]
        update = process_decision(state, decision)

        assert len(update["execution_plan"]) == 1
        assert update["execution_plan"][0]["id"] == "st_new"
        assert update["execution_plan"][0]["assigned_to"] == "analyst"
        assert update["execution_plan"][0]["status"] == SubTaskStatus.PENDING.value

    def test_trace_event_created_for_all_decisions(self):
        state = self._base_state()
        for action in ["approved", "rejected", "taken_over"]:
            decision = self._base_decision(action)
            if action == "taken_over":
                decision["human_output"] = "some output"
            update = process_decision(state, decision)
            assert len(update["trace_events"]) == 1
            assert update["trace_events"][0]["event_type"] == "human_decision"


# ─────────────────────────────────────────────
# APPROVAL QUEUE TESTS
# ─────────────────────────────────────────────

class TestApprovalQueue:
    """Tests use a mock Redis client."""

    def _make_mock_redis(self):
        store = {}
        hash_store = {}
        list_store = {}
        mock = MagicMock()

        def mock_hset(key, mapping=None, **kwargs):
            if key not in hash_store:
                hash_store[key] = {}
            if mapping:
                hash_store[key].update(mapping)
            hash_store[key].update(kwargs)

        def mock_hgetall(key):
            return hash_store.get(key, {})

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

        def mock_llen(key):
            return len(list_store.get(key, []))

        def mock_lrem(key, count, value):
            if key in list_store:
                list_store[key] = [v for v in list_store[key] if v != value]

        def mock_expire(key, seconds):
            pass

        mock.hset = mock_hset
        mock.hgetall = mock_hgetall
        mock.set = mock_set
        mock.get = mock_get
        mock.rpush = mock_rpush
        mock.lrange = mock_lrange
        mock.llen = mock_llen
        mock.lrem = mock_lrem
        mock.expire = mock_expire
        return mock

    def test_push_and_retrieve_escalation(self):
        from hitl.queue import ApprovalQueue
        mock_redis = self._make_mock_redis()
        queue = ApprovalQueue(redis_client=mock_redis)

        state = dict(initial_state("t1", "u1", "Test task"))
        state["supervisor_confidence"] = 0.4
        state["execution_plan"] = []
        state["completed_outputs"] = {}
        state["memory_context"] = []

        trigger = TriggerResult(
            should_escalate=True,
            level=EscalationLevel.APPROVE_PLAN,
            reason="Low confidence",
            trigger_name="low_confidence",
            context={"confidence": 0.4},
        )

        esc_id = queue.push_escalation("t1", state, trigger)
        assert esc_id is not None

        escalation = queue.get_escalation(esc_id)
        assert escalation is not None
        assert escalation["task_id"] == "t1"
        assert escalation["trigger_name"] == "low_confidence"

    def test_submit_and_get_decision(self):
        from hitl.queue import ApprovalQueue
        mock_redis = self._make_mock_redis()
        queue = ApprovalQueue(redis_client=mock_redis)

        state = dict(initial_state("t1", "u1", "Test"))
        state["supervisor_confidence"] = 0.4
        state["execution_plan"] = []
        state["completed_outputs"] = {}
        state["memory_context"] = []

        trigger = TriggerResult(
            should_escalate=True,
            level=EscalationLevel.APPROVE_ACTION,
            reason="Test",
            trigger_name="test",
            context={},
        )

        esc_id = queue.push_escalation("t1", state, trigger)
        queue.submit_decision(esc_id, "approved", "reviewer_1", "Looks good")

        decision = queue.get_decision(esc_id)
        assert decision is not None
        assert decision["action"] == "approved"
        assert decision["reviewer_id"] == "reviewer_1"

    def test_no_decision_returns_none(self):
        from hitl.queue import ApprovalQueue
        mock_redis = self._make_mock_redis()
        queue = ApprovalQueue(redis_client=mock_redis)

        result = queue.get_decision("nonexistent_id")
        assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])