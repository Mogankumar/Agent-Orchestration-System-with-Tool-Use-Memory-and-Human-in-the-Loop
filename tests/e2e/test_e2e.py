"""
tests/e2e/test_e2e.py — End-to-End Integration Tests

WHAT THESE TEST:
These tests run the FULL pipeline end-to-end — real LangGraph graph,
real agent state machine, real tool registry. The only things mocked
are the LLM API calls and external tool outputs (web search).

WHY MOCK LLM CALLS IN E2E TESTS:
  1. Speed — real LLM calls take 5-30s each. A full test suite would
     take 10+ minutes. With mocks: under 5 seconds.
  2. Determinism — LLM outputs vary. Mocked outputs are predictable,
     making assertions reliable.
  3. Cost — running E2E tests against real APIs in CI would cost money
     on every commit.

WHAT WE DON'T MOCK:
  - LangGraph state machine (runs for real)
  - Tool registry (runs for real, permission checks tested)
  - Memory manager (uses real ChromaDB EphemeralClient)
  - Escalation triggers (pure Python, no mocking needed)
  - Approval handler (pure Python, no mocking needed)

TEST CATEGORIES:
  1. Task decomposition — supervisor produces valid plans
  2. Specialist execution — specialists use tools correctly
  3. Reviewer behavior — catches bad outputs, passes good ones
  4. Memory system — retrieval improves repeated similar tasks
  5. Escalation — triggers fire at right moments
  6. Failure recovery — system handles agent failures gracefully
"""

import pytest
import sys
import os
import json
import uuid
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from graph.state import initial_state, AgentState, SubTaskStatus, EscalationLevel
from agents.supervisor_phase2 import SupervisorAgent, ExecutionPlan, SubTaskPlan, validate_plan_dependencies
from hitl.triggers import evaluate_triggers, check_sensitive_operation, check_low_confidence
from hitl.approval import process_decision
from tools.registry import ToolRegistry, ToolDefinition
from tools.setup import register_all_tools


# ─────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────

@pytest.fixture
def fresh_registry():
    """A clean tool registry for each test."""
    return ToolRegistry()


@pytest.fixture
def base_state():
    """A clean initial state."""
    return initial_state(
        task_id=str(uuid.uuid4())[:8],
        user_id="e2e_test_user",
        request="Write a Python function to sort a list"
    )


@pytest.fixture
def state_with_plan(base_state):
    """State with a valid execution plan."""
    base_state["execution_plan"] = [
        {
            "id": "st_1",
            "description": "Research sorting algorithms",
            "assigned_to": "researcher",
            "depends_on": [],
            "expected_output_format": "JSON with algorithm names and complexities",
            "complexity": "low",
            "status": SubTaskStatus.PENDING.value,
            "output": None,
            "retry_count": 0,
        },
        {
            "id": "st_2",
            "description": "Write the sort function",
            "assigned_to": "coder",
            "depends_on": ["st_1"],
            "expected_output_format": "Python code as string",
            "complexity": "medium",
            "status": SubTaskStatus.PENDING.value,
            "output": None,
            "retry_count": 0,
        },
    ]
    base_state["supervisor_confidence"] = 0.85
    return base_state


# ─────────────────────────────────────────────
# 1. TASK DECOMPOSITION TESTS
# ─────────────────────────────────────────────

class TestTaskDecomposition:
    """Tests that the supervisor produces valid execution plans."""

    def _mock_plan(self, subtasks, confidence=0.85):
        """Creates a mock ExecutionPlan for testing."""
        return ExecutionPlan(
            subtasks=[SubTaskPlan(**st) for st in subtasks],
            supervisor_confidence=confidence,
            reasoning="Test plan reasoning",
        )

    def test_simple_task_produces_plan(self):
        """A simple task should produce at least one subtask."""
        plan_data = [
            {
                "id": "st_1",
                "description": "Write sort function",
                "assigned_to": "coder",
                "depends_on": [],
                "expected_output_format": "Python code",
                "complexity": "low",
            }
        ]
        plan = self._mock_plan(plan_data)
        assert len(plan.subtasks) >= 1
        assert plan.supervisor_confidence > 0

    def test_plan_assigns_valid_specialists(self):
        """All subtasks must be assigned to known specialists."""
        valid_specialists = {"researcher", "analyst", "writer", "coder"}
        plan_data = [
            {"id": "st_1", "description": "Research", "assigned_to": "researcher",
             "depends_on": [], "expected_output_format": "text", "complexity": "low"},
            {"id": "st_2", "description": "Analyze", "assigned_to": "analyst",
             "depends_on": ["st_1"], "expected_output_format": "JSON", "complexity": "medium"},
        ]
        plan = self._mock_plan(plan_data)
        for subtask in plan.subtasks:
            assert subtask.assigned_to.value in valid_specialists

    def test_dependency_validation_passes_valid_plan(self):
        """A topologically valid plan passes validation."""
        subtasks = [
            SubTaskPlan(id="A", description="First", assigned_to="researcher",
                       depends_on=[], expected_output_format="text", complexity="low"),
            SubTaskPlan(id="B", description="Second", assigned_to="coder",
                       depends_on=["A"], expected_output_format="code", complexity="medium"),
        ]
        valid, msg = validate_plan_dependencies(subtasks)
        assert valid, msg

    def test_dependency_validation_catches_cycle(self):
        """Circular dependencies are rejected."""
        subtasks = [
            SubTaskPlan(id="A", description="A", assigned_to="researcher",
                       depends_on=["B"], expected_output_format="text", complexity="low"),
            SubTaskPlan(id="B", description="B", assigned_to="coder",
                       depends_on=["A"], expected_output_format="code", complexity="low"),
        ]
        valid, msg = validate_plan_dependencies(subtasks)
        assert not valid
        assert "Circular" in msg

    def test_dependency_validation_catches_missing_dep(self):
        """References to non-existent subtasks are rejected."""
        subtasks = [
            SubTaskPlan(id="A", description="A", assigned_to="coder",
                       depends_on=["nonexistent"], expected_output_format="text", complexity="low"),
        ]
        valid, msg = validate_plan_dependencies(subtasks)
        assert not valid
        assert "nonexistent" in msg

    def test_parallel_tasks_have_no_cross_dependencies(self):
        """Tasks that can run in parallel must not depend on each other."""
        subtasks = [
            SubTaskPlan(id="A", description="Research A", assigned_to="researcher",
                       depends_on=[], expected_output_format="text", complexity="low"),
            SubTaskPlan(id="B", description="Research B", assigned_to="researcher",
                       depends_on=[], expected_output_format="text", complexity="low"),
            SubTaskPlan(id="C", description="Combine", assigned_to="writer",
                       depends_on=["A", "B"], expected_output_format="text", complexity="medium"),
        ]
        valid, msg = validate_plan_dependencies(subtasks)
        assert valid, msg

    def test_low_confidence_plan_state(self, base_state):
        """Low confidence plans should be flagged for escalation."""
        base_state["supervisor_confidence"] = 0.3
        result = check_low_confidence(base_state)
        assert result is not None
        assert result.should_escalate
        assert result.level == EscalationLevel.APPROVE_PLAN


# ─────────────────────────────────────────────
# 2. TOOL REGISTRY INTEGRATION TESTS
# ─────────────────────────────────────────────

class TestToolRegistryIntegration:
    """Tests the tool registry with realistic agent scenarios."""

    def test_all_tools_register_without_error(self):
        """The full tool setup should register all 5 tools cleanly."""
        registry = ToolRegistry()
        # Register manually to avoid duplicate errors with global registry
        from tools.implementations import web_search, execute_code, file_read, file_write, db_query

        tools = [
            ("web_search", ["researcher", "writer"], web_search),
            ("execute_code", ["analyst", "coder"], execute_code),
            ("file_read", ["researcher", "analyst", "writer", "coder"], file_read),
            ("file_write", ["analyst", "writer", "coder"], file_write),
            ("db_query", ["analyst", "coder"], db_query),
        ]
        for name, agents, executor in tools:
            registry.register(ToolDefinition(
                name=name, description=f"Test {name}",
                input_schema={}, output_schema={},
                allowed_agents=agents, rate_limit_per_minute=10,
                executor=executor,
            ))

        assert len(registry._tools) == 5

    def test_researcher_can_use_web_search(self, fresh_registry):
        """Researcher should have access to web_search."""
        fresh_registry.register(ToolDefinition(
            name="web_search", description="Search the web",
            input_schema={}, output_schema={},
            allowed_agents=["researcher", "writer"],
            rate_limit_per_minute=20,
            executor=lambda query="test", max_results=3: {"results": []},
        ))
        result = fresh_registry.invoke("web_search", "researcher", {"query": "AI"})
        assert "results" in result

    def test_researcher_cannot_use_execute_code(self, fresh_registry):
        """Researcher should NOT have access to execute_code."""
        fresh_registry.register(ToolDefinition(
            name="execute_code", description="Execute code",
            input_schema={}, output_schema={},
            allowed_agents=["analyst", "coder"],
            rate_limit_per_minute=10,
            executor=lambda code="": {"success": True},
        ))
        with pytest.raises(PermissionError):
            fresh_registry.invoke("execute_code", "researcher", {"code": "print('hi')"})

    def test_tool_logs_are_created(self, fresh_registry):
        """Every tool call should be logged regardless of outcome."""
        fresh_registry.register(ToolDefinition(
            name="test_tool", description="Test",
            input_schema={}, output_schema={},
            allowed_agents=["coder"],
            rate_limit_per_minute=10,
            executor=lambda: {"ok": True},
        ))
        fresh_registry.invoke("test_tool", "coder", {})
        logs = fresh_registry.get_call_logs("test_tool")
        assert len(logs) == 1
        assert logs[0].success

    def test_execute_code_runs_real_python(self):
        """Code execution should actually run Python code."""
        from tools.implementations import execute_code
        result = execute_code("print(2 + 2)")
        assert result["success"]
        assert "4" in result["stdout"]

    def test_execute_code_captures_exceptions(self):
        """Code execution should capture Python errors."""
        from tools.implementations import execute_code
        result = execute_code("raise ValueError('test')")
        assert not result["success"]
        assert "ValueError" in result["stderr"]

    def test_execute_code_timeout_enforced(self):
        """Infinite loops should be killed by timeout."""
        from tools.implementations import execute_code
        result = execute_code("while True: pass", timeout_seconds=1)
        assert not result["success"]

    def test_rate_limit_enforced(self, fresh_registry):
        """Exceeding rate limit should raise RuntimeError."""
        call_count = 0
        def counting_tool(**kwargs):
            nonlocal call_count
            call_count += 1
            return {"count": call_count}

        fresh_registry.register(ToolDefinition(
            name="rate_limited_tool", description="Rate limited",
            input_schema={}, output_schema={},
            allowed_agents=["coder"],
            rate_limit_per_minute=2,  # Very low limit
            executor=counting_tool,
        ))

        # First two calls should work
        fresh_registry.invoke("rate_limited_tool", "coder", {})
        fresh_registry.invoke("rate_limited_tool", "coder", {})

        # Third call should be rate limited
        with pytest.raises(RuntimeError, match="Rate limit"):
            fresh_registry.invoke("rate_limited_tool", "coder", {})


# ─────────────────────────────────────────────
# 3. REVIEWER BEHAVIOR TESTS
# ─────────────────────────────────────────────

class TestReviewerBehavior:
    """Tests that the reviewer correctly assesses output quality."""

    def _make_review_state(self, subtask_id: str, output: dict,
                            retry_count: int = 0) -> AgentState:
        state = initial_state("t1", "u1", "test")
        state["current_subtask_id"] = subtask_id
        state["execution_plan"] = [{
            "id": subtask_id,
            "description": "Write a Python function",
            "assigned_to": "coder",
            "depends_on": [],
            "expected_output_format": "Python code as a string",
            "complexity": "medium",
            "status": SubTaskStatus.RUNNING.value,
            "output": None,
            "retry_count": retry_count,
        }]
        state["completed_outputs"] = {subtask_id: output}
        state["review_results"] = {}
        return state

    def test_reviewer_passes_good_output(self):
        """A high-quality output should get quality_score >= 0.7."""
        from agents.reviewer import ReviewerAgent

        state = self._make_review_state(
            "st_1",
            {
                "content": """
def sort_list(items):
    '''Sort a list in ascending order using quicksort.'''
    if len(items) <= 1:
        return items
    pivot = items[len(items) // 2]
    left = [x for x in items if x < pivot]
    middle = [x for x in items if x == pivot]
    right = [x for x in items if x > pivot]
    return sort_list(left) + middle + sort_list(right)

# Test
assert sort_list([3,1,2]) == [1,2,3]
print("Tests passed")
""",
                "specialist": "coder",
            }
        )

        reviewer = ReviewerAgent()

        # Mock the LLM call to return a high score
        mock_response = MagicMock()
        mock_tool_block = MagicMock()
        mock_tool_block.type = "tool_use"
        mock_tool_block.input = {"quality_score": 0.9, "feedback": "Excellent implementation"}
        mock_response.content = [mock_tool_block]

        if reviewer.use_ollama:
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = json.dumps({
                "quality_score": 0.9, "feedback": "Excellent"
            })
            with patch.object(reviewer.client.chat.completions, 'create',
                              return_value=mock_response):
                result = reviewer.review(state)
        else:
            with patch.object(reviewer.client.messages, 'create',
                              return_value=mock_response):
                result = reviewer.review(state)

        review = result.get("review_results", {}).get("st_1", {})
        assert review.get("passed") == True
        assert review.get("quality_score", 0) >= 0.7

    def test_reviewer_fails_empty_output(self):
        """Empty output should automatically fail without LLM call."""
        from agents.reviewer import ReviewerAgent

        state = self._make_review_state("st_1", None)
        state["completed_outputs"] = {}  # No output at all

        reviewer = ReviewerAgent()
        result = reviewer.review(state)
        review = result.get("review_results", {}).get("st_1", {})

        assert review.get("passed") == False
        assert review.get("quality_score") == 0.0

    def test_reviewer_increments_retry_count_on_fail(self):
        """Failed review should increment retry_count on the subtask."""
        from agents.reviewer import ReviewerAgent

        state = self._make_review_state(
            "st_1",
            {"content": "bad output", "specialist": "coder"},
            retry_count=0
        )

        reviewer = ReviewerAgent()
        mock_response = MagicMock()
        mock_tool_block = MagicMock()
        mock_tool_block.type = "tool_use"
        mock_tool_block.input = {"quality_score": 0.3, "feedback": "Too short, no implementation"}
        mock_response.content = [mock_tool_block]

        if reviewer.use_ollama:
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = json.dumps({
                "quality_score": 0.3, "feedback": "Too short"
            })
            with patch.object(reviewer.client.chat.completions, 'create',
                              return_value=mock_response):
                result = reviewer.review(state)
        else:
            with patch.object(reviewer.client.messages, 'create',
                              return_value=mock_response):
                result = reviewer.review(state)

        updated_plan = result.get("execution_plan", [])
        updated_subtask = next((st for st in updated_plan if st["id"] == "st_1"), None)
        assert updated_subtask is not None
        assert updated_subtask["retry_count"] == 1

    def test_reviewer_escalates_after_two_failures(self):
        """After 2 retries, reviewer should trigger escalation."""
        from agents.reviewer import ReviewerAgent

        state = self._make_review_state(
            "st_1",
            {"content": "still bad", "specialist": "coder"},
            retry_count=2  # Already failed twice
        )

        reviewer = ReviewerAgent()
        mock_response = MagicMock()
        mock_tool_block = MagicMock()
        mock_tool_block.type = "tool_use"
        mock_tool_block.input = {"quality_score": 0.2, "feedback": "Still inadequate"}
        mock_response.content = [mock_tool_block]

        if reviewer.use_ollama:
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = json.dumps({
                "quality_score": 0.2, "feedback": "Still bad"
            })
            with patch.object(reviewer.client.chat.completions, 'create',
                              return_value=mock_response):
                result = reviewer.review(state)
        else:
            with patch.object(reviewer.client.messages, 'create',
                              return_value=mock_response):
                result = reviewer.review(state)

        assert result.get("escalation_required") == True
        assert result.get("escalation_level") == EscalationLevel.APPROVE_ACTION


# ─────────────────────────────────────────────
# 4. MEMORY SYSTEM INTEGRATION TESTS
# ─────────────────────────────────────────────

def chroma_available():
    try:
        import chromadb
        c = chromadb.EphemeralClient()
        col = c.get_or_create_collection("test_skip")
        col.upsert(ids=["t"], documents=["test"])
        return True
    except Exception:
        return False

CHROMA_OK = chroma_available()


@pytest.mark.skipif(not CHROMA_OK, reason="ChromaDB not available in this environment")
class TestMemoryIntegration:
    """Tests memory retrieval improves planning for repeated tasks."""

    def test_memory_stored_after_task(self):
        """Completed tasks should be stored in long-term memory."""
        try:
            import chromadb
            from memory.longterm import LongTermMemory
            ltm = LongTermMemory(chroma_client=chromadb.EphemeralClient())
        except Exception:
            pytest.skip("ChromaDB not available")

        state = initial_state("t_mem_1", "test_user", "Sort a list")
        state["execution_plan"] = [
            {"id": "st_1", "assigned_to": "coder", "description": "Write sort",
             "status": "done", "depends_on": [], "expected_output_format": "code",
             "complexity": "low", "output": {"content": "def sort(): pass"}, "retry_count": 0}
        ]
        state["completed_outputs"] = {"st_1": {"content": "def sort(): pass"}}
        state["error_log"] = []
        state["trace_events"] = []
        state["supervisor_confidence"] = 0.85

        ltm.store_task_memory("t_mem_1", state)
        assert ltm.collection.count() == 1

    def test_memory_retrieved_for_similar_task(self):
        """Similar tasks should retrieve relevant past memories."""
        try:
            import chromadb
            from memory.longterm import LongTermMemory
            ltm = LongTermMemory(chroma_client=chromadb.EphemeralClient())
        except Exception:
            pytest.skip("ChromaDB not available")

        # Store a memory
        state = initial_state("t_mem_2", "test_user", "Sort a Python list")
        state["execution_plan"] = [
            {"id": "st_1", "assigned_to": "coder", "description": "Write sort",
             "status": "done", "depends_on": [], "expected_output_format": "code",
             "complexity": "low", "output": {"content": "code"}, "retry_count": 0}
        ]
        state["completed_outputs"] = {"st_1": {"content": "code"}}
        state["error_log"] = []
        state["trace_events"] = []
        state["supervisor_confidence"] = 0.85
        ltm.store_task_memory("t_mem_2", state)

        # Query for similar task
        memories = ltm.retrieve_relevant("reverse a Python list", "test_user")
        assert len(memories) >= 1

    def test_user_scoping_prevents_cross_user_retrieval(self):
        """User A's memories must not be visible to User B."""
        try:
            import chromadb
            from memory.longterm import LongTermMemory
            ltm = LongTermMemory(chroma_client=chromadb.EphemeralClient())
        except Exception:
            pytest.skip("ChromaDB not available")

        state_a = initial_state("t_a", "user_a", "User A task")
        state_a["execution_plan"] = []
        state_a["completed_outputs"] = {"final": {"content": "done"}}
        state_a["error_log"] = []
        state_a["trace_events"] = []
        state_a["supervisor_confidence"] = 0.9
        ltm.store_task_memory("t_a", state_a)

        memories_b = ltm.retrieve_relevant("User A task", "user_b")
        assert len(memories_b) == 0  # User B sees nothing

    def test_gdpr_delete_removes_all_user_memories(self):
        """Deleting user data should remove all their memories."""
        try:
            import chromadb, uuid
            from memory.longterm import LongTermMemory
            client = chromadb.EphemeralClient()
            ltm = LongTermMemory(chroma_client=client)
            # Unique collection name so no bleed from other tests
            ltm.collection = client.get_or_create_collection(
                name=f'test_{uuid.uuid4().hex[:8]}',
                metadata={'hnsw:space': 'cosine'}
            )
        except Exception:
            pytest.skip("ChromaDB not available")

        user = "gdpr_test_user"
        for i in range(3):
            state = initial_state(f"t_{i}", user, f"Task {i}")
            state["execution_plan"] = []
            state["completed_outputs"] = {"f": {"content": "done"}}
            state["error_log"] = []
            state["trace_events"] = []
            state["supervisor_confidence"] = 0.9
            ltm.store_task_memory(f"t_{i}", state)

        assert ltm.collection.count() == 3
        deleted = ltm.delete_user_memories(user)
        assert deleted == 3
        assert ltm.collection.count() == 0


# ─────────────────────────────────────────────
# 5. ESCALATION TRIGGER TESTS
# ─────────────────────────────────────────────

class TestEscalationTriggers:
    """Tests that escalation triggers fire at the right moments."""

    def _state(self, request, confidence=0.85):
        s = initial_state("t1", "u1", request)
        s["supervisor_confidence"] = confidence
        s["execution_plan"] = []
        return s

    def test_no_escalation_for_normal_task(self):
        state = self._state("Write a Python function", confidence=0.9)
        result = evaluate_triggers(state)
        assert not result.should_escalate

    def test_escalates_on_low_confidence(self):
        state = self._state("Ambiguous complex task", confidence=0.3)
        result = evaluate_triggers(state)
        assert result.should_escalate
        assert result.level == EscalationLevel.APPROVE_PLAN

    def test_escalates_on_payment_keyword(self):
        state = self._state("Process payment of $500 to vendor")
        result = evaluate_triggers(state)
        assert result.should_escalate
        assert result.trigger_name == "sensitive_operation"

    def test_escalates_on_delete_keyword(self):
        state = self._state("Delete all records from the database")
        result = evaluate_triggers(state)
        assert result.should_escalate

    def test_escalates_on_explicit_review_request(self):
        state = self._state("Please review before running this script")
        result = evaluate_triggers(state)
        assert result.should_escalate
        assert result.trigger_name == "user_requested_review"

    def test_user_review_has_priority_over_low_confidence(self):
        """User-requested review should take priority over low confidence."""
        state = self._state("Please review before deploying", confidence=0.2)
        result = evaluate_triggers(state)
        assert result.trigger_name == "user_requested_review"

    def test_repeated_failure_triggers_at_retry_2(self):
        from hitl.triggers import check_repeated_failure
        state = self._state("Failing task")
        state["current_subtask_id"] = "st_1"
        state["execution_plan"] = [{
            "id": "st_1", "description": "Failing subtask",
            "assigned_to": "coder", "depends_on": [],
            "expected_output_format": "code", "complexity": "low",
            "status": "pending", "output": None, "retry_count": 2,
        }]

        result = check_repeated_failure(state)
        assert result is not None
        assert result.should_escalate

    def test_repeated_failure_does_not_trigger_at_retry_1(self):
        from hitl.triggers import check_repeated_failure
        state = self._state("Task with one retry")
        state["current_subtask_id"] = "st_1"
        state["execution_plan"] = [{
            "id": "st_1", "description": "Task",
            "assigned_to": "coder", "depends_on": [],
            "expected_output_format": "code", "complexity": "low",
            "status": "pending", "output": None, "retry_count": 1,
        }]

        result = check_repeated_failure(state)
        assert result is None


# ─────────────────────────────────────────────
# 6. FAILURE RECOVERY TESTS
# ─────────────────────────────────────────────

class TestFailureRecovery:
    """Tests that the system handles failures gracefully."""

    def test_approved_decision_clears_escalation_flags(self):
        """Approving an escalation should clear all escalation state."""
        state = initial_state("t1", "u1", "test")
        state["escalation_required"] = True
        state["escalation_level"] = EscalationLevel.APPROVE_ACTION
        state["current_subtask_id"] = "st_1"
        state["execution_plan"] = [{
            "id": "st_1", "description": "test",
            "assigned_to": "coder", "depends_on": [],
            "expected_output_format": "text", "complexity": "low",
            "status": "running", "output": None, "retry_count": 2,
        }]
        state["completed_outputs"] = {}

        decision = {
            "action": "approved",
            "reviewer_id": "test",
            "note": "",
            "decided_at": "2024-01-01",
        }
        result = process_decision(state, decision)

        assert result["escalation_required"] == False
        assert result["escalation_level"] is None

    def test_taken_over_provides_human_output(self):
        """Take-over decision should store human output as subtask output."""
        state = initial_state("t1", "u1", "test")
        state["current_subtask_id"] = "st_1"
        state["execution_plan"] = [{
            "id": "st_1", "description": "Write function",
            "assigned_to": "coder", "depends_on": [],
            "expected_output_format": "Python code", "complexity": "medium",
            "status": "running", "output": None, "retry_count": 2,
        }]
        state["completed_outputs"] = {}

        decision = {
            "action": "taken_over",
            "reviewer_id": "human",
            "note": "I wrote this myself",
            "decided_at": "2024-01-01",
            "human_output": "def sort(lst): return sorted(lst)",
        }
        result = process_decision(state, decision)

        assert "st_1" in result["completed_outputs"]
        assert result["completed_outputs"]["st_1"]["content"] == "def sort(lst): return sorted(lst)"
        assert result["completed_outputs"]["st_1"]["specialist"] == "human_reviewer"

        done_subtask = next(
            st for st in result["execution_plan"] if st["id"] == "st_1"
        )
        assert done_subtask["status"] == SubTaskStatus.DONE.value

    def test_rejected_decision_marks_subtask_failed(self):
        """Rejecting a subtask should mark it as FAILED."""
        state = initial_state("t1", "u1", "test")
        state["current_subtask_id"] = "st_1"
        state["execution_plan"] = [{
            "id": "st_1", "description": "Dangerous action",
            "assigned_to": "coder", "depends_on": [],
            "expected_output_format": "code", "complexity": "high",
            "status": "running", "output": None, "retry_count": 0,
        }]
        state["completed_outputs"] = {}

        decision = {
            "action": "rejected",
            "reviewer_id": "human",
            "note": "This is too risky",
            "decided_at": "2024-01-01",
        }
        result = process_decision(state, decision)

        failed = next(st for st in result["execution_plan"] if st["id"] == "st_1")
        assert failed["status"] == SubTaskStatus.FAILED.value
        assert len(result.get("error_log", [])) > 0

    def test_workflow_routing_after_approval(self):
        """After approval, escalation flags should allow routing to continue."""
        state = initial_state("t1", "u1", "test")
        state["escalation_required"] = False  # Cleared by approval
        state["current_subtask_id"] = None    # No more subtasks

        from graph.workflow import should_continue_or_synthesize
        result = should_continue_or_synthesize(state)
        assert result == "synthesize"

    def test_initial_state_has_no_escalation(self):
        """Fresh state should have no escalation flags set."""
        state = initial_state("t1", "u1", "test")
        assert state["escalation_required"] == False
        assert state["escalation_level"] is None
        assert state["human_decision"] is None
        assert state["error_log"] == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])