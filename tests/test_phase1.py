"""
tests/test_phase1.py — Phase 1 Tests

Testing strategy for a multi-agent system:
  - Unit test each layer in isolation (state, tools, agents)
  - Integration test the full workflow end-to-end

We test WITHOUT making real API calls (too slow and expensive for a test suite)
by mocking the Anthropic client. This is standard practice — you test your
orchestration logic, not that Anthropic's API works (that's their job to test).
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph.state import (
    AgentState, SubTask, SubTaskStatus, EscalationLevel,
    SpecialistType, initial_state
)
from agents.supervisor_phase2 import validate_plan_dependencies, SubTaskPlan, ExecutionPlan
from tools.registry import ToolRegistry, ToolDefinition
from tools.implementations import execute_code, web_search


# ─────────────────────────────────────────────
# STATE TESTS
# ─────────────────────────────────────────────

class TestAgentState:
    def test_initial_state_has_all_required_fields(self):
        state = initial_state("task_1", "user_1", "Do some research")
        assert state["task_id"] == "task_1"
        assert state["user_id"] == "user_1"
        assert state["original_request"] == "Do some research"
        assert state["execution_plan"] == []
        assert state["completed_outputs"] == {}
        assert state["escalation_required"] == False
        assert state["trace_events"] == []
        assert state["total_cost_usd"] == 0.0

    def test_subtask_has_correct_defaults(self):
        subtask = SubTask(
            id="st_1",
            description="Search for competitors",
            assigned_to="researcher",
            depends_on=[],
            expected_output_format="JSON list of company names",
            complexity="low",
            status=SubTaskStatus.PENDING,
            output=None,
            retry_count=0,
        )
        assert subtask["retry_count"] == 0
        assert subtask["status"] == SubTaskStatus.PENDING
        assert subtask["output"] is None


# ─────────────────────────────────────────────
# DEPENDENCY VALIDATION TESTS
# ─────────────────────────────────────────────

class TestDependencyValidation:
    def _make_subtask(self, id, depends_on):
        return SubTaskPlan(
            id=id,
            description=f"Task {id}",
            assigned_to=SpecialistType.RESEARCHER,
            depends_on=depends_on,
            expected_output_format="text",
            complexity="low",
        )

    def test_valid_linear_plan(self):
        """A → B → C is valid"""
        subtasks = [
            self._make_subtask("A", []),
            self._make_subtask("B", ["A"]),
            self._make_subtask("C", ["B"]),
        ]
        valid, msg = validate_plan_dependencies(subtasks)
        assert valid, msg

    def test_valid_parallel_plan(self):
        """A and B run in parallel, C depends on both"""
        subtasks = [
            self._make_subtask("A", []),
            self._make_subtask("B", []),
            self._make_subtask("C", ["A", "B"]),
        ]
        valid, msg = validate_plan_dependencies(subtasks)
        assert valid, msg

    def test_circular_dependency_detected(self):
        """A depends on B, B depends on A — should fail"""
        subtasks = [
            self._make_subtask("A", ["B"]),
            self._make_subtask("B", ["A"]),
        ]
        valid, msg = validate_plan_dependencies(subtasks)
        assert not valid
        assert "Circular dependency" in msg

    def test_missing_dependency_reference(self):
        """A depends on 'nonexistent' — should fail"""
        subtasks = [
            self._make_subtask("A", ["nonexistent"]),
        ]
        valid, msg = validate_plan_dependencies(subtasks)
        assert not valid
        assert "nonexistent" in msg

    def test_empty_plan_is_valid(self):
        """Edge case: empty plan"""
        valid, msg = validate_plan_dependencies([])
        assert valid


# ─────────────────────────────────────────────
# TOOL REGISTRY TESTS
# ─────────────────────────────────────────────

class TestToolRegistry:
    def setup_method(self):
        """Fresh registry for each test"""
        self.registry = ToolRegistry()
        self.registry.register(ToolDefinition(
            name="test_tool",
            description="A test tool",
            input_schema={"type": "object", "properties": {"msg": {"type": "string"}}},
            output_schema={"type": "object"},
            allowed_agents=["researcher"],
            rate_limit_per_minute=10,
            executor=lambda msg="hello": {"result": msg.upper()},
        ))

    def test_registered_tool_can_be_invoked(self):
        result = self.registry.invoke("test_tool", "researcher", {"msg": "hello"})
        assert result == {"result": "HELLO"}

    def test_unregistered_tool_raises(self):
        with pytest.raises(ValueError, match="not found in registry"):
            self.registry.invoke("nonexistent_tool", "researcher", {})

    def test_unauthorized_agent_raises(self):
        with pytest.raises(PermissionError, match="not authorized"):
            self.registry.invoke("test_tool", "writer", {})  # writer not allowed

    def test_duplicate_registration_raises(self):
        with pytest.raises(ValueError, match="already registered"):
            self.registry.register(ToolDefinition(
                name="test_tool",  # same name
                description="Another tool",
                input_schema={},
                output_schema={},
                allowed_agents=["researcher"],
                rate_limit_per_minute=5,
                executor=lambda: {},
            ))

    def test_call_is_logged(self):
        self.registry.invoke("test_tool", "researcher", {"msg": "logged"})
        logs = self.registry.get_call_logs("test_tool")
        assert len(logs) == 1
        assert logs[0].success == True
        assert logs[0].agent_name == "researcher"

    def test_failed_call_is_also_logged(self):
        def failing_tool(**kwargs):
            raise ValueError("Intentional failure")

        self.registry.register(ToolDefinition(
            name="failing_tool",
            description="Always fails",
            input_schema={},
            output_schema={},
            allowed_agents=["researcher"],
            rate_limit_per_minute=10,
            executor=failing_tool,
        ))

        with pytest.raises(ValueError):
            self.registry.invoke("failing_tool", "researcher", {})

        logs = self.registry.get_call_logs("failing_tool")
        assert len(logs) == 1
        assert logs[0].success == False
        assert "Intentional failure" in logs[0].error

    def test_get_tools_for_agent(self):
        tools = self.registry.get_tools_for_agent("researcher")
        assert any(t.name == "test_tool" for t in tools)

        tools_for_writer = self.registry.get_tools_for_agent("writer")
        assert not any(t.name == "test_tool" for t in tools_for_writer)


# ─────────────────────────────────────────────
# TOOL IMPLEMENTATION TESTS
# ─────────────────────────────────────────────

class TestToolImplementations:
    def test_code_execution_success(self):
        result = execute_code("print('hello world')")
        assert result["success"] == True
        assert "hello world" in result["stdout"]

    def test_code_execution_captures_error(self):
        result = execute_code("raise ValueError('test error')")
        assert result["success"] == False
        assert "ValueError" in result["stderr"]

    def test_code_execution_timeout(self):
        result = execute_code("import time; time.sleep(100)", timeout_seconds=1)
        assert result["success"] == False
        assert "timed out" in result["stderr"].lower() or result["return_code"] == -1

    def test_web_search_returns_results(self):
        result = web_search("artificial intelligence trends")
        assert "results" in result
        assert len(result["results"]) > 0
        assert "query" in result

    def test_code_execution_math(self):
        result = execute_code("print(sum(range(1, 101)))")
        assert result["success"] == True
        assert "5050" in result["stdout"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])