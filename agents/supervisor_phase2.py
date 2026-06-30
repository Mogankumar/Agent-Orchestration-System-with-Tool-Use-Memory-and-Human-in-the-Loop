"""
agents/supervisor.py — The Supervisor Agent (Phase 2: Memory-Enabled)

CHANGES FROM PHASE 1:
  1. plan() now queries long-term memory BEFORE planning
     Retrieved memories are injected into the planning prompt
  2. synthesize() now triggers memory storage AFTER completion
     The MemoryManager extracts and persists learnings to ChromaDB

Everything else (structured output, dependency validation, Ollama/Anthropic
toggle) is identical to Phase 1.
"""

import json
import os
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, field_validator

from graph.state import AgentState, SubTask, SubTaskStatus, SpecialistType, TraceEvent

USE_OLLAMA = os.getenv("USE_OLLAMA", "false").lower() == "true"


# ─────────────────────────────────────────────
# PYDANTIC MODELS
# ─────────────────────────────────────────────

class SubTaskPlan(BaseModel):
    id: str
    description: str
    assigned_to: SpecialistType
    depends_on: list[str]
    expected_output_format: str
    complexity: str

    @field_validator("complexity")
    @classmethod
    def validate_complexity(cls, v: str) -> str:
        if v not in ("low", "medium", "high"):
            raise ValueError(f"complexity must be 'low', 'medium', or 'high', got '{v}'")
        return v


class ExecutionPlan(BaseModel):
    subtasks: list[SubTaskPlan]
    supervisor_confidence: float
    reasoning: str


# ─────────────────────────────────────────────
# DEPENDENCY VALIDATION
# ─────────────────────────────────────────────

def validate_plan_dependencies(subtasks: list[SubTaskPlan]) -> tuple[bool, str]:
    subtask_ids = {st.id for st in subtasks}

    for st in subtasks:
        for dep_id in st.depends_on:
            if dep_id not in subtask_ids:
                return False, (
                    f"Subtask '{st.id}' depends on '{dep_id}', "
                    f"which doesn't exist in the plan."
                )

    in_degree = {st.id: len(st.depends_on) for st in subtasks}
    queue = [st.id for st in subtasks if in_degree[st.id] == 0]
    processed = 0

    successors: dict[str, list[str]] = {st.id: [] for st in subtasks}
    for st in subtasks:
        for dep_id in st.depends_on:
            successors[dep_id].append(st.id)

    while queue:
        current = queue.pop(0)
        processed += 1
        for successor in successors[current]:
            in_degree[successor] -= 1
            if in_degree[successor] == 0:
                queue.append(successor)

    if processed != len(subtasks):
        stuck = [st.id for st in subtasks if in_degree[st.id] > 0]
        return False, f"Circular dependency detected among subtasks: {stuck}"

    return True, "Plan is valid"


# ─────────────────────────────────────────────
# SUPERVISOR AGENT
# ─────────────────────────────────────────────

class SupervisorAgent:

    def __init__(self):
        if USE_OLLAMA:
            from openai import OpenAI
            self.client = OpenAI(
                base_url="http://localhost:11434/v1",
                api_key="ollama",
            )
            self.model = "llama3.1"
            self.use_ollama = True
        else:
            import anthropic
            self.client = anthropic.Anthropic()
            self.model = "claude-sonnet-4-6"
            self.use_ollama = False

        self._plan_tool_schema = self._build_plan_tool_schema()

    def plan(self, state: AgentState) -> dict:
        """
        PHASE 2 CHANGE: Query long-term memory BEFORE building the prompt.
        Retrieved memories are injected so the supervisor learns from past tasks.
        """
        print(f"\n[Supervisor] Planning task: {state['task_id']}")
        print(f"[Supervisor] Request: {state['original_request'][:100]}...")

        # ── PHASE 2: Retrieve relevant memories ───────────────────────────────
        from memory.manager import memory_manager
        memories = memory_manager.retrieve_relevant_memories(
            query=state["original_request"],
            user_id=state["user_id"],
        )
        memory_context_str = memory_manager.format_memories_for_prompt(memories)

        if memories:
            print(f"[Supervisor] Injecting {len(memories)} relevant memories into plan")
        else:
            print(f"[Supervisor] No relevant memories found — planning from scratch")
        # ──────────────────────────────────────────────────────────────────────

        prompt = self._build_planning_prompt(state["original_request"], memory_context_str)

        max_retries = 2
        plan = None
        last_error = None

        for attempt in range(max_retries + 1):
            try:
                plan = self._call_llm_for_plan(prompt)
                break
            except Exception as e:
                last_error = str(e)
                print(f"[Supervisor] Plan attempt {attempt + 1} failed: {e}")
                if attempt < max_retries:
                    prompt += f"\n\nYour previous attempt failed with: {e}. Please try again."

        if plan is None:
            return {
                "error_log": [{"error": last_error, "agent": "supervisor"}],
                "trace_events": [TraceEvent(
                    event_type="plan_failed",
                    agent="supervisor",
                    timestamp=datetime.utcnow().isoformat(),
                    data={"error": last_error},
                    cost_usd=0.0,
                )],
                "escalation_required": True,
            }

        is_valid, validation_msg = validate_plan_dependencies(plan.subtasks)
        if not is_valid:
            return {
                "error_log": [{"error": validation_msg}],
                "trace_events": [TraceEvent(
                    event_type="plan_invalid",
                    agent="supervisor",
                    timestamp=datetime.utcnow().isoformat(),
                    data={"error": validation_msg},
                    cost_usd=0.0,
                )],
                "escalation_required": True,
            }

        subtasks: list[SubTask] = [
            SubTask(
                id=st.id,
                description=st.description,
                assigned_to=st.assigned_to.value,
                depends_on=st.depends_on,
                expected_output_format=st.expected_output_format,
                complexity=st.complexity,
                status=SubTaskStatus.PENDING,
                output=None,
                retry_count=0,
            )
            for st in plan.subtasks
        ]

        plan_event = TraceEvent(
            event_type="plan_created",
            agent="supervisor",
            timestamp=datetime.utcnow().isoformat(),
            data={
                "subtask_count": len(subtasks),
                "confidence": plan.supervisor_confidence,
                "reasoning": plan.reasoning,
                "memories_used": len(memories),
                "subtask_ids": [st["id"] for st in subtasks],
            },
            cost_usd=0.0,
        )

        print(f"[Supervisor] Plan created: {len(subtasks)} subtasks, "
              f"confidence={plan.supervisor_confidence:.2f}")

        return {
            "execution_plan": subtasks,
            "supervisor_confidence": plan.supervisor_confidence,
            "memory_context": memories,
            "trace_events": [plan_event],
        }

    def synthesize(self, state: AgentState) -> dict:
        """
        PHASE 2 CHANGE: After synthesizing, trigger memory storage.
        The MemoryManager extracts learnings and stores them in ChromaDB.
        """
        print(f"\n[Supervisor] Synthesizing final output for task: {state['task_id']}")

        completed = state.get("completed_outputs", {})
        if not completed:
            return {
                "error_log": [{"error": "No completed outputs to synthesize"}],
                "trace_events": [TraceEvent(
                    event_type="synthesis_failed",
                    agent="supervisor",
                    timestamp=datetime.utcnow().isoformat(),
                    data={"reason": "no completed outputs"},
                    cost_usd=0.0,
                )]
            }

        outputs_summary = "\n\n".join([
            f"=== Output from subtask '{sid}' ===\n{json.dumps(out, indent=2)}"
            for sid, out in completed.items()
        ])

        synthesis_prompt = f"""You are synthesizing the final deliverable for this task:

ORIGINAL REQUEST:
{state['original_request']}

SPECIALIST OUTPUTS:
{outputs_summary}

Combine these into a single, coherent, well-structured final response."""

        final_output = self._call_llm_text(synthesis_prompt)

        synthesis_event = TraceEvent(
            event_type="synthesis_complete",
            agent="supervisor",
            timestamp=datetime.utcnow().isoformat(),
            data={
                "output_length": len(final_output),
                "inputs_synthesized": list(completed.keys()),
            },
            cost_usd=0.0,
        )

        # ── PHASE 2: Store memory after task completes ─────────────────────
        try:
            from memory.manager import memory_manager
            # Add final output to state for memory extraction
            final_state = {
                **state,
                "completed_outputs": {
                    **completed,
                    "final_output": {"content": final_output}
                }
            }
            memory_manager.on_task_complete(state["task_id"], final_state)
        except Exception as e:
            print(f"[Supervisor] Memory storage failed (non-critical): {e}")
        # ──────────────────────────────────────────────────────────────────

        print(f"[Supervisor] Synthesis complete: {len(final_output)} chars")

        return {
            "completed_outputs": {"final_output": {"content": final_output}},
            "trace_events": [synthesis_event],
        }

    # ─────────────────────────────────────────────
    # LLM CALLS (unchanged from Phase 1)
    # ─────────────────────────────────────────────

    def _call_llm_for_plan(self, prompt: str) -> ExecutionPlan:
        if self.use_ollama:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content
            data = json.loads(raw)
            return ExecutionPlan(**data)
        else:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                tools=[self._plan_tool_schema],
                tool_choice={"type": "any"},
                messages=[{"role": "user", "content": prompt}],
            )
            tool_use_block = next(
                (block for block in response.content if block.type == "tool_use"),
                None
            )
            if tool_use_block is None:
                raise ValueError("Claude did not call the create_execution_plan tool.")
            return ExecutionPlan(**tool_use_block.input)

    def _call_llm_text(self, prompt: str) -> str:
        if self.use_ollama:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.choices[0].message.content
        else:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text

    def _build_planning_prompt(self, request: str, memory_context: str) -> str:
        base = f"""You are a Supervisor Agent responsible for decomposing complex tasks
into structured execution plans for a team of specialist AI agents.

YOUR TEAM:
- researcher: Web search, information gathering, fact-finding
- analyst:    Data analysis, code execution, database queries
- writer:     Writing, summarizing, formatting documents
- coder:      Writing code, debugging, technical implementation

TASK TO DECOMPOSE:
{request}

{memory_context}"""

        if self.use_ollama:
            base += """

Respond with ONLY valid JSON in this exact format, nothing else:
{
  "subtasks": [
    {
      "id": "subtask_1",
      "description": "What this subtask does",
      "assigned_to": "researcher",
      "depends_on": [],
      "expected_output_format": "JSON with keys: ...",
      "complexity": "low"
    }
  ],
  "supervisor_confidence": 0.85,
  "reasoning": "Why you structured it this way"
}

Only use these assigned_to values: researcher, analyst, writer, coder"""
        else:
            base += "\n\nCall the create_execution_plan tool to submit your plan."

        return base

    def _build_plan_tool_schema(self) -> dict:
        return {
            "name": "create_execution_plan",
            "description": "Create a structured execution plan. You MUST call this tool.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "subtasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id":                     {"type": "string"},
                                "description":            {"type": "string"},
                                "assigned_to":            {"type": "string", "enum": ["researcher", "analyst", "writer", "coder"]},
                                "depends_on":             {"type": "array", "items": {"type": "string"}},
                                "expected_output_format": {"type": "string"},
                                "complexity":             {"type": "string", "enum": ["low", "medium", "high"]},
                            },
                            "required": ["id", "description", "assigned_to", "depends_on",
                                         "expected_output_format", "complexity"]
                        }
                    },
                    "supervisor_confidence": {"type": "number"},
                    "reasoning":             {"type": "string"},
                },
                "required": ["subtasks", "supervisor_confidence", "reasoning"]
            }
        }

    def _format_memories(self, memories: list[dict]) -> str:
        if not memories:
            return ""
        memory_strs = [
            f"- Past task: {m.get('task_summary', 'N/A')} | Approach: {m.get('approach_used', 'N/A')}"
            for m in memories[:3]
        ]
        return "\nRELEVANT PAST EXPERIENCE:\n" + "\n".join(memory_strs) + "\n"