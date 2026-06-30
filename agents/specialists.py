"""
agents/specialists.py — The Specialist Agents

OLLAMA / ANTHROPIC TOGGLE:
Controlled by the USE_OLLAMA environment variable (set in .env).
  USE_OLLAMA=true  → uses Ollama locally, free, weaker models
  USE_OLLAMA=false → uses Anthropic API, costs money, stronger models

The ReAct loop logic is identical for both. The only differences are:
  1. Which client is instantiated
  2. How the response is parsed (Anthropic vs OpenAI format)
  3. How tool calls are structured in the conversation history
"""

import json
import os
from datetime import datetime
from typing import Optional

from graph.state import AgentState, SubTask, SubTaskStatus, TraceEvent
from tools.registry import registry

USE_OLLAMA = os.getenv("USE_OLLAMA", "false").lower() == "true"


class BaseSpecialist:
    """
    Base class implementing the ReAct tool-use loop.

    CLIENT SETUP:
    Each specialist instantiates ONE client in __init__ based on USE_OLLAMA.
    It never switches mid-execution.

    RESPONSE FORMAT DIFFERENCES:
    Anthropic:
      response.content → list of blocks (TextBlock, ToolUseBlock)
      response.stop_reason → "end_turn" | "tool_use"
      tool block: block.type == "tool_use", block.name, block.id, block.input (dict)

    OpenAI / Ollama:
      response.choices[0].message.content → string
      response.choices[0].message.tool_calls → list of tool call objects
      tool call: tc.function.name, tc.id, tc.function.arguments (JSON STRING — must parse)
    """

    name: str = "base"
    system_prompt: str = ""
    max_iterations: int = 5

    def __init__(self):
        if USE_OLLAMA:
            from openai import OpenAI
            self.client = OpenAI(
                base_url="http://localhost:11434/v1",
                api_key="ollama",
            )
            self.model = "mistral"
            self.use_ollama = True
        else:
            import anthropic
            self.client = anthropic.Anthropic()
            self.model = "claude-haiku-4-5-20251001"
            self.use_ollama = False

    def execute_subtask(self, state: AgentState) -> dict:
        subtask = self._get_current_subtask(state)
        if subtask is None:
            return {"error_log": [{"error": f"No current subtask found for {self.name}"}]}

        print(f"\n[{self.name.capitalize()}] Starting subtask: {subtask['id']}")
        print(f"[{self.name.capitalize()}] Description: {subtask['description']}")

        dependency_context = self._gather_dependency_outputs(subtask, state)

        try:
            output = self._react_loop(subtask, dependency_context)
            status = SubTaskStatus.DONE
            error = None
        except Exception as e:
            output = None
            status = SubTaskStatus.FAILED
            error = str(e)
            print(f"[{self.name.capitalize()}] ✗ Subtask failed: {e}")

        updated_plan = [
            {**st, "status": status.value, "output": output}
            if st["id"] == subtask["id"] else st
            for st in state["execution_plan"]
        ]

        trace_event = TraceEvent(
            event_type="subtask_completed" if status == SubTaskStatus.DONE else "subtask_failed",
            agent=self.name,
            timestamp=datetime.utcnow().isoformat(),
            data={
                "subtask_id": subtask["id"],
                "status": status.value,
                "output_keys": list(output.keys()) if output else [],
                "error": error,
            },
            cost_usd=0.0,
        )

        result = {
            "execution_plan": updated_plan,
            "trace_events": [trace_event],
        }

        if output:
            result["completed_outputs"] = {subtask["id"]: output}

        if error:
            result["error_log"] = [{"subtask_id": subtask["id"], "error": error, "agent": self.name}]

        return result

    def _react_loop(self, subtask: SubTask, dependency_context: str) -> dict:
        if self.use_ollama:
            return self._react_loop_ollama(subtask, dependency_context)
        else:
            return self._react_loop_anthropic(subtask, dependency_context)

    # ─────────────────────────────────────────────
    # ANTHROPIC REACT LOOP
    # ─────────────────────────────────────────────

    def _react_loop_anthropic(self, subtask: SubTask, dependency_context: str) -> dict:
        """
        CONVERSATION HISTORY FORMAT (Anthropic):
        User message:    {"role": "user", "content": "..."}
        Assistant:       {"role": "assistant", "content": [TextBlock, ToolUseBlock, ...]}
        Tool result:     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": ..., "content": ...}]}
        """
        tools = registry.get_tool_schemas_for_agent(self.name)
        messages = [
            {"role": "user", "content": self._build_task_prompt(subtask, dependency_context)}
        ]

        for iteration in range(self.max_iterations):
            print(f"[{self.name.capitalize()}] Iteration {iteration + 1}/{self.max_iterations}")

            response = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                system=self.system_prompt,
                tools=tools,
                messages=messages,
            )

            if response.stop_reason == "end_turn":
                text_blocks = [b for b in response.content if b.type == "text"]
                if text_blocks:
                    print(f"[{self.name.capitalize()}] ✓ Subtask complete")
                    return {
                        "content": text_blocks[0].text,
                        "iterations_used": iteration + 1,
                        "specialist": self.name,
                    }

            tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
            if not tool_use_blocks:
                break

            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for tool_use in tool_use_blocks:
                print(f"[{self.name.capitalize()}] Calling tool: {tool_use.name}")
                try:
                    tool_output = registry.invoke(
                        tool_name=tool_use.name,
                        agent_name=self.name,
                        inputs=tool_use.input,   # already a dict in Anthropic format
                    )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use.id,
                        "content": json.dumps(tool_output),
                    })
                except Exception as e:
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use.id,
                        "content": f"ERROR: {str(e)}",
                        "is_error": True,
                    })

            messages.append({"role": "user", "content": tool_results})

        raise RuntimeError(
            f"Specialist '{self.name}' exceeded max iterations ({self.max_iterations}) "
            f"for subtask '{subtask['id']}'."
        )

    # ─────────────────────────────────────────────
    # OLLAMA REACT LOOP
    # ─────────────────────────────────────────────

    def _react_loop_ollama(self, subtask: SubTask, dependency_context: str) -> dict:
        """
        CONVERSATION HISTORY FORMAT (OpenAI / Ollama):
        User message:    {"role": "user", "content": "..."}
        Assistant:       {"role": "assistant", "content": "...", "tool_calls": [...]}
        Tool result:     {"role": "tool", "tool_call_id": ..., "content": "..."}

        CRITICAL DIFFERENCE:
        tc.function.arguments is a JSON STRING, not a dict.
        You must json.loads() it before passing to registry.invoke().
        Forgetting this causes a TypeError that's hard to debug.
        """
        tools = self._get_ollama_tool_schemas()
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self._build_task_prompt(subtask, dependency_context)}
        ]

        for iteration in range(self.max_iterations):
            print(f"[{self.name.capitalize()}] Iteration {iteration + 1}/{self.max_iterations}")

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
            )

            message = response.choices[0].message
            tool_calls = message.tool_calls or []

            # No tool calls — agent is done
            if not tool_calls:
                if message.content:
                    print(f"[{self.name.capitalize()}] ✓ Subtask complete")
                    return {
                        "content": message.content,
                        "iterations_used": iteration + 1,
                        "specialist": self.name,
                    }
                break

            # Add assistant message with tool_calls to history
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                    }
                    for tc in tool_calls
                ]
            })

            # Execute each tool call and add results
            for tc in tool_calls:
                print(f"[{self.name.capitalize()}] Calling tool: {tc.function.name}")
                try:
                    inputs = json.loads(tc.function.arguments)  # must parse from string
                    tool_output = registry.invoke(
                        tool_name=tc.function.name,
                        agent_name=self.name,
                        inputs=inputs,
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(tool_output),
                    })
                except Exception as e:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": f"ERROR: {str(e)}",
                    })

        raise RuntimeError(
            f"Specialist '{self.name}' exceeded max iterations ({self.max_iterations}) "
            f"for subtask '{subtask['id']}'."
        )

    # ─────────────────────────────────────────────
    # SHARED HELPERS
    # ─────────────────────────────────────────────

    def _get_ollama_tool_schemas(self) -> list[dict]:
        """
        Converts registry schemas to OpenAI function-calling format.

        ANTHROPIC FORMAT:           OPENAI / OLLAMA FORMAT:
        {                           {
          "name": "...",              "type": "function",
          "description": "...",       "function": {
          "input_schema": {...}         "name": "...",
        }                               "description": "...",
                                        "parameters": {...}
                                      }
                                    }
        """
        schemas = registry.get_tool_schemas_for_agent(self.name)
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                }
            }
            for t in schemas
        ]

    def _get_current_subtask(self, state: AgentState) -> Optional[SubTask]:
        current_id = state.get("current_subtask_id")
        if not current_id:
            return None
        return next(
            (st for st in state["execution_plan"] if st["id"] == current_id),
            None
        )

    def _gather_dependency_outputs(self, subtask: SubTask, state: AgentState) -> str:
        if not subtask["depends_on"]:
            return ""

        parts = []
        completed = state.get("completed_outputs", {})
        for dep_id in subtask["depends_on"]:
            if dep_id in completed:
                parts.append(
                    f"Output from dependency '{dep_id}':\n"
                    f"{json.dumps(completed[dep_id], indent=2)}"
                )

        if not parts:
            return ""

        return "\n\nOUTPUTS FROM PREREQUISITE SUBTASKS:\n" + "\n\n".join(parts)

    def _build_task_prompt(self, subtask: SubTask, dependency_context: str) -> str:
        return f"""Complete this subtask:

DESCRIPTION: {subtask['description']}
EXPECTED OUTPUT FORMAT: {subtask['expected_output_format']}
COMPLEXITY: {subtask['complexity']}
{dependency_context}

Use your available tools as needed. When you have completed the task,
respond with your final output in the expected format.
Do NOT call any more tools after you have your final answer — just write it out."""


# ─────────────────────────────────────────────
# FOUR CONCRETE SPECIALISTS
# ─────────────────────────────────────────────

class ResearcherAgent(BaseSpecialist):
    name = "researcher"
    system_prompt = """You are a Research Specialist. Your job is to find accurate,
relevant information by searching the web and reading reference documents.

Guidelines:
- Always search for specific, targeted information rather than broad queries
- Verify important facts with multiple searches when possible
- Synthesize information from multiple sources into clear, structured findings
- Cite sources for all claims
- Be concise but complete — include all relevant findings
- If search results are poor quality, try different search terms"""


class AnalystAgent(BaseSpecialist):
    name = "analyst"
    system_prompt = """You are a Data Analyst Specialist. Your job is to analyze data,
run calculations, and extract meaningful insights using code and database queries.

Guidelines:
- Write clean, well-commented Python code
- Always print results to stdout so they're captured
- Handle errors gracefully — if code fails, read the error and fix it
- Present findings with clear labels and units
- For comparisons, use structured formats (tables, dicts) rather than prose
- Verify your calculations with sanity checks"""


class WriterAgent(BaseSpecialist):
    name = "writer"
    system_prompt = """You are a Writing Specialist. Your job is to create clear,
well-structured written content based on research and analysis provided to you.

Guidelines:
- Write for the audience specified in the task (executive, technical, general)
- Structure content logically with clear sections
- Be specific — reference actual findings, not vague generalities
- Maintain consistent tone throughout
- Use active voice and concrete language
- Proofread your output before submitting"""


class CoderAgent(BaseSpecialist):
    name = "coder"
    system_prompt = """You are a Software Engineering Specialist. Your job is to write,
debug, and explain code to accomplish technical tasks.

Guidelines:
- Write production-quality code with error handling
- Always test your code by executing it before submitting
- Add comments explaining non-obvious logic
- If code fails, read the error carefully and fix it systematically
- Follow Python best practices (PEP 8, type hints where appropriate)
- Return working, tested code — not pseudocode or untested snippets"""


# ─────────────────────────────────────────────
# SPECIALIST REGISTRY
# ─────────────────────────────────────────────

SPECIALIST_MAP = {
    "researcher": ResearcherAgent(),
    "analyst":    AnalystAgent(),
    "writer":     WriterAgent(),
    "coder":      CoderAgent(),
}


def get_specialist(name: str) -> BaseSpecialist:
    specialist = SPECIALIST_MAP.get(name)
    if specialist is None:
        raise ValueError(
            f"Unknown specialist: '{name}'. "
            f"Available specialists: {list(SPECIALIST_MAP.keys())}"
        )
    return specialist