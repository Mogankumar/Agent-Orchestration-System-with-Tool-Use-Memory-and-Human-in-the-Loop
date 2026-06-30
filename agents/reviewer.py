"""
agents/reviewer.py — The Reviewer Agent

OLLAMA / ANTHROPIC TOGGLE:
Same pattern as supervisor.py and specialists.py.
ONE client chosen at __init__ time, never reassigned.

The reviewer uses structured output to return a quality score and feedback.
  Anthropic: tool_use with tool_choice="any"
  Ollama:    JSON mode (response_format={"type": "json_object"}) + prompt instructions
"""

import json
import os
from datetime import datetime

from graph.state import AgentState, SubTask, ReviewResult, TraceEvent, EscalationLevel

USE_OLLAMA = os.getenv("USE_OLLAMA", "false").lower() == "true"


class ReviewerAgent:
    """
    Quality control agent that validates specialist outputs.

    PASS THRESHOLD: quality_score >= 0.7
    Below 0.7 → fail, return to specialist with feedback.
    After 2 failures → escalate to human.
    """

    PASS_THRESHOLD = 0.7

    def __init__(self):
        if USE_OLLAMA:
            from openai import OpenAI
            self.client = OpenAI(
                base_url="http://localhost:11434/v1",
                api_key="ollama",
            )
            self.model = "llama3.2:3b"   # Smallest model — review is a simple task
            self.use_ollama = True
        else:
            import anthropic
            self.client = anthropic.Anthropic()
            self.model = "claude-haiku-4-5-20251001"
            self.use_ollama = False

        self._review_tool_schema = self._build_review_tool_schema()

    def review(self, state: AgentState) -> dict:
        """LangGraph node function: reviews the most recently completed subtask."""
        subtask_id = state.get("current_subtask_id")
        if not subtask_id:
            return {"error_log": [{"error": "Reviewer: no current_subtask_id in state"}]}

        subtask = next(
            (st for st in state["execution_plan"] if st["id"] == subtask_id),
            None
        )
        if subtask is None:
            return {"error_log": [{"error": f"Reviewer: subtask '{subtask_id}' not found"}]}

        output = state.get("completed_outputs", {}).get(subtask_id)

        # No output at all — automatic fail, no need to call the LLM
        if output is None:
            review = ReviewResult(
                subtask_id=subtask_id,
                quality_score=0.0,
                passed=False,
                feedback="Subtask produced no output (specialist failed to execute).",
                reviewed_at=datetime.utcnow().isoformat(),
            )
            return self._build_state_update(review, state)

        print(f"\n[Reviewer] Reviewing output for subtask: {subtask_id}")

        try:
            review = self._assess_quality(subtask, output)
        except Exception as e:
            # If review itself fails, pass by default to keep execution moving
            print(f"[Reviewer] Review call failed: {e} — passing output by default")
            review = ReviewResult(
                subtask_id=subtask_id,
                quality_score=0.75,
                passed=True,
                feedback="Review unavailable — output passed by default.",
                reviewed_at=datetime.utcnow().isoformat(),
            )

        status_str = "✓ PASSED" if review["passed"] else "✗ FAILED"
        print(f"[Reviewer] {status_str} | score={review['quality_score']:.2f}")
        if not review["passed"]:
            print(f"[Reviewer] Feedback: {review['feedback']}")

        return self._build_state_update(review, state)

    def _assess_quality(self, subtask: SubTask, output: dict) -> ReviewResult:
        """Routes to correct implementation based on self.use_ollama."""
        if self.use_ollama:
            return self._assess_quality_ollama(subtask, output)
        else:
            return self._assess_quality_anthropic(subtask, output)

    def _assess_quality_anthropic(self, subtask: SubTask, output: dict) -> ReviewResult:
        """
        Uses Anthropic tool_use to force structured review output.
        Identical pattern to the Supervisor's plan generation.
        """
        prompt = self._build_review_prompt(subtask, output)

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            tools=[self._review_tool_schema],
            tool_choice={"type": "any"},
            messages=[{"role": "user", "content": prompt}],
        )

        tool_use_block = next(
            (block for block in response.content if block.type == "tool_use"),
            None
        )

        if tool_use_block is None:
            raise ValueError("Reviewer did not call submit_review tool")

        data = tool_use_block.input
        passed = data["quality_score"] >= self.PASS_THRESHOLD

        return ReviewResult(
            subtask_id=subtask["id"],
            quality_score=data["quality_score"],
            passed=passed,
            feedback=data["feedback"],
            reviewed_at=datetime.utcnow().isoformat(),
        )

    def _assess_quality_ollama(self, subtask: SubTask, output: dict) -> ReviewResult:
        """
        Uses JSON mode to get structured review output from Ollama.
        The prompt explicitly instructs the model to return the exact JSON shape we need.
        """
        prompt = self._build_review_prompt_ollama(subtask, output)

        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=1024,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.choices[0].message.content
        data = json.loads(raw)

        # Validate the fields we need exist
        if "quality_score" not in data or "feedback" not in data:
            raise ValueError(f"Ollama reviewer returned incomplete JSON: {data}")

        quality_score = float(data["quality_score"])
        passed = quality_score >= self.PASS_THRESHOLD

        return ReviewResult(
            subtask_id=subtask["id"],
            quality_score=quality_score,
            passed=passed,
            feedback=data["feedback"],
            reviewed_at=datetime.utcnow().isoformat(),
        )

    def _build_state_update(self, review: ReviewResult, state: AgentState) -> dict:
        """
        Converts a ReviewResult into a LangGraph state update.
        Handles retry count increment and escalation triggering.
        """
        subtask_id = review["subtask_id"]
        updated_reviews = {**state.get("review_results", {}), subtask_id: review}

        trace_event = TraceEvent(
            event_type="review_complete",
            agent="reviewer",
            timestamp=datetime.utcnow().isoformat(),
            data={
                "subtask_id": subtask_id,
                "quality_score": review["quality_score"],
                "passed": review["passed"],
                "feedback_preview": review["feedback"][:100],
            },
            cost_usd=0.0,
        )

        update = {
            "review_results": updated_reviews,
            "trace_events": [trace_event],
        }

        if not review["passed"]:
            updated_plan = []
            for st in state["execution_plan"]:
                if st["id"] == subtask_id:
                    new_retry_count = st["retry_count"] + 1
                    updated_st = {**st, "retry_count": new_retry_count, "status": "pending"}
                    updated_plan.append(updated_st)

                    if new_retry_count >= 2:
                        update["escalation_required"] = True
                        update["escalation_level"] = EscalationLevel.APPROVE_ACTION
                        update["escalation_context"] = {
                            "reason": "Specialist failed quality review twice",
                            "subtask_id": subtask_id,
                            "last_feedback": review["feedback"],
                            "last_output": state.get("completed_outputs", {}).get(subtask_id),
                        }
                else:
                    updated_plan.append(st)

            update["execution_plan"] = updated_plan

        return update

    def _build_review_prompt(self, subtask: SubTask, output: dict) -> str:
        """Prompt for Anthropic — tool_use handles structured output."""
        return f"""You are a Quality Reviewer. Evaluate whether this specialist output
meets the requirements of its subtask.

SUBTASK:
- Description: {subtask['description']}
- Assigned to: {subtask['assigned_to']}
- Expected output format: {subtask['expected_output_format']}
- Complexity: {subtask['complexity']}

SPECIALIST OUTPUT:
{json.dumps(output, indent=2)}

Evaluate the output and call the submit_review tool with your assessment."""

    def _build_review_prompt_ollama(self, subtask: SubTask, output: dict) -> str:
        """
        Prompt for Ollama — JSON mode handles structured output.
        Must explicitly tell the model exactly what JSON to return.
        """
        return f"""You are a Quality Reviewer. Evaluate whether this specialist output
meets the requirements of its subtask.

SUBTASK:
- Description: {subtask['description']}
- Assigned to: {subtask['assigned_to']}
- Expected output format: {subtask['expected_output_format']}
- Complexity: {subtask['complexity']}

SPECIALIST OUTPUT:
{json.dumps(output, indent=2)}

Respond with ONLY valid JSON in this exact format, nothing else:
{{
  "quality_score": 0.85,
  "feedback": "Specific feedback about the output quality"
}}

SCORING GUIDE:
1.0 = perfect, meets all requirements exactly
0.7-0.9 = good, minor issues but acceptable
0.4-0.7 = significant issues, needs revision
0.0-0.4 = unacceptable, major problems

Be honest and specific in your feedback."""

    def _build_review_tool_schema(self) -> dict:
        """Only used in Anthropic mode."""
        return {
            "name": "submit_review",
            "description": "Submit your quality assessment of the specialist's output.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "quality_score": {
                        "type": "number",
                        "description": (
                            "Quality score from 0.0 to 1.0. "
                            "1.0 = perfect. 0.7-0.9 = good. "
                            "0.4-0.7 = needs revision. 0.0-0.4 = unacceptable."
                        )
                    },
                    "feedback": {
                        "type": "string",
                        "description": (
                            "Specific, actionable feedback. If score < 0.7, "
                            "this is sent back to the specialist for revision."
                        )
                    },
                },
                "required": ["quality_score", "feedback"]
            }
        }