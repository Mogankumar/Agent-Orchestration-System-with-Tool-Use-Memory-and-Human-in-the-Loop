"""
hitl/triggers.py — Escalation Trigger Definitions

WHAT ARE ESCALATION TRIGGERS:
Triggers are conditions that cause the system to pause and ask a human
for input before continuing. Not every problem needs human intervention
— only situations where the system genuinely can't or shouldn't proceed
autonomously.

THE FIVE TRIGGER CATEGORIES:

1. LOW SUPERVISOR CONFIDENCE
   The supervisor self-assessed its plan as uncertain (< 0.6).
   Human reviews the full plan before any work starts.
   → Level: APPROVE_PLAN

2. SPECIALIST REPEATED FAILURE
   The same subtask has failed and been retried twice.
   Something systematic is wrong — the human decides whether to
   modify the approach, provide the output directly, or abandon.
   → Level: APPROVE_ACTION

3. SENSITIVE OPERATION DETECTED
   The task description contains keywords indicating high-risk actions:
   financial transactions, data deletion, external communications,
   production deployments. These should never run autonomously.
   → Level: APPROVE_ACTION

4. LOW REVIEWER QUALITY SCORE
   The reviewer scored output below 0.5 (not just below 0.7 pass threshold,
   but genuinely bad). The human decides if the specialist should retry
   with guidance or if human input is needed.
   → Level: APPROVE_ACTION

5. USER EXPLICITLY REQUESTED REVIEW
   The user said "please review before proceeding" or similar.
   Respects user intent — always escalate when explicitly asked.
   → Level: APPROVE_PLAN

WHY GRANULAR LEVELS MATTER:
  NOTIFY         → Just tell human, don't block. Lowest friction.
  APPROVE_ACTION → Block until human confirms ONE next action.
  APPROVE_PLAN   → Block until human reviews FULL plan.
  TAKE_OVER      → Human provides output directly, agents stand down.

Matching trigger severity to approval level avoids review fatigue.
If everything triggers APPROVE_PLAN, humans stop paying attention.
"""

from dataclasses import dataclass
from typing import Optional

from graph.state import AgentState, EscalationLevel


# ─────────────────────────────────────────────
# SENSITIVE KEYWORDS
# ─────────────────────────────────────────────

# Keywords that indicate a task involves potentially dangerous operations.
# If any of these appear in the task description or subtask description,
# we escalate regardless of how confident the supervisor is.
SENSITIVE_KEYWORDS = {
    # Financial
    "payment", "transaction", "transfer money", "wire transfer",
    "bank account", "credit card", "invoice", "charge", "billing",
    # Data operations
    "delete", "drop table", "truncate", "wipe", "purge", "destroy",
    "remove all", "clear database",
    # External communications
    "send email", "send message", "post to", "publish", "tweet",
    "notify customers", "blast", "broadcast",
    # Production systems
    "production", "prod database", "live server", "deploy to prod",
    "push to main", "merge to master",
    # Access control
    "admin access", "root access", "sudo", "grant permission",
}


# ─────────────────────────────────────────────
# TRIGGER RESULT
# ─────────────────────────────────────────────

@dataclass
class TriggerResult:
    """
    The result of evaluating escalation triggers.

    should_escalate: bool — whether to pause and ask a human
    level: EscalationLevel — how deep the review needs to be
    reason: str — human-readable explanation (shown in review UI)
    trigger_name: str — which specific trigger fired (for analytics)
    context: dict — additional data relevant to this escalation
    """
    should_escalate: bool
    level: Optional[EscalationLevel]
    reason: str
    trigger_name: Optional[str]
    context: dict


# ─────────────────────────────────────────────
# INDIVIDUAL TRIGGER EVALUATORS
# ─────────────────────────────────────────────

def check_low_confidence(state: AgentState) -> Optional[TriggerResult]:
    """
    Trigger 1: Supervisor confidence below threshold.

    WHY 0.6 AS THRESHOLD:
    Below 0.6 means the supervisor is more uncertain than confident.
    At that point the plan is likely to be wrong or suboptimal, and
    having a human review it before spending time/money on execution
    is almost always worth the friction.

    This check runs AFTER planning, BEFORE any specialist work starts.
    It's the earliest and cheapest escalation point.
    """
    confidence = state.get("supervisor_confidence", 1.0)
    threshold = 0.6

    if confidence < threshold:
        return TriggerResult(
            should_escalate=True,
            level=EscalationLevel.APPROVE_PLAN,
            reason=(
                f"Supervisor confidence is {confidence:.0%} — below the {threshold:.0%} threshold. "
                f"The task may be ambiguous or complex enough to warrant human review of the plan."
            ),
            trigger_name="low_confidence",
            context={
                "confidence": confidence,
                "threshold": threshold,
                "execution_plan": state.get("execution_plan", []),
            }
        )
    return None


def check_repeated_failure(state: AgentState) -> Optional[TriggerResult]:
    """
    Trigger 2: Specialist has failed on the same subtask multiple times.

    WHY 2 RETRIES BEFORE ESCALATION:
    One failure could be transient (network hiccup, rate limit).
    Two failures indicates something systematic — the agent's approach
    isn't working for this task. A human can either:
      - Modify the approach (change the subtask description)
      - Provide the output directly (take over that subtask)
      - Abandon the subtask (mark as skipped)
    """
    current_id = state.get("current_subtask_id")
    if not current_id:
        return None

    current_subtask = next(
        (st for st in state.get("execution_plan", []) if st["id"] == current_id),
        None
    )

    if current_subtask and current_subtask.get("retry_count", 0) >= 2:
        review = state.get("review_results", {}).get(current_id, {})
        return TriggerResult(
            should_escalate=True,
            level=EscalationLevel.APPROVE_ACTION,
            reason=(
                f"Subtask '{current_id}' has failed {current_subtask['retry_count']} times. "
                f"Last reviewer feedback: {review.get('feedback', 'No feedback available')}"
            ),
            trigger_name="repeated_failure",
            context={
                "subtask_id": current_id,
                "retry_count": current_subtask["retry_count"],
                "subtask_description": current_subtask.get("description", ""),
                "last_feedback": review.get("feedback", ""),
                "last_output": state.get("completed_outputs", {}).get(current_id),
            }
        )
    return None


def check_sensitive_operation(state: AgentState) -> Optional[TriggerResult]:
    """
    Trigger 3: Task involves sensitive or high-risk operations.

    DETECTION APPROACH:
    We check both the original request AND each subtask description
    for sensitive keywords. This catches cases where the user's request
    was innocent-sounding but the supervisor decomposed it into a
    sensitive subtask ("send confirmation email to all users").

    WHY KEYWORD MATCHING INSTEAD OF LLM CLASSIFICATION:
    Keywords are deterministic, fast, and auditable. An LLM classifier
    might miss something or have false positives in unpredictable ways.
    For a security control, deterministic behavior is preferred.
    In production you'd combine both: keywords for speed, LLM for recall.
    """
    # Check the original request
    request_lower = state.get("original_request", "").lower()
    matched_keywords = [kw for kw in SENSITIVE_KEYWORDS if kw in request_lower]

    # Also check each subtask description
    sensitive_subtasks = []
    for subtask in state.get("execution_plan", []):
        desc_lower = subtask.get("description", "").lower()
        subtask_keywords = [kw for kw in SENSITIVE_KEYWORDS if kw in desc_lower]
        if subtask_keywords:
            sensitive_subtasks.append({
                "id": subtask["id"],
                "description": subtask["description"],
                "matched_keywords": subtask_keywords,
            })

    if matched_keywords or sensitive_subtasks:
        all_matched = matched_keywords + [
            kw for st in sensitive_subtasks for kw in st["matched_keywords"]
        ]
        return TriggerResult(
            should_escalate=True,
            level=EscalationLevel.APPROVE_ACTION,
            reason=(
                f"Sensitive operation detected. "
                f"Matched keywords: {list(set(all_matched))}. "
                f"Human approval required before proceeding."
            ),
            trigger_name="sensitive_operation",
            context={
                "matched_keywords": list(set(all_matched)),
                "sensitive_subtasks": sensitive_subtasks,
                "original_request": state.get("original_request", ""),
            }
        )
    return None


def check_low_quality_score(state: AgentState) -> Optional[TriggerResult]:
    """
    Trigger 4: Reviewer scored output critically low.

    TWO THRESHOLDS:
    - Below 0.7 → fail and retry (handled by reviewer node)
    - Below 0.5 → escalate to human (handled here)

    The distinction matters: 0.6 quality might just need another try.
    0.3 quality means something is fundamentally wrong with the approach
    and more retries won't help — human judgment is needed.
    """
    critical_threshold = 0.5
    current_id = state.get("current_subtask_id")
    if not current_id:
        return None

    review = state.get("review_results", {}).get(current_id)
    if review and review.get("quality_score", 1.0) < critical_threshold:
        return TriggerResult(
            should_escalate=True,
            level=EscalationLevel.APPROVE_ACTION,
            reason=(
                f"Reviewer scored subtask '{current_id}' at "
                f"{review['quality_score']:.0%} — critically below the "
                f"{critical_threshold:.0%} threshold. "
                f"Feedback: {review.get('feedback', 'None')}"
            ),
            trigger_name="low_quality_score",
            context={
                "subtask_id": current_id,
                "quality_score": review["quality_score"],
                "feedback": review.get("feedback", ""),
                "output": state.get("completed_outputs", {}).get(current_id),
            }
        )
    return None


def check_user_requested_review(state: AgentState) -> Optional[TriggerResult]:
    """
    Trigger 5: User explicitly asked for human review.

    DETECTION:
    We look for explicit review-request phrases in the original request.
    This respects user intent — if someone says "please review before
    running", we should honor that regardless of confidence or quality.

    WHY THIS IS APPROVE_PLAN (not APPROVE_ACTION):
    If the user wants review, they likely want to see the full plan
    before any work begins, not just approve individual actions.
    """
    review_phrases = [
        "please review", "human review", "review before",
        "check with me", "confirm before", "ask me before",
        "don't proceed without", "wait for approval",
        "need approval", "require approval",
    ]

    request_lower = state.get("original_request", "").lower()
    matched = [phrase for phrase in review_phrases if phrase in request_lower]

    if matched:
        return TriggerResult(
            should_escalate=True,
            level=EscalationLevel.APPROVE_PLAN,
            reason=(
                f"User explicitly requested human review "
                f"(matched: '{matched[0]}'). "
                f"Pausing for approval before proceeding."
            ),
            trigger_name="user_requested_review",
            context={
                "matched_phrases": matched,
                "original_request": state.get("original_request", ""),
            }
        )
    return None


# ─────────────────────────────────────────────
# MAIN EVALUATOR
# ─────────────────────────────────────────────

# All trigger functions in priority order.
# Higher priority triggers are evaluated first.
# If multiple triggers fire, the highest priority one wins.
TRIGGERS = [
    check_user_requested_review,   # Highest — explicit user intent
    check_sensitive_operation,      # High — security boundary
    check_low_confidence,           # Medium — plan quality
    check_repeated_failure,         # Medium — execution quality
    check_low_quality_score,        # Lower — output quality
]


def evaluate_triggers(state: AgentState) -> TriggerResult:
    """
    Evaluates all triggers in priority order.
    Returns the first trigger that fires, or a no-escalation result.

    WHY FIRST-MATCH INSTEAD OF ALL-MATCH:
    If multiple triggers fire simultaneously, the escalation context
    would be confusing — "do I need to review the plan AND approve
    an action AND handle a sensitive operation?" First-match keeps
    the human's decision clear and focused on the most important issue.

    The priority order ensures the most important concerns surface first.
    """
    for trigger_fn in TRIGGERS:
        result = trigger_fn(state)
        if result and result.should_escalate:
            print(f"[Triggers] 🔴 Escalation triggered: {result.trigger_name}")
            print(f"[Triggers] Level: {result.level}")
            print(f"[Triggers] Reason: {result.reason[:100]}...")
            return result

    return TriggerResult(
        should_escalate=False,
        level=None,
        reason="No escalation triggers fired",
        trigger_name=None,
        context={},
    )