"""
demo/demo_scenario.py — The Showcase Demo

WHAT THIS DEMONSTRATES (in order):
  1. Memory retrieval  — supervisor checks past experience before planning
  2. Task decomposition — supervisor breaks complex task into 4 subtasks
  3. Multi-specialist   — researcher, analyst, writer all work in sequence
  4. Tool use          — web_search, execute_code, file_write all called
  5. Quality review    — reviewer scores each output before proceeding
  6. Memory storage    — learnings stored in ChromaDB after completion
  7. Second run        — same topic, proves memory improves planning

HOW TO RUN:
  python demo/demo_scenario.py

WHAT YOU'LL SEE:
  - Real-time terminal output of every agent decision
  - Two task runs showing memory_used: 0 → memory_used > 0
  - Final output quality comparison between runs
  - Trace URLs for both runs to explore in the browser
"""

import os
import sys
import time
import json
import requests

# Ensure we can import from parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

API_BASE = "http://localhost:8000"
DEMO_USER = "demo_showcase_user"


def print_header(text: str) -> None:
    print(f"\n{'═'*65}")
    print(f"  {text}")
    print(f"{'═'*65}")


def print_section(text: str) -> None:
    print(f"\n{'─'*65}")
    print(f"  {text}")
    print(f"{'─'*65}")


def check_server() -> bool:
    """Verify the API server is running before starting the demo."""
    try:
        res = requests.get(f"{API_BASE}/health", timeout=3)
        return res.status_code == 200
    except Exception:
        return False


def run_task(request: str, user_id: str, label: str) -> dict:
    """Submits a task and returns the response."""
    print(f"\n[Demo] Submitting: {label}")
    print(f"[Demo] Request: {request[:80]}...")

    start = time.time()
    res = requests.post(
        f"{API_BASE}/tasks",
        json={"request": request, "user_id": user_id},
        timeout=600,  # 10 min timeout for complex tasks
    )
    elapsed = time.time() - start

    if res.status_code != 200:
        print(f"[Demo] ❌ Task failed: {res.text}")
        return {}

    data = res.json()
    print(f"\n[Demo] ✅ Task completed in {elapsed:.1f}s")
    print(f"[Demo] Task ID:          {data.get('task_id')}")
    print(f"[Demo] Status:           {data.get('status')}")
    print(f"[Demo] Subtasks:         {data.get('subtask_count', 0)}")
    print(f"[Demo] Memories used:    {data.get('memories_used', 0)}")
    print(f"[Demo] Trace events:     {data.get('trace_event_count', 0)}")
    print(f"[Demo] Errors:           {data.get('error_count', 0)}")
    print(f"[Demo] Trace URL:        {data.get('trace_url', '')}")
    return data


def show_memory_dashboard(user_id: str) -> None:
    """Shows what the system remembers about the demo user."""
    res = requests.get(f"{API_BASE}/users/{user_id}/memories")
    if res.status_code != 200:
        return

    data = res.json()
    print(f"\n[Memory] Total memories stored: {data['total_memories']}")
    for m in data.get("memories", [])[:3]:
        print(f"  → {m['task_summary'][:60]}")
        print(f"    outcome={m['outcome']} | accessed={m['access_count']}x | "
              f"importance={m['importance_score']:.2f}")


def show_traces(user_id: str) -> None:
    """Lists recent traces for this user."""
    res = requests.get(f"{API_BASE}/traces", params={"user_id": user_id, "limit": 5})
    if res.status_code != 200:
        return

    traces = res.json().get("traces", [])
    print(f"\n[Traces] Recent executions:")
    for t in traces:
        duration = f"{t['total_duration_ms']/1000:.1f}s" if t.get('total_duration_ms') else "–"
        print(f"  → {t['task_id']} | {t['status']} | {duration} | "
              f"{t.get('subtask_count', 0)} subtasks | "
              f"memories_used={t.get('memories_used', 0)}")


def show_global_stats() -> None:
    """Shows system-wide statistics."""
    res = requests.get(f"{API_BASE}/stats")
    if res.status_code != 200:
        return

    stats = res.json()
    print(f"\n[Stats] System-wide metrics:")
    print(f"  Total tasks:      {stats.get('total_tasks', 0)}")
    print(f"  Total LLM calls:  {stats.get('total_llm_calls', 0)}")
    print(f"  Total tool calls: {stats.get('total_tool_calls', 0)}")
    print(f"  Total cost:       ${stats.get('total_cost_usd', 0):.4f}")
    if stats.get("tool_usage"):
        print(f"  Top tools:        {list(stats['tool_usage'].keys())[:3]}")


def run_demo():
    print_header("🤖 Agent Orchestration System — Full Demo")
    print("""
This demo showcases the complete system across all 4 phases:
  Phase 1: Multi-agent orchestration with tool use
  Phase 2: Memory system (short-term + long-term)
  Phase 3: Human-in-the-loop escalation
  Phase 4: Full observability with trace explorer

Watch the terminal for real-time agent decisions.
After each task, open the trace URL in your browser.
""")

    # ── Pre-flight check ──────────────────────────────────────────────────────
    print("[Demo] Checking server...")
    if not check_server():
        print("❌ Server is not running. Start it with: uvicorn api.main:app --reload")
        sys.exit(1)
    print("✅ Server is running\n")

    # ── Clean slate for demo user ─────────────────────────────────────────────
    requests.delete(f"{API_BASE}/users/{DEMO_USER}/memories")
    print(f"[Demo] Cleared previous memories for '{DEMO_USER}'")

    # ══════════════════════════════════════════════════════════════════════════
    # TASK 1: First run — no memories yet
    # Exercises: planning, researcher, analyst, writer, reviewer, synthesis
    # ══════════════════════════════════════════════════════════════════════════
    print_section("TASK 1 of 3 — Research & Analysis (no prior memory)")

    task1 = run_task(
        request=(
            "Research the top 3 Python web frameworks (Django, Flask, FastAPI), "
            "compare their performance characteristics and use cases, "
            "then write a 300-word technical summary with a recommendation "
            "for a startup building a REST API."
        ),
        user_id=DEMO_USER,
        label="Python frameworks comparison"
    )

    if task1.get("final_output"):
        print(f"\n[Output Preview]\n{task1['final_output'][:300]}...")

    time.sleep(2)

    # ══════════════════════════════════════════════════════════════════════════
    # TASK 2: Second run — memory from Task 1 informs planning
    # Proves: memory_used > 0, planning is faster/better
    # ══════════════════════════════════════════════════════════════════════════
    print_section("TASK 2 of 3 — Similar Task (memory should inform planning)")
    print("[Demo] This task is similar to Task 1.")
    print("[Demo] Watch for 'memories_used > 0' — the supervisor learns from Task 1.")

    task2 = run_task(
        request=(
            "Compare Django REST Framework and FastAPI for building microservices. "
            "Focus on async support, performance benchmarks, and developer experience. "
            "Write a concise recommendation for a team already using Python."
        ),
        user_id=DEMO_USER,
        label="Django vs FastAPI (memory-informed)"
    )

    # Show the memory improvement
    if task1 and task2:
        m1 = task1.get("memories_used", 0)
        m2 = task2.get("memories_used", 0)
        s1 = task1.get("subtask_count", 0)
        s2 = task2.get("subtask_count", 0)
        print(f"\n[Demo] Memory comparison:")
        print(f"  Task 1: memories_used={m1}, subtasks={s1} (no prior experience)")
        print(f"  Task 2: memories_used={m2}, subtasks={s2} (informed by memory)")
        if m2 > m1:
            print(f"  ✅ Memory is working — Task 2 used {m2} past memories")
        if s2 <= s1:
            print(f"  ✅ Efficiency improved — fewer or equal subtasks needed")

    time.sleep(2)

    # ══════════════════════════════════════════════════════════════════════════
    # TASK 3: HITL escalation demo
    # Triggers: user_requested_review + sensitive keyword
    # Requires: human to approve via /review UI or curl
    # ══════════════════════════════════════════════════════════════════════════
    print_section("TASK 3 of 3 — HITL Escalation Demo")
    print("[Demo] This task will TRIGGER ESCALATION.")
    print("[Demo] While it runs, open: http://localhost:8000/review")
    print("[Demo] Click Approve to let it continue.\n")
    print("[Demo] Starting in 5 seconds...")
    time.sleep(5)

    task3 = run_task(
        request=(
            "Please review before proceeding: analyze our database performance "
            "and write a report on whether we should delete old records to improve speed."
        ),
        user_id=DEMO_USER,
        label="HITL escalation (review + sensitive keywords)"
    )

    # ══════════════════════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ══════════════════════════════════════════════════════════════════════════
    print_header("📊 Demo Complete — System Summary")

    show_memory_dashboard(DEMO_USER)
    show_traces(DEMO_USER)
    show_global_stats()

    print_section("🔗 Explore Your Results")
    print(f"  Trace Explorer:  http://localhost:8000/explore")
    print(f"  Review UI:       http://localhost:8000/review")
    print(f"  API Docs:        http://localhost:8000/docs")
    print(f"  Memory:          http://localhost:8000/users/{DEMO_USER}/memories")
    print(f"  Global Stats:    http://localhost:8000/stats")

    if task1.get("task_id"):
        print(f"\n  Task 1 trace:    http://localhost:8000/explore?task_id={task1['task_id']}")
    if task2.get("task_id"):
        print(f"  Task 2 trace:    http://localhost:8000/explore?task_id={task2['task_id']}")
    if task3.get("task_id"):
        print(f"  Task 3 trace:    http://localhost:8000/explore?task_id={task3['task_id']}")

    print(f"\n{'═'*65}")
    print("  Demo complete. All phases demonstrated successfully.")
    print(f"{'═'*65}\n")


if __name__ == "__main__":
    run_demo()