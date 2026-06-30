# Agent Orchestration System

A production-grade multi-agent AI platform with tool use, persistent memory, human-in-the-loop escalation, and full observability. Built across 5 phases to demonstrate every layer of real AI engineering.

## What It Does

Give it a complex task. A Supervisor agent breaks it into subtasks, assigns each to a Specialist agent (researcher, analyst, writer, coder), a Reviewer checks quality, and the Supervisor synthesizes a final output. The system remembers what worked in past tasks, escalates to a human when confidence is low or the task is sensitive, and traces every decision for debugging.

## Quick Start

```bash
# 1. Clone and set up
git clone <repo>
cd agent-orchestration
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Edit .env — set USE_OLLAMA=true for free local models

# 3. Start dependencies
brew install redis && brew services start redis
ollama pull llama3.1 && ollama pull mistral && ollama pull llama3.2:3b

# 4. Start the server
uvicorn api.main:app --reload

# 5. Run a task
curl -X POST http://localhost:8000/tasks \
  -H "Content-Type: application/json" \
  -d '{"request": "Write a Python function to calculate prime numbers", "user_id": "demo"}'
```

## Run the Full Demo

```bash
python demo/demo_scenario.py
```

This runs 3 tasks showing: memory learning across runs, multi-specialist coordination, and HITL escalation.

## Docker

```bash
docker-compose up --build
```

All services start automatically: API, Redis, PostgreSQL, ChromaDB.

## Architecture

```
User Request
     ↓
Supervisor Agent  →  queries long-term memory (ChromaDB)
     ↓               creates execution plan
     ↓
Specialist Agents  →  Researcher (web_search, file_read)
                      Analyst    (execute_code, db_query)
                      Writer     (web_search, file_write)
                      Coder      (execute_code, file_write)
     ↓
Reviewer Agent  →  scores quality (0.0–1.0)
     ↓             retry or escalate if below threshold
     ↓
HITL Escalation  →  pauses graph, waits for human decision
(if triggered)       approve / modify / reject / take over
     ↓
Supervisor Synthesizes  →  final deliverable
     ↓
Memory Storage  →  stores learnings in ChromaDB
```

## What Was Built (5 Phases)

| Phase | What | Key Files |
|-------|------|-----------|
| 1 | Agent architecture, tool registry, LangGraph workflow | `agents/`, `tools/`, `graph/` |
| 2 | Redis working memory + ChromaDB long-term memory | `memory/` |
| 3 | HITL escalation triggers, approval queue, review UI | `hitl/` |
| 4 | OpenTelemetry tracing, cost tracking, replay system | `observability/` |
| 5 | Demo scenario, Docker, end-to-end tests | `demo/`, `docker-compose.yml`, `tests/e2e/` |

## API Endpoints

```
POST /tasks                              Run a task
GET  /tasks/{id}                         Task status

GET  /traces                             List recent traces
GET  /traces/{id}                        Full span tree
GET  /traces/{id}/cost                   Cost breakdown
GET  /traces/{id}/replay                 Step-through replay
POST /traces/{id}/replay                 Counterfactual replay

GET  /hitl/escalations                   Pending reviews
POST /hitl/escalations/{id}/decide       Submit decision

GET  /users/{user_id}/memories           Memory dashboard
DELETE /users/{user_id}/memories         GDPR deletion

GET  /stats                              System-wide metrics
GET  /explore                            Trace Explorer UI
GET  /review                             Human Review UI
GET  /docs                               API documentation
```

## Test Suite

```bash
python -m pytest tests/ -v
# 101 passing across all 5 phases
```

## Tech Stack

| Component | Tool | Why |
|-----------|------|-----|
| Language | Python 3.11 | Ecosystem standard |
| Orchestration | LangGraph | State machine for agent workflows |
| LLM (free) | Ollama (llama3.1, mistral) | Local, no API cost |
| LLM (paid) | Claude Sonnet / Haiku | Production quality |
| Working memory | Redis | Fast, TTL support, atomic ops |
| Long-term memory | ChromaDB | Semantic vector search |
| Checkpointer | LangGraph MemorySaver | HITL pause/resume |
| API | FastAPI | Async, auto-docs |
| Testing | pytest | 101 tests |

## Switch Between Free (Ollama) and Paid (Claude)

```bash
# .env
USE_OLLAMA=true   # free, local, good for development
USE_OLLAMA=false  # paid API, production quality for demos
```

One env variable. The entire system switches.