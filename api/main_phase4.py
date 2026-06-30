"""
api/main.py — FastAPI Application (Phase 4: Observability Endpoints + Trace Explorer)

NEW IN PHASE 4:
  GET /traces                         → list all recent traces
  GET /traces/{task_id}               → full trace with all spans
  GET /traces/{task_id}/cost          → cost breakdown for a task
  GET /stats                          → global system stats
  GET /traces/{task_id}/replay        → replay summary (step-through)
  POST /traces/{task_id}/replay       → counterfactual replay
  GET /explore                        → trace explorer UI
"""

from dotenv import load_dotenv
load_dotenv()

import uuid
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from tools.setup import register_all_tools
from graph.workflow import invoke_with_tracing

register_all_tools()

app = FastAPI(
    title="Agent Orchestration System",
    version="4.0.0-phase4",
)


# ─────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────

class TaskRequest(BaseModel):
    request: str
    user_id: str = "demo_user"

class DecisionRequest(BaseModel):
    action: str
    reviewer_id: str = "human_reviewer"
    note: str = ""
    modified_plan: Optional[list] = None
    human_output: Optional[str] = None

class ReplayRequest(BaseModel):
    from_step: int = 0
    modifications: dict = {}


# ─────────────────────────────────────────────
# CORE ROUTES
# ─────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "phase": "4", "timestamp": datetime.utcnow().isoformat()}


@app.post("/tasks")
def run_task(req: TaskRequest):
    task_id = str(uuid.uuid4())[:8]
    print(f"\n{'='*60}\nNEW TASK: {task_id}\nUser: {req.user_id}\nRequest: {req.request}\n{'='*60}\n")

    try:
        final_state = invoke_with_tracing(req.request, req.user_id, task_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    final_output = None
    completed = final_state.get("completed_outputs", {})
    if "final_output" in completed:
        final_output = completed["final_output"].get("content")

    return {
        "task_id":             task_id,
        "status":              "completed" if final_output else "partial",
        "final_output":        final_output,
        "subtask_count":       len(final_state.get("execution_plan", [])),
        "supervisor_confidence": final_state.get("supervisor_confidence", 0.0),
        "trace_event_count":   len(final_state.get("trace_events", [])),
        "error_count":         len(final_state.get("error_log", [])),
        "memories_used":       len(final_state.get("memory_context", [])),
        "trace_url":           f"http://localhost:8000/explore?task_id={task_id}",
    }


# ─────────────────────────────────────────────
# OBSERVABILITY ROUTES (NEW IN PHASE 4)
# ─────────────────────────────────────────────

@app.get("/traces")
def list_traces(user_id: str = None, limit: int = 20):
    """Lists recent traces. Filter by user_id or get all."""
    from observability.tracer import tracer
    return {"traces": tracer.list_traces(user_id=user_id, limit=limit)}


@app.get("/traces/{task_id}")
def get_trace(task_id: str):
    """Full trace with every span — used by the trace explorer."""
    from observability.tracer import tracer
    trace = tracer.get_trace(task_id)
    if not trace:
        raise HTTPException(status_code=404, detail=f"Trace '{task_id}' not found")
    return trace


@app.get("/traces/{task_id}/cost")
def get_task_cost(task_id: str):
    """Detailed cost breakdown: by agent, by model, by tool."""
    from observability.cost_tracker import cost_tracker
    return cost_tracker.get_task_detail(task_id)


@app.get("/stats")
def get_global_stats():
    """System-wide aggregated stats — total cost, tokens, escalation rate."""
    from observability.cost_tracker import cost_tracker
    return cost_tracker.get_global_stats()


@app.get("/traces/{task_id}/replay")
def get_replay_summary(task_id: str):
    """Step-through summary of a past execution. No re-running."""
    from observability.replay import replay_system
    return replay_system.get_replay_summary(task_id)


@app.post("/traces/{task_id}/replay")
def replay_task(task_id: str, req: ReplayRequest):
    """
    Counterfactual replay — re-run from a step with optional modifications.
    Example: replay from step 0 with {"supervisor_confidence": 0.3}
    to see what happens when the supervisor is less confident.
    """
    from observability.replay import replay_system
    return replay_system.replay_from_step(
        task_id=task_id,
        from_step=req.from_step,
        state_modifications=req.modifications or None,
    )


# ─────────────────────────────────────────────
# TRACE EXPLORER UI (NEW IN PHASE 4)
# ─────────────────────────────────────────────

@app.get("/explore", response_class=HTMLResponse)
def trace_explorer():
    return HTMLResponse(content=TRACE_EXPLORER_HTML)


TRACE_EXPLORER_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Trace Explorer</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #0d0d0d; color: #e0e0e0; display: flex; height: 100vh; overflow: hidden; }

/* Sidebar */
.sidebar { width: 340px; min-width: 340px; background: #141414;
           border-right: 1px solid #2a2a2a; display: flex; flex-direction: column; }
.sidebar-header { padding: 14px 16px; border-bottom: 1px solid #2a2a2a;
                  font-size: 13px; font-weight: 600; color: #fff; }
.task-list { overflow-y: auto; flex: 1; }
.task-item { padding: 12px 16px; border-bottom: 1px solid #1e1e1e;
             cursor: pointer; transition: background 0.1s; }
.task-item:hover { background: #1a1a1a; }
.task-item.active { background: #1a2a3a; border-left: 3px solid #3b82f6; }
.task-req { font-size: 13px; white-space: nowrap; overflow: hidden;
            text-overflow: ellipsis; margin-bottom: 4px; }
.task-meta { font-size: 11px; color: #666; display: flex; gap: 8px; }
.status-dot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; margin-right: 4px; }
.status-completed { background: #22c55e; }
.status-failed     { background: #ef4444; }
.status-running    { background: #f59e0b; }

/* Main panel */
.main { flex: 1; display: flex; flex-direction: column; overflow: hidden; }
.main-header { padding: 14px 20px; border-bottom: 1px solid #2a2a2a;
               display: flex; align-items: center; gap: 12px; }
.main-header h2 { font-size: 14px; color: #fff; flex: 1; }
.tab-bar { display: flex; gap: 2px; }
.tab { padding: 5px 12px; border-radius: 4px; font-size: 12px; cursor: pointer;
       color: #888; background: none; border: none; }
.tab.active { background: #1e3a5f; color: #60a5fa; }
.main-content { flex: 1; overflow-y: auto; padding: 20px; }

/* Spans / trace tree */
.span-tree { }
.span-row { display: flex; align-items: flex-start; margin-bottom: 6px; cursor: pointer; }
.span-indent { width: 20px; min-width: 20px; }
.span-card { flex: 1; background: #1a1a1a; border: 1px solid #2a2a2a;
             border-radius: 6px; padding: 10px 14px; transition: border-color 0.1s; }
.span-card:hover { border-color: #444; }
.span-card.expanded { border-color: #3b82f6; }
.span-header { display: flex; align-items: center; gap: 8px; }
.span-name { font-size: 13px; font-weight: 500; flex: 1; }
.span-badge { padding: 2px 7px; border-radius: 3px; font-size: 10px; font-weight: bold; }
.badge-ok        { background: #14532d; color: #4ade80; }
.badge-error     { background: #7f1d1d; color: #fca5a5; }
.badge-running   { background: #78350f; color: #fcd34d; }
.badge-escalated { background: #312e81; color: #a5b4fc; }
.span-duration { font-size: 11px; color: #666; }
.span-agent { font-size: 11px; color: #888; }
.span-detail { margin-top: 10px; padding-top: 10px; border-top: 1px solid #2a2a2a;
               display: none; }
.span-detail.open { display: block; }
.attr-grid { display: grid; grid-template-columns: 140px 1fr; gap: 4px 12px; font-size: 12px; }
.attr-key { color: #888; }
.attr-val { color: #e0e0e0; word-break: break-all; }

/* Metrics panel */
.metrics-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 20px; }
.metric-card { background: #1a1a1a; border: 1px solid #2a2a2a; border-radius: 8px; padding: 16px; }
.metric-value { font-size: 24px; font-weight: 700; color: #fff; margin-bottom: 4px; }
.metric-label { font-size: 11px; color: #888; text-transform: uppercase; letter-spacing: 0.5px; }

/* Empty state */
.empty { text-align: center; padding: 60px 20px; color: #555; }
.empty h3 { margin-bottom: 8px; color: #666; }
</style>
</head>
<body>

<div class="sidebar">
  <div class="sidebar-header">📊 Task Traces</div>
  <div class="task-list" id="task-list">
    <div style="padding:20px;color:#555;font-size:13px">Loading...</div>
  </div>
</div>

<div class="main">
  <div class="main-header">
    <h2 id="main-title">Select a task to explore</h2>
    <div class="tab-bar">
      <button class="tab active" onclick="showTab('spans')">Spans</button>
      <button class="tab" onclick="showTab('metrics')">Metrics</button>
      <button class="tab" onclick="showTab('replay')">Replay</button>
    </div>
  </div>
  <div class="main-content" id="main-content">
    <div class="empty">
      <h3>No task selected</h3>
      <p>Select a task from the sidebar to explore its trace</p>
    </div>
  </div>
</div>

<script>
let currentTaskId = null;
let currentTab = 'spans';
let expandedSpans = new Set();

// Check for task_id in URL
const urlParams = new URLSearchParams(window.location.search);
const urlTaskId = urlParams.get('task_id');

async function loadTasks() {
  const res = await fetch('/traces');
  const data = await res.json();
  const list = document.getElementById('task-list');

  if (!data.traces.length) {
    list.innerHTML = '<div style="padding:20px;color:#555;font-size:13px">No traces yet.<br>Run a task first.</div>';
    return;
  }

  list.innerHTML = data.traces.map(t => `
    <div class="task-item ${t.task_id === currentTaskId ? 'active' : ''}"
         onclick="selectTask('${t.task_id}')">
      <div class="task-req">${t.original_request || 'Unknown request'}</div>
      <div class="task-meta">
        <span><span class="status-dot status-${t.status}"></span>${t.status}</span>
        <span>${t.subtask_count || 0} subtasks</span>
        <span>${t.total_duration_ms ? (t.total_duration_ms/1000).toFixed(1)+'s' : '–'}</span>
        <span>${t.error_count ? '⚠ '+t.error_count+' errors' : ''}</span>
      </div>
    </div>
  `).join('');

  // Auto-select URL task or first task
  if (urlTaskId && !currentTaskId) {
    selectTask(urlTaskId);
  } else if (data.traces.length && !currentTaskId) {
    selectTask(data.traces[0].task_id);
  }
}

async function selectTask(taskId) {
  currentTaskId = taskId;
  document.getElementById('main-title').textContent = 'Loading trace...';
  await loadTasks(); // Refresh sidebar selection
  showTab(currentTab);
}

async function showTab(tab) {
  currentTab = tab;
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab')[['spans','metrics','replay'].indexOf(tab)].classList.add('active');

  if (!currentTaskId) return;

  if (tab === 'spans')   await renderSpans();
  if (tab === 'metrics') await renderMetrics();
  if (tab === 'replay')  await renderReplay();
}

async function renderSpans() {
  const res = await fetch(`/traces/${currentTaskId}`);
  const trace = await res.json();
  document.getElementById('main-title').textContent = trace.original_request?.slice(0,60) || currentTaskId;

  const spans = trace.spans || [];
  const content = document.getElementById('main-content');

  if (!spans.length) {
    content.innerHTML = '<div class="empty"><h3>No spans recorded</h3><p>Spans are recorded during task execution</p></div>';
    return;
  }

  // Build tree structure
  const byId = {};
  spans.forEach(s => byId[s.span_id] = s);
  const roots = spans.filter(s => !s.parent_id);
  const children = {};
  spans.forEach(s => {
    if (s.parent_id) {
      if (!children[s.parent_id]) children[s.parent_id] = [];
      children[s.parent_id].push(s);
    }
  });

  function renderSpan(span, depth) {
    const isExpanded = expandedSpans.has(span.span_id);
    const hasChildren = children[span.span_id]?.length > 0;
    const attrs = span.attributes || {};
    const attrRows = Object.entries(attrs).map(([k,v]) =>
      `<div class="attr-key">${k}</div><div class="attr-val">${JSON.stringify(v)}</div>`
    ).join('');

    const childHtml = hasChildren
      ? (children[span.span_id] || []).map(c => renderSpan(c, depth+1)).join('')
      : '';

    return `
      <div class="span-row" style="padding-left: ${depth*20}px">
        <div class="span-card ${isExpanded ? 'expanded' : ''}" onclick="toggleSpan('${span.span_id}')">
          <div class="span-header">
            <span class="span-name">${span.name}</span>
            <span class="span-badge badge-${span.status}">${span.status}</span>
            <span class="span-duration">${span.duration_ms != null ? span.duration_ms+'ms' : '–'}</span>
            <span class="span-agent">${span.agent}</span>
          </div>
          ${span.error ? `<div style="color:#fca5a5;font-size:12px;margin-top:6px">⚠ ${span.error}</div>` : ''}
          <div class="span-detail ${isExpanded ? 'open' : ''}" id="detail-${span.span_id}">
            <div class="attr-grid">${attrRows}</div>
          </div>
        </div>
      </div>
      ${childHtml}
    `;
  }

  content.innerHTML = `<div class="span-tree">${spans.map(s => renderSpan(s, 0)).join('')}</div>`;
}

function toggleSpan(spanId) {
  if (expandedSpans.has(spanId)) {
    expandedSpans.delete(spanId);
  } else {
    expandedSpans.add(spanId);
  }
  renderSpans();
}

async function renderMetrics() {
  const [traceRes, costRes] = await Promise.all([
    fetch(`/traces/${currentTaskId}`),
    fetch(`/traces/${currentTaskId}/cost`),
  ]);
  const trace = await traceRes.json();
  const cost  = await costRes.json();
  const m = trace.metrics || {};
  const summary = cost.summary || {};
  const content = document.getElementById('main-content');

  content.innerHTML = `
    <div class="metrics-grid">
      <div class="metric-card">
        <div class="metric-value">${m.total_llm_calls || 0}</div>
        <div class="metric-label">LLM Calls</div>
      </div>
      <div class="metric-card">
        <div class="metric-value">${m.total_tool_calls || 0}</div>
        <div class="metric-label">Tool Calls</div>
      </div>
      <div class="metric-card">
        <div class="metric-value">${m.subtask_count || 0}</div>
        <div class="metric-label">Subtasks</div>
      </div>
      <div class="metric-card">
        <div class="metric-value">${m.total_tokens_used?.toLocaleString() || 0}</div>
        <div class="metric-label">Tokens Used</div>
      </div>
      <div class="metric-card">
        <div class="metric-value">$${(m.total_cost_usd || 0).toFixed(4)}</div>
        <div class="metric-label">Total Cost</div>
      </div>
      <div class="metric-card">
        <div class="metric-value">${trace.total_duration_ms ? (trace.total_duration_ms/1000).toFixed(1)+'s' : '–'}</div>
        <div class="metric-label">Wall-clock Time</div>
      </div>
      <div class="metric-card">
        <div class="metric-value">${m.escalation_count || 0}</div>
        <div class="metric-label">Escalations</div>
      </div>
      <div class="metric-card">
        <div class="metric-value">${m.escalation_wait_ms ? (m.escalation_wait_ms/1000).toFixed(0)+'s' : '–'}</div>
        <div class="metric-label">Human Review Time</div>
      </div>
      <div class="metric-card">
        <div class="metric-value">${m.error_count || 0}</div>
        <div class="metric-label">Errors</div>
      </div>
    </div>

    <div style="margin-bottom:16px">
      <div style="font-size:13px;color:#888;margin-bottom:8px">Cost by Agent</div>
      ${Object.entries(cost.cost_by_agent || {}).map(([agent, cost_usd]) => `
        <div style="display:flex;justify-content:space-between;padding:6px 10px;background:#1a1a1a;border-radius:4px;margin-bottom:4px;font-size:13px">
          <span>${agent}</span><span style="color:#60a5fa">$${cost_usd.toFixed(6)}</span>
        </div>
      `).join('') || '<div style="color:#555;font-size:13px">No LLM calls tracked yet</div>'}
    </div>

    <div>
      <div style="font-size:13px;color:#888;margin-bottom:8px">Tool Usage</div>
      ${Object.entries(cost.tool_usage || {}).map(([tool, count]) => `
        <div style="display:flex;justify-content:space-between;padding:6px 10px;background:#1a1a1a;border-radius:4px;margin-bottom:4px;font-size:13px">
          <span>${tool}</span><span style="color:#a78bfa">${count} calls</span>
        </div>
      `).join('') || '<div style="color:#555;font-size:13px">No tool calls tracked yet</div>'}
    </div>
  `;
}

async function renderReplay() {
  const res = await fetch(`/traces/${currentTaskId}/replay`);
  const data = await res.json();
  const content = document.getElementById('main-content');

  if (data.error) {
    content.innerHTML = `<div class="empty"><h3>${data.error}</h3></div>`;
    return;
  }

  content.innerHTML = `
    <div style="margin-bottom:16px">
      <div style="font-size:13px;color:#888;margin-bottom:12px">${data.total_steps} execution steps recorded</div>
      ${(data.steps || []).map(step => `
        <div style="display:flex;gap:12px;align-items:flex-start;margin-bottom:8px">
          <div style="font-size:12px;color:#555;min-width:50px;padding-top:10px">Step ${step.step}</div>
          <div style="flex:1;background:#1a1a1a;border:1px solid #2a2a2a;border-radius:6px;padding:10px 14px">
            <div style="font-size:13px;font-weight:500;margin-bottom:4px">${step.node_name}</div>
            <div style="font-size:11px;color:#666;display:flex;gap:12px">
              <span>${step.subtasks_complete}/${step.subtasks_total} subtasks done</span>
              ${step.error_count ? `<span style="color:#ef4444">⚠ ${step.error_count} errors</span>` : ''}
              ${step.escalation_required ? '<span style="color:#a78bfa">⚡ escalation pending</span>' : ''}
            </div>
          </div>
          <button onclick="replayFrom(${step.step})"
                  style="padding:6px 12px;background:#1e3a5f;border:none;border-radius:4px;color:#60a5fa;font-size:12px;cursor:pointer;white-space:nowrap">
            ↺ Replay from here
          </button>
        </div>
      `).join('')}
    </div>
  `;
}

async function replayFrom(step) {
  if (!confirm(`Replay task from step ${step}? This will re-run agents from this point.`)) return;
  const res = await fetch(`/traces/${currentTaskId}/replay`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({from_step: step, modifications: {}})
  });
  const result = await res.json();
  alert(`Replay started!\nNew task ID: ${result.replay_task_id}\nStatus: ${result.status}`);
  await loadTasks();
}

loadTasks();
setInterval(loadTasks, 5000);
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────
# HITL ROUTES (Phase 3, unchanged)
# ─────────────────────────────────────────────

@app.get("/hitl/escalations")
def list_escalations():
    from hitl.queue import approval_queue
    return {"pending": approval_queue.get_pending_escalations(),
            "queue_depth": approval_queue.get_queue_depth()}

@app.get("/hitl/escalations/{escalation_id}")
def get_escalation(escalation_id: str):
    from hitl.queue import approval_queue
    esc = approval_queue.get_escalation(escalation_id)
    if not esc:
        raise HTTPException(status_code=404, detail="Not found")
    return esc

@app.post("/hitl/escalations/{escalation_id}/decide")
def submit_decision(escalation_id: str, req: DecisionRequest):
    from hitl.queue import approval_queue
    esc = approval_queue.get_escalation(escalation_id)
    if not esc:
        raise HTTPException(status_code=404, detail="Not found")
    if esc.get("status") == "decided":
        raise HTTPException(status_code=400, detail="Already decided")
    try:
        decision = approval_queue.submit_decision(
            escalation_id, req.action, req.reviewer_id,
            req.note, req.modified_plan, req.human_output
        )
        return {"message": "Decision submitted", "decision": decision}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/review", response_class=HTMLResponse)
def review_ui():
    from api.review_ui import REVIEW_UI_HTML
    return HTMLResponse(content=REVIEW_UI_HTML)

# ─────────────────────────────────────────────
# MEMORY + TOOLS ROUTES (Phase 2, unchanged)
# ─────────────────────────────────────────────

@app.get("/users/{user_id}/memories")
def get_user_memories(user_id: str):
    from memory.manager import memory_manager
    return memory_manager.get_user_memory_dashboard(user_id)

@app.delete("/users/{user_id}/memories")
def delete_user_memories(user_id: str):
    from memory.manager import memory_manager
    return memory_manager.delete_user_data(user_id)

@app.post("/memory/maintenance")
def run_memory_maintenance(stale_days: int = 90):
    from memory.manager import memory_manager
    return memory_manager.run_maintenance(stale_days=stale_days)

@app.get("/tools")
def list_tools():
    from tools.registry import registry
    return {"tools": [
        {"name": t.name, "description": t.description,
         "allowed_agents": t.allowed_agents, "rate_limit_per_minute": t.rate_limit_per_minute}
        for t in registry._tools.values()
    ]}