# Review UI HTML — imported by main.py
REVIEW_UI_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Agent Orchestration — Human Review</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
               background: #0f0f0f; color: #e0e0e0; min-height: 100vh; }
        header { background: #1a1a2e; padding: 16px 24px; border-bottom: 1px solid #333;
                 display: flex; align-items: center; gap: 12px; }
        header h1 { font-size: 18px; color: #fff; }
        .badge { background: #e74c3c; color: white; padding: 2px 8px;
                 border-radius: 12px; font-size: 12px; font-weight: bold; }
        .container { max-width: 960px; margin: 24px auto; padding: 0 24px; }
        .empty { text-align: center; padding: 48px; color: #555;
                 border: 1px dashed #333; border-radius: 8px; }
        .card { background: #1a1a1a; border: 1px solid #333; border-radius: 8px;
                margin-bottom: 12px; overflow: hidden; }
        .card-header { padding: 16px; display: flex; justify-content: space-between;
                       align-items: flex-start; cursor: pointer; }
        .card-header:hover { background: #222; }
        .card-title { font-weight: 600; margin-bottom: 4px; }
        .card-meta { font-size: 12px; color: #777; }
        .level-badge { padding: 3px 10px; border-radius: 4px; font-size: 11px;
                       font-weight: bold; text-transform: uppercase; }
        .level-approve_plan   { background: #c0392b22; color: #e74c3c; border: 1px solid #c0392b55; }
        .level-approve_action { background: #e67e2222; color: #e67e22; border: 1px solid #e67e2255; }
        .card-body { padding: 16px; border-top: 1px solid #2a2a2a; display: none; }
        .card-body.open { display: block; }
        .field-label { font-size: 11px; color: #777; text-transform: uppercase;
                       letter-spacing: 0.5px; margin-bottom: 6px; }
        .actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 16px; }
        .btn { padding: 8px 16px; border: none; border-radius: 6px; font-size: 14px;
               cursor: pointer; font-weight: 500; }
        .btn-approve  { background: #27ae60; color: white; }
        .btn-reject   { background: #c0392b; color: white; }
        .btn-takeover { background: #8e44ad; color: white; }
        .note-input { width: 100%; background: #111; border: 1px solid #333;
                      border-radius: 4px; padding: 8px 12px; color: #e0e0e0;
                      font-size: 14px; resize: vertical; margin-top: 8px; }
        .decided-label { color: #27ae60; font-size: 12px; margin-top: 8px; }
    </style>
</head>
<body>
<header>
    <h1>🤖 Human Review Queue</h1>
    <span style="margin-left:auto;font-size:12px;color:#666" id="last-refresh"></span>
</header>
<div class="container">
    <div id="escalation-list"><div class="empty">Loading...</div></div>
</div>
<script>
let openCards = new Set();
let decidedCards = new Set();

async function load() {
    const res = await fetch('/hitl/escalations');
    const data = await res.json();
    render(data.pending || []);
    document.getElementById('last-refresh').textContent = 'Refreshed: ' + new Date().toLocaleTimeString();
}

function render(items) {
    const list = document.getElementById('escalation-list');
    if (!items.length) {
        list.innerHTML = '<div class="empty">✅ No pending escalations</div>';
        return;
    }
    list.innerHTML = items.map(e => `
        <div class="card">
            <div class="card-header" onclick="toggle('${e.escalation_id}')">
                <div>
                    <div class="card-title">${e.original_request}</div>
                    <div class="card-meta">Task: ${e.task_id} · Trigger: ${e.trigger_name} · ${new Date(e.created_at).toLocaleTimeString()}</div>
                    <div class="card-meta" style="color:#e67e22;margin-top:4px">${e.trigger_reason}</div>
                </div>
                <span class="level-badge level-${e.escalation_level}">${e.escalation_level.replace('_',' ')}</span>
            </div>
            <div class="card-body ${openCards.has(e.escalation_id)?'open':''}" id="body-${e.escalation_id}">
                <div class="field-label">Reviewer Note</div>
                <textarea class="note-input" id="note-${e.escalation_id}" rows="2" placeholder="Optional note..."></textarea>
                <div class="actions ${decidedCards.has(e.escalation_id)?'decided':''}">
                    <button class="btn btn-approve" onclick="decide('${e.escalation_id}','approved')">✓ Approve</button>
                    <button class="btn btn-reject"  onclick="decide('${e.escalation_id}','rejected')">✗ Reject</button>
                    <button class="btn btn-takeover" onclick="takeOver('${e.escalation_id}')">👤 Take Over</button>
                </div>
                ${decidedCards.has(e.escalation_id) ? '<div class="decided-label">✅ Decision submitted</div>' : ''}
            </div>
        </div>
    `).join('');
}

function toggle(id) {
    if (openCards.has(id)) openCards.delete(id); else openCards.add(id);
    load();
}

async function decide(id, action, humanOutput) {
    const note = document.getElementById('note-'+id)?.value || '';
    const res = await fetch('/hitl/escalations/'+id+'/decide', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({action, reviewer_id:'human_reviewer', note, human_output: humanOutput||null})
    });
    if (res.ok) { decidedCards.add(id); load(); }
    else { const e = await res.json(); alert(e.detail); }
}

function takeOver(id) {
    const output = prompt('Provide your output:');
    if (output !== null) decide(id, 'taken_over', output);
}

load();
setInterval(load, 3000);
</script>
</body>
</html>
"""