"""Lightweight local FastAPI + single-page HTML interactive demo for PulseGate."""

from __future__ import annotations

import time
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from pulsegate.funnel import EventDigestWorkbench, L1NoiseFilter, L2RuleAndWindowLayer
from pulsegate.live_telemetry import build_live_metric_signals
from pulsegate.llm import (
    MODEL_PROFILES,
    BudgetExceededError,
    BudgetGuard,
    DeterministicMockBackend,
    LLMBackend,
    OpenAICompatibleBackend,
)
from pulsegate.pipeline import RunMode, run_benchmark_mode
from pulsegate.replay import generate_benchmark_scenario
from pulsegate.rules import NaturalLanguageRuleCompiler, RuleAction, RuleManager
from pulsegate.schema import Modality, PriorityHint, ProactiveAlert, RawSignal


class ChatInput(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)


class IngestInput(BaseModel):
    source: str = "im.casual_group"
    modality: Modality = Modality.CHAT
    wall_hour: int = Field(default=14, ge=0, le=23)
    payload: dict[str, Any] = Field(default_factory=dict)


class ReplayInput(BaseModel):
    concurrency: int = Field(default=1, ge=1, le=2)


class BackendSwitchInput(BaseModel):
    profile: str = Field(..., description="mock | deepseek-flash | hy4-flash | qwen4-max | local")


class DemoState:
    """In-memory state backing the local interactive PulseGate demo."""

    def __init__(self) -> None:
        self.rule_manager = RuleManager()
        self.l1 = L1NoiseFilter(rule_manager=self.rule_manager)
        self.l2 = L2RuleAndWindowLayer(self.rule_manager)
        self.workbench = EventDigestWorkbench()
        self.mock_backend = DeterministicMockBackend(latency_scale=0.05)
        self.active_profile: str = "mock"
        self.web_budget_guard = BudgetGuard(
            max_calls=20,
            max_cost_cny=0.5,
            checkpoint_path="eval_outputs/web_live_calls.jsonl",
        )
        self.active_backend: LLMBackend = self.mock_backend
        self.event_feed: list[dict[str, Any]] = []
        self.alerts: list[ProactiveAlert] = []
        self.chat_log: list[dict[str, Any]] = []
        self.last_replay_comparison: dict[str, Any] | None = None
        self.last_host_snapshot: dict[str, Any] | None = None
        self._seq: int = 0
        self._alert_seq: int = 0

    def switch_backend(self, profile: str) -> dict[str, Any]:
        if profile == "mock":
            self.active_profile = "mock"
            self.active_backend = self.mock_backend
            return {"ok": True, "profile": "mock", "message": "Switched to 0-CNY Offline Deterministic Mock."}
        if profile not in MODEL_PROFILES:
            return {"ok": False, "profile": self.active_profile, "message": f"Unknown profile: {profile}"}
        candidate = OpenAICompatibleBackend(profile_name=profile, budget_guard=self.web_budget_guard)
        if profile != "local" and not candidate._api_key:  # noqa: SLF001
            return {
                "ok": False,
                "profile": self.active_profile,
                "message": f"Missing {candidate.profile.api_key_env} in environment/.env; staying on {self.active_profile}.",
            }
        self.active_profile = profile
        self.active_backend = candidate
        return {
            "ok": True,
            "profile": profile,
            "message": f"Switched to live OpenAI-compatible backend '{profile}' (guarded: max 20 calls / 0.50 CNY).",
        }

    def ingest_signal(self, sig: RawSignal) -> dict[str, Any]:
        ev = self.l1.process(sig)
        if ev is None:
            self.event_feed.append(
                {
                    "signal_id": sig.signal_id,
                    "source": sig.source,
                    "modality": sig.modality.value,
                    "outcome": "dropped_l1",
                    "summary": f"Filtered at L1 zero-token adapter ({sig.payload})",
                }
            )
            return {"signal_id": sig.signal_id, "outcome": "dropped_l1", "alert": None}

        route = self.l2.process(ev)
        outcome_str = "deduped_l2" if route.deduped_l2 else route.decision.action.value
        self.event_feed.append(
            {
                "signal_id": sig.signal_id,
                "source": ev.source,
                "modality": ev.modality.value,
                "outcome": outcome_str,
                "summary": ev.summary,
            }
        )
        alert_obj: dict[str, Any] | None = None
        if not route.deduped_l2 and route.decision.action == RuleAction.NOTIFY_NOW:
            self._alert_seq += 1
            alert = ProactiveAlert(
                alert_id=f"wal-{self._alert_seq:04d}",
                event_id=ev.event_id,
                ts=ev.ts,
                source=ev.source,
                modality=ev.modality,
                priority=PriorityHint.P0,
                title=f"Urgent ({route.decision.rule_id})",
                message=ev.summary,
                rule_id=route.decision.rule_id,
            )
            self.alerts.append(alert)
            self.workbench.add_alert({"priority": "P0", "source": ev.source, "title": alert.title})
            alert_obj = alert.model_dump(mode="json")

        return {"signal_id": sig.signal_id, "outcome": outcome_str, "rule_id": route.decision.rule_id, "alert": alert_obj}

    def status_dict(self) -> dict[str, Any]:
        return {
            "service": "pulsegate-demo",
            "active_backend": self.active_profile,
            "available_backends": ["mock", "deepseek-flash", "hy4-flash", "local"],
            "web_budget": self.web_budget_guard.summary(),
            "rule_version": self.rule_manager.current.version,
            "rule_note": self.rule_manager.current.note,
            "rules": [r.model_dump(mode="json") for r in sorted(self.rule_manager.current.rules, key=lambda x: x.priority)],
            "metric_thresholds": self.rule_manager.current.metric_thresholds,
            "history_depth": len(self.rule_manager.history),
            "l1_stats": self.l1.stats(),
            "l2_stats": self.l2.stats(),
            "alerts": [a.model_dump(mode="json") for a in self.alerts[-15:]][::-1],
            "event_feed": self.event_feed[-30:][::-1],
            "chat_log": self.chat_log[-20:],
            "last_replay_comparison": self.last_replay_comparison,
            "last_host_snapshot": self.last_host_snapshot,
        }


state = DemoState()
app = FastAPI(title="PulseGate Demo", version="0.1.0")


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PulseGate — Low-Concurrency Multimodal Personal Agent Demo</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f1f5f9;
    --muted: #94a3b8; --accent: #38bdf8; --green: #22c55e; --red: #ef4444; --amber: #f59e0b; --purple: #a855f7;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 14px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; background: #0b1220; }
  header h1 { margin: 0; font-size: 20px; }
  header span { color: var(--muted); font-size: 13px; }
  .toolbar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  select { background: #1e293b; color: var(--text); border: 1px solid var(--border); padding: 7px 10px; border-radius: 6px; font-size: 13px; }
  button { background: var(--accent); color: #0b1220; border: none; padding: 8px 13px; border-radius: 6px; font-weight: 600; cursor: pointer; font-size: 12.5px; }
  button.secondary { background: #334155; color: var(--text); }
  button.emerald { background: #10b981; color: #052e16; }
  button:disabled { opacity: 0.5; cursor: wait; }
  .container { max-width: 1360px; margin: 0 auto; padding: 18px 24px; display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; }
  .stats-row { grid-column: 1 / -1; display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; }
  .stat-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .stat-card .label { color: var(--muted); font-size: 12px; }
  .stat-card .val { font-size: 22px; font-weight: 700; margin-top: 4px; color: var(--accent); }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
  .card h2 { margin: 0; font-size: 15px; display: flex; justify-content: space-between; align-items: center; }
  .scroll-box { max-height: 270px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .b-p0, .b-notify_now { background: rgba(239,68,68,0.2); color: #fca5a5; border: 1px solid #ef4444; }
  .b-dropped_l1, .b-ignore { background: rgba(148,163,184,0.18); color: #cbd5e1; }
  .b-digest_later { background: rgba(56,189,248,0.18); color: #7dd3fc; }
  .b-log_only { background: rgba(245,158,11,0.18); color: #fcd34d; }
  .item { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; font-size: 13px; }
  .item .meta { color: var(--muted); font-size: 11px; margin-bottom: 3px; display: flex; justify-content: space-between; }
  .chat-form { display: flex; gap: 8px; }
  input[type=text] { flex: 1; background: #0f172a; border: 1px solid var(--border); color: var(--text); padding: 9px 12px; border-radius: 6px; font-size: 13px; }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip { background: #0f172a; border: 1px solid #475569; color: #cbd5e1; font-size: 11px; padding: 4px 8px; border-radius: 999px; cursor: pointer; }
  .chip:hover { border-color: var(--accent); color: var(--accent); }
  .notice { grid-column: 1 / -1; background: #0b1220; border: 1px solid var(--border); border-radius: 8px; padding: 8px 14px; font-size: 12.5px; color: var(--muted); display: flex; justify-content: space-between; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); }
</style>
</head>
<body>
<header>
  <div>
    <h1>PulseGate Live Console</h1>
    <span>Four-Layer Multimodal Funnel · Preemptive Scheduler (concurrency=1~2) · Hot NL Rule Engine</span>
  </div>
  <div class="toolbar">
    <select id="backendSelect" onchange="switchBackend(this.value)" title="Choose Chat LLM Backend">
      <option value="mock">Model: Offline Mock (0 CNY)</option>
      <option value="deepseek-flash">Model: DeepSeek Flash (Live)</option>
      <option value="hy4-flash">Model: HY4 Flash (Live)</option>
      <option value="local">Model: Local Ollama/vLLM</option>
    </select>
    <button id="btnReplay" onclick="runReplay()">▶ Run Replay Comparison</button>
    <button class="emerald" onclick="sampleHostTelemetry()">🖥 Sample Real Host Metrics</button>
    <button class="secondary" onclick="injectSample('urgent')">+ P0 Urgent</button>
    <button class="secondary" onclick="injectSample('noise')">+ Storm Noise</button>
  </div>
</header>

<div class="container">
  <div class="notice">
    <span id="backendBanner">Active Chat Backend: Offline Mock (0 CNY)</span>
    <span id="hostBanner">Real Host Telemetry: click "Sample Real Host Metrics" to sample live CPU / Memory / Battery</span>
  </div>

  <div class="stats-row">
    <div class="stat-card"><div class="label">Signals Received (L1)</div><div class="val" id="stRecv">0</div></div>
    <div class="stat-card"><div class="label">L1 Zero-Token Dropped</div><div class="val" id="stL1Drop" style="color:var(--green)">0</div></div>
    <div class="stat-card"><div class="label">L2 Ignored / Batched</div><div class="val" id="stL2">0 / 0</div></div>
    <div class="stat-card"><div class="label">Active Rule Version</div><div class="val" id="stRuleV" style="color:var(--purple)">v1</div></div>
    <div class="stat-card"><div class="label">Last Replay Token Saved</div><div class="val" id="stSaved" style="color:var(--green)">—</div></div>
  </div>

  <div class="card">
    <h2>💬 Lane 0 User Chat &amp; Natural-Language Rule Editor</h2>
    <div class="chips">
      <span class="chip" onclick="sendChat('下午屏蔽闲聊群，但提到上线或故障立刻提醒')">下午屏蔽闲聊群，但提到上线或故障立刻提醒</span>
      <span class="chip" onclick="sendChat('把内存告警阈值调到 90%')">把内存告警阈值调到 90%</span>
      <span class="chip" onclick="sendChat('恢复默认规则')">恢复默认规则</span>
      <span class="chip" onclick="sendChat('用一句话总结我现在最需要关注什么？')">总结当前高优事项</span>
    </div>
    <div class="scroll-box" id="chatBox"></div>
    <form class="chat-form" onsubmit="event.preventDefault(); submitChat();">
      <input type="text" id="chatInput" placeholder="输入对话或自然语言规则（如：下午屏蔽闲聊群，但提到故障立刻提醒）..." />
      <button type="submit">Send</button>
    </form>
  </div>

  <div class="card">
    <h2>
      <span>⚙️ Active L1/L2 Routing Rules (<span id="ruleMeta">v1</span>)</span>
      <span>
        <button class="secondary" onclick="rollbackRules()">↩ Rollback</button>
        <button class="secondary" onclick="resetRules()">Reset</button>
      </span>
    </h2>
    <div id="thresholdLine" style="font-size:12px;color:var(--muted)"></div>
    <div class="scroll-box" id="rulesBox"></div>
  </div>

  <div class="card">
    <h2>🚨 Proactive Alerts (Lane 1)</h2>
    <div class="scroll-box" id="alertsBox"></div>
  </div>

  <div class="card">
    <h2>📡 Multimodal Event Funnel Stream</h2>
    <div class="scroll-box" id="feedBox"></div>
  </div>

  <div class="card" style="grid-column: 1 / -1;">
    <h2>📊 Direct-Push vs PulseGate Replay Benchmark Summary</h2>
    <div id="replaySummary" style="color:var(--muted);font-size:13px">Click "Run Replay Comparison" above to benchmark Direct-Push vs PulseGate on 240+ multimodal signals.</div>
  </div>
</div>

<script>
async function refreshStatus() {
  const res = await fetch('/api/status');
  const d = await res.json();
  document.getElementById('backendSelect').value = d.active_backend;
  const b = d.web_budget;
  document.getElementById('backendBanner').textContent =
    `Active Chat Backend: ${d.active_backend} | Live Web Budget: ${b.calls_made}/${b.max_calls} calls, ${b.spent_cny.toFixed(4)}/${b.max_cost_cny.toFixed(2)} CNY`;

  if (d.last_host_snapshot) {
    const m = d.last_host_snapshot.metrics;
    const parts = Object.entries(m).map(([k, v]) => `${k}=${v}%`).join(', ');
    document.getElementById('hostBanner').textContent = `Real Host (${d.last_host_snapshot.platform}): ${parts}`;
  }

  document.getElementById('stRecv').textContent = d.l1_stats.received;
  document.getElementById('stL1Drop').textContent = `${d.l1_stats.dropped_l1} (${(d.l1_stats.drop_rate*100).toFixed(0)}%)`;
  document.getElementById('stL2').textContent = `${d.l2_stats.ignored} / ${d.l2_stats.buffered_digest}`;
  document.getElementById('stRuleV').textContent = `v${d.rule_version}`;
  document.getElementById('ruleMeta').textContent = `v${d.rule_version} · ${d.rule_note}`;
  const th = Object.entries(d.metric_thresholds).map(([k,v]) => `${k}: warn=${v.warn}%, crit=${v.critical}%`).join(' | ');
  document.getElementById('thresholdLine').textContent = `L1 Metric Thresholds: ${th}`;

  document.getElementById('rulesBox').innerHTML = d.rules.map(r => `
    <div class="item">
      <div class="meta"><span><strong>${r.rule_id}</strong> (prio ${r.priority})</span><span class="badge b-${r.action}">${r.action}</span></div>
      <div>${r.description}</div>
    </div>`).join('');

  document.getElementById('alertsBox').innerHTML = d.alerts.length ? d.alerts.map(a => `
    <div class="item">
      <div class="meta"><span>${a.source} · ${a.modality}</span><span class="badge b-p0">${a.priority}</span></div>
      <div><strong>${a.title}</strong> — ${a.message}</div>
    </div>`).join('') : '<div style="color:var(--muted);font-size:13px">No active urgent alerts yet.</div>';

  document.getElementById('feedBox').innerHTML = d.event_feed.length ? d.event_feed.map(e => `
    <div class="item">
      <div class="meta"><span>${e.source} · ${e.modality}</span><span class="badge b-${e.outcome}">${e.outcome}</span></div>
      <div>${e.summary}</div>
    </div>`).join('') : '<div style="color:var(--muted);font-size:13px">No events ingested yet.</div>';

  document.getElementById('chatBox').innerHTML = d.chat_log.length ? d.chat_log.map(c => `
    <div class="item">
      <div class="meta"><span>User (${c.backend || 'mock'})</span><span>${c.rule_updated ? '⚡ Hot Rule Updated' : 'Lane 0 Chat'}</span></div>
      <div style="margin-bottom:4px">${c.user}</div>
      <div style="color:var(--accent)">→ ${c.assistant}</div>
    </div>`).join('') : '<div style="color:var(--muted);font-size:13px">Try clicking a sample rule chip above or switching to DeepSeek Flash for live replies.</div>';

  if (d.last_replay_comparison) {
    const r = d.last_replay_comparison;
    document.getElementById('stSaved').textContent = `-${r.token_reduction_pct.toFixed(1)}%`;
    document.getElementById('replaySummary').innerHTML = `
      <table>
        <thead><tr><th>Mode</th><th>LLM Calls</th><th>Total Tokens</th><th>Chat P95 Wait (ms)</th><th>P0 Recall</th><th>False Alarm Rate</th></tr></thead>
        <tbody>
          <tr><td>Direct-Push (Baseline)</td><td>${r.direct_push.llm_calls}</td><td>${r.direct_push.total_tokens.toLocaleString()}</td><td>${r.direct_push.chat_wait_p95_ms.toFixed(1)}</td><td>${(r.direct_push.urgent_recall*100).toFixed(1)}%</td><td>${(r.direct_push.false_alarm_rate*100).toFixed(2)}%</td></tr>
          <tr><td><strong>PulseGate Full</strong></td><td><strong>${r.pulsegate_full.llm_calls}</strong></td><td><strong>${r.pulsegate_full.total_tokens.toLocaleString()} (-${r.token_reduction_pct.toFixed(1)}%)</strong></td><td><strong>${r.pulsegate_full.chat_wait_p95_ms.toFixed(1)} (-${r.chat_wait_reduction_pct.toFixed(1)}%)</strong></td><td><strong>${(r.pulsegate_full.urgent_recall*100).toFixed(1)}%</strong></td><td><strong>${(r.pulsegate_full.false_alarm_rate*100).toFixed(2)}%</strong></td></tr>
        </tbody>
      </table>`;
  }
}

async function switchBackend(profile) {
  const res = await fetch('/api/backend', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({profile}) });
  const data = await res.json();
  if (!data.ok) { alert(data.message); }
  await refreshStatus();
}
async function sendChat(msg) {
  await fetch('/api/chat', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({message: msg}) });
  await refreshStatus();
}
function submitChat() {
  const el = document.getElementById('chatInput');
  if (!el.value.trim()) return;
  const val = el.value.trim();
  el.value = '';
  sendChat(val);
}
async function rollbackRules() { await fetch('/api/rules/rollback', {method:'POST'}); await refreshStatus(); }
async function resetRules() { await fetch('/api/rules/reset', {method:'POST'}); await refreshStatus(); }
async function sampleHostTelemetry() {
  await fetch('/api/ingest/live-system', {method:'POST'});
  await refreshStatus();
}
async function injectSample(kind) {
  const body = kind === 'urgent'
    ? {source:'im.casual_group', modality:'chat', wall_hour:14, payload:{channel:'casual_group', sender:'oncall', text:'紧急：生产上线故障，请立刻介入'}}
    : {source:'im.casual_group', modality:'chat', wall_hour:14, payload:{channel:'casual_group', sender:'u1', text:'+1'}};
  await fetch('/api/ingest', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  await refreshStatus();
}
async function runReplay() {
  const btn = document.getElementById('btnReplay');
  btn.disabled = true; btn.textContent = 'Running replay...';
  try {
    await fetch('/api/replay', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({concurrency:1})});
  } finally {
    btn.disabled = false; btn.textContent = '▶ Run Replay Comparison';
  }
  await refreshStatus();
}
refreshStatus();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return DASHBOARD_HTML


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    return state.status_dict()


@app.post("/api/backend")
async def api_switch_backend(req: BackendSwitchInput) -> dict[str, Any]:
    return state.switch_backend(req.profile)


@app.post("/api/chat")
async def api_chat(req: ChatInput) -> dict[str, Any]:
    msg = req.message.strip()
    if NaturalLanguageRuleCompiler.looks_like_rule_command(msg):
        if state.active_profile != "mock":
            try:
                upd, _ = await NaturalLanguageRuleCompiler.compile_with_llm_async(
                    msg, state.rule_manager, state.active_backend
                )
            except (BudgetExceededError, RuntimeError):
                upd = NaturalLanguageRuleCompiler.compile_and_apply(msg, state.rule_manager)
        else:
            upd = NaturalLanguageRuleCompiler.compile_and_apply(msg, state.rule_manager)

        if upd.matched:
            entry = {
                "user": msg,
                "assistant": upd.summary,
                "rule_updated": True,
                "version": upd.new_version,
                "backend": state.active_profile,
            }
            state.chat_log.append(entry)
            return {
                "reply": upd.summary,
                "rule_updated": True,
                "rule_version": upd.new_version,
                "applied_changes": upd.applied_changes,
                "backend": state.active_profile,
            }

    messages = state.workbench.build_chat_messages(msg)
    used_backend = state.active_profile
    try:
        res = await state.active_backend.complete(messages, max_tokens=160, tag="web_chat")
        reply_text = res.text
    except (BudgetExceededError, RuntimeError) as exc:
        fallback = await state.mock_backend.complete(messages, max_tokens=120, tag="web_chat_fallback")
        reply_text = f"[{exc} → fallback to mock] {fallback.text}"
        used_backend = "mock-fallback"

    state.workbench.add_chat_turn(msg, reply_text)
    state.chat_log.append({"user": msg, "assistant": reply_text, "rule_updated": False, "backend": used_backend})
    return {
        "reply": reply_text,
        "rule_updated": False,
        "rule_version": state.rule_manager.current.version,
        "backend": used_backend,
    }


@app.post("/api/rules/rollback")
async def api_rules_rollback() -> dict[str, Any]:
    prev = state.rule_manager.rollback()
    return {
        "rolled_back": prev is not None,
        "rule_version": state.rule_manager.current.version,
        "note": state.rule_manager.current.note,
    }


@app.post("/api/rules/reset")
async def api_rules_reset() -> dict[str, Any]:
    rs = state.rule_manager.reset_defaults()
    return {"rule_version": rs.version, "note": rs.note}


@app.post("/api/ingest")
async def api_ingest(req: IngestInput) -> dict[str, Any]:
    state._seq += 1
    sig = RawSignal(
        signal_id=f"web-{state._seq:04d}",
        ts=round(time.time(), 3),
        source=req.source,
        modality=req.modality,
        wall_hour=req.wall_hour,
        payload=req.payload,
    )
    return state.ingest_signal(sig)


@app.post("/api/ingest/live-system")
async def api_ingest_live_system() -> dict[str, Any]:
    """Sample real local host CPU / Memory / Battery telemetry and route through L1/L2."""
    snapshot, signals = build_live_metric_signals()
    state.last_host_snapshot = snapshot
    outcomes = [state.ingest_signal(sig) for sig in signals]
    return {"snapshot": snapshot, "outcomes": outcomes}


@app.post("/api/replay")
async def api_replay(req: ReplayInput | None = None) -> dict[str, Any]:
    concurrency = req.concurrency if req else 1
    bench = generate_benchmark_scenario(seed=42)
    dp_out = await run_benchmark_mode(
        bench,
        DeterministicMockBackend(latency_scale=0.18),
        mode=RunMode.DIRECT_PUSH,
        concurrency=concurrency,
        timeline_compress=0.0006,
    )
    pg_out = await run_benchmark_mode(
        bench,
        DeterministicMockBackend(latency_scale=0.18),
        mode=RunMode.PULSEGATE_FULL,
        concurrency=concurrency,
        rule_manager=state.rule_manager,
        timeline_compress=0.0006,
    )
    tok_red = round((1.0 - pg_out.metrics.total_tokens / max(1, dp_out.metrics.total_tokens)) * 100.0, 2)
    wait_red = round((1.0 - pg_out.metrics.chat_wait_p95_ms / max(0.01, dp_out.metrics.chat_wait_p95_ms)) * 100.0, 2)

    state.alerts.extend(pg_out.alerts)
    for al in pg_out.alerts[-10:]:
        state.event_feed.append(
            {
                "signal_id": al.event_id,
                "source": al.source,
                "modality": al.modality.value,
                "outcome": "notify_now",
                "summary": al.message,
            }
        )
    summary = {
        "concurrency": concurrency,
        "token_reduction_pct": tok_red,
        "chat_wait_reduction_pct": wait_red,
        "direct_push": dp_out.metrics.model_dump(mode="json"),
        "pulsegate_full": pg_out.metrics.model_dump(mode="json"),
    }
    state.last_replay_comparison = summary
    return summary
