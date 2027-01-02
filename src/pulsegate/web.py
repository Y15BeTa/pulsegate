"""Lightweight local FastAPI + single-page HTML interactive demo for PulseGate."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager, suppress
import os
import io
from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError

from pulsegate.funnel import EventDigestWorkbench, L1NoiseFilter, L2RuleAndWindowLayer
from pulsegate.live_telemetry import build_live_metric_signals
from pulsegate.live_audio import LocalWhisper, MAX_WAV_BYTES, validate_audio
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
from pulsegate.scheduler import Lane, PreemptiveScheduler, SchedulerBusyError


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


class ScheduledChatBackend(LLMBackend):
    """Route NL rule compiler calls through the same queue as regular chat."""
    name = "scheduled-web-chat"
    async def complete(self, messages, *, max_tokens=160, temperature=0.0, tag=""):
        result, _ = await state.complete(messages, max_tokens=max_tokens, tag=tag)
        return result


class DemoState:
    """In-memory state backing the local interactive PulseGate demo."""

    def __init__(self) -> None:
        self.rule_manager = RuleManager()
        self.rules_file = Path(os.environ["PULSEGATE_RULES_FILE"]).expanduser() if os.environ.get("PULSEGATE_RULES_FILE") else None
        if self.rules_file and self.rules_file.is_file():
            self.rule_manager.load_json(self.rules_file.read_text(encoding="utf-8"))
        self.l1 = L1NoiseFilter(rule_manager=self.rule_manager)
        self.l1.audio_adapter.rms_threshold = 0.015
        self.l1.audio_adapter.dbfs_threshold = -36.5
        self.l2 = L2RuleAndWindowLayer(self.rule_manager)
        self.workbench = EventDigestWorkbench()
        self.mock_backend = DeterministicMockBackend(latency_scale=0.05)
        self.active_profile: str = "mock"
        self.web_budget_guard = BudgetGuard(
            max_calls=20,
            max_cost_cny=0.5,
            checkpoint_path=None,  # user chat must not silently persist to disk
        )
        self.active_backend: LLMBackend = self.mock_backend
        self.event_feed = deque(maxlen=200)
        self.alerts = deque(maxlen=100)
        self.chat_log = deque(maxlen=50)
        self.last_replay_comparison: dict[str, Any] | None = None
        self.last_host_snapshot: dict[str, Any] | None = None
        self._seq: int = 0
        self._alert_seq: int = 0
        self.asr = LocalWhisper()
        self.last_audio: dict[str, Any] | None = None
        self.scheduler = PreemptiveScheduler(concurrency=int(os.environ.get("PULSEGATE_CONCURRENCY", "1")))
        self._loop = None
        self._ticker = None
        self._pending_digests = deque(maxlen=32)
        self.last_digest = None

    def save_rules(self) -> None:
        if self.rules_file is not None:
            self.rules_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.rules_file.with_suffix(".tmp")
            temporary.write_text(self.rule_manager.export_json(), encoding="utf-8")
            temporary.chmod(0o600)
            temporary.replace(self.rules_file)

    async def start(self) -> None:
        self._ensure_scheduler()
        await self.scheduler.start()
        if self._ticker is None or self._ticker.done():
            self._ticker = asyncio.create_task(self._digest_loop())

    def _ensure_scheduler(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            self.scheduler = PreemptiveScheduler(concurrency=self.scheduler.concurrency)
            self._loop = loop

    async def close(self) -> None:
        if self._ticker is not None:
            self._ticker.cancel()
            with suppress(asyncio.CancelledError):
                await self._ticker
        await self.scheduler.stop(drain=False)

    async def complete(self, messages, *, lane=Lane.USER_CHAT, max_tokens=160, tag="web_chat"):
        self._ensure_scheduler()
        backend = self.active_backend  # pin backend at admission time
        self._seq += 1
        return await self.scheduler.submit(
            task_id=f"web-llm-{self._seq}", lane=lane,
            coro_factory=lambda: backend.complete(messages, max_tokens=max_tokens, tag=tag),
            timeout_sec=50.0,
        )

    async def _digest_loop(self) -> None:
        while True:
            await asyncio.sleep(1)
            for entry in self.l2.flush_due(time.time()):
                self.workbench.add_digest(entry)
                self._pending_digests.append(entry)
            if self._pending_digests:
                entries = list(self._pending_digests)
                self._pending_digests.clear()
                try:
                    result, metric = await self.complete(self.workbench.build_digest_messages(entries), lane=Lane.PERIODIC_DIGEST, max_tokens=96, tag="digest")
                    if result is not None:
                        self.last_digest = {"text": result.text, "queue_wait_ms": metric.queue_wait_ms, "backend": self.active_profile}
                except (RuntimeError, asyncio.TimeoutError):
                    self.last_digest = {"text": "Summary unavailable; structured digest retained.", "backend": self.active_profile}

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
                    "summary": f"Filtered at L1 ({sig.modality.value}; raw payload omitted)",
                }
            )
            return {"signal_id": sig.signal_id, "outcome": "dropped_l1", "alert": None}

        route = self.l2.process(ev)
        if route.batched_digest is not None:
            self.workbench.add_digest(route.batched_digest)
            self._pending_digests.append(route.batched_digest)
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
            self.workbench.add_alert({"priority": "P0", "source": ev.source, "title": ev.summary[:160]})
            alert_obj = alert.model_dump(mode="json")

        return {"signal_id": sig.signal_id, "outcome": outcome_str, "rule_id": route.decision.rule_id, "alert": alert_obj}

    def status_dict(self) -> dict[str, Any]:
        return {
            "service": "pulsegate-demo",
            "public_demo": os.environ.get("PULSEGATE_PUBLIC_DEMO") == "1",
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
            "alerts": [a.model_dump(mode="json") for a in list(self.alerts)[-15:]][::-1],
            "event_feed": list(self.event_feed)[-30:][::-1],
            "chat_log": list(self.chat_log)[-20:],
            "last_replay_comparison": self.last_replay_comparison,
            "last_host_snapshot": self.last_host_snapshot,
            "audio": {**self.asr.status(), "last_result": self.last_audio},
            "scheduler": self.scheduler.status(),
            "last_digest": self.last_digest,
        }


state = DemoState()
@asynccontextmanager
async def lifespan(app):
    await state.start()
    try:
        yield
    finally:
        await state.close()

app = FastAPI(title="PulseGate Demo", version="0.1.0", lifespan=lifespan)


def _normalize_netloc(netloc: str) -> str:
    value = netloc.strip().lower()
    if value.endswith(":443"):
        return value[:-4]
    if value.endswith(":80"):
        return value[:-3]
    return value


@app.middleware("http")
async def same_origin_mutations(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method == "POST" and origin:
        from urllib.parse import urlsplit

        origin_netloc = _normalize_netloc(urlsplit(origin).netloc)
        allowed_hosts = set()
        for header in ("host", "x-forwarded-host", "x-original-host"):
            raw = request.headers.get(header)
            if raw:
                first = _normalize_netloc(raw.split(",")[0])
                if first:
                    allowed_hosts.add(first)
        extra_hosts = os.environ.get("PULSEGATE_ALLOWED_HOSTS", "")
        for item in extra_hosts.split(","):
            norm = _normalize_netloc(item)
            if norm:
                allowed_hosts.add(norm)
        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        # Allow exact host/forwarded-host match or browser-enforced same-origin fetch
        # (handles hosting reverse proxies such as ModelScope Studio that rewrite Host).
        same_origin = (bool(origin_netloc) and origin_netloc in allowed_hosts) or (sec_fetch_site == "same-origin")
        if not same_origin:
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "Cross-origin mutations are not allowed."}, status_code=403)
    return await call_next(request)


def require_local_capture() -> None:
    if os.environ.get("PULSEGATE_PUBLIC_DEMO") == "1":
        raise HTTPException(403, "Live hardware inputs are disabled in the public replay demo.")


DASHBOARD_HTML = r"""<!DOCTYPE html>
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
  @media (max-width: 720px) { .container { grid-template-columns: 1fr; padding: 12px; } .stats-row { grid-template-columns: repeat(2, 1fr) !important; } .notice { flex-direction: column; gap: 8px; } }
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
    <span>Four-Layer Multimodal Funnel · Queued Priority (concurrency=1~2) · Hot NL Rule Engine</span>
  </div>
  <div class="toolbar">
    <select id="backendSelect" onchange="switchBackend(this.value)" title="Choose Chat LLM Backend">
      <option value="mock">Model: Offline Mock (0 CNY)</option>
      <option value="deepseek-flash">Model: DeepSeek Flash (Live)</option>
      <option value="hy4-flash">Model: HY4 Flash (Live)</option>
      <option value="local">Model: Local Ollama/vLLM</option>
    </select>
    <button id="btnReplay" onclick="runReplay()">▶ Run Replay Comparison</button>
    <button id="btnHost" class="emerald" onclick="sampleHostTelemetry()">🖥 Sample Real Host Metrics</button>
    <button class="secondary" onclick="injectSample('urgent')">+ P0 Urgent</button>
    <button class="secondary" onclick="injectSample('noise')">+ Storm Noise</button>
    <button class="secondary" onclick="enableNotifications()">开启桌面提醒</button>
  </div>
</header>

<div class="container">
  <div class="notice">
    <span id="backendBanner">Active Chat Backend: Offline Mock (0 CNY)</span>
    <span id="hostBanner">Real Host Telemetry: click "Sample Real Host Metrics" to sample live CPU / Memory / Battery</span>
    <span id="schedulerBanner">Model queue: —</span>
  </div>

  <div class="stats-row">
    <div class="stat-card"><div class="label">Signals Received (L1)</div><div class="val" id="stRecv">0</div></div>
    <div class="stat-card"><div class="label">L1 Zero-Token Dropped</div><div class="val" id="stL1Drop" style="color:var(--green)">0</div></div>
    <div class="stat-card"><div class="label">L2 Ignored / Batched</div><div class="val" id="stL2">0 / 0</div></div>
    <div class="stat-card"><div class="label">Active Rule Version</div><div class="val" id="stRuleV" style="color:var(--purple)">v1</div></div>
    <div class="stat-card"><div class="label">Last Replay Token Saved</div><div class="val" id="stSaved" style="color:var(--green)">—</div></div>
  </div>

  <div class="card">
    <h2>🎙 Real Microphone · Local Speech Recognition</h2>
    <div style="font-size:13px;color:var(--muted)">点击后才申请麦克风权限。句末停顿自动识别，最长 8 秒；静音不运行 ASR，音频不落盘。请在 localhost 使用。</div>
    <div><button id="micStart" onclick="startMicrophone()">开始监听</button> <button id="micStop" class="secondary" onclick="stopMicrophone()" disabled>停止监听</button> <button class="secondary" onclick="flushAudioDigest()">汇总普通事件</button></div>
    <div id="micStatus" role="status" style="font-size:13px">未监听</div>
    <div id="audioResult" style="font-size:13px;white-space:pre-wrap"></div>
    <h2>🖥 Screen Change Detection</h2>
    <div><button id="screenStart" class="secondary" onclick="startScreen()">选择共享窗口</button> <button id="screenStop" class="secondary" onclick="stopScreen()" disabled>停止共享</button></div>
    <div id="screenStatus" role="status" style="font-size:13px">未共享 · 仅检测画面变化，不读取文字；图像不落盘</div>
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
    <div class="scroll-box" id="alertsBox" aria-live="polite"></div>
  </div>

  <div class="card">
    <h2>📡 Multimodal Event Funnel Stream</h2>
    <div id="digestStatus" style="font-size:13px;color:var(--muted)"></div>
    <div class="scroll-box" id="feedBox"></div>
  </div>

  <div class="card" style="grid-column: 1 / -1;">
    <h2>📊 Direct-Push vs PulseGate Replay Benchmark Summary</h2>
    <div id="replaySummary" style="color:var(--muted);font-size:13px">Click "Run Replay Comparison" above to benchmark Direct-Push vs PulseGate on 240+ multimodal signals.</div>
  </div>
</div>

<script>
let notificationsEnabled=false, seenAlerts=new Set(), firstStatus=true;
async function enableNotifications() {
  if(!('Notification' in window)) return alert('当前浏览器不支持桌面提醒，页面内仍会显示提醒。');
  notificationsEnabled=(await Notification.requestPermission())==='granted';
}
let screenStream=null, screenTimer=null, screenPending=false, screenSession=0;
async function startScreen() {
  if(screenStream) return;
  const session=++screenSession;
  try {
    const stream=await navigator.mediaDevices.getDisplayMedia({video:{frameRate:1},audio:false});
    if(session!==screenSession) {stream.getTracks().forEach(t=>t.stop());return;}
    screenStream=stream;
    const video=document.createElement('video'); video.srcObject=stream; video.muted=true; await video.play();
    const canvas=document.createElement('canvas'); canvas.width=320; canvas.height=180;
    const capture=async()=>{
      if(screenPending || session!==screenSession) return;
      screenPending=true;
      try {
        canvas.getContext('2d').drawImage(video,0,0,320,180);
        const png=await new Promise(r=>canvas.toBlob(r,'image/png'));
        if(session!==screenSession) return;
        const response=await fetch('/api/ingest/live-screen',{method:'POST',headers:{'Content-Type':'image/png'},body:png});
        const data=await response.json(); if(!response.ok) throw new Error(data.detail || '屏幕处理失败');
        if(session===screenSession) document.getElementById('screenStatus').textContent=`正在共享 · ${data.outcome}（pHash 去重，无 OCR）`;
        await refreshStatus();
      } catch(error) {stopScreen(); document.getElementById('screenStatus').textContent=error.message;}
      finally {screenPending=false;}
    };
    stream.getVideoTracks()[0].onended=()=>stopScreen();
    document.getElementById('screenStart').disabled=true; document.getElementById('screenStop').disabled=false;
    screenTimer=setInterval(capture,3000); await capture();
  } catch(error) {stopScreen(); document.getElementById('screenStatus').textContent=error.message;}
}
function stopScreen() {
  ++screenSession; clearInterval(screenTimer);
  if(screenStream) screenStream.getTracks().forEach(t=>t.stop()); screenStream=null;
  document.getElementById('screenStart').disabled=false; document.getElementById('screenStop').disabled=true;
  document.getElementById('screenStatus').textContent='已停止共享 · 图像未保存';
}
window.addEventListener('pagehide',stopScreen);
function escapeHTML(value) {
  const el = document.createElement('span'); el.textContent = String(value ?? ''); return el.innerHTML;
}
let micStream = null, micContext = null, micNode = null, micSource = null;
let micSession = 0, micPending = false, micAbort = null;
let micChunks = [], micSamples = 0, micVoiced = false, micSilence = 0;
let micPreRoll = [], micPreSamples = 0;

function encodeWav(chunks, count, rate) {
  const buffer = new ArrayBuffer(44 + count * 2), view = new DataView(buffer);
  const str = (offset, text) => [...text].forEach((c,i) => view.setUint8(offset+i,c.charCodeAt(0)));
  str(0,'RIFF'); view.setUint32(4,36+count*2,true); str(8,'WAVE'); str(12,'fmt ');
  view.setUint32(16,16,true); view.setUint16(20,1,true); view.setUint16(22,1,true);
  view.setUint32(24,rate,true); view.setUint32(28,rate*2,true); view.setUint16(32,2,true);
  view.setUint16(34,16,true); str(36,'data'); view.setUint32(40,count*2,true);
  let offset=44;
  for (const chunk of chunks) for (const sample of chunk) {
    const v=Math.max(-1,Math.min(1,sample)); view.setInt16(offset,v<0?v*32768:v*32767,true); offset+=2;
  }
  return buffer;
}

async function submitMicChunk(chunks, count, rate, session) {
  if (micPending || session !== micSession) return; // bounded: drop instead of queueing stale audio
  micPending = true; micAbort = new AbortController();
  document.getElementById('micStatus').textContent = '正在监听 · 本地处理音频…';
  try {
    const res = await fetch('/api/ingest/live-audio', {method:'POST',headers:{'Content-Type':'audio/wav'},body:encodeWav(chunks,count,rate),signal:micAbort.signal});
    const data = await res.json();
    if(res.status === 429) {
      document.getElementById('micStatus').textContent='正在监听 · ASR 忙，已丢弃该片段'; return;
    }
    if (!res.ok) throw new Error(data.detail || '音频处理失败');
    if (session !== micSession) return;
    document.getElementById('audioResult').textContent = `${data.transcript || '（静音 / 无可识别人声）'}\n路由：${data.outcome} · ASR ${data.asr_ms || 0} ms · 总计 ${data.total_ms} ms`;
    document.getElementById('micStatus').textContent = '正在监听 · 麦克风开启';
    await refreshStatus();
  } catch (err) {
    if (session === micSession && err.name !== 'AbortError') {
      await stopMicrophone(); document.getElementById('micStatus').textContent = err.message;
    }
  } finally { micPending=false; micAbort=null; }
}

async function startMicrophone() {
  if (micStream || document.getElementById('micStart').disabled) return;
  const session=++micSession;
  document.getElementById('micStart').disabled=true;
  document.getElementById('micStop').disabled=false;
  document.getElementById('micStatus').textContent='正在检查本地 ASR / 等待麦克风权限…';
  let stream, context;
  try {
    const status=await (await fetch('/api/status')).json();
    if (!status.audio.installed || !status.audio.model_ready) throw new Error('请先安装 audio 依赖并运行 pulsegate audio-setup');
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('麦克风需要 localhost 或 HTTPS 安全页面');
    stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true},video:false});
    if (session !== micSession) { stream.getTracks().forEach(t=>t.stop()); return; }
    micStream=stream;
    context=new AudioContext({sampleRate:16000}); micContext=context;
    const code=`class PCMCollector extends AudioWorkletProcessor { process(inputs) { const channel=inputs[0]?.[0]; if(channel) this.port.postMessage(channel.slice()); return true; } } registerProcessor('pcm-collector',PCMCollector);`;
    const url=URL.createObjectURL(new Blob([code],{type:'text/javascript'}));
    try { await context.audioWorklet.addModule(url); } finally { URL.revokeObjectURL(url); }
    if(session !== micSession) { await context.close(); return; }
    micSource=context.createMediaStreamSource(stream);
    micNode=new AudioWorkletNode(context,'pcm-collector');
    micChunks=[]; micSamples=0; micVoiced=false; micSilence=0; micPreRoll=[]; micPreSamples=0;
    micNode.port.onmessage=event=>{
      if(session !== micSession) return;
      const samples=event.data;
      let energy=0; for(const value of samples) energy+=value*value;
      const voiced=Math.sqrt(energy/samples.length)>=0.015;
      if(voiced && !micVoiced) {
        micVoiced=true; micChunks=micPreRoll.slice(); micSamples=micPreSamples; micSilence=0;
      }
      micChunks.push(samples); micSamples+=samples.length;
      micSilence=voiced?0:micSilence+samples.length;
      micPreRoll.push(samples); micPreSamples+=samples.length;
      while(micPreSamples>context.sampleRate*0.25) micPreSamples-=micPreRoll.shift().length;
      const endOfSpeech=micVoiced && micSilence>=context.sampleRate*0.6;
      const capped=micSamples>=context.sampleRate*(micVoiced?8:4);
      if(endOfSpeech || capped) {
        const chunks=micChunks,count=micSamples; micChunks=[]; micSamples=0;
        micVoiced=false; micSilence=0;
        submitMicChunk(chunks,count,context.sampleRate,session);
      }
    };
    const mute=context.createGain(); mute.gain.value=0;
    micSource.connect(micNode); micNode.connect(mute); mute.connect(context.destination);
    await context.resume();
    stream.getAudioTracks()[0].onended=()=>stopMicrophone();
    document.getElementById('micStatus').textContent='正在监听 · 句末停顿自动识别（最长 8 秒）';
  } catch(err) {
    if(stream) stream.getTracks().forEach(t=>t.stop());
    if(session === micSession) { await stopMicrophone(); document.getElementById('micStatus').textContent=err.message; }
  }
}

async function stopMicrophone() {
  ++micSession;
  if(micAbort) micAbort.abort();
  if(micStream) micStream.getTracks().forEach(t=>t.stop());
  if(micNode) { micNode.port.onmessage=null; micNode.disconnect(); }
  if(micSource) micSource.disconnect();
  if(micContext && micContext.state !== 'closed') await micContext.close();
  micStream=micContext=micNode=micSource=null; micChunks=[]; micSamples=0;
  document.getElementById('micStart').disabled=false;
  document.getElementById('micStop').disabled=true;
  document.getElementById('micStatus').textContent='已停止监听 · 未发送的片段已丢弃';
}
window.addEventListener('pagehide',()=>{ if(micStream) micStream.getTracks().forEach(t=>t.stop()); });
async function flushAudioDigest() {
  const data=await (await fetch('/api/digest/flush',{method:'POST'})).json();
  document.getElementById('audioResult').textContent=data.summaries.join('\n') || '暂无待汇总事件';
  await refreshStatus();
}

async function refreshStatus() {
  const res = await fetch('/api/status');
  const d = await res.json();
  const scheduler=d.scheduler;
  document.getElementById('schedulerBanner').textContent=`Model slots ${scheduler.active}/${scheduler.concurrency} · queued ${scheduler.queued} · chat overtakes waiting work`;
  document.getElementById('digestStatus').textContent=d.last_digest?`Latest background summary (${d.last_digest.backend}): ${d.last_digest.text}`:'Ordinary events are summarized automatically after the aggregation window.';
  for(const alertItem of d.alerts) {
    if(!firstStatus && !seenAlerts.has(alertItem.alert_id) && notificationsEnabled) {
      new Notification('PulseGate · 重要事件',{body:alertItem.message,tag:alertItem.alert_id});
    }
    seenAlerts.add(alertItem.alert_id);
  }
  if(seenAlerts.size>500) seenAlerts=new Set(d.alerts.map(a=>a.alert_id));
  firstStatus=false;
  document.getElementById('backendSelect').value = d.active_backend;
  const b = d.web_budget;
  document.getElementById('backendBanner').textContent =
    `Active Chat Backend: ${d.active_backend} | Live Web Budget: ${b.calls_made}/${b.max_calls} calls, ${b.spent_cny.toFixed(4)}/${b.max_cost_cny.toFixed(2)} CNY`;

  if (d.public_demo) {
    document.getElementById('hostBanner').textContent = 'Public Replay Demo Mode: Replay, Chat, NL Rules & Signal Injection active; live hardware capture & paid APIs are local-install only.';
    document.getElementById('btnHost').title = 'Local install only (disabled in public replay demo)';
  } else if (d.last_host_snapshot) {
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
      <div class="meta"><span><strong>${escapeHTML(r.rule_id)}</strong> (prio ${r.priority})</span><span class="badge b-${r.action}">${r.action}</span></div>
      <div>${escapeHTML(r.description)}</div>
    </div>`).join('');

  document.getElementById('alertsBox').innerHTML = d.alerts.length ? d.alerts.map(a => `
    <div class="item">
      <div class="meta"><span>${escapeHTML(a.source)} · ${escapeHTML(a.modality)}</span><span class="badge b-p0">${escapeHTML(a.priority)}</span></div>
      <div><strong>${escapeHTML(a.title)}</strong> — ${escapeHTML(a.message)}</div>
    </div>`).join('') : '<div style="color:var(--muted);font-size:13px">No active urgent alerts yet.</div>';

  document.getElementById('feedBox').innerHTML = d.event_feed.length ? d.event_feed.map(e => `
    <div class="item">
      <div class="meta"><span>${escapeHTML(e.source)} · ${escapeHTML(e.modality)}</span><span class="badge b-${e.outcome}">${e.outcome}</span></div>
      <div>${escapeHTML(e.summary)}</div>
    </div>`).join('') : '<div style="color:var(--muted);font-size:13px">No events ingested yet.</div>';

  document.getElementById('chatBox').innerHTML = d.chat_log.length ? d.chat_log.map(c => `
    <div class="item">
      <div class="meta"><span>User (${escapeHTML(c.backend || 'mock')})</span><span>${c.rule_updated ? '⚡ Hot Rule Updated' : `Chat · 总计 ${c.elapsed_ms ?? '—'} ms · 排队 ${c.queue_wait_ms ?? '—'} ms`}</span></div>
      <div style="margin-bottom:4px">${escapeHTML(c.user)}</div>
      <div style="color:var(--accent)">→ ${escapeHTML(c.assistant)}</div>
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
  if (!res.ok) { alert(data.detail || 'Backend switch rejected'); }
  else if (!data.ok) { alert(data.message); }
  await refreshStatus();
}
async function sendChat(msg) {
  const response=await fetch('/api/chat', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({message: msg}) });
  if(!response.ok) {const error=await response.json(); alert(error.detail || 'Chat request failed');}
  await refreshStatus();
}
function submitChat() {
  const el = document.getElementById('chatInput');
  if (!el.value.trim()) return;
  const val = el.value.trim();
  el.value = '';
  sendChat(val);
}
async function rollbackRules() {
  const res = await fetch('/api/rules/rollback', {method:'POST'});
  if (!res.ok) { const err = await res.json().catch(()=>({})); alert(err.detail || `Rollback failed (HTTP ${res.status})`); return; }
  await refreshStatus();
}
async function resetRules() {
  const res = await fetch('/api/rules/reset', {method:'POST'});
  if (!res.ok) { const err = await res.json().catch(()=>({})); alert(err.detail || `Reset failed (HTTP ${res.status})`); return; }
  await refreshStatus();
}
async function sampleHostTelemetry() {
  const res = await fetch('/api/ingest/live-system', {method:'POST'});
  if (!res.ok) {
    const err = await res.json().catch(()=>({}));
    document.getElementById('hostBanner').textContent = err.detail || `Host sampling failed (HTTP ${res.status})`;
    return;
  }
  await refreshStatus();
}
async function injectSample(kind) {
  const body = kind === 'urgent'
    ? {source:'im.casual_group', modality:'chat', wall_hour:14, payload:{channel:'casual_group', sender:'oncall', text:'紧急：生产上线故障，请立刻介入'}}
    : {source:'im.casual_group', modality:'chat', wall_hour:14, payload:{channel:'casual_group', sender:'u1', text:'+1'}};
  const res = await fetch('/api/ingest', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  if (!res.ok) { const err = await res.json().catch(()=>({})); alert(err.detail || `Signal ingest failed (HTTP ${res.status})`); return; }
  await refreshStatus();
}
async function runReplay() {
  const btn = document.getElementById('btnReplay');
  btn.disabled = true; btn.textContent = 'Running replay...';
  try {
    const res = await fetch('/api/replay', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({concurrency:1})});
    if (!res.ok) {
      const err = await res.json().catch(()=>({}));
      document.getElementById('replaySummary').textContent = `Replay failed: ${err.detail || `HTTP ${res.status}`}`;
      return;
    }
  } finally {
    btn.disabled = false; btn.textContent = '▶ Run Replay Comparison';
  }
  await refreshStatus();
}
refreshStatus();
let statusPolling=false;
setInterval(async()=>{if(statusPolling || document.hidden) return; statusPolling=true; try{await refreshStatus();}catch{}finally{statusPolling=false;}},1500);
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
    if os.environ.get("PULSEGATE_PUBLIC_DEMO") == "1" and req.profile != "mock":
        raise HTTPException(403, "Public replay demo uses the offline backend only.")
    return state.switch_backend(req.profile)


@app.post("/api/chat")
async def api_chat(req: ChatInput) -> dict[str, Any]:
    started = time.perf_counter()
    msg = req.message.strip()
    if NaturalLanguageRuleCompiler.looks_like_rule_command(msg):
        if state.active_profile != "mock":
            try:
                upd, _ = await NaturalLanguageRuleCompiler.compile_with_llm_async(
                    msg, state.rule_manager, ScheduledChatBackend()
                )
            except (BudgetExceededError, RuntimeError):
                upd = NaturalLanguageRuleCompiler.compile_and_apply(msg, state.rule_manager)
        else:
            upd = NaturalLanguageRuleCompiler.compile_and_apply(msg, state.rule_manager)

        if upd.matched:
            state.save_rules()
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

    for digest in state.l2.flush_all():
        state.workbench.add_digest(digest)
    messages = state.workbench.build_chat_messages(msg)
    used_backend = state.active_profile
    try:
        res, metric = await state.complete(messages, max_tokens=160, tag="web_chat")
        reply_text = res.text
    except SchedulerBusyError as exc:
        raise HTTPException(429, str(exc)) from exc
    except asyncio.TimeoutError:
        raise HTTPException(504, "Model request timed out.") from None
    except (BudgetExceededError, RuntimeError) as exc:
        fallback = await state.mock_backend.complete(messages, max_tokens=120, tag="web_chat_fallback")
        reply_text = f"[{exc} → fallback to mock] {fallback.text}"
        used_backend = "mock-fallback"
        metric = None

    state.workbench.add_chat_turn(msg, reply_text)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    queue_wait_ms = metric.queue_wait_ms if metric else None
    state.chat_log.append({"user": msg, "assistant": reply_text, "rule_updated": False, "backend": used_backend, "elapsed_ms": elapsed_ms, "queue_wait_ms": queue_wait_ms})
    return {
        "reply": reply_text,
        "rule_updated": False,
        "rule_version": state.rule_manager.current.version,
        "backend": used_backend,
        "elapsed_ms": elapsed_ms,
        "queue_wait_ms": queue_wait_ms,
    }


@app.post("/api/rules/rollback")
async def api_rules_rollback() -> dict[str, Any]:
    prev = state.rule_manager.rollback()
    state.save_rules()
    return {
        "rolled_back": prev is not None,
        "rule_version": state.rule_manager.current.version,
        "note": state.rule_manager.current.note,
    }


@app.post("/api/rules/reset")
async def api_rules_reset() -> dict[str, Any]:
    rs = state.rule_manager.reset_defaults()
    state.save_rules()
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
    require_local_capture()
    snapshot, signals = await asyncio.to_thread(build_live_metric_signals)
    state.last_host_snapshot = snapshot
    outcomes = [state.ingest_signal(sig) for sig in signals]
    return {"snapshot": snapshot, "outcomes": outcomes}


@app.post("/api/ingest/live-audio")
async def api_ingest_live_audio(request: Request) -> dict[str, Any]:
    """Process browser PCM locally; never accept a client-supplied transcript."""
    require_local_capture()
    started = time.perf_counter()
    chunks = bytearray()
    async for chunk in request.stream():
        if len(chunks) + len(chunk) > MAX_WAV_BYTES:
            raise HTTPException(413, "WAV exceeds 1 MB limit.")
        chunks.extend(chunk)
    data = bytes(chunks)
    try:
        features = await asyncio.to_thread(validate_audio, data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    adapter = state.l1.audio_adapter
    voiced = features["rms"] >= adapter.rms_threshold and features["rms_dbfs"] >= adapter.dbfs_threshold and features["voiced_sec"] >= 0.15
    transcript, asr_ms = "", 0.0
    if voiced:
        try:
            transcript, asr_ms = await state.asr.transcribe(data)
        except BlockingIOError as exc:
            raise HTTPException(429, str(exc)) from exc
        except (RuntimeError, ImportError) as exc:
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(503, "Local ASR failed; check server log/model installation.") from exc
    state._seq += 1
    now = time.time()
    # Only energy features and recognized text enter the event feed, never WAV/base64.
    # Empty ASR output must not become a synthetic 'voice detected' event.
    sig = RawSignal(
        signal_id=f"mic-{state._seq:06d}", ts=now, source="mic.browser",
        modality=Modality.AUDIO, wall_hour=time.localtime(now).tm_hour,
        scenario="live_microphone",
        payload={"rms": features["rms"] if transcript else 0.0,
                 "rms_dbfs": features["rms_dbfs"] if transcript else -96.0,
                 "zcr": features["zcr"], "transcript": transcript, "speaker": "local"},
    )
    result = state.ingest_signal(sig)
    result.update({"transcript": transcript, "asr_ms": asr_ms,
                   "asr_called": voiced, "duration_sec": features["duration_sec"],
                   "total_ms": round((time.perf_counter() - started) * 1000, 2)})
    state.last_audio = result
    return result


@app.post("/api/ingest/live-screen")
async def api_ingest_live_screen(request: Request) -> dict[str, Any]:
    require_local_capture()
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 1_000_000:
            raise HTTPException(413, "Screen frame exceeds 1 MB.")
        data.extend(chunk)
    def decode():
        try:
            with Image.open(io.BytesIO(data)) as image:
                if image.width * image.height > 1_000_000 or image.format != "PNG":
                    raise ValueError("Expected PNG up to 1 megapixel.")
                return image.convert("RGB").resize((320, 180))
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError("Invalid or oversized PNG frame.") from exc
    try:
        image = await asyncio.to_thread(decode)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    state._seq += 1
    now = time.time()
    signal = RawSignal(signal_id=f"screen-{state._seq}", ts=now, source="screen.browser",
                       modality=Modality.SCREEN, wall_hour=time.localtime(now).tm_hour,
                       payload={"image": image, "ocr_hint": "Shared window changed (no OCR)", "variant": "live"})
    return state.ingest_signal(signal)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/rules/export")
async def export_rules():
    from fastapi.responses import JSONResponse
    return JSONResponse(state.rule_manager.current.model_dump(mode="json"), headers={"Content-Disposition": 'attachment; filename="pulsegate-rules.json"'})


@app.post("/api/digest/flush")
async def api_digest_flush() -> dict[str, Any]:
    entries = state.l2.flush_all()
    for entry in entries:
        state.workbench.add_digest(entry)
    return {"summaries": [entry.summary for entry in entries]}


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
