"""End-to-end execution modes: Direct-Push baseline, Ablations (+L1, +L1+L2), and PulseGate Full.

All modes share the exact same replay stream, LLMBackend, and concurrency constraint (1 or 2)
so token consumption, Chat wait latency, P0 recall, and false alarm rate are apples-to-apples.
"""

from __future__ import annotations

import asyncio
import json
import math
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from pulsegate.funnel import (
    EventDigestWorkbench,
    L1NoiseFilter,
    L2RuleAndWindowLayer,
    normalize_raw_signal_to_event,
)
from pulsegate.llm import LLMBackend
from pulsegate.replay import ReplayBenchmark
from pulsegate.rules import NaturalLanguageRuleCompiler, RuleAction, RuleManager
from pulsegate.scheduler import Lane, PreemptiveScheduler
from pulsegate.schema import DigestEntry, PriorityHint, ProactiveAlert, RawSignal, UnifiedEvent, UserChatTurn


class RunMode(str, Enum):
    DIRECT_PUSH = "direct_push"
    ABLATION_L1 = "ablation_l1"
    ABLATION_L1_L2 = "ablation_l1_l2"
    PULSEGATE_FULL = "pulsegate_full"


class BenchmarkMetrics(BaseModel):
    mode: RunMode
    concurrency: int
    total_signals: int
    total_chats: int
    llm_calls: int
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    total_cost_cny: float
    chat_count: int
    chat_timeouts: int
    chat_wait_p50_ms: float
    chat_wait_p95_ms: float
    chat_wait_max_ms: float
    chat_total_p95_ms: float
    urgent_total: int
    urgent_recalled: int
    urgent_recall: float
    urgent_alert_p95_ms: float
    false_alarms: int
    non_urgent_total: int
    false_alarm_rate: float
    alerts_emitted: int
    max_active_workers: int
    l1_stats: dict[str, Any] = Field(default_factory=dict)
    l2_stats: dict[str, Any] = Field(default_factory=dict)
    checkpoint_hits: int = 0
    evaluation_version: str = "2.0-fair-mock"


class BenchmarkRunOutput(BaseModel):
    metrics: BenchmarkMetrics
    alerts: list[ProactiveAlert] = Field(default_factory=list)
    chat_replies: list[dict[str, Any]] = Field(default_factory=list)
    digests: list[DigestEntry] = Field(default_factory=list)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 3)


def _parse_triage_action(text: str, default_notify: bool) -> tuple[bool, str]:
    """Parse JSON action from LLM triage/direct-push output with safe fallback."""
    stripped = text.strip()
    try:
        # Handle fenced JSON if live LLM wraps in ```json ... ```
        if "```" in stripped:
            parts = stripped.split("```")
            for p in parts:
                p_clean = p.strip().removeprefix("json").strip()
                if p_clean.startswith("{"):
                    stripped = p_clean
                    break
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end != -1 and end > start:
            obj = json.loads(stripped[start : end + 1])
            action = str(obj.get("action", "")).upper()
            title = str(obj.get("title") or obj.get("reason") or "Alert")
            if action in ("NOTIFY_NOW", "NOTIFY", "ALERT", "URGENT"):
                return True, title
            if action in ("LOG_ONLY", "IGNORE", "DIGEST_LATER", "SKIP", "NO"):
                return False, title
    except (json.JSONDecodeError, ValueError):
        pass
    upper = stripped.upper()
    if "NOTIFY_NOW" in upper or '"ACTION": "NOTIFY' in upper:
        return True, stripped[:60] or "Alert"
    if "IGNORE" in upper or "LOG_ONLY" in upper:
        return False, stripped[:60] or "Ignored"
    return default_notify, stripped[:60] or "Alert"


async def run_benchmark_mode(
    benchmark: ReplayBenchmark,
    backend: LLMBackend,
    *,
    mode: RunMode,
    concurrency: int = 1,
    rule_manager: RuleManager | None = None,
    timeline_compress: float = 0.004,
    chat_timeout_sec: float = 30.0,
) -> BenchmarkRunOutput:
    """Replay a multimodal benchmark under a given architecture mode and concurrency limit.

    `timeline_compress` scales benchmark timestamps (e.g. 200s -> 0.8s wall clock) so signal
    bursts genuinely overlap with concurrent user chats at realistic queuing pressure while
    keeping full benchmark suites fast and deterministic.
    """
    rm = rule_manager or RuleManager()
    use_l1 = mode in (RunMode.ABLATION_L1, RunMode.ABLATION_L1_L2, RunMode.PULSEGATE_FULL)
    use_l2 = mode in (RunMode.ABLATION_L1_L2, RunMode.PULSEGATE_FULL)
    use_preemptive = mode == RunMode.PULSEGATE_FULL

    l1 = L1NoiseFilter(rule_manager=rm if use_l1 else None)
    l2 = L2RuleAndWindowLayer(rm, window_sec=45.0, dedup_ttl_sec=45.0)
    workbench = EventDigestWorkbench()
    # Finite benchmark deliberately admits its whole stream (baseline must not
    # silently discard events). The long-running web runtime uses a smaller cap.
    scheduler = PreemptiveScheduler(concurrency=concurrency, preemptive=use_preemptive,
                                    max_pending=len(benchmark.signals) + len(benchmark.chat_turns) + 1)
    await scheduler.start()

    # Naive rolling history for Direct-Push (demonstrating raw-event context inflation)
    direct_push_history: list[str] = []

    llm_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    total_cost_cny = 0.0
    checkpoint_hits = 0

    alerts: list[ProactiveAlert] = []
    chat_replies: list[dict[str, Any]] = []
    digests_collected: list[DigestEntry] = []
    chat_wait_ms: list[float] = []
    chat_total_ms: list[float] = []
    chat_timeouts = 0
    urgent_alert_latencies_ms: list[float] = []
    alert_seq = 0
    pending_tasks: list[asyncio.Task[Any]] = []
    pending_digests_batch: list[DigestEntry] = []

    def _record_usage(res: Any) -> None:
        nonlocal llm_calls, prompt_tokens, completion_tokens, total_tokens, total_cost_cny, checkpoint_hits
        checkpoint_hits += int(res.from_checkpoint)
        llm_calls += 1
        prompt_tokens += res.usage.prompt_tokens
        completion_tokens += res.usage.completion_tokens
        total_tokens += res.usage.total_tokens
        total_cost_cny = round(total_cost_cny + res.usage.cost_cny, 8)

    async def _dispatch_direct_push(raw_sig: RawSignal) -> None:
        nonlocal alert_seq
        ev = normalize_raw_signal_to_event(raw_sig)
        # Direct-Push flattens raw incoming events into a growing context window (capped at 12 recent)
        direct_push_history.append(f"[{ev.ts:.1f}s] {ev.summary}")
        if len(direct_push_history) > 12:
            del direct_push_history[:-12]
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a Personal Agent receiving raw real-time sensor & message stream events. "
                    "Inspect the stream context and decide if the latest event needs user notification. "
                    'Respond ONLY in JSON: {"action":"NOTIFY_NOW"|"IGNORE","title":"...","reason":"..."}'
                ),
            },
            {
                "role": "user",
                "content": "Recent raw stream:\n" + "\n".join(direct_push_history) + f"\nLatest: {ev.summary}",
            },
        ]
        res, metric = await scheduler.submit(
            task_id=f"dp-{ev.event_id}",
            lane=Lane.PERIODIC_DIGEST,
            coro_factory=lambda: backend.complete(messages, max_tokens=96, tag="direct_push"),
        )
        if res is None:
            return
        _record_usage(res)
        should_notify, title = _parse_triage_action(res.text, default_notify=False)
        if should_notify:
            alert_seq += 1
            alerts.append(
                ProactiveAlert(
                    alert_id=f"al-{alert_seq:04d}",
                    event_id=ev.event_id,
                    ts=ev.ts,
                    source=ev.source,
                    modality=ev.modality,
                    priority=ev.priority_hint,
                    title=title,
                    message=ev.summary,
                    latency_ms=metric.total_latency_ms,
                )
            )
            if ev.event_id in benchmark.ground_truth.urgent_signal_ids:
                urgent_alert_latencies_ms.append(metric.total_latency_ms)

    async def _dispatch_triage(ev: UnifiedEvent, *, rule_id: str | None = None, lane: Lane = Lane.URGENT_ALERT) -> None:
        nonlocal alert_seq
        messages = workbench.build_triage_messages(ev)
        res, metric = await scheduler.submit(
            task_id=f"tri-{ev.event_id}",
            lane=lane,
            coro_factory=lambda: backend.complete(messages, max_tokens=96, tag="triage"),
        )
        if res is None:
            return
        _record_usage(res)
        # For explicit rule_id notify_now on P0, default_notify=True on ambiguous LLM text
        should_notify, title = _parse_triage_action(
            res.text, default_notify=(ev.priority_hint == PriorityHint.P0)
        )
        if should_notify:
            alert_seq += 1
            alert = ProactiveAlert(
                alert_id=f"al-{alert_seq:04d}",
                event_id=ev.event_id,
                ts=ev.ts,
                source=ev.source,
                modality=ev.modality,
                priority=ev.priority_hint,
                title=title,
                message=ev.summary,
                rule_id=rule_id,
                latency_ms=metric.total_latency_ms,
            )
            alerts.append(alert)
            workbench.add_alert(
                {"priority": ev.priority_hint.value, "source": ev.source, "title": title, "event_id": ev.event_id}
            )
            if ev.event_id in benchmark.ground_truth.urgent_signal_ids:
                urgent_alert_latencies_ms.append(metric.total_latency_ms)

    async def _dispatch_digest_batch(entries: list[DigestEntry]) -> None:
        if not entries:
            return
        for entry in entries:
            digests_collected.append(entry)
            workbench.add_digest(entry)
        messages = workbench.build_digest_messages(entries)
        res, _ = await scheduler.submit(
            task_id=f"dig-batch-{entries[-1].digest_id}",
            lane=Lane.PERIODIC_DIGEST,
            coro_factory=lambda: backend.complete(messages, max_tokens=96, tag="digest"),
        )
        if res is not None:
            _record_usage(res)

    async def _dispatch_chat(turn: UserChatTurn) -> None:
        nonlocal chat_timeouts
        # Support dynamic rule commands directly in Chat at zero token cost when in PulseGate mode
        if use_l2 and NaturalLanguageRuleCompiler.looks_like_rule_command(turn.message):
            upd = NaturalLanguageRuleCompiler.compile_and_apply(turn.message, rm)
            if upd.matched:
                chat_wait_ms.append(0.0)
                chat_total_ms.append(0.1)
                chat_replies.append(
                    {"chat_id": turn.chat_id, "message": turn.message, "reply": upd.summary, "rule_updated": True}
                )
                return

        if mode == RunMode.DIRECT_PUSH:
            # Direct-push carries bloated raw event history into chat prompt too
            ctx = "\n".join(direct_push_history[-10:]) or "(empty)"
            messages = [
                {"role": "system", "content": f"You are a Personal Agent. Raw event history:\n{ctx}"},
                {"role": "user", "content": turn.message},
            ]
        else:
            messages = workbench.build_chat_messages(turn.message)

        try:
            res, metric = await scheduler.submit(
                task_id=turn.chat_id,
                lane=Lane.USER_CHAT,
                coro_factory=lambda: backend.complete(messages, max_tokens=120, tag="chat"),
                timeout_sec=chat_timeout_sec,
            )
            _record_usage(res)
            workbench.add_chat_turn(turn.message, res.text)
            chat_wait_ms.append(metric.queue_wait_ms)
            chat_total_ms.append(metric.total_latency_ms)
            chat_replies.append(
                {
                    "chat_id": turn.chat_id,
                    "message": turn.message,
                    "reply": res.text,
                    "queue_wait_ms": metric.queue_wait_ms,
                    "total_ms": metric.total_latency_ms,
                }
            )
        except asyncio.TimeoutError:
            chat_timeouts += 1

    try:
        # Merge signals and user chat turns onto a unified chronological timeline
        timeline: list[tuple[float, int, str, Any]] = []
        for sig in benchmark.signals:
            timeline.append((sig.ts, 0, sig.signal_id, sig))
        for chat in benchmark.chat_turns:
            timeline.append((chat.ts, 1, chat.chat_id, chat))
        timeline.sort(key=lambda x: (x[0], x[1], x[2]))

        prev_ts = timeline[0][0] if timeline else 0.0
        for ts, kind, _, obj in timeline:
            dt = max(0.0, ts - prev_ts)
            prev_ts = ts
            if dt > 0 and timeline_compress > 0:
                await asyncio.sleep(dt * timeline_compress)

            if kind == 1:
                pending_tasks.append(asyncio.create_task(_dispatch_chat(obj)))
                continue

            sig: RawSignal = obj
            if mode == RunMode.DIRECT_PUSH:
                pending_tasks.append(asyncio.create_task(_dispatch_direct_push(sig)))
                continue

            # L1 zero-token preprocessing
            ev = l1.process(sig)
            if ev is None:
                continue

            if mode == RunMode.ABLATION_L1:
                # +L1 only (no L2 aggregation/routing, FIFO scheduler)
                pending_tasks.append(asyncio.create_task(_dispatch_triage(ev, lane=Lane.PERIODIC_DIGEST)))
                continue

            # L2 rule routing & sliding-window aggregation
            outcome = l2.process(ev)
            if outcome.deduped_l2:
                continue
            if outcome.decision.action == RuleAction.NOTIFY_NOW:
                pending_tasks.append(
                    asyncio.create_task(
                        _dispatch_triage(ev, rule_id=outcome.decision.rule_id, lane=Lane.URGENT_ALERT)
                    )
                )
            elif outcome.batched_digest is not None:
                pending_digests_batch.append(outcome.batched_digest)
                if len(pending_digests_batch) >= 3:
                    batch = list(pending_digests_batch)
                    pending_digests_batch.clear()
                    pending_tasks.append(asyncio.create_task(_dispatch_digest_batch(batch)))

        # Flush remaining L2 windows in a single consolidated digest call
        if use_l2:
            tail_digests = l2.flush_all()
            pending_digests_batch.extend(tail_digests)
            if pending_digests_batch:
                batch = list(pending_digests_batch)
                pending_digests_batch.clear()
                pending_tasks.append(asyncio.create_task(_dispatch_digest_batch(batch)))

        if pending_tasks:
            await asyncio.gather(*pending_tasks)

    finally:
        for task in pending_tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*pending_tasks, return_exceptions=True)
        await scheduler.stop(drain=False)

    # Compute ground-truth recall & false alarm rate
    alerted_ids = {a.event_id for a in alerts}
    gt = benchmark.ground_truth
    urgent_recalled = len(alerted_ids & gt.urgent_signal_ids)
    urgent_total = len(gt.urgent_signal_ids)
    urgent_recall = round(urgent_recalled / urgent_total, 4) if urgent_total else 1.0

    false_alarms = len(alerted_ids & gt.non_urgent_signal_ids)
    non_urgent_total = len(gt.non_urgent_signal_ids)
    false_alarm_rate = round(false_alarms / non_urgent_total, 4) if non_urgent_total else 0.0

    metrics = BenchmarkMetrics(
        mode=mode,
        concurrency=concurrency,
        total_signals=len(benchmark.signals),
        total_chats=len(benchmark.chat_turns),
        llm_calls=llm_calls,
        total_tokens=total_tokens,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_cost_cny=round(total_cost_cny, 6),
        chat_count=len(benchmark.chat_turns),
        chat_timeouts=chat_timeouts,
        chat_wait_p50_ms=_percentile(chat_wait_ms, 50),
        chat_wait_p95_ms=_percentile(chat_wait_ms, 95),
        chat_wait_max_ms=round(max(chat_wait_ms), 3) if chat_wait_ms else 0.0,
        chat_total_p95_ms=_percentile(chat_total_ms, 95),
        urgent_total=urgent_total,
        urgent_recalled=urgent_recalled,
        urgent_recall=urgent_recall,
        urgent_alert_p95_ms=_percentile(urgent_alert_latencies_ms, 95),
        false_alarms=false_alarms,
        non_urgent_total=non_urgent_total,
        false_alarm_rate=false_alarm_rate,
        alerts_emitted=len(alerts),
        max_active_workers=scheduler.max_active_workers_seen,
        l1_stats=l1.stats() if use_l1 else {},
        l2_stats=l2.stats() if use_l2 else {},
        checkpoint_hits=checkpoint_hits,
    )
    return BenchmarkRunOutput(
        metrics=metrics,
        alerts=alerts,
        chat_replies=chat_replies,
        digests=digests_collected,
    )
