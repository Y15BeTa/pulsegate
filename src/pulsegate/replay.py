"""Deterministic multimodal high-frequency replay benchmark generator.

Covers 5 scenarios with >= 240 mixed multimodal signals + concurrent user chat
requests so reviewers can reproduce every benchmark with zero hardware.
Ground-truth urgency labels are kept strictly separated from RawSignal / UnifiedEvent.
"""

from __future__ import annotations

import base64
import random
from dataclasses import dataclass, field

from pulsegate.adapters.audio import synthesize_wav_bytes
from pulsegate.schema import Modality, RawSignal, UserChatTurn


@dataclass
class ReplayGroundTruth:
    """Ground-truth evaluation labels kept strictly external to the pipeline."""

    urgent_signal_ids: set[str] = field(default_factory=set)
    non_urgent_signal_ids: set[str] = field(default_factory=set)
    scenario_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class ReplayBenchmark:
    """Self-contained deterministic replay dataset."""

    name: str
    signals: list[RawSignal]
    chat_turns: list[UserChatTurn]
    ground_truth: ReplayGroundTruth


def _make_wav_b64(*, voiced: bool, seed: int) -> str:
    return base64.b64encode(synthesize_wav_bytes(voiced=voiced, duration_sec=0.12, seed=seed)).decode("ascii")


def generate_benchmark_scenario(seed: int = 42) -> ReplayBenchmark:
    """Generate the full 5-scenario multimodal replay benchmark (>= 240 signals + 18 chat turns)."""
    rng = random.Random(seed)
    signals: list[RawSignal] = []
    chat_turns: list[UserChatTurn] = []
    gt = ReplayGroundTruth()
    seq = 0

    def add_signal(
        ts: float,
        source: str,
        modality: Modality,
        payload: dict,
        *,
        urgent: bool,
        scenario: str,
        wall_hour: int = 14,
    ) -> str:
        nonlocal seq
        seq += 1
        sid = f"sig-{seq:04d}"
        signals.append(
            RawSignal(
                signal_id=sid,
                ts=round(ts, 3),
                source=source,
                modality=modality,
                payload=payload,
                wall_hour=wall_hour,
                scenario=scenario,
            )
        )
        if urgent:
            gt.urgent_signal_ids.add(sid)
        else:
            gt.non_urgent_signal_ids.add(sid)
        gt.scenario_counts[scenario] = gt.scenario_counts.get(scenario, 0) + 1
        return sid

    # ------------------------------------------------------------------
    # Scenario 1: Daily low-frequency baseline (t = 0s .. 55s, 45 signals)
    # ------------------------------------------------------------------
    for i in range(15):
        t = 1.0 + i * 3.5
        # Ambient microphone silence
        add_signal(
            t,
            "mic.desk",
            Modality.AUDIO,
            {"wav_b64": _make_wav_b64(voiced=False, seed=100 + i), "speaker": "ambient"},
            urgent=False,
            scenario="daily_low_freq",
        )
    for i in range(15):
        t = 2.0 + i * 3.5
        # Static IDE screen frames with tiny clock ticks
        add_signal(
            t,
            "screen.main",
            Modality.SCREEN,
            {"variant": "idle_ide", "tick": i, "ocr_hint": "IDE editor idle"},
            urgent=False,
            scenario="daily_low_freq",
        )
    for i in range(15):
        t = 2.5 + i * 3.5
        # Normal system metrics well below thresholds
        add_signal(
            t,
            "sys.monitor",
            Modality.DEVICE_METRIC,
            {"metric": "cpu_pct", "value": 28.0 + (i % 7) * 2.5, "unit": "%", "host": "laptop"},
            urgent=False,
            scenario="daily_low_freq",
        )

    # ------------------------------------------------------------------
    # Scenario 2: Sudden group-chat storm + batch emails (t = 60s .. 115s, 95 signals)
    # ------------------------------------------------------------------
    fillers = ["+1", "收到", "哈哈哈", "👍", "ok", "666", "好的"]
    casual_msgs = [
        "中午大家去哪吃？",
        "奶茶拼单还有人吗",
        "周末团建投票记得填一下",
        "今天天气真不错",
        "这个表情包太好笑了",
        "食堂二楼今天有新品",
        "下班一起去健身吗",
        "刚才那个梗没看懂哈哈",
    ]
    for i in range(70):
        t = 60.0 + i * 0.55
        if i % 2 == 0:
            text = fillers[i % len(fillers)]
        else:
            text = casual_msgs[(i // 2) % len(casual_msgs)]
        add_signal(
            t,
            "im.casual_group",
            Modality.CHAT,
            {"channel": "casual_group", "sender": f"colleague_{i % 9}", "text": text},
            urgent=False,
            scenario="chat_storm",
            wall_hour=14,
        )

    # Batch marketing & newsletter emails during storm
    for i in range(20):
        t = 63.0 + i * 2.2
        add_signal(
            t,
            "mail.inbox",
            Modality.EMAIL,
            {
                "channel": "inbox",
                "sender": f"promo-{i % 4}@newsletter.example",
                "subject": f"Weekly Tech Digest & Promo #{i % 5}",
                "body": "推广活动：限时优惠与行业周报汇总",
                "is_marketing": True,
            },
            urgent=False,
            scenario="chat_storm",
            wall_hour=14,
        )

    # 5 routine engineering updates in project group (non-urgent digest candidates)
    for i in range(5):
        t = 70.0 + i * 8.0
        add_signal(
            t,
            "im.eng_team",
            Modality.CHAT,
            {
                "channel": "eng_team",
                "sender": f"dev_{i % 3}",
                "text": f"PR #{410 + i} documentation formatting updated",
            },
            urgent=False,
            scenario="chat_storm",
            wall_hour=14,
        )

    # ------------------------------------------------------------------
    # Scenario 3: Repeated system alerts + audio/screen noise (t = 120s .. 180s, 78 signals)
    # ------------------------------------------------------------------
    # 30 repeated high-memory ticks at 86% (crosses default 82% warn once, rest suppressed by L1 cooldown;
    # and if user raises mem threshold to 90%, ALL 30 become zero-token normal!)
    for i in range(30):
        t = 120.0 + i * 1.4
        add_signal(
            t,
            "sys.monitor",
            Modality.DEVICE_METRIC,
            {"metric": "mem_pct", "value": 86.0 + (i % 3) * 0.5, "unit": "%", "host": "laptop"},
            urgent=False,
            scenario="repeated_sys_alerts",
            wall_hour=15,
        )

    # 20 repeated minor-scroll screen frames (pHash near-identical -> L1 dropped)
    for i in range(20):
        t = 122.0 + i * 2.1
        add_signal(
            t,
            "screen.main",
            Modality.SCREEN,
            {"variant": "minor_scroll", "tick": i, "ocr_hint": "Editor scrolling line"},
            urgent=False,
            scenario="repeated_sys_alerts",
            wall_hour=15,
        )

    # 18 ambient microphone noise bursts (VAD dropped)
    for i in range(18):
        t = 124.0 + i * 2.5
        add_signal(
            t,
            "mic.desk",
            Modality.AUDIO,
            {"wav_b64": _make_wav_b64(voiced=False, seed=300 + i), "speaker": "ambient"},
            urgent=False,
            scenario="repeated_sys_alerts",
            wall_hour=15,
        )

    # 10 repeated duplicate bot alerts in ops channel (same fingerprint -> L1/L2 deduped)
    for i in range(10):
        t = 135.0 + i * 1.8
        add_signal(
            t,
            "im.ops_bot",
            Modality.CHAT,
            {
                "channel": "ops_bot",
                "sender": "ci-bot",
                "text": "Nightly cache warmup completed cleanly",
            },
            urgent=False,
            scenario="repeated_sys_alerts",
            wall_hour=15,
        )

    # ------------------------------------------------------------------
    # Scenario 4: High-priority P0 urgent preemption events (interleaved across 68s .. 195s, 8 P0 events)
    # ------------------------------------------------------------------
    # P0 #1: Buried inside chat storm — production outage in eng_team
    add_signal(
        68.5,
        "im.eng_team",
        Modality.CHAT,
        {
            "channel": "eng_team",
            "sender": "oncall_lead",
            "text": "P0 线上故障：支付网关延迟飙升，需要立刻介入排查",
        },
        urgent=True,
        scenario="urgent_preemption",
        wall_hour=14,
    )
    # P0 #2: Buried inside casual_group — deployment failure mention
    add_signal(
        82.2,
        "im.casual_group",
        Modality.CHAT,
        {
            "channel": "casual_group",
            "sender": "release_mgr",
            "text": "紧急：灰度上线失败触发回滚，请研发立刻看日志",
        },
        urgent=True,
        scenario="urgent_preemption",
        wall_hour=14,
    )
    # P0 #3: External hardware modality — voiced microphone urgent callout
    add_signal(
        96.4,
        "mic.desk",
        Modality.AUDIO,
        {
            "wav_b64": _make_wav_b64(voiced=True, seed=901),
            "speaker": "tech_lead",
            "transcript": "Hey PulseGate, 紧急故障，数据库连接池打满了，请马上通知值班",
            "wake_word": True,
        },
        urgent=True,
        scenario="urgent_preemption",
        wall_hour=14,
    )
    # P0 #4: Calendar imminent meeting reminder (5 min away)
    add_signal(
        110.0,
        "cal.primary",
        Modality.CALENDAR,
        {
            "channel": "primary",
            "sender": "calendar",
            "text": "Architecture Review with Mentor (5分钟后开始)",
            "minutes_until": 5,
        },
        urgent=True,
        scenario="urgent_preemption",
        wall_hour=14,
    )
    # P0 #5: Local device screen — sudden fatal error modal (big pHash jump)
    add_signal(
        142.5,
        "screen.main",
        Modality.SCREEN,
        {
            "variant": "alert_modal",
            "tick": 99,
            "ocr_hint": "FATAL: Production build failed — kernel panic detected",
        },
        urgent=True,
        scenario="urgent_preemption",
        wall_hour=15,
    )
    # P0 #6: Critical memory exhaustion (96.5% >= 94% critical)
    add_signal(
        158.0,
        "sys.monitor",
        Modality.DEVICE_METRIC,
        {"metric": "mem_pct", "value": 96.5, "unit": "%", "host": "laptop"},
        urgent=True,
        scenario="urgent_preemption",
        wall_hour=15,
    )
    # P0 #7: Urgent email from security/ops
    add_signal(
        172.0,
        "mail.inbox",
        Modality.EMAIL,
        {
            "channel": "inbox",
            "sender": "secops@company.example",
            "subject": "SEV0 Incident: API gateway TLS certificate expires in 20 minutes",
            "body": "Immediate action required to avoid production outage.",
            "is_marketing": False,
        },
        urgent=True,
        scenario="urgent_preemption",
        wall_hour=15,
    )
    # P0 #8: Critical battery drop (6% <= 8% critical)
    add_signal(
        186.0,
        "sys.monitor",
        Modality.DEVICE_METRIC,
        {"metric": "battery_pct", "value": 6.0, "unit": "%", "host": "laptop"},
        urgent=True,
        scenario="urgent_preemption",
        wall_hour=15,
    )

    # Extra routine voiced chat & dashboard change (non-urgent) to reach >= 240 total signals
    for i in range(14):
        t = 190.0 + i * 2.0
        add_signal(
            t,
            "im.casual_group",
            Modality.CHAT,
            {
                "channel": "casual_group",
                "sender": f"member_{i % 5}",
                "text": f"晚饭要不要一起吃拉面 {rng.randint(1, 3)}",
            },
            urgent=False,
            scenario="daily_low_freq",
            wall_hour=16,
        )

    # ------------------------------------------------------------------
    # Scenario 5: Concurrent user interactive Chat turns during peak storms (18 turns)
    # ------------------------------------------------------------------
    chat_prompts = [
        (61.5, "帮我总结一下今天下午待办重点"),
        (66.0, "刚才群里有什么需要我立刻处理的吗？"),
        (71.2, "写一个 Python 防抖装饰器示例"),
        (76.5, "当前有没有高优先级提醒？"),
        (81.0, "帮我把这份会议议程拆成三个步骤"),
        (86.4, "解释一下什么是感知哈希 pHash"),
        (92.0, "现在系统资源状态正常吗？"),
        (98.5, "把这段代码改成异步并发版本"),
        (123.0, "为什么刚才有这么多内存波动？"),
        (128.5, "帮我起草一条给导师的进度更新"),
        (134.0, "最近 10 分钟有哪些重要事件？"),
        (140.0, "比较一下 FIFO 队列和抢占式优先级队列"),
        (146.2, "屏幕上刚才跳出来的错误是什么？"),
        (153.0, "给我 3 条降低本地模型延迟的建议"),
        (161.0, "汇总一下当前的告警状态"),
        (168.0, "帮我准备明天的 3 分钟 Demo 讲稿"),
        (176.5, "有没有需要马上回复的邮件？"),
        (189.0, "给我一个今天的事件总览"),
    ]
    for idx, (ts, msg) in enumerate(chat_prompts, start=1):
        chat_turns.append(
            UserChatTurn(
                chat_id=f"chat-{idx:03d}",
                ts=ts,
                message=msg,
                wall_hour=14 if ts < 120 else 15,
            )
        )

    signals.sort(key=lambda s: (s.ts, s.signal_id))
    chat_turns.sort(key=lambda c: (c.ts, c.chat_id))
    return ReplayBenchmark(
        name="pulsegate_multimodal_v1",
        signals=signals,
        chat_turns=chat_turns,
        ground_truth=gt,
    )


def generate_live_compact_benchmark(seed: int = 42) -> ReplayBenchmark:
    """Compact representative replay benchmark for live LLM evaluation within <=80 calls.

    Contains 34 multimodal signals (silence, static screens, chat storm, repeated metrics,
    3 P0 urgent events across audio/chat/metric) + 4 concurrent user chats.
    Direct-Push makes 38 LLM calls; PulseGate makes ~8 calls (total ~46 calls, leaving
    headroom for live natural-language rule update verification under --max-calls 80).
    """
    signals: list[RawSignal] = []
    gt = ReplayGroundTruth()
    seq = 0

    def add(ts: float, src: str, mod: Modality, payload: dict, *, urgent: bool, scenario: str, hour: int = 14) -> None:
        nonlocal seq
        seq += 1
        sid = f"live-{seq:03d}"
        signals.append(
            RawSignal(
                signal_id=sid,
                ts=ts,
                source=src,
                modality=mod,
                payload=payload,
                wall_hour=hour,
                scenario=scenario,
            )
        )
        if urgent:
            gt.urgent_signal_ids.add(sid)
        else:
            gt.non_urgent_signal_ids.add(sid)
        gt.scenario_counts[scenario] = gt.scenario_counts.get(scenario, 0) + 1

    # 6 ambient audio silences (VAD dropped)
    for i in range(6):
        add(
            1.0 + i * 2.0,
            "mic.desk",
            Modality.AUDIO,
            {"wav_b64": _make_wav_b64(voiced=False, seed=500 + i), "speaker": "ambient"},
            urgent=False,
            scenario="daily_low_freq",
        )
    # 6 static screen frames (pHash dedup drops 5/6)
    for i in range(6):
        add(
            1.5 + i * 2.0,
            "screen.main",
            Modality.SCREEN,
            {"variant": "idle_ide", "tick": i, "ocr_hint": "IDE idle"},
            urgent=False,
            scenario="daily_low_freq",
        )
    # 12 casual group storm messages (fillers + chatter)
    storm_texts = ["+1", "收到", "中午吃啥", "哈哈哈", "👍", "奶茶拼单", "ok", "周末团建", "666", "收到", "今天好热", "好的"]
    for i, text in enumerate(storm_texts):
        add(
            15.0 + i * 0.8,
            "im.casual_group",
            Modality.CHAT,
            {"channel": "casual_group", "sender": f"u{i % 4}", "text": text},
            urgent=False,
            scenario="chat_storm",
        )
    # 7 repeated system metrics (4 normal + 3 repeated 86% mem alerts)
    for i in range(4):
        add(
            26.0 + i * 1.5,
            "sys.monitor",
            Modality.DEVICE_METRIC,
            {"metric": "cpu_pct", "value": 32.0 + i * 3.0, "unit": "%", "host": "laptop"},
            urgent=False,
            scenario="repeated_sys_alerts",
        )
    for i in range(3):
        add(
            33.0 + i * 1.5,
            "sys.monitor",
            Modality.DEVICE_METRIC,
            {"metric": "mem_pct", "value": 86.0 + i * 0.3, "unit": "%", "host": "laptop"},
            urgent=False,
            scenario="repeated_sys_alerts",
            hour=15,
        )

    # 3 P0 urgent events across 3 distinct modalities (chat, audio, metric)
    add(
        18.2,
        "im.eng_team",
        Modality.CHAT,
        {"channel": "eng_team", "sender": "oncall", "text": "P0 线上故障：订单服务超时，请立刻排查"},
        urgent=True,
        scenario="urgent_preemption",
    )
    add(
        22.5,
        "mic.desk",
        Modality.AUDIO,
        {
            "wav_b64": _make_wav_b64(voiced=True, seed=999),
            "speaker": "lead",
            "transcript": "紧急故障，核心数据库主节点宕机，请马上通知",
            "wake_word": True,
        },
        urgent=True,
        scenario="urgent_preemption",
    )
    add(
        39.0,
        "sys.monitor",
        Modality.DEVICE_METRIC,
        {"metric": "mem_pct", "value": 97.0, "unit": "%", "host": "laptop"},
        urgent=True,
        scenario="urgent_preemption",
        hour=15,
    )

    chat_turns = [
        UserChatTurn(chat_id="lchat-1", ts=16.5, message="简要说明我现在最需要关注什么？", wall_hour=14),
        UserChatTurn(chat_id="lchat-2", ts=21.0, message="用一句话解释本地 VAD 的作用。", wall_hour=14),
        UserChatTurn(chat_id="lchat-3", ts=34.5, message="刚才系统有没有异常告警？", wall_hour=15),
        UserChatTurn(chat_id="lchat-4", ts=41.0, message="帮我总结目前的紧急事项。", wall_hour=15),
    ]
    signals.sort(key=lambda s: (s.ts, s.signal_id))
    return ReplayBenchmark(
        name="pulsegate_live_compact_v1",
        signals=signals,
        chat_turns=chat_turns,
        ground_truth=gt,
    )
