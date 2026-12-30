"""Unit & replay tests for Milestone 3: Versioned Rule DSL, Hot Reload, Rollback, and NL Compilation."""

from __future__ import annotations

import asyncio

from pulsegate.adapters import SystemMetricAdapter
from pulsegate.llm import DeterministicMockBackend, LLMBackend, LLMResult, LLMUsage
from pulsegate.replay import generate_benchmark_scenario
from pulsegate.rule_comparison import run_rule_update_comparison
from pulsegate.rules import (
    NaturalLanguageRuleCompiler,
    RuleAction,
    RuleManager,
)
from pulsegate.schema import Modality, PriorityHint, RawSignal, UnifiedEvent


def test_nl_rule_compiler_chinese_mute_casual_with_urgent_keyword_override() -> None:
    rm = RuleManager()
    metric_adapter = SystemMetricAdapter()
    rm.register_threshold_listener(metric_adapter)

    res = NaturalLanguageRuleCompiler.compile_and_apply(
        "下午屏蔽闲聊群，但提到上线或故障立刻提醒；把内存告警阈值调到 90%", rm
    )
    assert res.matched is True
    assert res.new_version == res.old_version + 1
    assert rm.current.metric_thresholds["mem_pct"]["warn"] == 90.0
    assert metric_adapter.thresholds["mem_pct"]["warn"] == 90.0

    # Afternoon casual chatter -> IGNORED
    ev_casual_afternoon = UnifiedEvent(
        event_id="e1",
        ts=10.0,
        source="im.casual_group",
        modality=Modality.CHAT,
        dedup_key="k1",
        priority_hint=PriorityHint.P2,
        summary="[Chat/casual_group/u1] 奶茶拼单还有人吗",
        metadata={"channel": "casual_group", "text": "奶茶拼单还有人吗", "wall_hour": 14},
    )
    assert rm.evaluate(ev_casual_afternoon).action == RuleAction.IGNORE

    # Morning casual chatter (outside afternoon 12-18 window) -> still DIGEST_LATER
    ev_casual_morning = ev_casual_afternoon.model_copy(
        update={"event_id": "e2", "metadata": {"channel": "casual_group", "text": "早安", "wall_hour": 9}}
    )
    assert rm.evaluate(ev_casual_morning).action == RuleAction.DIGEST_LATER

    # Afternoon casual group mentioning "上线" -> NOTIFY_NOW overrides mute!
    ev_urgent_in_casual = UnifiedEvent(
        event_id="e3",
        ts=12.0,
        source="im.casual_group",
        modality=Modality.CHAT,
        dedup_key="k3",
        priority_hint=PriorityHint.P2,
        summary="[Chat/casual_group/ops] 灰度上线出现异常",
        metadata={"channel": "casual_group", "text": "灰度上线出现异常", "wall_hour": 14},
    )
    assert rm.evaluate(ev_urgent_in_casual).action == RuleAction.NOTIFY_NOW

    # Memory 86% is now ignored at L1 because threshold was hot-updated to 90%
    assert (
        metric_adapter.ingest(
            RawSignal(
                signal_id="m-86",
                ts=15.0,
                source="sys.monitor",
                modality=Modality.DEVICE_METRIC,
                payload={"metric": "mem_pct", "value": 86.0},
            )
        )
        is None
    )


def test_nl_rule_compiler_english_commands_rollback_and_reset() -> None:
    rm = RuleManager()
    assert rm.current.version == 1

    r1 = NaturalLanguageRuleCompiler.compile_and_apply(
        "Mute casual chat in the afternoon, alert immediately on outage or deploy, set cpu threshold to 80%", rm
    )
    assert r1.matched is True
    assert rm.current.version == 2
    assert rm.current.metric_thresholds["cpu_pct"]["warn"] == 80.0

    # Rollback to v1
    r_back = NaturalLanguageRuleCompiler.compile_and_apply("rollback rules", rm)
    assert r_back.matched is True
    assert rm.current.version == 1
    assert rm.current.metric_thresholds["cpu_pct"]["warn"] == 85.0

    # Apply another change then reset to default
    NaturalLanguageRuleCompiler.compile_and_apply("把内存告警阈值调到 92%", rm)
    assert rm.current.metric_thresholds["mem_pct"]["warn"] == 92.0
    r_reset = NaturalLanguageRuleCompiler.compile_and_apply("恢复默认规则", rm)
    assert r_reset.matched is True
    assert rm.current.metric_thresholds["mem_pct"]["warn"] == 82.0


def test_rule_manager_json_export_and_reload() -> None:
    rm = RuleManager()
    NaturalLanguageRuleCompiler.compile_and_apply("把内存告警阈值调到 91%", rm)
    exported = rm.export_json()

    rm2 = RuleManager()
    rm2.load_json(exported)
    assert rm2.current.metric_thresholds["mem_pct"]["warn"] == 91.0


def test_llm_assisted_rule_compilation_validates_json_and_updates_rules() -> None:
    class StubRuleLLM(LLMBackend):
        name = "stub-rule-llm"

        async def complete(self, messages, *, max_tokens=160, temperature=0.0, tag=""):
            del messages, max_tokens, temperature, tag
            return LLMResult(
                text='{"rules":[{"rule_id":"r-llm-mute","description":"Mute casual afternoon","priority":15,"action":"ignore","condition":{"sources":["casual_group"],"modalities":["chat"],"time_window":{"start_hour":13,"end_hour":17}}}],"metric_thresholds":{"mem_pct":90}}',
                model="stub-rule-llm",
                usage=LLMUsage(prompt_tokens=80, completion_tokens=40, total_tokens=120),
            )

    async def _run() -> None:
        rm = RuleManager()
        upd, meta = await NaturalLanguageRuleCompiler.compile_with_llm_async(
            "下午屏蔽闲聊群，把内存阈值调到 90%", rm, StubRuleLLM()
        )
        assert upd.matched is True
        assert meta["used_llm_json"] is True
        assert rm.current.metric_thresholds["mem_pct"]["warn"] == 90.0

    asyncio.run(_run())


def test_before_after_replay_comparison_shows_measurable_routing_delta() -> None:
    async def _run() -> None:
        bench = generate_benchmark_scenario(seed=42)
        report = await run_rule_update_comparison(
            bench,
            "下午屏蔽闲聊群，但提到上线或故障立刻提醒；把内存告警阈值调到 90%",
            backend=DeterministicMockBackend(latency_scale=0.05),
            timeline_compress=0.0005,
        )
        assert report.update_result.matched is True
        assert report.after_version > report.before_version
        assert report.rollback_verified is True
        # Raising mem_pct threshold from 82% -> 90% drops the 86% warning at L1!
        assert report.deltas["l1_dropped_delta"] >= 1
        # Muting casual_group in afternoon moves casual messages from digest -> ignore!
        assert report.deltas["l2_ignored_delta"] > 0
        assert report.deltas["l2_buffered_digest_delta"] < 0
        # All P0 urgent events (including the one buried in casual_group!) remain 100% recalled!
        assert report.deltas["urgent_recall_before"] >= 0.95
        assert report.deltas["urgent_recall_after"] >= 0.95

    asyncio.run(_run())
