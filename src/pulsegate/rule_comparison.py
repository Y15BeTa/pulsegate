"""Before/After dynamic rule hot-update verification on the same replay stream."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from pulsegate.llm import DeterministicMockBackend, LLMBackend
from pulsegate.pipeline import BenchmarkMetrics, RunMode, run_benchmark_mode
from pulsegate.replay import ReplayBenchmark
from pulsegate.rules import NaturalLanguageRuleCompiler, RuleManager, RuleUpdateResult


class RuleComparisonReport(BaseModel):
    instruction: str
    update_result: RuleUpdateResult
    before_version: int
    after_version: int
    before_metrics: BenchmarkMetrics
    after_metrics: BenchmarkMetrics
    deltas: dict[str, Any] = Field(default_factory=dict)
    llm_compiler_meta: dict[str, Any] = Field(default_factory=dict)
    rollback_verified: bool = False


async def run_rule_update_comparison(
    benchmark: ReplayBenchmark,
    instruction: str = "下午屏蔽闲聊群，但提到上线或故障立刻提醒；把内存告警阈值调到 90%",
    *,
    backend: LLMBackend | None = None,
    concurrency: int = 1,
    use_llm_compiler: bool = False,
    timeline_compress: float = 0.001,
) -> RuleComparisonReport:
    """Verify routing, L1/L2 drops, alerts, and rollback on identical replay before & after Chat NL rule edit."""
    be = backend or DeterministicMockBackend(latency_scale=0.1)
    rm = RuleManager()
    before_v = rm.current.version

    before_out = await run_benchmark_mode(
        benchmark,
        be,
        mode=RunMode.PULSEGATE_FULL,
        concurrency=concurrency,
        rule_manager=rm,
        timeline_compress=timeline_compress,
    )

    llm_meta: dict[str, Any] = {}
    if use_llm_compiler:
        upd, llm_meta = await NaturalLanguageRuleCompiler.compile_with_llm_async(instruction, rm, be)
    else:
        upd = NaturalLanguageRuleCompiler.compile_and_apply(instruction, rm)

    after_v = rm.current.version
    after_out = await run_benchmark_mode(
        benchmark,
        be,
        mode=RunMode.PULSEGATE_FULL,
        concurrency=concurrency,
        rule_manager=rm,
        timeline_compress=timeline_compress,
    )

    # Verify rollback restores exact original version & threshold
    rolled = rm.rollback()
    rollback_ok = rolled is not None and rolled.version == before_v

    b_l1 = before_out.metrics.l1_stats
    a_l1 = after_out.metrics.l1_stats
    b_l2 = before_out.metrics.l2_stats
    a_l2 = after_out.metrics.l2_stats

    deltas = {
        "l1_dropped_delta": a_l1.get("dropped_l1", 0) - b_l1.get("dropped_l1", 0),
        "l2_ignored_delta": a_l2.get("ignored", 0) - b_l2.get("ignored", 0),
        "l2_buffered_digest_delta": a_l2.get("buffered_digest", 0) - b_l2.get("buffered_digest", 0),
        "l2_digests_flushed_delta": a_l2.get("digests_flushed", 0) - b_l2.get("digests_flushed", 0),
        "llm_calls_delta": after_out.metrics.llm_calls - before_out.metrics.llm_calls,
        "total_tokens_delta": after_out.metrics.total_tokens - before_out.metrics.total_tokens,
        "urgent_recall_before": before_out.metrics.urgent_recall,
        "urgent_recall_after": after_out.metrics.urgent_recall,
    }

    return RuleComparisonReport(
        instruction=instruction,
        update_result=upd,
        before_version=before_v,
        after_version=after_v,
        before_metrics=before_out.metrics,
        after_metrics=after_out.metrics,
        deltas=deltas,
        llm_compiler_meta=llm_meta,
        rollback_verified=rollback_ok,
    )
