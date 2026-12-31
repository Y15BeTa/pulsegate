"""Automated evaluation CLI for PulseGate (offline full suite + guarded live model benchmark).

Usage:
    python -m pulsegate.eval --check
    python -m pulsegate.eval --live --model deepseek-flash --max-calls 80 --max-cost-cny 2.0
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pulsegate.llm import BudgetGuard, DeterministicMockBackend, OpenAICompatibleBackend  # noqa: E402
from pulsegate.pipeline import BenchmarkMetrics, RunMode, run_benchmark_mode  # noqa: E402
from pulsegate.replay import generate_benchmark_scenario, generate_live_compact_benchmark  # noqa: E402
from pulsegate.rule_comparison import RuleComparisonReport, run_rule_update_comparison  # noqa: E402
from pulsegate.rules import NaturalLanguageRuleCompiler, RuleManager  # noqa: E402


def _pct_reduction(baseline: float, current: float) -> float:
    if baseline <= 0:
        return 0.0
    return round((1.0 - (current / baseline)) * 100.0, 2)


def generate_comparison_chart(
    runs: dict[str, dict[str, BenchmarkMetrics]],
    rule_cmp: RuleComparisonReport,
    output_path: Path,
) -> None:
    """Render a clean 2x2 matplotlib comparison figure to PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "PulseGate Evaluation: 4-Layer Funnel vs Direct-Push Baseline (concurrency = 1 & 2)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    modes_order = [
        (RunMode.DIRECT_PUSH.value, "Direct-Push\n(Baseline)", "#d9534f"),
        (RunMode.ABLATION_L1.value, "+L1\n(Noise Filter)", "#f0ad4e"),
        (RunMode.ABLATION_L1_L2.value, "+L1+L2\n(Rules+Batch)", "#5bc0de"),
        (RunMode.PULSEGATE_FULL.value, "PulseGate Full\n(+L3+L4)", "#2e8b57"),
    ]

    # Panel 1: Token consumption ablation (c=1)
    ax1 = axes[0, 0]
    c1 = runs["c1"]
    labels = [lbl for _, lbl, _ in modes_order]
    tok_vals = [c1[m].total_tokens for m, _, _ in modes_order]
    colors = [col for _, _, col in modes_order]
    bars = ax1.bar(labels, tok_vals, color=colors, width=0.58, edgecolor="#222222", linewidth=0.6)
    base_tok = tok_vals[0]
    for bar, val in zip(bars, tok_vals):
        red = _pct_reduction(base_tok, val)
        annot = f"{val:,}\n(-{red:.1f}%)" if val != base_tok else f"{val:,}\n(base)"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(tok_vals) * 0.02,
            annot,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_title("A. Total Token Cost Ablation (concurrency=1)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Total Tokens")
    ax1.set_ylim(0, max(tok_vals) * 1.24 if tok_vals else 100)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: User Chat P95 Queue Wait Latency (c=1 vs c=2)
    ax2 = axes[0, 1]
    c2 = runs["c2"]
    x_pos = [0, 1, 2, 3]
    width = 0.36
    c1_wait = [c1[m].chat_wait_p95_ms for m, _, _ in modes_order]
    c2_wait = [c2[m].chat_wait_p95_ms for m, _, _ in modes_order]
    b1 = ax2.bar([x - width / 2 for x in x_pos], c1_wait, width=width, label="concurrency=1", color="#3b7ddd")
    b2 = ax2.bar([x + width / 2 for x in x_pos], c2_wait, width=width, label="concurrency=2", color="#17a2b8")
    max_w = max(c1_wait + c2_wait + [10.0])
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max_w * 0.02,
            f"{h:.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_title("B. Interactive Chat P95 Queue Wait (ms, lower is better)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("P95 Wait Latency (ms)")
    ax2.set_ylim(0, max_w * 1.22)
    ax2.legend(frameon=True, fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Urgent Recall vs False Alarm Rate (c=1)
    ax3 = axes[1, 0]
    recall_vals = [c1[m].urgent_recall * 100.0 for m, _, _ in modes_order]
    far_vals = [c1[m].false_alarm_rate * 100.0 for m, _, _ in modes_order]
    br = ax3.bar([x - width / 2 for x in x_pos], recall_vals, width=width, label="P0 Urgent Recall (%)", color="#2e8b57")
    bf = ax3.bar([x + width / 2 for x in x_pos], far_vals, width=width, label="False Alarm Rate (%)", color="#d9534f")
    for bar in list(br) + list(bf):
        h = bar.get_height()
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.8,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(labels, fontsize=8.5)
    ax3.set_title("C. Proactive Alert Quality: Recall vs False Alarm Rate", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Percentage (%)")
    ax3.set_ylim(0, 132)
    ax3.legend(frameon=True, fontsize=8.5, loc="upper center", ncol=2)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 4: Chat NL Dynamic Rule Update (Before vs After on Same Replay)
    ax4 = axes[1, 1]
    cats = ["L1 Dropped", "L2 Ignored", "L2 Buffered\nDigest", "P0 Recalled"]
    b_l1 = rule_cmp.before_metrics.l1_stats
    a_l1 = rule_cmp.after_metrics.l1_stats
    b_l2 = rule_cmp.before_metrics.l2_stats
    a_l2 = rule_cmp.after_metrics.l2_stats
    before_vals = [
        b_l1.get("dropped_l1", 0),
        b_l2.get("ignored", 0),
        b_l2.get("buffered_digest", 0),
        rule_cmp.before_metrics.urgent_recalled,
    ]
    after_vals = [
        a_l1.get("dropped_l1", 0),
        a_l2.get("ignored", 0),
        a_l2.get("buffered_digest", 0),
        rule_cmp.after_metrics.urgent_recalled,
    ]
    cx = [0, 1, 2, 3]
    bb = ax4.bar([x - width / 2 for x in cx], before_vals, width=width, label=f"Before (v{rule_cmp.before_version})", color="#6c757d")
    ba = ax4.bar([x + width / 2 for x in cx], after_vals, width=width, label=f"After NL Rule (v{rule_cmp.after_version})", color="#6f42c1")
    max_c = max(before_vals + after_vals + [10])
    for bar in list(bb) + list(ba):
        h = bar.get_height()
        ax4.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max_c * 0.02,
            f"{int(h)}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax4.set_xticks(cx)
    ax4.set_xticklabels(cats, fontsize=8.5)
    ax4.set_title("D. Chat Natural-Language Hot Rule Update Effect", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Event Count")
    ax4.set_ylim(0, max_c * 1.24)
    ax4.legend(frameon=True, fontsize=8.5)
    ax4.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def format_offline_markdown_report(
    runs: dict[str, dict[str, BenchmarkMetrics]],
    rule_cmp: RuleComparisonReport,
    checks: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# PulseGate Offline Evaluation Report",
        "",
        f"- Overall Status: `{'PASS' if checks['all_passed'] else 'FAIL'}`",
        "- Benchmark: `pulsegate_multimodal_v1` (5 scenarios, 3+ modalities, deterministic 0-CNY offline mock backend)",
        "",
        "## 1. Main Comparison & Ablation Table",
        "",
        "| Concurrency | Mode | LLM Calls | Total Tokens | Token Reduction | Chat P95 Wait (ms) | Chat Wait Reduction | P0 Recall | False Alarm Rate |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c_key, c_num in (("c1", 1), ("c2", 2)):
        base = runs[c_key][RunMode.DIRECT_PUSH.value]
        for mode in (RunMode.DIRECT_PUSH, RunMode.ABLATION_L1, RunMode.ABLATION_L1_L2, RunMode.PULSEGATE_FULL):
            m = runs[c_key][mode.value]
            tok_red = _pct_reduction(base.total_tokens, m.total_tokens)
            wait_red = _pct_reduction(base.chat_wait_p95_ms, m.chat_wait_p95_ms)
            lines.append(
                f"| `c={c_num}` | `{mode.value}` | {m.llm_calls} | {m.total_tokens:,} | "
                f"{tok_red:.1f}% | {m.chat_wait_p95_ms:.1f} | {wait_red:.1f}% | "
                f"{m.urgent_recall * 100:.1f}% ({m.urgent_recalled}/{m.urgent_total}) | {m.false_alarm_rate * 100:.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 2. Chat Natural-Language Dynamic Rule Update (Before vs After)",
            "",
            f"- Instruction: `{rule_cmp.instruction}`",
            f"- Version transition: `v{rule_cmp.before_version} -> v{rule_cmp.after_version}` (rollback verified: `{rule_cmp.rollback_verified}`)",
            f"- Applied changes: `{', '.join(rule_cmp.update_result.applied_changes)}`",
            f"- L1 dropped delta: `{rule_cmp.deltas['l1_dropped_delta']:+d}` (86% memory warnings suppressed after raising threshold to 90%)",
            f"- L2 ignored delta: `{rule_cmp.deltas['l2_ignored_delta']:+d}` (afternoon casual group muted at zero tokens)",
            f"- L2 buffered digest delta: `{rule_cmp.deltas['l2_buffered_digest_delta']:+d}`",
            f"- P0 urgent recall: `{rule_cmp.deltas['urgent_recall_before'] * 100:.1f}% -> {rule_cmp.deltas['urgent_recall_after'] * 100:.1f}%` (buried urgent keywords still trigger `notify_now`)",
            "",
            "## 3. Acceptance Gate Checks",
            "",
        ]
    )
    for name, passed in checks["items"].items():
        lines.append(f"- [{'x' if passed else ' '}] `{name}`: `{'PASS' if passed else 'FAIL'}`")
    lines.append("")
    return "\n".join(lines)


async def run_offline_eval(
    *,
    output_dir: Path = Path("eval_outputs"),
    latency_scale: float = 0.65,
    timeline_compress: float = 0.002,
) -> tuple[dict[str, Any], bool]:
    """Run full offline benchmark across c=1 and c=2, ablations, and rule-update comparison."""
    benchmark = generate_benchmark_scenario(seed=42)
    runs: dict[str, dict[str, BenchmarkMetrics]] = {"c1": {}, "c2": {}}

    for c_key, concurrency in (("c1", 1), ("c2", 2)):
        for mode in (RunMode.DIRECT_PUSH, RunMode.ABLATION_L1, RunMode.ABLATION_L1_L2, RunMode.PULSEGATE_FULL):
            backend = DeterministicMockBackend(latency_scale=latency_scale)
            out = await run_benchmark_mode(
                benchmark,
                backend,
                mode=mode,
                concurrency=concurrency,
                timeline_compress=timeline_compress,
            )
            runs[c_key][mode.value] = out.metrics

    rule_cmp = await run_rule_update_comparison(
        benchmark,
        "下午屏蔽闲聊群，但提到上线或故障立刻提醒；把内存告警阈值调到 90%",
        backend=DeterministicMockBackend(latency_scale=0.15),
        concurrency=1,
        timeline_compress=0.001,
    )

    check_items: dict[str, bool] = {}
    summary_deltas: dict[str, Any] = {}
    for c_key in ("c1", "c2"):
        dp = runs[c_key][RunMode.DIRECT_PUSH.value]
        pg = runs[c_key][RunMode.PULSEGATE_FULL.value]
        tok_red = _pct_reduction(dp.total_tokens, pg.total_tokens)
        wait_red = _pct_reduction(dp.chat_wait_p95_ms, pg.chat_wait_p95_ms)
        summary_deltas[c_key] = {
            "token_reduction_pct": tok_red,
            "chat_wait_p95_reduction_pct": wait_red,
            "pulsegate_urgent_recall": pg.urgent_recall,
            "pulsegate_false_alarm_rate": pg.false_alarm_rate,
            "direct_push_false_alarm_rate": dp.false_alarm_rate,
        }
        check_items[f"{c_key}_token_reduction_ge_80pct"] = tok_red >= 80.0
        check_items[f"{c_key}_chat_zero_timeouts"] = pg.chat_timeouts == 0
        check_items[f"{c_key}_chat_wait_p95_reduction_ge_70pct"] = wait_red >= 70.0
        check_items[f"{c_key}_urgent_recall_ge_95pct"] = pg.urgent_recall >= 0.95
        check_items[f"{c_key}_false_alarm_no_worse_than_baseline"] = pg.false_alarm_rate <= dp.false_alarm_rate

    check_items["rule_update_verified_with_rollback"] = (
        rule_cmp.update_result.matched
        and rule_cmp.rollback_verified
        and rule_cmp.deltas["l2_ignored_delta"] > 0
        and rule_cmp.deltas["l1_dropped_delta"] >= 1
    )
    all_passed = all(check_items.values())
    checks = {"all_passed": all_passed, "items": check_items, "summary_deltas": summary_deltas}

    output_dir.mkdir(parents=True, exist_ok=True)
    report_payload = {
        "evaluation_version": "2.0-fair-mock",
        "methodology": "Same deterministic urgency policy for baseline and triage; mock quality is not semantic validation. Queue wait is not TTFT; priority affects queued tasks only.",
        "benchmark": {
            "name": benchmark.name,
            "total_signals": len(benchmark.signals),
            "total_chats": len(benchmark.chat_turns),
            "urgent_ground_truth": len(benchmark.ground_truth.urgent_signal_ids),
            "scenarios": benchmark.ground_truth.scenario_counts,
        },
        "runs": {
            c_key: {mode_name: m.model_dump() for mode_name, m in mode_map.items()}
            for c_key, mode_map in runs.items()
        },
        "rule_comparison": rule_cmp.model_dump(),
        "checks": checks,
    }
    (output_dir / "report.json").write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "report.md").write_text(
        format_offline_markdown_report(runs, rule_cmp, checks), encoding="utf-8"
    )
    generate_comparison_chart(runs, rule_cmp, output_dir / "comparison.png")
    return report_payload, all_passed


async def run_live_eval(
    *,
    model_profile: str = "deepseek-flash",
    max_calls: int = 80,
    max_cost_cny: float = 2.0,
    output_dir: Path = Path("eval_outputs"),
    seed: int = 42,
    concurrency: int = 1,
    fresh: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Run guarded live benchmark on an OpenAI-compatible model with JSONL checkpointing."""
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "live_calls.jsonl"
    guard = BudgetGuard(
        max_calls=max_calls,
        max_cost_cny=max_cost_cny,
        checkpoint_path=checkpoint_path,
    )
    backend = OpenAICompatibleBackend(
        profile_name=model_profile,
        budget_guard=guard,
        replay_cached_latency_scale=1.0,
        use_cache=not fresh,
    )
    benchmark = generate_live_compact_benchmark(seed=seed)

    # 1. Direct-Push baseline (concurrency=1)
    dp_out = await run_benchmark_mode(
        benchmark,
        backend,
        mode=RunMode.DIRECT_PUSH,
        concurrency=concurrency,
        timeline_compress=0.002,
        chat_timeout_sec=120.0,
    )

    # 2. PulseGate Full (concurrency=1)
    pg_out = await run_benchmark_mode(
        benchmark,
        backend,
        mode=RunMode.PULSEGATE_FULL,
        concurrency=concurrency,
        timeline_compress=0.002,
        chat_timeout_sec=120.0,
    )

    # 3. Live Chat NL rule compilation + zero-token L1/L2 verification on the same stream
    rule_manager = RuleManager()
    instruction = "下午屏蔽闲聊群，但提到上线或故障立刻提醒；把内存告警阈值调到 90%"
    upd, llm_meta = await NaturalLanguageRuleCompiler.compile_with_llm_async(instruction, rule_manager, backend)
    # Run L1/L2 zero-token simulation before/after (0 extra API calls!) to verify immediate rule effect
    from pulsegate.funnel import L1NoiseFilter, L2RuleAndWindowLayer  # noqa: PLC0415

    def _simulate_l1_l2(rm: RuleManager) -> dict[str, int]:
        l1_sim = L1NoiseFilter(rule_manager=rm)
        l2_sim = L2RuleAndWindowLayer(rm)
        for sig in benchmark.signals:
            ev = l1_sim.process(sig)
            if ev is not None:
                l2_sim.process(ev)
        l1_s = l1_sim.stats()
        l2_s = l2_sim.stats()
        return {
            "l1_dropped": int(l1_s["dropped_l1"]),
            "l2_ignored": int(l2_s["ignored"]),
            "l2_buffered": int(l2_s["buffered_digest"]),
            "l2_notify_now": int(l2_s["routed_notify_now"]),
        }

    before_l12 = _simulate_l1_l2(RuleManager())
    after_l12 = _simulate_l1_l2(rule_manager)

    token_red = _pct_reduction(dp_out.metrics.total_tokens, pg_out.metrics.total_tokens)
    wait_red = _pct_reduction(dp_out.metrics.chat_wait_p95_ms, pg_out.metrics.chat_wait_p95_ms)
    budget_summary = guard.summary()

    checks = {
        "token_reduction_ge_80pct": token_red >= 80.0,
        "within_max_calls": budget_summary["calls_made"] <= max_calls,
        "within_max_cost_cny": budget_summary["spent_cny"] <= max_cost_cny,
        "pulsegate_urgent_recall_ge_95pct": pg_out.metrics.urgent_recall >= 0.95,
        "rule_hot_update_matched": upd.matched,
    }
    all_passed = all(checks.values())

    live_payload = {
        "evaluation_version": "2.0-fair-mock",
        "seed": seed,
        "concurrency": concurrency,
        "fresh": fresh,
        "model_id": backend.profile.model_id,
        "checkpoint_hits": dp_out.metrics.checkpoint_hits + pg_out.metrics.checkpoint_hits,
        "case_evidence": {
            mode: {
                "missed_urgent_ids": sorted(benchmark.ground_truth.urgent_signal_ids - {a.event_id for a in out.alerts}),
                "false_alarm_ids": sorted(benchmark.ground_truth.non_urgent_signal_ids & {a.event_id for a in out.alerts}),
                "alerts": [a.model_dump(mode="json") for a in out.alerts],
                "chat_replies": out.chat_replies,
            } for mode, out in (("direct_push", dp_out), ("pulsegate_full", pg_out))
        },
        "model_profile": model_profile,
        "benchmark": {
            "name": benchmark.name,
            "total_signals": len(benchmark.signals),
            "total_chats": len(benchmark.chat_turns),
            "urgent_ground_truth": len(benchmark.ground_truth.urgent_signal_ids),
        },
        "direct_push": dp_out.metrics.model_dump(),
        "pulsegate_full": pg_out.metrics.model_dump(),
        "comparison": {
            "token_reduction_pct": token_red,
            "chat_wait_p95_reduction_pct": wait_red,
        },
        "live_rule_update": {
            "instruction": instruction,
            "update_result": upd.model_dump(),
            "llm_compiler_meta": llm_meta,
            "before_l1_l2": before_l12,
            "after_l1_l2": after_l12,
        },
        "budget": budget_summary,
        "checks": checks,
        "all_passed": all_passed,
    }

    (output_dir / "live_report.json").write_text(
        json.dumps(live_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        f"# PulseGate Live Model Evaluation Report (`{model_profile}`)",
        "",
        f"- Overall Status: `{'PASS' if all_passed else 'FAIL'}`",
        f"- Model Profile: `{model_profile}` (OpenAI-compatible endpoint)",
        f"- Budget Used: `{budget_summary['calls_made']} / {max_calls}` calls, `{budget_summary['spent_cny']:.6f} / {max_cost_cny:.2f}` CNY",
        "- Checkpoint File: `eval_outputs/live_calls.jsonl` (sanitized, zero API keys)",
        "",
        f"## 1. Direct-Push vs PulseGate (Live API, `concurrency={concurrency}`)",
        "",
        "| Mode | LLM Calls | Prompt Tokens | Completion Tokens | Total Tokens | Cost (CNY) | Chat P95 Wait (ms) | P0 Recall | False Alarm Rate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `direct_push` | {dp_out.metrics.llm_calls} | {dp_out.metrics.prompt_tokens:,} | {dp_out.metrics.completion_tokens:,} | "
        f"{dp_out.metrics.total_tokens:,} | {dp_out.metrics.total_cost_cny:.6f} | {dp_out.metrics.chat_wait_p95_ms:.1f} | "
        f"{dp_out.metrics.urgent_recall * 100:.1f}% ({dp_out.metrics.urgent_recalled}/{dp_out.metrics.urgent_total}) | {dp_out.metrics.false_alarm_rate * 100:.2f}% |",
        f"| `pulsegate_full` | {pg_out.metrics.llm_calls} | {pg_out.metrics.prompt_tokens:,} | {pg_out.metrics.completion_tokens:,} | "
        f"{pg_out.metrics.total_tokens:,} | {pg_out.metrics.total_cost_cny:.6f} | {pg_out.metrics.chat_wait_p95_ms:.1f} | "
        f"{pg_out.metrics.urgent_recall * 100:.1f}% ({pg_out.metrics.urgent_recalled}/{pg_out.metrics.urgent_total}) | {pg_out.metrics.false_alarm_rate * 100:.2f}% |",
        "",
        f"- **Token Reduction**: `{token_red:.2f}%` (target >= 80%)",
        f"- **Chat P95 Queue Wait Reduction**: `{wait_red:.2f}%`",
        "",
        "## 2. Live Chat Natural-Language Rule Compilation & Hot Update",
        "",
        f"- Instruction: `{instruction}`",
        f"- Compiled by LLM JSON: `{llm_meta.get('used_llm_json')}` (tokens={llm_meta.get('tokens', 0)}, cost={llm_meta.get('cost_cny', 0.0):.6f} CNY)",
        f"- Applied Summary: `{upd.summary}`",
        f"- Before L1/L2 routing: `{before_l12}`",
        f"- After L1/L2 routing: `{after_l12}`",
        "",
        "## 3. Acceptance Checks",
        "",
    ]
    for k, ok in checks.items():
        md_lines.append(f"- [{'x' if ok else ' '}] `{k}`: `{'PASS' if ok else 'FAIL'}`")
    md_lines.append("")

    (output_dir / "live_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return live_payload, all_passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PulseGate evaluation runner")
    parser.add_argument("--check", action="store_true", help="Run full offline benchmark and enforce acceptance thresholds")
    parser.add_argument("--live", action="store_true", help="Run budgeted live model benchmark via OpenAI-compatible API")
    parser.add_argument("--model", default="deepseek-flash", help="Live model profile (deepseek-flash | hy4-flash | qwen4-max | local)")
    parser.add_argument("--max-calls", type=int, default=80, help="Hard call ceiling for --live mode")
    parser.add_argument("--max-cost-cny", type=float, default=2.0, help="Hard CNY cost ceiling for --live mode")
    parser.add_argument("--output-dir", default="eval_outputs", help="Output directory for reports and charts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, choices=[1, 2], default=1)
    parser.add_argument("--fresh", action="store_true", help="Disable response cache for actual timing measurements")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    if args.live:
        payload, passed = asyncio.run(
            run_live_eval(
                model_profile=args.model,
                max_calls=args.max_calls,
                max_cost_cny=args.max_cost_cny,
                output_dir=out_dir,
                seed=args.seed, concurrency=args.concurrency, fresh=args.fresh,
            )
        )
        print(
            f"[LIVE:{args.model}] status={'PASS' if passed else 'FAIL'} "
            f"token_reduction={payload['comparison']['token_reduction_pct']:.2f}% "
            f"calls={payload['budget']['calls_made']}/{args.max_calls} "
            f"cost={payload['budget']['spent_cny']:.6f} CNY"
        )
        return 0 if passed else 1

    # Default / --check offline full benchmark
    payload, passed = asyncio.run(run_offline_eval(output_dir=out_dir))
    c1 = payload["checks"]["summary_deltas"]["c1"]
    c2 = payload["checks"]["summary_deltas"]["c2"]
    print(
        f"[OFFLINE] status={'PASS' if passed else 'FAIL'} "
        f"c1_tok_red={c1['token_reduction_pct']:.1f}% c1_wait_red={c1['chat_wait_p95_reduction_pct']:.1f}% "
        f"c2_tok_red={c2['token_reduction_pct']:.1f}% c2_wait_red={c2['chat_wait_p95_reduction_pct']:.1f}% "
        f"recall={c1['pulsegate_urgent_recall'] * 100:.1f}%"
    )
    return 0 if (passed or not args.check) else 1


if __name__ == "__main__":
    sys.exit(main())
