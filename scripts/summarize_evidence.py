"""Generate public-safe evidence/report from a completed local evaluation directory."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runs", default="eval_outputs/release-v2")
parser.add_argument("--audio", default="eval_outputs/audio-v2/report.json")
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
runs = root / args.runs
docs = root / "docs"
offline = json.loads((runs / "offline/report.json").read_text())
local = []
for path in sorted(runs.glob("local-*/live_report.json")):
    raw = json.loads(path.read_text())
    local.append({key: raw[key] for key in ("seed", "concurrency", "fresh", "checkpoint_hits", "benchmark", "direct_push", "pulsegate_full", "comparison", "checks", "all_passed")})
    local[-1]["rule_compiler_used_llm_json"] = raw["live_rule_update"]["llm_compiler_meta"]["used_llm_json"]
    local[-1]["failure_ids"] = {mode: {key: value for key, value in evidence.items() if key.endswith("_ids")}
                                for mode, evidence in raw.get("case_evidence", {}).items()}
assert len(local) >= 4, "Expected three c=1 runs and a c=2 smoke run"
payload = {
    "evaluation_version": "2.0-fair-mock", "verified_date": "2026-12-31",
    "hardware": {"platform": platform.system(), "architecture": platform.machine()},
    "local_model": "mlx-community/Qwen2.5-0.5B-Instruct-4bit", "server": "mlx-lm 0.32.2",
    "server_admission": "one prompt/decode request; application c=1 or c=2 as labelled",
    "protocol": "Fixed small synthetic streams; baseline first; response cache disabled; server prompt cache size=1. Not a randomized broad quality study.",
    "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root / "src/pulsegate").rglob("*.py"))},
    "offline": offline, "local_runs": local,
}
(docs / "evaluation.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
audio = json.loads((root / args.audio).read_text())
(docs / "audio-evaluation.json").write_text(json.dumps(audio, ensure_ascii=False, indent=2) + "\n")
(docs / "comparison.png").write_bytes((runs / "offline/comparison.png").read_bytes())
rows = []
for row in local:
    dp, pg = row["direct_push"], row["pulsegate_full"]
    rows.append(f"| {row['concurrency']} | {row['seed']} | {dp['llm_calls']} / {pg['llm_calls']} | {dp['total_tokens']} / {pg['total_tokens']} | {row['comparison']['token_reduction_pct']:.2f}% | {dp['chat_wait_p95_ms']:.1f} / {pg['chat_wait_p95_ms']:.1f} | {pg['urgent_recalled']}/{pg['urgent_total']} | {pg['false_alarm_rate']:.1%} |")
c1 = [row for row in local if row["concurrency"] == 1]
token_mean = statistics.mean(row["comparison"]["token_reduction_pct"] for row in c1)
wait_mean = statistics.mean(row["comparison"]["chat_wait_p95_reduction_pct"] for row in c1)
report = '''# PulseGate Technical Report

This report describes the implemented prototype, reproducible measurements, and known failures for Topic 5.1. Source is published on GitHub and ModelScope Studio, competition registration is submitted, and the hosted public replay Docker app is running and verified; Mentor review remains pending.

Quick links: [demo recording](demo.mp4), [evaluation JSON](evaluation.json), [ASR cases](audio-evaluation.json), [source/reproduction](../README.md), [submission status](../SUBMISSION.md).

## 1. Project introduction

PulseGate is an event-driven Personal Agent harness for one or two admitted model requests. It separates asynchronous voice, visual, telemetry, and office events from the user's conversation, with local filtering and compact incremental context. This is a working engineering prototype, not a validated always-on safety assistant.

## 2. Value and completed work

Implemented: typed event adapters, zero-token noise filtering, versioned four-action rules, bounded deduplication and aggregation, queued priority scheduling, automatic digest expiry, interactive chat, natural-language rule updates with fallback, rollback/export/optional private persistence, offline multimodal replay, baseline and ablations, real local-model measurements, optional local ASR, browser window sharing, host telemetry, and opt-in desktop notifications. Audio/images are processed in memory. The web runtime does not save user chat or model responses to checkpoints.

The delivery includes locked dependencies, a diagnostic command, one-command verification, CI configuration, wheel/sdist/source packaging, a public replay Docker configuration, and a recorded console walkthrough. [Hosted CI](https://github.com/Y15BeTa/pulsegate/actions/runs/53283688285) passed tests, offline evaluation and builds on Python 3.11 and 3.12. The public replay Docker image is deployed and verified running on [ModelScope Studio (`Y15BeTa/pulsegate`)](https://modelscope.cn/studios/Y15BeTa/pulsegate) with replay comparison, signal injection, chat, NL rule editing, rollback, and public-demo hardware guards verified live on 2027-01-02.

## 3. Architecture and technical approach

```mermaid
flowchart TD
  A[Browser microphone] --> B[Energy gate and local Whisper ASR]
  C[Shared window / host metrics / office events] --> D[L1 typed adapters]
  B --> D
  D --> E[L2 routing and bounded aggregation]
  E --> F[Immediate rule-based alert]
  E --> G[Expired compact digests]
  G --> H[Lane 2 background model summaries]
  U[User chat and rule compiler] --> I[Lane 0 model requests]
  I --> J[Shared bounded priority scheduler]
  H --> J
  J --> K[Model-agnostic backend]
  F --> L[Incremental context / notification UI]
  K --> L
```

Signals carry IDs, source/modality, timestamps, priority hints, compact summaries and references. Ground-truth labels remain outside events. L1 performs PCM energy gating, pHash image deduplication, telemetry edge detection and office-message filtering. L2 chooses notify/digest/log/ignore and deduplicates ordinary events. Each bucket is capped at 64 events; there are at most 64 buckets and 4,096 fingerprints. Event feeds, alerts, scheduler traces and conversational context are also bounded.

User chat and background summaries share one model scheduler in the live console. Chat overtakes queued low-priority work; it does **not** interrupt an already-running generation. Residual execution time, provider latency and CPU/GPU contention can still delay chat. The legacy `PreemptiveScheduler` name is retained for compatibility and its actual semantics are documented. Explicit urgent rules produce immediate alerts without model triage in the web runtime; replay evaluation additionally exercises the model-triage lane. These two paths must not be conflated.

ASR is separate: CPU int8, two threads, one in-flight request, no audio backlog. Browser segmentation uses 250 ms pre-roll, 600 ms silence, and an eight-second cap. Server-side checks reject malformed, oversized, multichannel or too-long WAVs and require sustained energy before ASR. Window sharing captures only the explicitly selected surface; no OCR or visual semantic understanding is implemented.

## 4. Reproduction guide

```bash
./scripts/verify.sh
./scripts/run_demo.sh
uv run --frozen pulsegate doctor
uv run --frozen --extra audio pulsegate audio-setup
```

The default replay needs no model, keys or hardware. For Apple Silicon, run `./scripts/local_model.sh` in a second terminal, then:

```bash
LOCAL_LLM_BASE_URL=http://127.0.0.1:8081/v1 LOCAL_LLM_MODEL=default_model \\
  uv run --frozen pulsegate eval --live --model local --fresh \\
  --max-calls 60 --max-cost-cny 0 --output-dir eval_outputs/local-reproduction
uv run --frozen --extra dev --extra audio pulsegate audio-eval \\
  --output-dir eval_outputs/audio-reproduction
```

Audio evaluation uses macOS TTS and ffmpeg; other platforms can run replay or supply microphone PCM through the console. Model weights live outside the repository. Optional rule persistence uses `--rules-file ~/.config/pulsegate/rules.json`; only rules survive restart, not rollback history or chats. Public Docker mode disables hardware endpoints and paid backend switching. The replay demo is shared in-memory state, not a multi-user private assistant service.

## 5. Results and evaluation

### Protocol and scope

The offline benchmark contains 240 synthetic mixed signals, 18 user chat turns, five traffic scenarios and eight urgent labels. The real local comparison uses a compact 34-signal/four-chat stream with three urgent labels and the same 4-bit Qwen2.5-0.5B-Instruct model for both modes. MLX-LM 0.32.2 serves a single prompt/decode slot on Apple Silicon. Application admission is one or two as labelled. Every listed real run uses `--fresh` and has zero response-checkpoint hits.

Seeds 42/43/44 provide three c=1 runs; c=2 is a smoke check against the same single-slot server, not evidence of two-way hardware parallelism. Small seed changes do not create independently sampled real-world tasks. Baseline runs precede PulseGate; model/server warm state and a one-entry KV cache may affect latency. Queue wait is measured at scheduler admission. End-to-end response latency includes generation. **TTFT is not measured.** API token usage is measured on real runs; mock token usage is estimated.

| App concurrency | Seed | Calls DP / PG | Tokens DP / PG | Token reduction | Chat P95 queue ms DP / PG | PG urgent recall | PG false alarms |
|---|---|---|---|---|---|---|---|
''' + "\n".join(rows) + f'''

Across the three c=1 runs, mean token reduction is **{token_mean:.2f}%** and mean P95 queue-wait reduction is **{wait_mean:.2f}%**. This supports the narrow claim that filtering/aggregation and queued priority reduced work and chat waiting on this fixed small synthetic workload. It does not prove a universal 80% reduction or real-life reminder reliability.

![Offline ablations and queue measurements](comparison.png)

### Fairness correction and semantic failures

Version 1 used a deliberately more permissive Mock policy for Direct-Push than for triage. That quality comparison is invalid and superseded. Version 2 applies the same deterministic urgency policy to both paths and accepts an equal false-alarm rate; the mock remains a software/accounting test, not a language-understanding benchmark.

The tiny real model over-notified on the Direct-Push stream, whereas PulseGate's explicit rules and reduced prompts avoided those errors on the three urgent examples. This reflects the full system configuration and this weak model; it should not be presented as a broad model-quality result. The local model also failed to produce valid rule JSON. The deterministic, validated rule compiler applied the tested instruction; LLM-generated customization is not claimed to have passed.

### Synthetic speech and failure cases

Five OS-generated English/Chinese speech cases yielded **{audio['matched']}/{audio['total']}** matching routes, urgent recall **{audio['urgent_recall']:.0%}** on two positives and false-alarm rate **{audio['false_alarm_rate']:.0%}** on three negatives. The completed fault-drill sentence was still treated as urgent. The Chinese normal note also contained transcription errors. These tests use synthetic voices, not human microphone recordings. Silence skipped ASR and model calls. See the retained transcripts and outcomes in [audio-evaluation.json](audio-evaluation.json).

## 6. Highlights, limitations and future work

The main contribution is a small reusable runtime with zero-token rules, bounded memory and measured priority admission, accompanied by honest mock/real/failure evidence. Known limitations include keyword negation and ambiguity, missing OCR, tiny-model recognition/JSON quality, lossy low-priority backpressure, and lack of in-flight generation preemption. Provider cost checks depend on configured price estimates and are not a guarantee against unknown provider-side billing after network failures. Fresh-response mode excludes response caching, not server KV caching.

Broader held-out user events, real microphone/environment noise, stronger local models, randomized benchmark order, true streaming TTFT, authenticated per-user state and optional provider-supported cancellation are future work. The current low-concurrency scope is a prototype, not production readiness.

## 7. Contributor statement

This is an individual project with AI-assisted engineering and verification. The owner must review the implementation and supply their own final contribution/identity statement. The public source repositories are [GitHub (`Y15BeTa/pulsegate`)](https://github.com/Y15BeTa/pulsegate) and [ModelScope Studio (`Y15BeTa/pulsegate`)](https://modelscope.cn/studios/Y15BeTa/pulsegate). Competition registration has been submitted; Mentor approval and final-stage acceptance are not asserted in this report.

## 8. Acknowledgements and sources

Topic framing and acceptance checklist: [official Topic 5.1](https://yinchao-ms-aiht2027.ms.show/5.1.html) and [competition rules](https://yinchao-ms-aiht2027.ms.show/), checked 2026-12-31. Runtime ASR uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Local inference uses [MLX-LM](https://github.com/ml-explore/mlx-lm) and the [Qwen2.5-0.5B 4-bit community conversion](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit). Upstream licenses remain with their respective projects; weights are not redistributed in the source package.
'''
(docs / "TECHNICAL_REPORT.md").write_text(report)
print(f"Summarized {len(local)} real local-model runs and {audio['total']} synthetic speech cases.")
