# PulseGate

> Event-driven Personal Agent harness for low-concurrency local models (`concurrency = 1~2`) with high-frequency multimodal signal handling.  
> 魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）· 方向五 Personal Agent · 课题 5.1

## Architecture

PulseGate separates high-frequency asynchronous multimodal signals from the user's primary chat loop using a **four-layer zero-token-first funnel** and a **preemptive priority scheduler**:

```text
Multimodal Async Signals (Microphone Audio / System Telemetry & Screen pHash / Chat & Email & Calendar)
   │
   ▼ [L1 Zero-Token Signal Preprocessing]
     • Audio: PCM WAV RMS/ZCR local VAD silence filter + wake-word/keyword transcript wrapper
     • Device: Metric threshold edge detection with hysteresis/cooldown + 64-bit 2D-DCT screen pHash dedup
     • Office: Group-chat filler drop + short-window content fingerprint deduplication
   │
   ▼ [L2 Zero-Token Rule Routing & Sliding-Window Aggregation]
     • Hot-reloadable versioned JSON Rule DSL (notify_now / digest_later / log_only / ignore)
     • Chat natural-language rule compilation (ZH/EN) with instant rollback & L1 threshold sync
     • Sliding-window burst batching (45s) into compact DigestEntry objects
   │
   ▼ [L3 Preemptive Low-Concurrency Scheduler (concurrency = 1 or 2)]
     ├── Lane 0 (Highest): Interactive User Chat — always preempts background signal tasks
     ├── Lane 1 (Urgent):  P0 incident triage & proactive user alerts
     └── Lane 2 (Low):     Periodic batched digest summarization with backpressure protection
   │
   ▼ [L4 Model-Agnostic Execution & Incremental Event Digest]
     • Never flattens raw high-frequency events into main chat history
     • Supports offline 0-CNY deterministic mock, local OpenAI-compatible servers (Ollama /
       llama.cpp / PolyStrata), and cloud OpenAI-compatible endpoints with hard budget guards
       (--max-calls, --max-cost-cny) and JSONL checkpoint resume.
```

## Quickstart (Zero Hardware, Zero API Keys)

```bash
# 1. Create virtual environment & install editable package
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run 100% offline unit & integration tests
pytest -q

# 3. Run full offline evaluation & ablation benchmark (outputs JSON, Markdown, and PNG chart)
python -m pulsegate.eval --check

# 4. Launch the interactive local FastAPI web console
pulsegate demo --host 127.0.0.1 --port 8000
# or: uvicorn pulsegate.web:app --reload
```

## Live Model Evaluation (Optional, Budget-Guarded)

Copy `.env.example` to `.env` and set the desired provider API key (never commit `.env`):

```bash
cp .env.example .env
# Edit .env to set DEEPSEEK_API_KEY / HUNYUAN_API_KEY / QWEN_API_KEY or LOCAL_LLM_BASE_URL

python -m pulsegate.eval --live --model deepseek-flash --max-calls 80 --max-cost-cny 2.0
```

Supported OpenAI-compatible model profiles:
- `deepseek-flash`: sends `{"thinking": {"type": "disabled"}}` to avoid unnecessary reasoning tokens.
- `hy4-flash`: enforces `max_tokens >= 256` to accommodate reasoning token output cleanly.
- `qwen4-max`: high-capacity OpenAI-compatible endpoint.
- `local`: connects to local Ollama / llama.cpp / PolyStrata endpoints at 0 cost.

All live API calls are guarded by `BudgetGuard` (`--max-calls` and `--max-cost-cny`) and cached to a sanitized JSONL checkpoint (`eval_outputs/live_calls.jsonl`) so interrupted runs resume without duplicate billing.

## Offline Benchmark Summary (`pulsegate_multimodal_v1`)

![PulseGate Evaluation Comparison](docs/comparison.png)

Evaluated on 240 deterministic multimodal signals across 5 scenarios (`daily_low_freq`, `chat_storm`, `repeated_sys_alerts`, `urgent_preemption`, `concurrent_user_chat`) + 18 interleaved user chat turns:

| Concurrency | Mode | LLM Calls | Total Tokens | Token Reduction | Chat P95 Wait (ms) | Wait Reduction | P0 Recall | False Alarm Rate |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c=1` | `direct_push` (Baseline) | 258 | 84,927 | 0.0% | 3298.1 | 0.0% | 100.0% (8/8) | 80.17% |
| `c=1` | `ablation_l1` (+L1) | 59 | 9,930 | 88.3% | 355.4 | 89.2% | 100.0% (8/8) | 0.00% |
| `c=1` | `ablation_l1_l2` (+L1+L2) | 27 | 6,556 | 92.3% | 40.3 | 98.8% | 100.0% (8/8) | 0.00% |
| `c=1` | `pulsegate_full` (+L3+L4) | **27** | **6,500** | **92.3%** | **10.7** | **99.7%** | **100.0% (8/8)** | **0.00%** |
| `c=2` | `direct_push` (Baseline) | 258 | 84,927 | 0.0% | 1426.9 | 0.0% | 100.0% (8/8) | 80.17% |
| `c=2` | `pulsegate_full` (+L3+L4) | **27** | **6,640** | **92.2%** | **1.3** | **99.9%** | **100.0% (8/8)** | **0.00%** |

### Live Model Verification (`deepseek-flash`, `concurrency=1`, compact 34-signal + 4-chat stream)

| Mode | LLM Calls | Total Tokens | Cost (CNY) | Chat P95 Wait (ms) | P0 Recall | False Alarm Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct_push` (Baseline) | 38 | 13,195 | 0.036522 | 25,396.3 | 100.0% (3/3) | 0.00% |
| `pulsegate_full` | **8** | **969 (-92.66%)** | **0.003462** | **2,756.1 (-89.15%)** | **100.0% (3/3)** | **0.00%** |

Live Chat natural-language rule compilation (`"下午屏蔽闲聊群，但提到上线或故障立刻提醒；把内存告警阈值调到 90%"`) compiled to validated JSON DSL in 1 call (400 tokens, 0.001796 CNY) and immediately took effect on L1/L2 (`l1_dropped: 25→26`, `l2_ignored: 0→4`, `l2_buffered: 6→1`, `l2_notify_now: 3→3`).

## Natural-Language Dynamic Rule Updates

Users can modify L1/L2 rules directly from the main chat window with zero restart:
- `"下午屏蔽闲聊群，但提到上线或故障立刻提醒"` → adds afternoon `ignore` rule for `casual_group` while preserving higher-priority `notify_now` for urgent keywords.
- `"把内存告警阈值调到 90%"` → hot-propagates threshold directly to L1 `SystemMetricAdapter`.
- `"回滚规则"` / `"恢复默认规则"` → instant version rollback or reset.

## Interactive Web Console & ModelScope Studio Deployment

Run locally:

```bash
pulsegate demo --host 127.0.0.1 --port 8000
```

Features in the single-page console:
- **Live Backend Switcher**: switch between 0-CNY Offline Mock, local Ollama/llama.cpp, or budget-guarded live API profiles (`deepseek-flash`, `hy4-flash`).
- **Opt-in Real Host Telemetry**: one-click read-only sampling of local CPU, memory, and battery metrics fed straight through the L1/L2 funnel (zero OS permission popups).
- **One-Click Replay Comparison & Natural-Language Rule Editing**: edit rules in plain Chinese/English and roll back versions live.

Deploy to Docker / ModelScope Studio (port `7860`):

```bash
docker build -t pulsegate-demo .
docker run -p 7860:7860 pulsegate-demo
```

## Project Layout

```text
src/pulsegate/
├── schema.py            # Unified LLM-friendly event schema & data models
├── adapters/
│   ├── base.py          # Abstract SignalAdapter interface
│   ├── audio.py         # Deterministic PCM WAV synthesizer & zero-token local VAD
│   ├── device.py        # System metric hysteresis/cooldown + 64-bit 2D-DCT screen pHash
│   └── office.py        # Group chat / email / calendar normalizer & fingerprint dedup
├── live_telemetry.py    # Zero-dependency opt-in local CPU/Memory/Battery sampler
├── replay.py            # Deterministic 5-scenario multimodal replay benchmark
├── rules.py             # Versioned JSON Rule DSL, hot-reload/rollback, Chat NL compiler
├── rule_comparison.py   # Before/After replay comparison for dynamic rule edits
├── funnel.py            # L1NoiseFilter, L2RuleAndWindowLayer, L4 EventDigestWorkbench
├── scheduler.py         # L3 Preemptive low-concurrency scheduler (Lane 0 / 1 / 2)
├── llm.py               # DeterministicMockBackend, OpenAICompatibleBackend, BudgetGuard
├── pipeline.py          # Direct-Push baseline, ablations, and PulseGate Full runner
├── eval.py              # CLI evaluation suite (--check offline / --live budgeted)
├── web.py               # Lightweight FastAPI + single-page HTML interactive console
└── cli.py               # `pulsegate eval` and `pulsegate demo` CLI entrypoint
docs/comparison.png      # Reproducible 4-panel benchmark & ablation chart
Dockerfile               # Container image for ModelScope Studio / Spaces deployment
tests/                   # 100% offline pytest suite (adapters, scheduler, rules, budget, web)
```

## License

MIT License (see `LICENSE`).
