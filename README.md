# PulseGate

> Event-driven Personal Agent harness for low-concurrency local models (`concurrency = 1~2`) with high-frequency multimodal signal handling.  
> 魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）· 方向五 Personal Agent · 课题 5.1

Source: [GitHub repository](https://github.com/Y15BeTa/pulsegate) · [ModelScope Studio and source](https://modelscope.cn/studios/Y15BeTa/pulsegate). The hosted replay demo uses the Mock backend; real capture and local-model evaluation are available through the local installation.

## Architecture

PulseGate separates high-frequency asynchronous multimodal signals from the user's primary chat loop using a **four-layer zero-token-first funnel** and a **bounded priority scheduler**:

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
   ▼ [L3 Bounded Priority Scheduler (concurrency = 1 or 2)]
     ├── Lane 0 (Highest): Interactive User Chat — overtakes queued background tasks
     ├── Lane 1 (Urgent):  P0 incident triage & proactive user alerts
     └── Lane 2 (Low):     Periodic batched digest summarization with backpressure protection
   │
   ▼ [L4 Model-Agnostic Execution & Incremental Event Digest]
     • Never flattens raw high-frequency events into main chat history
     • Supports offline 0-CNY deterministic mock, local OpenAI-compatible servers (Ollama /
       llama.cpp / PolyStrata), and cloud OpenAI-compatible endpoints with hard budget guards
       (--max-calls, --max-cost-cny) and JSONL checkpoint resume.
```

## Current delivery

Start with [SUBMISSION.md](SUBMISSION.md) for the requirement checklist, prepared English submission text,
publication status, and demo links. Source is published on GitHub and ModelScope, and competition registration has been submitted.

```bash
./scripts/run_demo.sh                          # locked local console; optional audio dependencies
uv run --frozen --extra audio pulsegate audio-setup  # explicit one-time ASR download
./scripts/verify.sh                            # tests, offline benchmark, and build
uv run --frozen pulsegate doctor               # no secrets printed, no model requests
```

Optional private rule persistence: `pulsegate demo --rules-file ~/.config/pulsegate/rules.json`.
Only the rule set is saved; chat, audio, and screen frames are not persisted by the web runtime.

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

## Live Microphone → Local ASR → Event Funnel

Install the optional audio dependencies and explicitly download multilingual Whisper
tiny once (model cache defaults to `~/.cache/pulsegate/whisper-tiny`, outside Git):

```bash
pip install -e '.[audio]'
pulsegate audio-setup
pulsegate demo --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`, click **开始监听**, and grant microphone permission.
Speak a short phrase and pause for 0.6 seconds, such as “紧急，服务器故障”
or “Emergency, there is an urgent server outage”. Watch the recognized text and
P0 alert, then try an ordinary note and click **汇总普通事件**. Chat also flushes pending
ordinary digests into its compact context. **停止监听** releases all microphone tracks
and discards unsent audio; leaving the page also releases the tracks.

The browser AudioWorklet segments speech with a 0.25-second pre-roll, 0.6-second trailing silence, and an eight-second cap; it sends mono PCM16 WAV only to the demo server.
Serve this demo on localhost: ASR runs on the server machine, not in the browser.
No browser speech-recognition/cloud service is used. Audio stays in memory; recognized
text remains in the demo's in-memory event feed. Silent chunks skip ASR and LLM calls.
ASR runs on a separate CPU worker with two threads and one in-flight request; busy
chunks are dropped rather than queued. The user chat does not wait in the ASR queue.
The endpoint accepts up to 10 seconds / 1 MB per request and rejects malformed WAVs.

Optional environment settings: `PULSEGATE_ASR_MODEL` points to an existing
faster-whisper model directory; `PULSEGATE_ASR_LANGUAGE=zh` fixes recognition to Chinese
(default: auto). Runtime recognition uses local files only and never downloads a model.
The initial `audio-setup` step requires internet; subsequent recognition is offline.
Implementation follows the [faster-whisper API](https://github.com/SYSTRAN/faster-whisper).

Current limits: the eight-second cap can split long utterances, tiny-model accuracy depends
on language/noise, and RMS gating is not a speech classifier. Urgency is keyword/rule
based, not reliable emergency detection. Stop aborts the client request; an already
running local ASR finishes in the background while its single-flight slot stays held.

Verified 2026-12-31: real local ASR transcribed a 4.13-second English TTS utterance
and generated a P0 alert (first run 1,507 ms ASR). In a separate concurrent check,
mock chat returned in 24.7 ms while real ASR was still running (604 ms). These are
individual smoke checks, not latency percentiles or real microphone measurements.
Real user speech and Chinese microphone accuracy still need a manual field check.
Browser smoke verification used a synthetic silent MediaStream (not the host microphone):
AudioWorklet capture → WAV POST → L1 silence drop passed, chat remained usable,
and stopping set every stream track to `ended`. Dashboard JavaScript syntax and
responsive rendering were also checked. The offline suite contains 40 passing tests.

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

## Evaluation evidence (v2)

The [technical report](docs/TECHNICAL_REPORT.md) and [machine-readable snapshot](docs/evaluation.json)
contain the current offline and fresh local-model comparisons. Earlier v1 figures
used different mock urgency policies for Direct-Push and triage and are superseded;
they should not be used as evidence of improved semantic accuracy.

![Offline v2 benchmark](docs/comparison.png)

Mock replay validates queueing, filtering, routing, and accounting. It does not prove
real reminder quality. Actual local-model runs use the same Qwen2.5-0.5B-Instruct
4-bit model with response caching disabled. Queue wait is measured separately from
full response time; **TTFT is not measured**. Chat overtakes waiting background work
but waits for an already-running request to finish.

Synthetic English/Chinese ASR tests recognize both urgent examples; the negative
sentence about a completed fault drill still triggers a false alert. The tiny
model's rule JSON was invalid and the validated deterministic fallback handled the
command. See [audio failure evidence](docs/audio-evaluation.json).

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

## Local model and live inputs

On Apple Silicon, `./scripts/local_model.sh` starts an optional MLX server on port 8081.
Set `LOCAL_LLM_BASE_URL=http://127.0.0.1:8081/v1` and `LOCAL_LLM_MODEL=default_model`
in your private environment or `.env`, then select Local in the console. A 0.5B
model is an engineering smoke target, not a strong production reasoning model.

```bash
LOCAL_LLM_BASE_URL=http://127.0.0.1:8081/v1 LOCAL_LLM_MODEL=default_model \
  pulsegate eval --live --model local --fresh --max-calls 60 --max-cost-cny 0 \
  --output-dir eval_outputs/my-local-run
pulsegate audio-eval --output-dir eval_outputs/my-audio-run  # macOS say + ffmpeg; synthetic speech
```

The console supports opt-in microphone listening, shared-window change detection,
real host metrics, and optional desktop notifications. Window sharing detects
visual changes only: no OCR or understanding of screen contents is claimed.
The Docker/public Studio configuration disables live hardware and paid backends;
judges can run offline replay without sharing their devices.

## License

MIT License (see `LICENSE`).
