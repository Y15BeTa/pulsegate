# PulseGate

> Event-driven Personal Agent harness for low-concurrency local models (`concurrency = 1~2`) with high-frequency multimodal signal handling.  
> 魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）· 方向五 Personal Agent · 课题 5.1

## Overview

PulseGate decouples asynchronous multimodal signals (voice/microphone hardware events, local system telemetry & screenshot change events, and high-volume office notifications) from a user's main chat loop via a four-layer funnel and preemptive priority scheduler:

1. **L1 Zero-Token Signal Preprocessing**: local VAD silence filtering, screenshot perceptual hashing (pHash) deduplication, and system threshold edge detection.
2. **L2 Zero-Token Rule Routing & Window Aggregation**: hot-reloadable user rule engine, duplicate fingerprinting, and sliding-window burst batching.
3. **L3 Preemptive Low-Concurrency Scheduler (`concurrency = 1~2`)**: `Lane 0` user chat always preempts background signal triage (`Lane 1` urgent alerts / `Lane 2` periodic digests) so chat never stalls.
4. **L4 OpenAI-Compatible Model Execution & Natural-Language Rule Customization**: model-agnostic backend (offline deterministic mock / Ollama / llama.cpp / PolyStrata / OpenAI-compatible API) with live chat-based rule updates.

## Quickstart

```bash
.venv/bin/pytest -q
```
