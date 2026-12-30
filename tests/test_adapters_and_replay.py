"""Unit tests for Milestone 1: Unified Event Schema, 3-Modality Adapters, and Replay Benchmark."""

from __future__ import annotations

import base64

from pulsegate.adapters import (
    MicrophoneAudioAdapter,
    OfficeTextAdapter,
    ScreenSnapshotAdapter,
    SystemMetricAdapter,
    compute_phash,
    extract_wav_energy_features,
    hamming_distance,
    synthesize_screen_frame,
    synthesize_wav_bytes,
)
from pulsegate.replay import generate_benchmark_scenario, generate_live_compact_benchmark
from pulsegate.schema import Modality, PriorityHint, RawSignal


def test_microphone_vad_drops_silence_and_keeps_voiced_speech() -> None:
    silent_wav = synthesize_wav_bytes(voiced=False, duration_sec=0.15, seed=1)
    voiced_wav = synthesize_wav_bytes(voiced=True, duration_sec=0.15, seed=2)

    silent_feat = extract_wav_energy_features(silent_wav)
    voiced_feat = extract_wav_energy_features(voiced_wav)
    assert silent_feat["rms"] < 0.02
    assert voiced_feat["rms"] > 0.10

    adapter = MicrophoneAudioAdapter()
    ev_silent = adapter.ingest(
        RawSignal(
            signal_id="a1",
            ts=1.0,
            source="mic.desk",
            modality=Modality.AUDIO,
            payload={"wav_b64": base64.b64encode(silent_wav).decode("ascii")},
        )
    )
    assert ev_silent is None

    ev_voiced = adapter.ingest(
        RawSignal(
            signal_id="a2",
            ts=2.0,
            source="mic.desk",
            modality=Modality.AUDIO,
            payload={
                "wav_b64": base64.b64encode(voiced_wav).decode("ascii"),
                "speaker": "lead",
                "transcript": "紧急故障，服务宕机了",
            },
        )
    )
    assert ev_voiced is not None
    assert ev_voiced.modality == Modality.AUDIO
    assert ev_voiced.priority_hint == PriorityHint.P0
    assert adapter.stats().dropped_l1 == 1
    assert adapter.stats().emitted == 1


def test_screen_phash_dedup_drops_static_and_detects_alert_modal() -> None:
    img_idle_0 = synthesize_screen_frame("idle_ide", tick=0)
    img_idle_1 = synthesize_screen_frame("idle_ide", tick=1)
    img_alert = synthesize_screen_frame("alert_modal", tick=2)

    h0 = compute_phash(img_idle_0)
    h1 = compute_phash(img_idle_1)
    h_alert = compute_phash(img_alert)

    assert hamming_distance(h0, h1) <= 4
    assert hamming_distance(h0, h_alert) > 10

    adapter = ScreenSnapshotAdapter(hamming_threshold=8)
    first = adapter.ingest(
        RawSignal(
            signal_id="s1",
            ts=1.0,
            source="screen.main",
            modality=Modality.SCREEN,
            payload={"variant": "idle_ide", "tick": 0},
        )
    )
    second = adapter.ingest(
        RawSignal(
            signal_id="s2",
            ts=2.0,
            source="screen.main",
            modality=Modality.SCREEN,
            payload={"variant": "idle_ide", "tick": 1},
        )
    )
    third = adapter.ingest(
        RawSignal(
            signal_id="s3",
            ts=3.0,
            source="screen.main",
            modality=Modality.SCREEN,
            payload={"variant": "alert_modal", "tick": 2, "ocr_hint": "FATAL build failed"},
        )
    )
    assert first is not None
    assert second is None  # Dropped by pHash deduplication
    assert third is not None
    assert third.priority_hint == PriorityHint.P0
    assert adapter.stats().dropped_l1 == 1


def test_system_metric_threshold_cooldown_and_dynamic_update() -> None:
    adapter = SystemMetricAdapter(repeat_cooldown_sec=60.0)
    # Normal reading -> dropped
    assert (
        adapter.ingest(
            RawSignal(
                signal_id="m1",
                ts=1.0,
                source="sys.monitor",
                modality=Modality.DEVICE_METRIC,
                payload={"metric": "mem_pct", "value": 55.0},
            )
        )
        is None
    )
    # Crosses default 82% warn -> emitted once
    ev_warn = adapter.ingest(
        RawSignal(
            signal_id="m2",
            ts=10.0,
            source="sys.monitor",
            modality=Modality.DEVICE_METRIC,
            payload={"metric": "mem_pct", "value": 86.0},
        )
    )
    assert ev_warn is not None
    assert ev_warn.priority_hint == PriorityHint.P1

    # Repeated 86.5% within cooldown -> suppressed
    assert (
        adapter.ingest(
            RawSignal(
                signal_id="m3",
                ts=15.0,
                source="sys.monitor",
                modality=Modality.DEVICE_METRIC,
                payload={"metric": "mem_pct", "value": 86.5},
            )
        )
        is None
    )

    # Escalation to critical 96% -> immediately emitted as P0
    ev_crit = adapter.ingest(
        RawSignal(
            signal_id="m4",
            ts=20.0,
            source="sys.monitor",
            modality=Modality.DEVICE_METRIC,
            payload={"metric": "mem_pct", "value": 96.0},
        )
    )
    assert ev_crit is not None
    assert ev_crit.priority_hint == PriorityHint.P0

    # Hot-update threshold to 90% -> 86% is now normal (dropped)
    adapter.set_threshold("mem_pct", warn=90.0, critical=96.0)
    assert (
        adapter.ingest(
            RawSignal(
                signal_id="m5",
                ts=100.0,
                source="sys.monitor",
                modality=Modality.DEVICE_METRIC,
                payload={"metric": "mem_pct", "value": 86.0},
            )
        )
        is None
    )


def test_office_adapter_drops_fillers_and_duplicates() -> None:
    adapter = OfficeTextAdapter(modality=Modality.CHAT, duplicate_window_sec=30.0)
    assert (
        adapter.ingest(
            RawSignal(
                signal_id="c1",
                ts=1.0,
                source="im.casual_group",
                modality=Modality.CHAT,
                payload={"channel": "casual_group", "sender": "u1", "text": "+1"},
            )
        )
        is None
    )
    ev1 = adapter.ingest(
        RawSignal(
            signal_id="c2",
            ts=2.0,
            source="im.casual_group",
            modality=Modality.CHAT,
            payload={"channel": "casual_group", "sender": "u1", "text": "中午去吃拉面吗"},
        )
    )
    ev2 = adapter.ingest(
        RawSignal(
            signal_id="c3",
            ts=10.0,
            source="im.casual_group",
            modality=Modality.CHAT,
            payload={"channel": "casual_group", "sender": "u2", "text": "中午去吃拉面吗"},
        )
    )
    assert ev1 is not None
    assert ev2 is None  # Duplicate within 30s window


def test_replay_benchmark_covers_five_scenarios_and_determinism() -> None:
    b1 = generate_benchmark_scenario(seed=42)
    b2 = generate_benchmark_scenario(seed=42)
    assert len(b1.signals) >= 200
    assert len(b1.chat_turns) >= 15
    assert [s.signal_id for s in b1.signals] == [s.signal_id for s in b2.signals]

    modalities = {s.modality for s in b1.signals}
    assert {Modality.AUDIO, Modality.DEVICE_METRIC, Modality.SCREEN, Modality.CHAT, Modality.EMAIL, Modality.CALENDAR} <= modalities

    scenarios = set(b1.ground_truth.scenario_counts.keys())
    assert {"daily_low_freq", "chat_storm", "repeated_sys_alerts", "urgent_preemption"} <= scenarios
    assert len(b1.ground_truth.urgent_signal_ids) >= 6

    compact = generate_live_compact_benchmark(seed=42)
    assert 25 <= len(compact.signals) <= 45
    assert len(compact.ground_truth.urgent_signal_ids) == 3
