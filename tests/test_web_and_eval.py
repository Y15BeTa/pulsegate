"""Tests for Milestone 4: FastAPI Web Demo endpoints and offline evaluation artifacts."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from pulsegate.eval import run_offline_eval
from pulsegate.live_telemetry import _parse_macos_battery_pct, _parse_macos_memory_pct, sample_local_system_metrics
from pulsegate.web import app


def test_web_root_and_status_endpoints() -> None:
    client = TestClient(app)
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "PulseGate Live Console" in r_root.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    data = r_status.json()
    assert data["service"] == "pulsegate-demo"
    assert isinstance(data["rules"], list) and len(data["rules"]) >= 5


def test_web_chat_nl_rule_update_rollback_and_reset() -> None:
    client = TestClient(app)
    # Reset first for clean state
    client.post("/api/rules/reset")
    v0 = client.get("/api/status").json()["rule_version"]

    r_upd = client.post(
        "/api/chat",
        json={"message": "下午屏蔽闲聊群，但提到上线或故障立刻提醒；把内存告警阈值调到 90%"},
    )
    assert r_upd.status_code == 200
    body = r_upd.json()
    assert body["rule_updated"] is True
    assert body["rule_version"] == v0 + 1

    st = client.get("/api/status").json()
    assert st["metric_thresholds"]["mem_pct"]["warn"] == 90.0

    # Normal chat turn
    r_chat = client.post("/api/chat", json={"message": "现在有什么重要提醒吗？"})
    assert r_chat.status_code == 200
    assert r_chat.json()["rule_updated"] is False

    # Rollback
    r_rb = client.post("/api/rules/rollback")
    assert r_rb.status_code == 200
    assert r_rb.json()["rolled_back"] is True


def test_web_ingest_l1_drop_and_urgent_alert() -> None:
    client = TestClient(app)
    client.post("/api/rules/reset")

    r_drop = client.post(
        "/api/ingest",
        json={
            "source": "im.casual_group",
            "modality": "chat",
            "wall_hour": 14,
            "payload": {"channel": "casual_group", "sender": "u1", "text": "+1"},
        },
    )
    assert r_drop.status_code == 200
    assert r_drop.json()["outcome"] == "dropped_l1"

    r_alert = client.post(
        "/api/ingest",
        json={
            "source": "im.eng_team",
            "modality": "chat",
            "wall_hour": 14,
            "payload": {"channel": "eng_team", "sender": "oncall", "text": "P0 线上故障：支付服务宕机"},
        },
    )
    assert r_alert.status_code == 200
    assert r_alert.json()["outcome"] == "notify_now"
    assert r_alert.json()["alert"] is not None


def test_web_replay_endpoint_returns_comparison() -> None:
    client = TestClient(app)
    r = client.post("/api/replay", json={"concurrency": 1})
    assert r.status_code == 200
    payload = r.json()
    assert payload["token_reduction_pct"] >= 80.0
    assert payload["pulsegate_full"]["urgent_recall"] >= 0.95


def test_offline_eval_generates_json_md_and_png(tmp_path: Path) -> None:
    payload, passed = asyncio.run(
        run_offline_eval(output_dir=tmp_path, latency_scale=0.2, timeline_compress=0.0005)
    )
    assert passed is True
    assert (tmp_path / "report.json").is_file()
    assert (tmp_path / "report.md").is_file()
    assert (tmp_path / "comparison.png").is_file()
    assert (tmp_path / "comparison.png").stat().st_size > 10_000
    assert payload["checks"]["summary_deltas"]["c1"]["token_reduction_pct"] >= 80.0
    assert payload["checks"]["summary_deltas"]["c2"]["token_reduction_pct"] >= 80.0


def test_live_telemetry_parsers_and_web_endpoints() -> None:
    vm_sample = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages active: 200000.\n"
        "Pages wired down: 100000.\n"
        "Pages occupied by compressor: 50000.\n"
    )
    mem_pct = _parse_macos_memory_pct(vm_sample, total_bytes=16 * 1024**3)
    assert mem_pct is not None and 20.0 <= mem_pct <= 60.0

    batt = _parse_macos_battery_pct("Now drawing from 'AC Power'\n -InternalBattery-0 (id=1) 87%; charging")
    assert batt == 87.0

    snap = sample_local_system_metrics()
    assert "metrics" in snap and "cpu_pct" in snap["metrics"]

    client = TestClient(app)
    r_live = client.post("/api/ingest/live-system")
    assert r_live.status_code == 200
    assert "snapshot" in r_live.json()

    # Backend switcher stays safe on invalid profile and cleanly returns to mock
    r_bad = client.post("/api/backend", json={"profile": "nonexistent-model"})
    assert r_bad.status_code == 200 and r_bad.json()["ok"] is False

    r_mock = client.post("/api/backend", json={"profile": "mock"})
    assert r_mock.status_code == 200 and r_mock.json()["ok"] is True

