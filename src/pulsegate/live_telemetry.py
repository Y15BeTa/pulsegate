"""Opt-in zero-dependency local system telemetry sampler (macOS & Linux).

Reads real CPU load, memory usage, and battery percentage using OS-native
read-only utilities without requiring elevated permissions or GUI popups.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import time
from typing import Any

from pulsegate.schema import Modality, RawSignal


def _run_cmd(cmd: list[str], timeout: float = 2.0) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", errors="ignore")
    except Exception:  # noqa: BLE001
        return ""


def _parse_macos_memory_pct(vm_stat_output: str, total_bytes: int) -> float | None:
    if not vm_stat_output or total_bytes <= 0:
        return None
    page_match = re.search(r"page size of (\d+) bytes", vm_stat_output)
    page_size = int(page_match.group(1)) if page_match else 16384

    def _pages(label: str) -> int:
        m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", vm_stat_output)
        return int(m.group(1)) if m else 0

    active = _pages("Pages active")
    wired = _pages("Pages wired down")
    compressed = _pages("Pages occupied by compressor")
    used_bytes = (active + wired + compressed) * page_size
    return round(max(0.0, min(100.0, (used_bytes / total_bytes) * 100.0)), 1)


def _parse_macos_battery_pct(pmset_output: str) -> float | None:
    m = re.search(r"(\d{1,3})%", pmset_output)
    if not m:
        return None
    val = float(m.group(1))
    return val if 0.0 <= val <= 100.0 else None


def sample_local_system_metrics() -> dict[str, Any]:
    """Sample real CPU, memory, and battery percentages from the local host."""
    system = platform.system()
    cpu_count = os.cpu_count() or 1
    metrics: dict[str, float] = {}

    # 1. CPU estimate via 1-min load average normalized by logical CPU cores
    try:
        load1, _, _ = os.getloadavg()
        metrics["cpu_pct"] = round(max(0.0, min(100.0, (load1 / cpu_count) * 100.0)), 1)
    except (AttributeError, OSError):
        metrics["cpu_pct"] = 0.0

    # 2. Memory & Battery (macOS vs Linux)
    if system == "Darwin":
        memsize_str = _run_cmd(["sysctl", "-n", "hw.memsize"]).strip()
        total_bytes = int(memsize_str) if memsize_str.isdigit() else 0
        mem_pct = _parse_macos_memory_pct(_run_cmd(["vm_stat"]), total_bytes)
        if mem_pct is not None:
            metrics["mem_pct"] = mem_pct

        batt_pct = _parse_macos_battery_pct(_run_cmd(["pmset", "-g", "batt"]))
        if batt_pct is not None:
            metrics["battery_pct"] = batt_pct
    elif system == "Linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                meminfo = fh.read()
            tot_m = re.search(r"MemTotal:\s+(\d+)\s+kB", meminfo)
            avail_m = re.search(r"MemAvailable:\s+(\d+)\s+kB", meminfo)
            if tot_m and avail_m:
                tot = float(tot_m.group(1))
                avail = float(avail_m.group(1))
                if tot > 0:
                    metrics["mem_pct"] = round(max(0.0, min(100.0, ((tot - avail) / tot) * 100.0)), 1)
        except OSError:
            pass

    return {
        "platform": system.lower(),
        "cpu_cores": cpu_count,
        "sampled_at": round(time.time(), 3),
        "metrics": metrics,
    }


def build_live_metric_signals(prefix: str = "host") -> tuple[dict[str, Any], list[RawSignal]]:
    """Wrap sampled local host metrics as RawSignals for the L1/L2 funnel."""
    snapshot = sample_local_system_metrics()
    ts = float(snapshot["sampled_at"])
    hour = time.localtime(ts).tm_hour
    signals: list[RawSignal] = []
    for idx, (metric_name, value) in enumerate(snapshot["metrics"].items(), start=1):
        signals.append(
            RawSignal(
                signal_id=f"{prefix}-{int(ts)}-{idx}",
                ts=ts,
                source="sys.monitor",
                modality=Modality.DEVICE_METRIC,
                wall_hour=hour,
                scenario="live_host_telemetry",
                payload={
                    "metric": metric_name,
                    "value": value,
                    "unit": "%",
                    "host": "local-machine",
                },
            )
        )
    return snapshot, signals
