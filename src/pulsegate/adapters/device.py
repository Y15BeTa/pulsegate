"""Local device modality: System metric edge detection & Pillow screen pHash dedup.

Synthetic frames are generated in-memory via Pillow. Opt-in browser window
sharing passes real frames through the same adapter without storing images.
"""

from __future__ import annotations

import base64
import io
import math
from typing import Any

from PIL import Image, ImageDraw

from pulsegate.adapters.base import SignalAdapter
from pulsegate.schema import Modality, PriorityHint, RawSignal, UnifiedEvent


DEFAULT_METRIC_THRESHOLDS: dict[str, dict[str, float | str]] = {
    "cpu_pct": {"op": ">=", "warn": 85.0, "critical": 95.0, "hysteresis": 5.0},
    "mem_pct": {"op": ">=", "warn": 82.0, "critical": 94.0, "hysteresis": 4.0},
    "battery_pct": {"op": "<=", "warn": 15.0, "critical": 8.0, "hysteresis": 3.0},
    "disk_pct": {"op": ">=", "warn": 90.0, "critical": 96.0, "hysteresis": 2.0},
}


class SystemMetricAdapter(SignalAdapter):
    """Zero-token L1 threshold-crossing and cooldown filter for system telemetry."""

    def __init__(
        self,
        name: str = "system_metrics",
        thresholds: dict[str, dict[str, float | str]] | None = None,
        repeat_cooldown_sec: float = 60.0,
    ) -> None:
        super().__init__(name=name, modality=Modality.DEVICE_METRIC)
        self.thresholds: dict[str, dict[str, float | str]] = {
            k: dict(v) for k, v in (thresholds or DEFAULT_METRIC_THRESHOLDS).items()
        }
        self.repeat_cooldown_sec = repeat_cooldown_sec
        self._active_alerts: dict[str, tuple[str, float]] = {}  # metric -> (level, last_emit_ts)

    def set_threshold(self, metric: str, warn: float, critical: float | None = None) -> None:
        """Hot-update threshold at L1 without restarting."""
        cfg = self.thresholds.setdefault(
            metric, {"op": ">=", "warn": warn, "critical": max(warn + 8.0, 95.0), "hysteresis": 4.0}
        )
        cfg["warn"] = float(warn)
        if critical is not None:
            cfg["critical"] = float(critical)
        elif cfg["op"] == ">=":
            cfg["critical"] = min(99.0, max(float(warn) + 6.0, float(cfg.get("critical", 95.0))))
        else:
            cfg["critical"] = max(1.0, min(float(warn) - 5.0, float(cfg.get("critical", 8.0))))
        # Clear cooldown state for updated metric so new threshold takes effect immediately
        self._active_alerts.pop(metric, None)

    def reset_state(self) -> None:
        self._active_alerts.clear()

    def _classify(self, metric: str, value: float) -> str:
        cfg = self.thresholds.get(metric)
        if not cfg:
            return "normal"
        op = str(cfg["op"])
        warn = float(cfg["warn"])
        crit = float(cfg["critical"])
        if op == ">=":
            if value >= crit:
                return "critical"
            if value >= warn:
                return "warn"
            return "normal"
        # "<=" e.g. battery_pct
        if value <= crit:
            return "critical"
        if value <= warn:
            return "warn"
        return "normal"

    def _process(self, signal: RawSignal) -> UnifiedEvent | None:
        payload = signal.payload
        metric = str(payload.get("metric", "cpu_pct"))
        value = float(payload.get("value", 0.0))
        unit = str(payload.get("unit", "%"))
        host = str(payload.get("host", "local-workstation"))

        level = self._classify(metric, value)
        prev = self._active_alerts.get(metric)

        if level == "normal":
            # Hysteresis reset if previously in alert
            if prev is not None:
                cfg = self.thresholds.get(metric, {})
                hyst = float(cfg.get("hysteresis", 3.0))
                warn = float(cfg.get("warn", 80.0))
                op = str(cfg.get("op", ">="))
                recovered = (value <= warn - hyst) if op == ">=" else (value >= warn + hyst)
                if recovered:
                    self._active_alerts.pop(metric, None)
            return None

        # Suppress flat repeated alerts within cooldown unless severity escalated to critical
        if prev is not None:
            prev_level, last_ts = prev
            escalated = prev_level == "warn" and level == "critical"
            if not escalated and (signal.ts - last_ts) < self.repeat_cooldown_sec:
                return None

        self._active_alerts[metric] = (level, signal.ts)
        priority = PriorityHint.P0 if level == "critical" else PriorityHint.P1
        return UnifiedEvent(
            event_id=signal.signal_id,
            ts=signal.ts,
            source=signal.source,
            modality=Modality.DEVICE_METRIC,
            dedup_key=f"metric:{host}:{metric}:{level}",
            priority_hint=priority,
            summary=f"[System/{host}] {metric}={value:.1f}{unit} ({level.upper()} threshold crossed)",
            payload_ref=f"metric://{host}/{metric}@{int(signal.ts)}",
            metadata={
                "host": host,
                "metric_name": metric,
                "metric_value": value,
                "unit": unit,
                "level": level,
                "wall_hour": signal.wall_hour,
                "scenario": signal.scenario,
            },
        )


def synthesize_screen_frame(
    variant: str = "idle_ide",
    tick: int = 0,
    size: tuple[int, int] = (160, 100),
) -> Image.Image:
    """Create a deterministic synthetic desktop screenshot using Pillow.

    - 'idle_ide': static editor layout with tiny 1px-level clock tick (visually identical)
    - 'minor_scroll': slight cursor shift (still near-identical pHash)
    - 'alert_modal': high-contrast red/white fatal error modal dialog (large pHash jump)
    - 'meeting_banner': full-width blue/yellow calendar join banner (large pHash jump)
    - 'dashboard_view': split bright chart dashboard (distinct pHash)
    """
    w, h = size
    img = Image.new("RGB", (w, h), color=(28, 32, 42))
    draw = ImageDraw.Draw(img)

    # Sidebar & top bar common desktop chrome
    draw.rectangle([0, 0, w, 12], fill=(42, 48, 60))
    draw.rectangle([0, 12, 28, h], fill=(34, 38, 48))

    if variant in ("idle_ide", "minor_scroll"):
        # Static code blocks
        for row in range(6):
            y = 18 + row * 12
            bar_w = 45 + ((row * 17) % 60)
            draw.rectangle([36, y, 36 + bar_w, y + 5], fill=(95, 115, 145))
        # Tiny clock blink in top-right (should NOT defeat pHash dedup)
        clock_color = (200, 200, 200) if (tick % 2 == 0) else (175, 175, 175)
        draw.rectangle([w - 14, 4, w - 4, 8], fill=clock_color)
        if variant == "minor_scroll":
            draw.rectangle([36, 18 + (tick % 3) * 2, 40, 22 + (tick % 3) * 2], fill=(160, 180, 210))
    elif variant == "alert_modal":
        # Bright high-contrast alert overlay covering center-right
        draw.rectangle([20, 16, w - 12, h - 14], fill=(235, 55, 55), outline=(255, 255, 255), width=3)
        draw.rectangle([30, 32, w - 24, 52], fill=(255, 245, 245))
        draw.rectangle([30, 62, w - 45, 76], fill=(255, 220, 80))
    elif variant == "meeting_banner":
        # Bright top half banner + split right panel
        draw.rectangle([0, 12, w, 58], fill=(240, 245, 255))
        draw.rectangle([12, 22, w - 12, 46], fill=(35, 115, 235))
        draw.rectangle([w // 2, 58, w, h], fill=(250, 210, 75))
    elif variant == "dashboard_view":
        # White canvas with dark geometric charts
        draw.rectangle([28, 12, w, h], fill=(245, 248, 252))
        draw.rectangle([38, 50, 58, 92], fill=(35, 95, 200))
        draw.rectangle([66, 30, 86, 92], fill=(20, 160, 110))
        draw.rectangle([94, 65, 114, 92], fill=(225, 120, 30))
        draw.rectangle([122, 20, 142, 92], fill=(195, 45, 75))
    return img


def compute_phash(img: Image.Image) -> int:
    """Compute a real 64-bit 2D-DCT perceptual hash (pHash) using Pillow + pure math."""
    # Resize to 32x32 grayscale
    small = img.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    pixels = list(small.tobytes())
    matrix = [pixels[r * 32 : (r + 1) * 32] for r in range(32)]

    # Precompute 1D DCT cosine basis for 8 low-frequency components over N=32
    cos_table = [
        [math.cos(((2 * x + 1) * u * math.pi) / 64.0) for x in range(32)]
        for u in range(8)
    ]

    # Separable 2D DCT: first transform rows (32 x 8), then columns (8 x 8)
    row_dct = [
        [
            sum(matrix[r][c] * cos_table[u][c] for c in range(32))
            for u in range(8)
        ]
        for r in range(32)
    ]
    dct_8x8: list[float] = []
    for v in range(8):
        for u in range(8):
            val = sum(row_dct[r][u] * cos_table[v][r] for r in range(32))
            dct_8x8.append(val)

    # Exclude DC component [0] when computing median for luminance invariance
    ac_vals = sorted(dct_8x8[1:])
    median = ac_vals[len(ac_vals) // 2]

    bits = 0
    for idx, val in enumerate(dct_8x8):
        if val > median:
            bits |= 1 << idx
    return bits


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Bitwise Hamming distance between two 64-bit integer hashes."""
    return (hash_a ^ hash_b).bit_count()


class ScreenSnapshotAdapter(SignalAdapter):
    """Zero-token L1 screen change detector using 64-bit 2D-DCT perceptual hashing."""

    def __init__(
        self,
        name: str = "screen_phash",
        hamming_threshold: int = 8,
    ) -> None:
        super().__init__(name=name, modality=Modality.SCREEN)
        self.hamming_threshold = hamming_threshold
        self._last_hash_by_source: dict[str, int] = {}

    def reset_state(self) -> None:
        self._last_hash_by_source.clear()

    def _load_image(self, payload: dict[str, Any]) -> Image.Image:
        if isinstance(payload.get("image"), Image.Image):
            return payload["image"]
        png_b64 = payload.get("png_b64")
        if isinstance(png_b64, str) and png_b64:
            return Image.open(io.BytesIO(base64.b64decode(png_b64)))
        variant = str(payload.get("variant", "idle_ide"))
        tick = int(payload.get("tick", 0))
        return synthesize_screen_frame(variant=variant, tick=tick)

    def _process(self, signal: RawSignal) -> UnifiedEvent | None:
        payload = signal.payload
        img = self._load_image(payload)
        phash = compute_phash(img)
        prev_hash = self._last_hash_by_source.get(signal.source)

        dist = hamming_distance(prev_hash, phash) if prev_hash is not None else 64
        if prev_hash is not None and dist <= self.hamming_threshold:
            # Visually unchanged frame: drop at L1 with zero tokens
            return None

        self._last_hash_by_source[signal.source] = phash
        caption = str(payload.get("ocr_hint") or f"Screen changed ({payload.get('variant', 'frame')})")
        variant = str(payload.get("variant", "frame"))
        is_urgent = variant == "alert_modal" or any(
            k in caption.lower() for k in ("fatal", "outage", "build failed", "故障", "崩溃", "error")
        )
        priority = PriorityHint.P0 if is_urgent else PriorityHint.P2

        return UnifiedEvent(
            event_id=signal.signal_id,
            ts=signal.ts,
            source=signal.source,
            modality=Modality.SCREEN,
            dedup_key=f"screen:{signal.source}:{phash:016x}",
            priority_hint=priority,
            summary=f"[Screen/{signal.source}] {caption} (pHash Δ={dist})",
            payload_ref=f"screen://{signal.source}/{signal.signal_id}.png",
            metadata={
                "phash": f"{phash:016x}",
                "hamming_dist": dist,
                "variant": variant,
                "wall_hour": signal.wall_hour,
                "scenario": signal.scenario,
            },
        )
