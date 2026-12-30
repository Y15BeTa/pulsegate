"""External hardware modality: Microphone audio stream with zero-token local VAD.

Includes a deterministic PCM WAV generator for zero-hardware offline replay.
Live microphone capture is intentionally left as an opt-in stub so tests and
demos never trigger macOS microphone permission dialogs.
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import random
import struct
import wave
from typing import Any

from pulsegate.adapters.base import SignalAdapter
from pulsegate.schema import Modality, PriorityHint, RawSignal, UnifiedEvent

URGENT_VOICE_KEYWORDS = (
    "紧急",
    "故障",
    "宕机",
    "火警",
    "上线",
    "emergency",
    "outage",
    "urgent",
    "fire",
    "p0",
    "hey pulsegate",
)


def synthesize_wav_bytes(
    *,
    voiced: bool,
    duration_sec: float = 0.25,
    sample_rate: int = 8000,
    seed: int = 0,
    amplitude: float | None = None,
) -> bytes:
    """Synthesize a deterministic 16-bit mono PCM WAV segment.

    - voiced=False: low-amplitude ambient/silence noise floor.
    - voiced=True: speech-like modulated harmonic tone burst (180Hz + 360Hz + 720Hz).
    """
    rng = random.Random(seed)
    n_samples = max(1, int(sample_rate * duration_sec))
    if amplitude is None:
        amplitude = 0.42 if voiced else 0.008

    samples: list[int] = []
    for i in range(n_samples):
        t = i / sample_rate
        if voiced:
            # Speech-like syllable envelope + multi-harmonic formants
            env = 0.55 + 0.45 * math.sin(2.0 * math.pi * 6.0 * t)
            wave_val = (
                0.55 * math.sin(2.0 * math.pi * 195.0 * t)
                + 0.30 * math.sin(2.0 * math.pi * 390.0 * t)
                + 0.15 * math.sin(2.0 * math.pi * 780.0 * t)
            )
            noise = rng.uniform(-0.04, 0.04)
            val = max(-1.0, min(1.0, amplitude * env * wave_val + noise))
        else:
            val = max(-1.0, min(1.0, rng.uniform(-amplitude, amplitude)))
        samples.append(int(val * 32767))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


def extract_wav_energy_features(wav_bytes: bytes) -> dict[str, float]:
    """Compute zero-token RMS amplitude, RMS dBFS, and zero-crossing rate from WAV bytes."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if not raw:
        return {"rms": 0.0, "rms_dbfs": -96.0, "zcr": 0.0, "n_samples": 0.0}

    count = len(raw) // 2
    samples = struct.unpack(f"<{count}h", raw)
    sq_sum = 0.0
    zero_crossings = 0
    prev = samples[0]
    for s in samples:
        norm = s / 32768.0
        sq_sum += norm * norm
        if (s >= 0 and prev < 0) or (s < 0 and prev >= 0):
            zero_crossings += 1
        prev = s

    rms = math.sqrt(sq_sum / count)
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-5))
    zcr = zero_crossings / max(1, count - 1)
    return {
        "rms": round(rms, 5),
        "rms_dbfs": round(rms_dbfs, 2),
        "zcr": round(zcr, 4),
        "n_samples": float(count),
    }


class MicrophoneAudioAdapter(SignalAdapter):
    """L1 zero-token VAD & lightweight local transcript wrapper for microphone audio."""

    def __init__(
        self,
        name: str = "microphone_vad",
        rms_threshold: float = 0.045,
        dbfs_threshold: float = -28.0,
        enable_live_capture: bool = False,
    ) -> None:
        super().__init__(name=name, modality=Modality.AUDIO)
        self.rms_threshold = rms_threshold
        self.dbfs_threshold = dbfs_threshold
        self.enable_live_capture = enable_live_capture

    def _decode_wav(self, payload: dict[str, Any]) -> bytes | None:
        wav_b64 = payload.get("wav_b64")
        if isinstance(wav_b64, str) and wav_b64:
            return base64.b64decode(wav_b64)
        wav_raw = payload.get("wav_bytes")
        if isinstance(wav_raw, (bytes, bytearray)):
            return bytes(wav_raw)
        if "voiced" in payload:
            return synthesize_wav_bytes(
                voiced=bool(payload["voiced"]),
                seed=int(payload.get("seed", 0)),
                amplitude=payload.get("amplitude"),
            )
        return None

    def _process(self, signal: RawSignal) -> UnifiedEvent | None:
        payload = signal.payload
        wav_bytes = self._decode_wav(payload)
        if wav_bytes is not None:
            features = extract_wav_energy_features(wav_bytes)
        else:
            rms = float(payload.get("rms", 0.0))
            dbfs = float(payload.get("rms_dbfs", -96.0 if rms <= 0 else 20.0 * math.log10(rms)))
            features = {"rms": rms, "rms_dbfs": round(dbfs, 2), "zcr": float(payload.get("zcr", 0.0))}

        # Zero-token local VAD gate: drop silence / background hum
        if features["rms"] < self.rms_threshold or features["rms_dbfs"] < self.dbfs_threshold:
            return None

        transcript = str(payload.get("transcript", "")).strip()
        if not transcript:
            transcript = "[voiced audio segment detected]"

        speaker = str(payload.get("speaker", "unknown"))
        lower_t = transcript.lower()
        is_urgent = any(kw in lower_t for kw in URGENT_VOICE_KEYWORDS) or bool(
            payload.get("wake_word", False)
        )
        priority = PriorityHint.P0 if is_urgent else PriorityHint.P2

        norm_key = hashlib.sha1(f"{signal.source}:{speaker}:{lower_t}".encode()).hexdigest()[:12]
        return UnifiedEvent(
            event_id=signal.signal_id,
            ts=signal.ts,
            source=signal.source,
            modality=Modality.AUDIO,
            dedup_key=f"audio:{norm_key}",
            priority_hint=priority,
            summary=f"[Voice/{speaker}] {transcript}",
            payload_ref=f"audio://{signal.source}/{signal.signal_id}.wav",
            metadata={
                "speaker": speaker,
                "transcript": transcript,
                "rms": features["rms"],
                "rms_dbfs": features["rms_dbfs"],
                "zcr": features["zcr"],
                "wall_hour": signal.wall_hour,
                "scenario": signal.scenario,
            },
        )
