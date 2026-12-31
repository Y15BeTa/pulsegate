"""Bounded in-memory PCM ingestion and offline, single-flight Whisper recognition."""

from __future__ import annotations

import asyncio
import io
import os
from pathlib import Path
import time
import wave

from pulsegate.adapters.audio import extract_wav_energy_features

MAX_WAV_BYTES = 1_000_000


def validate_audio(data: bytes) -> dict[str, float]:
    """Accept at most 10 seconds of mono PCM16; reject malformed/compressed WAVs."""
    if not data or len(data) > MAX_WAV_BYTES:
        raise ValueError("Audio must be a WAV smaller than 1 MB.")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            rate, frames = wav.getframerate(), wav.getnframes()
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise ValueError("Expected mono PCM16 WAV.")
            if not 8000 <= rate <= 96000 or not 0 < frames <= rate * 10:
                raise ValueError("Expected 0–10 seconds of audio at 8–96 kHz.")
            pcm = wav.readframes(frames)
            if len(pcm) != frames * 2:
                raise ValueError("Truncated WAV data.")
    except (wave.Error, EOFError) as exc:
        raise ValueError("Invalid PCM WAV.") from exc
    # Frame-wise gate avoids diluting a short utterance with surrounding silence.
    peak = {"rms": 0.0, "rms_dbfs": -96.0, "zcr": 0.0}
    voiced_samples = 0
    for pos in range(0, len(pcm), max(2, (rate // 20) * 2)):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as frame:
            frame.setnchannels(1)
            frame.setsampwidth(2)
            frame.setframerate(rate)
            frame.writeframes(pcm[pos:pos + (rate // 20) * 2])
        features = extract_wav_energy_features(buf.getvalue())
        if features["rms"] >= 0.015:
            voiced_samples += features["n_samples"]
        if features["rms"] > peak["rms"]:
            peak = features
    return {**peak, "duration_sec": frames / rate, "voiced_sec": voiced_samples / rate}


class LocalWhisper:
    """No cloud calls or implicit downloads; prepare the model explicitly with CLI."""

    def __init__(self) -> None:
        self.model_path = Path(os.environ.get("PULSEGATE_ASR_MODEL", "~/.cache/pulsegate/whisper-tiny")).expanduser()
        self.language = os.environ.get("PULSEGATE_ASR_LANGUAGE") or None
        self._model = None
        self.busy = False

    def status(self) -> dict:
        from importlib.util import find_spec
        return {
            "installed": find_spec("faster_whisper") is not None,
            "model_ready": (self.model_path / "model.bin").is_file(),
            "busy": self.busy,
            "language": self.language or "auto",
        }

    def _transcribe(self, data: bytes) -> str:
        from faster_whisper import WhisperModel
        import numpy as np
        if self._model is None:
            self._model = WhisperModel(
                str(self.model_path), device="cpu", compute_type="int8",
                cpu_threads=2, num_workers=1, local_files_only=True,
            )
        # WAV is already validated PCM16. Passing samples also avoids decoder
        # API differences across PyAV releases; Whisper expects mono 16 kHz.
        with wave.open(io.BytesIO(data), "rb") as wav:
            rate = wav.getframerate()
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        if rate != 16000:
            samples = np.interp(
                np.arange(round(len(samples) * 16000 / rate)) * rate / 16000,
                np.arange(len(samples)), samples,
            ).astype(np.float32)
        segments, _ = self._model.transcribe(
            samples, language=self.language, beam_size=1,
            condition_on_previous_text=False, vad_filter=True,
        )
        return " ".join(s.text.strip() for s in segments).strip()

    async def transcribe(self, data: bytes) -> tuple[str, float]:
        if self.busy:
            raise BlockingIOError("ASR busy; this chunk was dropped (no audio backlog).")
        status = self.status()
        if not status["installed"] or not status["model_ready"]:
            raise RuntimeError("Run: pip install -e '.[audio]' && pulsegate audio-setup")
        self.busy = True
        started = time.perf_counter()
        task = asyncio.create_task(asyncio.to_thread(self._transcribe, data))
        # A disconnected HTTP client must not release the slot while its thread runs.
        task.add_done_callback(self._finished)
        try:
            text = await asyncio.shield(task)
            return text, round((time.perf_counter() - started) * 1000, 2)
        finally:
            if task.done():
                self.busy = False

    def _finished(self, task: asyncio.Task) -> None:
        self.busy = False
        if not task.cancelled():
            task.exception()


def prepare_model() -> None:
    """Explicit one-time public model download, kept outside the repository."""
    from faster_whisper.utils import download_model
    target = LocalWhisper().model_path
    download_model("tiny", output_dir=str(target))
    print("Local multilingual Whisper tiny model is ready.")
