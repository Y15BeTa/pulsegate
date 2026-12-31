"""Live audio contract, silence, routing, backpressure and concurrent chat tests."""

import asyncio
import io
import wave

import httpx
import pytest
from fastapi.testclient import TestClient

from pulsegate.adapters.audio import synthesize_wav_bytes
from pulsegate.live_audio import LocalWhisper, validate_audio
from pulsegate import web


@pytest.fixture
def demo(monkeypatch):
    state = web.DemoState()
    monkeypatch.setattr(web, "state", state)
    return state


def test_silence_never_calls_asr_or_llm(demo, monkeypatch):
    async def forbidden(*args, **kwargs):
        raise AssertionError("Silence must not invoke ASR/LLM")
    monkeypatch.setattr(demo.asr, "transcribe", forbidden)
    monkeypatch.setattr(demo.active_backend, "complete", forbidden)
    with TestClient(web.app) as client:
        res = client.post("/api/ingest/live-audio", content=synthesize_wav_bytes(voiced=False))
    assert res.status_code == 200
    assert res.json()["outcome"] == "dropped_l1"
    assert res.json()["asr_called"] is False
    assert demo.l1.stats()["received"] == 1


def test_transcribed_urgent_alert_and_normal_digest(demo, monkeypatch):
    texts = iter(["紧急，生产服务故障，请处理", "今天整理一下会议记录", ""])
    async def recognize(data):
        return next(texts), 12.0
    monkeypatch.setattr(demo.asr, "transcribe", recognize)
    with TestClient(web.app) as client:
        urgent = client.post("/api/ingest/live-audio", content=synthesize_wav_bytes(voiced=True)).json()
        assert urgent["outcome"] == "notify_now"
        assert "故障" in urgent["alert"]["message"]
        normal = client.post("/api/ingest/live-audio", content=synthesize_wav_bytes(voiced=True)).json()
        assert normal["outcome"] == "digest_later"
        summaries = client.post("/api/digest/flush").json()["summaries"]
        assert any("会议记录" in summary for summary in summaries)
        assert demo.workbench.digests
        empty = client.post("/api/ingest/live-audio", content=synthesize_wav_bytes(voiced=True)).json()
        assert empty["outcome"] == "dropped_l1"
    assert all("wav_bytes" not in entry and "wav_b64" not in entry for entry in demo.event_feed)


def test_bad_audio_size_format_and_duration(demo):
    with TestClient(web.app) as client:
        assert client.post("/api/ingest/live-audio", content=b"no wav").status_code == 422
        assert client.post("/api/ingest/live-audio", content=b"x" * 1_000_001).status_code == 413
        stereo = io.BytesIO()
        with wave.open(stereo, "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00" * 640)
        assert client.post("/api/ingest/live-audio", content=stereo.getvalue()).status_code == 422
    with pytest.raises(ValueError):
        validate_audio(synthesize_wav_bytes(voiced=True, duration_sec=10.1))


def test_chat_completes_while_asr_is_waiting(demo, monkeypatch):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        async def slow_recognize(data):
            entered.set()
            await release.wait()
            return "紧急故障", 1000.0
        monkeypatch.setattr(demo.asr, "transcribe", slow_recognize)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=web.app), base_url="http://test") as client:
            audio = asyncio.create_task(client.post("/api/ingest/live-audio", content=synthesize_wav_bytes(voiced=True)))
            await asyncio.wait_for(entered.wait(), 2)
            try:
                chat = await asyncio.wait_for(client.post("/api/chat", json={"message": "你好"}), 1)
                assert chat.status_code == 200
                assert not audio.done()
                assert chat.json()["elapsed_ms"] < 1000
            finally:
                release.set()
                await audio
    asyncio.run(scenario())


def test_single_flight_recognition_rejects_backlog(monkeypatch):
    import threading
    recognizer = LocalWhisper()
    release = threading.Event()
    monkeypatch.setattr(recognizer, "status", lambda: {"installed": True, "model_ready": True})
    def slow(data):
        release.wait(3)
        return "hello"
    monkeypatch.setattr(recognizer, "_transcribe", slow)
    async def scenario():
        first = asyncio.create_task(recognizer.transcribe(b"audio"))
        await asyncio.sleep(0)
        try:
            with pytest.raises(BlockingIOError):
                await recognizer.transcribe(b"second")
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert recognizer.busy  # client cancellation must not permit a second worker
        finally:
            release.set()
            for _ in range(100):
                if not recognizer.busy:
                    break
                await asyncio.sleep(0.01)
        assert not recognizer.busy
    asyncio.run(scenario())


def test_pcm_to_whisper_resamples_without_pyav(monkeypatch):
    import sys
    from types import SimpleNamespace
    import numpy as np
    class FakeModel:
        def transcribe(self, samples, **kwargs):
            assert isinstance(samples, np.ndarray)
            assert samples.dtype == np.float32
            assert len(samples) == 4000  # 0.25 sec at 16 kHz, from 48 kHz input
            return iter([SimpleNamespace(text="urgent outage")]), None
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))
    recognizer = LocalWhisper()
    recognizer._model = FakeModel()
    assert recognizer._transcribe(synthesize_wav_bytes(voiced=True, sample_rate=48000)) == "urgent outage"
