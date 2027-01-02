"""Runtime acceptance: queue fairness, cancellation, bounded state, and real input boundaries."""

import asyncio
import io

from fastapi.testclient import TestClient
import httpx
import pytest

from pulsegate import web
from pulsegate.adapters.device import synthesize_screen_frame
from pulsegate.funnel import L2RuleAndWindowLayer
from pulsegate.llm import BudgetGuard, DeterministicMockBackend, OpenAICompatibleBackend
from pulsegate.rules import RuleManager
from pulsegate.scheduler import Lane, PreemptiveScheduler
from pulsegate.schema import Modality, UnifiedEvent


def test_priority_waits_for_inflight_but_skips_cancelled_queued_work():
    async def scenario():
        scheduler = PreemptiveScheduler(concurrency=1)
        started, release = asyncio.Event(), asyncio.Event()
        executed = []
        async def running():
            started.set()
            await release.wait()
            executed.append("running")
        async def job(label):
            executed.append(label)
        first = asyncio.create_task(scheduler.submit(task_id="running", lane=Lane.PERIODIC_DIGEST, coro_factory=running))
        await started.wait()
        cancelled = asyncio.create_task(scheduler.submit(task_id="cancelled", lane=Lane.PERIODIC_DIGEST, coro_factory=lambda: job("cancelled")))
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        chat = asyncio.create_task(scheduler.submit(task_id="chat", lane=Lane.USER_CHAT, coro_factory=lambda: job("chat")))
        await asyncio.sleep(0)
        assert not chat.done()  # no false in-flight preemption claim
        release.set()
        await asyncio.gather(first, chat)
        await scheduler.stop()
        assert executed == ["running", "chat"]
    asyncio.run(scenario())


def test_web_uses_one_shared_model_slot(monkeypatch):
    demo = web.DemoState()
    monkeypatch.setattr(web, "state", demo)
    async def scenario():
        active, peak = 0, 0
        original = demo.mock_backend.complete
        async def tracked(*args, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(.01)
            try:
                return await original(*args, **kwargs)
            finally:
                active -= 1
        monkeypatch.setattr(demo.mock_backend, "complete", tracked)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=web.app), base_url="http://test") as client:
            responses = await asyncio.gather(*[client.post("/api/chat", json={"message": f"hello {i}"}) for i in range(6)])
        await demo.close()
        assert peak == 1
        assert all(r.status_code == 200 for r in responses)
        assert max(r.json()["queue_wait_ms"] for r in responses) > 10
    asyncio.run(scenario())


def test_expired_window_flushes_without_a_new_event_and_state_stays_bounded():
    layer = L2RuleAndWindowLayer(RuleManager(), window_sec=1)
    def event(i):
        return UnifiedEvent(event_id=str(i), ts=float(i), source=f"source-{i}", modality=Modality.CHAT,
                            dedup_key=str(i), summary="Ordinary note")
    layer.process(event(0))
    assert not layer.flush_due(.5)
    assert layer.flush_due(1.1)[0].event_count == 1
    layer.max_fingerprints = 16
    for i in range(1, 300):
        layer.process(event(i))
    assert len(layer._seen_keys) <= 16
    assert len(layer._window_buckets) <= 64


def test_screen_dedup_foreign_origin_and_public_demo(monkeypatch):
    monkeypatch.setattr(web, "state", web.DemoState())
    buf = io.BytesIO()
    synthesize_screen_frame().save(buf, format="PNG")
    with TestClient(web.app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        first = client.post("/api/ingest/live-screen", content=buf.getvalue())
        second = client.post("/api/ingest/live-screen", content=buf.getvalue())
        assert first.json()["outcome"] == "digest_later"
        assert second.json()["outcome"] == "dropped_l1"
        assert client.post("/api/ingest/live-screen", content=b"not an image").status_code == 422
        assert client.post("/api/rules/reset", headers={"Origin": "https://other.example"}).status_code == 403
        assert client.post(
            "/api/rules/reset",
            headers={"Origin": "https://y15beta-pulsegate.ms.show", "X-Forwarded-Host": "y15beta-pulsegate.ms.show"},
        ).status_code == 200
        assert client.post(
            "/api/rules/reset",
            headers={"Origin": "https://y15beta-pulsegate.ms.show", "Sec-Fetch-Site": "same-origin"},
        ).status_code == 200
        assert client.post(
            "/api/rules/reset",
            headers={"Origin": "https://evil.ms.show", "Sec-Fetch-Site": "same-site"},
        ).status_code == 403
        monkeypatch.setenv("PULSEGATE_PUBLIC_DEMO", "1")
        assert client.get("/api/status").json()["public_demo"] is True
        assert client.post("/api/ingest/live-system").status_code == 403
        assert client.post("/api/ingest/live-audio", content=b"x").status_code == 403
        assert client.post(
            "/api/replay",
            json={"concurrency": 1},
            headers={"Origin": "https://y15beta-pulsegate.ms.show", "Sec-Fetch-Site": "same-origin"},
        ).status_code == 200


def test_opt_in_rules_survive_restart_without_chat_storage(tmp_path, monkeypatch):
    path = tmp_path / "rules.json"
    monkeypatch.setenv("PULSEGATE_RULES_FILE", str(path))
    demo = web.DemoState()
    demo.rule_manager.update_metric_threshold("mem_pct", warn=90)
    demo.save_rules()
    restarted = web.DemoState()
    assert restarted.rule_manager.current.metric_thresholds["mem_pct"]["warn"] == 90
    assert restarted.l1.metric_adapter.thresholds["mem_pct"]["warn"] == 90
    assert not restarted.chat_log
    assert path.stat().st_mode & 0o777 == 0o600


def test_mock_triage_and_baseline_share_policy():
    backend = DeterministicMockBackend(latency_scale=0)
    for text in ["Routine CPU warning", "P0 server outage", "Lunch meeting notes"]:
        a = backend._generate_reply(text, tag="triage")
        b = backend._generate_reply("Old context: P0 outage\nLatest: " + text, tag="direct_push")
        assert a == b


def test_local_dotenv_model_and_fresh_cache_behavior(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_LLM_MODEL", raising=False)
    config = tmp_path / ".env"
    config.write_text("LOCAL_LLM_MODEL=my-local-model\n")
    calls = 0
    async def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 1}})
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            backend = OpenAICompatibleBackend("local", dotenv_path=config, http_client=client, use_cache=False,
                                               budget_guard=BudgetGuard(max_calls=2, max_cost_cny=0))
            assert backend.build_request_payload([])["model"] == "my-local-model"
            for _ in range(2):
                await backend.complete([{"role": "user", "content": "hello"}])
            assert calls == 2
    asyncio.run(scenario())
