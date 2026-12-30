"""Unit tests for LLM backends, model profiles, budget guards, and JSONL checkpointing (100% offline)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from pulsegate.llm import (
    MODEL_PROFILES,
    BudgetExceededError,
    BudgetGuard,
    DeterministicMockBackend,
    OpenAICompatibleBackend,
    load_dotenv_file,
)


def test_model_profiles_configuration_and_cost_calculation() -> None:
    ds = MODEL_PROFILES["deepseek-flash"]
    assert ds.extra_body == {"thinking": {"type": "disabled"}}
    # 1M miss + 0.5M out = 2.0 + 4.0 = 6.0 CNY
    assert ds.compute_cost_cny(prompt_tokens=1_000_000, cached_tokens=0, completion_tokens=500_000) == 6.0
    # 1M cached hit + 0 out = 0.04 CNY
    assert ds.compute_cost_cny(prompt_tokens=1_000_000, cached_tokens=1_000_000, completion_tokens=0) == 0.04

    hy = MODEL_PROFILES["hy4-flash"]
    assert hy.min_max_tokens >= 256
    assert hy.compute_cost_cny(prompt_tokens=1_000_000, cached_tokens=0, completion_tokens=1_000_000) == 2.5

    qw = MODEL_PROFILES["qwen4-max"]
    assert qw.compute_cost_cny(prompt_tokens=1_000_000, cached_tokens=0, completion_tokens=1_000_000) == 40.0


def test_openai_compatible_payload_respects_profile_requirements(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("DEEPSEEK_API_KEY=dummy-key-never-logged\nHUNYUAN_API_KEY=dummy-hy\n", encoding="utf-8")

    ds_backend = OpenAICompatibleBackend("deepseek-flash", dotenv_path=env_file)
    ds_payload = ds_backend.build_request_payload([{"role": "user", "content": "hi"}], max_tokens=64)
    assert ds_payload["thinking"] == {"type": "disabled"}
    assert ds_payload["model"] == "deepseek-flash"

    hy_backend = OpenAICompatibleBackend("hy4-flash", dotenv_path=env_file)
    hy_payload = hy_backend.build_request_payload([{"role": "user", "content": "hi"}], max_tokens=64)
    assert hy_payload["max_tokens"] >= 256


def test_budget_guard_hard_limits_and_checkpoint_resume_offline(tmp_path: Path) -> None:
    ckpt = tmp_path / "live_calls.jsonl"
    env_file = tmp_path / ".env"
    secret_token = "sk-SUPER-SECRET-TEST-KEY-99999"
    env_file.write_text(f"DEEPSEEK_API_KEY={secret_token}\n", encoding="utf-8")

    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            200,
            json={
                "model": "deepseek-flash",
                "choices": [{"message": {"content": f"mocked-live-reply-{http_calls}"}}],
                "usage": {
                    "prompt_tokens": 200,
                    "prompt_cache_hit_tokens": 50,
                    "completion_tokens": 40,
                    "total_tokens": 240,
                },
            },
        )

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        guard1 = BudgetGuard(max_calls=2, max_cost_cny=1.0, checkpoint_path=ckpt)
        async with httpx.AsyncClient(transport=transport) as client:
            backend1 = OpenAICompatibleBackend(
                "deepseek-flash", budget_guard=guard1, dotenv_path=env_file, http_client=client
            )
            r1 = await backend1.complete([{"role": "user", "content": "hello 1"}], tag="chat")
            r2 = await backend1.complete([{"role": "user", "content": "hello 2"}], tag="chat")
            assert not r1.from_checkpoint
            assert not r2.from_checkpoint
            assert http_calls == 2

            # 3rd unique call must fail immediately due to max_calls=2
            with pytest.raises(BudgetExceededError):
                await backend1.complete([{"role": "user", "content": "hello 3"}], tag="chat")

        # Verify checkpoint file NEVER contains API key
        raw_log = ckpt.read_text(encoding="utf-8")
        assert secret_token not in raw_log
        lines = [json.loads(line) for line in raw_log.splitlines() if line.strip()]
        assert len(lines) == 2

        # Restart with a new BudgetGuard loading the checkpoint: cached calls cost 0 extra HTTP requests!
        guard2 = BudgetGuard(max_calls=2, max_cost_cny=1.0, checkpoint_path=ckpt)
        async with httpx.AsyncClient(transport=transport) as client2:
            backend2 = OpenAICompatibleBackend(
                "deepseek-flash", budget_guard=guard2, dotenv_path=env_file, http_client=client2
            )
            r1_cached = await backend2.complete([{"role": "user", "content": "hello 1"}], tag="chat")
            assert r1_cached.from_checkpoint is True
            assert r1_cached.text == r1.text
            assert http_calls == 2  # No additional network call!

    asyncio.run(_run())


def test_budget_guard_cost_limit_stops_before_call() -> None:
    async def _run() -> None:
        guard = BudgetGuard(max_calls=100, max_cost_cny=0.0001)
        with pytest.raises(BudgetExceededError):
            await guard.check_before_call(estimated_cost_cny=0.001)

    asyncio.run(_run())


def test_deterministic_mock_backend_is_zero_cost() -> None:
    async def _run() -> None:
        backend = DeterministicMockBackend(latency_scale=0.0)
        res = await backend.complete([{"role": "user", "content": "P0 线上故障"}], tag="triage")
        assert res.usage.cost_cny == 0.0
        assert "NOTIFY_NOW" in res.text

    asyncio.run(_run())


def test_load_dotenv_file_ignores_comments(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text("# comment\nFOO='bar'\nBAZ=123\n", encoding="utf-8")
    parsed = load_dotenv_file(f)
    assert parsed == {"FOO": "bar", "BAZ": "123"}
