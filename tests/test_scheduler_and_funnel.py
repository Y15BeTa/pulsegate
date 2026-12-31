"""Unit & integration tests for L3 Preemptive Scheduler, L1/L2/L4 funnel, and Direct-Push vs PulseGate."""

from __future__ import annotations

import asyncio

from pulsegate.llm import DeterministicMockBackend
from pulsegate.pipeline import RunMode, run_benchmark_mode
from pulsegate.replay import generate_benchmark_scenario, generate_live_compact_benchmark
from pulsegate.scheduler import Lane, PreemptiveScheduler


def test_scheduler_enforces_concurrency_limit_and_lane0_preemption() -> None:
    async def _run() -> None:
        sched = PreemptiveScheduler(concurrency=1, preemptive=True)
        await sched.start()
        order: list[str] = []

        async def slow_job(label: str, delay: float) -> str:
            await asyncio.sleep(delay)
            order.append(label)
            return label

        # Occupy the single worker with a Lane 2 job, then queue 4 more Lane 2 jobs,
        # then submit a Lane 0 User Chat job which MUST preempt all queued Lane 2 jobs!
        t_running = asyncio.create_task(
            sched.submit(task_id="bg-0", lane=Lane.PERIODIC_DIGEST, coro_factory=lambda: slow_job("bg-0", 0.03))
        )
        await asyncio.sleep(0.005)
        bg_tasks = [
            asyncio.create_task(
                sched.submit(
                    task_id=f"bg-{i}",
                    lane=Lane.PERIODIC_DIGEST,
                    coro_factory=lambda i=i: slow_job(f"bg-{i}", 0.015),
                )
            )
            for i in range(1, 4)
        ]
        chat_task = asyncio.create_task(
            sched.submit(task_id="chat-urgent", lane=Lane.USER_CHAT, coro_factory=lambda: slow_job("chat-urgent", 0.005))
        )
        await asyncio.gather(t_running, *bg_tasks, chat_task)
        await sched.stop()

        assert sched.max_active_workers_seen == 1
        # bg-0 was already running, so chat-urgent MUST execute immediately second (before bg-1, bg-2, bg-3)!
        assert order[0] == "bg-0"
        assert order[1] == "chat-urgent"

    asyncio.run(_run())


def test_scheduler_fifo_mode_blocks_chat_behind_backlog() -> None:
    async def _run() -> None:
        sched = PreemptiveScheduler(concurrency=1, preemptive=False)
        await sched.start()
        order: list[str] = []

        async def job(label: str, delay: float) -> str:
            await asyncio.sleep(delay)
            order.append(label)
            return label

        tasks = [
            asyncio.create_task(
                sched.submit(
                    task_id=f"bg-{i}",
                    lane=Lane.PERIODIC_DIGEST,
                    coro_factory=lambda i=i: job(f"bg-{i}", 0.01),
                )
            )
            for i in range(4)
        ]
        await asyncio.sleep(0.002)
        chat_task = asyncio.create_task(
            sched.submit(task_id="chat-1", lane=Lane.USER_CHAT, coro_factory=lambda: job("chat-1", 0.005))
        )
        await asyncio.gather(*tasks, chat_task)
        await sched.stop()

        # In FIFO mode, chat-1 is stuck behind all 4 background tasks
        assert order[-1] == "chat-1"

    asyncio.run(_run())


def test_pulsegate_beats_direct_push_on_tokens_latency_and_recall() -> None:
    async def _run() -> None:
        bench = generate_benchmark_scenario(seed=42)
        dp_backend = DeterministicMockBackend(latency_scale=0.35)
        pg_backend = DeterministicMockBackend(latency_scale=0.35)

        dp = await run_benchmark_mode(
            bench, dp_backend, mode=RunMode.DIRECT_PUSH, concurrency=1, timeline_compress=0.001
        )
        pg = await run_benchmark_mode(
            bench, pg_backend, mode=RunMode.PULSEGATE_FULL, concurrency=1, timeline_compress=0.001
        )

        token_reduction = 1.0 - (pg.metrics.total_tokens / dp.metrics.total_tokens)
        assert token_reduction >= 0.80, f"Expected >=80% token reduction, got {token_reduction:.2%}"
        assert pg.metrics.chat_timeouts == 0
        assert pg.metrics.urgent_recall >= 0.95
        assert pg.metrics.false_alarm_rate <= dp.metrics.false_alarm_rate
        assert pg.metrics.chat_wait_p95_ms <= dp.metrics.chat_wait_p95_ms * 0.30
        assert pg.metrics.max_active_workers <= 1

    asyncio.run(_run())


def test_concurrency_2_worker_bound_respected() -> None:
    async def _run() -> None:
        bench = generate_live_compact_benchmark(seed=42)
        backend = DeterministicMockBackend(latency_scale=0.1)
        out = await run_benchmark_mode(
            bench, backend, mode=RunMode.PULSEGATE_FULL, concurrency=2, timeline_compress=0.0005
        )
        assert out.metrics.max_active_workers <= 2
        assert out.metrics.urgent_recall == 1.0
        assert out.metrics.chat_timeouts == 0

    asyncio.run(_run())
