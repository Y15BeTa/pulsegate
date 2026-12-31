"""Bounded priority admission for low-concurrency LLMs.

Chat overtakes queued background work. An in-flight model request is NOT interrupted;
its residual execution time still contributes to chat wait.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from collections import deque
from enum import IntEnum
from typing import Any


class Lane(IntEnum):
    """Scheduling lanes ordered from highest (0) to lowest (2) priority."""

    USER_CHAT = 0
    URGENT_ALERT = 1
    PERIODIC_DIGEST = 2


class SchedulerBusyError(RuntimeError):
    """The bounded admission queue is full; callers should retry later."""


@dataclass
class TaskExecutionMetrics:
    task_id: str
    lane: Lane
    enqueued_at: float
    started_at: float
    finished_at: float
    queue_wait_ms: float
    exec_ms: float
    total_latency_ms: float
    timed_out: bool = False


@dataclass(order=True)
class _QueuedItem:
    priority: int
    seq: int
    task_id: str = field(compare=False)
    lane: Lane = field(compare=False)
    enqueued_at: float = field(compare=False)
    coro_factory: Callable[[], Awaitable[Any]] = field(compare=False)
    future: asyncio.Future = field(compare=False)


class PreemptiveScheduler:
    """Low-concurrency async worker pool supporting preemptive priority lanes or FIFO mode.

    - preemptive=True (legacy name): PriorityQueue by (lane, seq), queued work only.
    - preemptive=False (Direct-Push / FIFO ablation): strict FIFO ordering regardless of lane.
    """

    def __init__(
        self,
        *,
        concurrency: int = 1,
        preemptive: bool = True,
        max_lane2_backlog: int = 4,
        max_pending: int = 128,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self.concurrency = concurrency
        self.preemptive = preemptive
        self.max_lane2_backlog = max_lane2_backlog
        self.max_pending = max_pending
        self._queue: asyncio.PriorityQueue[_QueuedItem] = asyncio.PriorityQueue()
        self._seq: int = 0
        self._workers: list[asyncio.Task[None]] = []
        self._running: bool = False
        self._lane2_pending: int = 0
        self.dropped_lane2_backpressure: int = 0
        self.metrics: deque[TaskExecutionMetrics] = deque(maxlen=512)
        self.max_active_workers_seen: int = 0
        self._active_workers: int = 0
        self._accepting = True

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._accepting = True
        self._workers = [
            asyncio.create_task(self._worker_loop(idx), name=f"pg-worker-{idx}")
            for idx in range(self.concurrency)
        ]

    async def stop(self, *, drain: bool = True) -> None:
        if not self._running:
            return
        self._accepting = False
        if drain:
            await self._queue.join()
        self._running = False
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        while not self._queue.empty():
            item = self._queue.get_nowait()
            item.future.cancel()
            self._queue.task_done()
        self._lane2_pending = 0

    def status(self) -> dict[str, Any]:
        return {
            "concurrency": self.concurrency, "queued": self._queue.qsize(),
            "active": self._active_workers, "max_active": self.max_active_workers_seen,
            "lane2_dropped": self.dropped_lane2_backpressure,
            "policy": "queued-priority; in-flight requests finish normally",
            "recent": [{"task_id": m.task_id, "lane": int(m.lane),
                        "queue_wait_ms": m.queue_wait_ms, "exec_ms": m.exec_ms}
                       for m in list(self.metrics)[-10:]],
        }

    async def submit(
        self,
        *,
        task_id: str,
        lane: Lane,
        coro_factory: Callable[[], Awaitable[Any]],
        timeout_sec: float | None = None,
    ) -> tuple[Any, TaskExecutionMetrics]:
        if not self._running:
            await self.start()
        if not self._accepting:
            raise SchedulerBusyError("Scheduler is shutting down.")
        if self._queue.qsize() >= self.max_pending:
            raise SchedulerBusyError("Model queue is full; retry later.")

        # Backpressure protection for low-priority Lane 2 digests under storms
        if self.preemptive and lane == Lane.PERIODIC_DIGEST and self._lane2_pending >= self.max_lane2_backlog:
            self.dropped_lane2_backpressure += 1
            now = time.perf_counter()
            m = TaskExecutionMetrics(
                task_id=task_id,
                lane=lane,
                enqueued_at=now,
                started_at=now,
                finished_at=now,
                queue_wait_ms=0.0,
                exec_ms=0.0,
                total_latency_ms=0.0,
            )
            return None, m

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._seq += 1
        priority = int(lane) if self.preemptive else 0
        item = _QueuedItem(
            priority=priority,
            seq=self._seq,
            task_id=task_id,
            lane=lane,
            enqueued_at=time.perf_counter(),
            coro_factory=coro_factory,
            future=fut,
        )
        if lane == Lane.PERIODIC_DIGEST:
            self._lane2_pending += 1
        await self._queue.put(item)

        if timeout_sec is not None:
            result, metric = await asyncio.wait_for(fut, timeout=timeout_sec)
            return result, metric
        return await fut

    async def _worker_loop(self, worker_idx: int) -> None:
        del worker_idx
        while True:
            item = await self._queue.get()
            if item.lane == Lane.PERIODIC_DIGEST:
                self._lane2_pending = max(0, self._lane2_pending - 1)
            if item.future.cancelled():
                self._queue.task_done()
                continue
            started_at = time.perf_counter()
            self._active_workers += 1
            if self._active_workers > self.max_active_workers_seen:
                self.max_active_workers_seen = self._active_workers
            try:
                value = await item.coro_factory()
                finished_at = time.perf_counter()
                metric = TaskExecutionMetrics(
                    task_id=item.task_id,
                    lane=item.lane,
                    enqueued_at=item.enqueued_at,
                    started_at=started_at,
                    finished_at=finished_at,
                    queue_wait_ms=round((started_at - item.enqueued_at) * 1000.0, 3),
                    exec_ms=round((finished_at - started_at) * 1000.0, 3),
                    total_latency_ms=round((finished_at - item.enqueued_at) * 1000.0, 3),
                )
                self.metrics.append(metric)
                if not item.future.done():
                    item.future.set_result((value, metric))
            except asyncio.CancelledError:
                item.future.cancel()
                raise
            except Exception as exc:  # noqa: BLE001
                if not item.future.done():
                    item.future.set_exception(exc)
            finally:
                self._active_workers -= 1
                self._queue.task_done()
