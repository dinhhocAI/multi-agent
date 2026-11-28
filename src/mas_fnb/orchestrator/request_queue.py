from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Generic, TypeVar


logger = logging.getLogger(__name__)


ResultT = TypeVar("ResultT")


class RequestQueueTimeout(TimeoutError):
    """Raised when a request cannot finish within the queue timeout."""


@dataclass(slots=True)
class _QueuedRequest(Generic[ResultT]):
    operation: Callable[[], Awaitable[ResultT]]
    started: asyncio.Future[None]
    result: asyncio.Future[ResultT]


class RequestQueue:
    """FIFO queue that limits concurrent async LLM operations."""

    def __init__(
        self,
        max_concurrency: int = 2,
        timeout_seconds: float = 60,
        max_retries: int = 3,
        backoff_seconds: float = 1,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")

        self._max_concurrency = max_concurrency
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._requests: asyncio.Queue[_QueuedRequest[object]] = asyncio.Queue()
        self._workers: set[asyncio.Task[None]] = set()
        self._closed = False

    async def run(
        self,
        operation: Callable[[], Awaitable[ResultT]],
    ) -> ResultT:
        if self._closed:
            raise RuntimeError("RequestQueue is closed")

        self._start_workers()
        logger.debug("queue.enqueue size=%d", self._requests.qsize())
        loop = asyncio.get_running_loop()
        started: asyncio.Future[None] = loop.create_future()
        result: asyncio.Future[ResultT] = loop.create_future()
        queued_request = _QueuedRequest(operation, started, result)

        try:
            await asyncio.wait_for(
                self._requests.put(queued_request),
                timeout=self._timeout_seconds,
            )
            await asyncio.wait_for(
                asyncio.shield(started),
                timeout=self._timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            started.cancel()
            result.cancel()
            raise RequestQueueTimeout(
                "Request waited too long in the LLM queue"
            ) from exc
        return await result

    def _start_workers(self) -> None:
        missing_workers = self._max_concurrency - len(self._workers)
        for _ in range(missing_workers):
            worker = asyncio.create_task(self._worker())
            self._workers.add(worker)
            worker.add_done_callback(self._workers.discard)

    async def _worker(self) -> None:
        while not self._closed:
            queued_request = await self._requests.get()
            logger.debug("queue.worker_started pending=%d", self._requests.qsize())
            try:
                if queued_request.result.cancelled():
                    continue

                if not queued_request.started.cancelled():
                    queued_request.started.set_result(None)
                async with self._semaphore:
                    value = await self._run_with_retries(
                        queued_request.operation
                    )
                if not queued_request.result.cancelled():
                    queued_request.result.set_result(value)
            except Exception as exc:
                if not queued_request.result.cancelled():
                    queued_request.result.set_exception(exc)
            finally:
                self._requests.task_done()

    async def _run_with_retries(
        self,
        operation: Callable[[], Awaitable[ResultT]],
    ) -> ResultT:
        for attempt in range(self._max_retries + 1):
            try:
                logger.debug("queue.attempt=%d", attempt + 1)
                return await operation()
            except Exception as exc:
                logger.debug("queue.attempt_failed=%d error=%s", attempt + 1, exc)
                if attempt >= self._max_retries:
                    raise
                await asyncio.sleep(
                    self._backoff_seconds * (2**attempt)
                )

        raise RuntimeError("Request retry loop ended unexpectedly")

    async def close(self) -> None:
        self._closed = True
        workers = tuple(self._workers)
        for worker in workers:
            worker.cancel()
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        self._workers.clear()
