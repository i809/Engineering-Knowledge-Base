"""Background ingestion loop: run queued jobs and report each finished one."""

import asyncio
import logging
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger(__name__)

Notify = Callable[[Any], Awaitable[None]]


class JobRunner:
    """Drains the job queue one job at a time.

    `worker.run_once()` is blocking (database and network), so it runs in a thread.
    A failed notification is logged and dropped: the job is already finished in the
    database, and a Telegram outage must not stop ingestion.
    """

    def __init__(
        self,
        worker: Any,
        notify: Optional[Notify] = None,
        poll_seconds: float = 2.0,
    ):
        self._worker = worker
        self._notify = notify
        self._poll_seconds = poll_seconds

    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                outcome = await asyncio.to_thread(self._worker.run_once)
            except Exception:
                logger.exception("Job worker failed; retrying after the poll interval")
                await self._pause(stop, max(self._poll_seconds, 5.0))
                continue

            if outcome is None:
                await self._pause(stop, self._poll_seconds)
                continue

            if self._notify is not None:
                try:
                    await self._notify(outcome)
                except Exception:
                    logger.exception("Could not report job %s", getattr(outcome, "job_id", "?"))

    @staticmethod
    async def _pause(stop: asyncio.Event, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        try:
            await asyncio.wait_for(stop.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass
