"""JobRunner: drain the queue in the background and notify once per finished job."""

import asyncio
from types import SimpleNamespace

from src.services.ingestion.runner import JobRunner


class Worker:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def run_once(self):
        self.calls += 1
        return self.outcomes.pop(0) if self.outcomes else None


async def test_every_finished_job_is_notified_and_the_loop_stops_cleanly():
    outcomes = [SimpleNamespace(job_id="a"), SimpleNamespace(job_id="b")]
    worker = Worker(outcomes)
    seen = []

    async def notify(outcome):
        seen.append(outcome.job_id)

    stop = asyncio.Event()
    task = asyncio.create_task(JobRunner(worker, notify=notify, poll_seconds=0).run(stop))
    await asyncio.sleep(0.05)
    stop.set()
    await asyncio.wait_for(task, timeout=1)

    assert seen == ["a", "b"]


async def test_an_idle_queue_does_not_break_the_loop():
    worker = Worker([])
    stop = asyncio.Event()
    task = asyncio.create_task(JobRunner(worker, poll_seconds=0).run(stop))
    await asyncio.sleep(0.02)
    stop.set()
    await asyncio.wait_for(task, timeout=1)

    assert worker.calls > 1


async def test_a_failing_notification_does_not_stop_the_runner():
    outcomes = [SimpleNamespace(job_id="a"), SimpleNamespace(job_id="b")]
    worker = Worker(outcomes)

    async def notify(outcome):
        if outcome.job_id == "a":
            raise RuntimeError("telegram is down")

    stop = asyncio.Event()
    task = asyncio.create_task(JobRunner(worker, notify=notify, poll_seconds=0).run(stop))
    await asyncio.sleep(0.05)
    stop.set()
    await asyncio.wait_for(task, timeout=1)

    assert worker.calls >= 2
