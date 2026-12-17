"""drain(): run queued jobs until the queue is empty or the cap is hit."""

from src.services.ingestion.cli import drain, format_source_row


class Worker:
    def __init__(self, n):
        self.left = n

    def run_once(self):
        if self.left == 0:
            return None
        self.left -= 1
        return object()


def test_drain_runs_everything_queued_then_stops():
    assert len(drain(Worker(3), max_jobs=100)) == 3


def test_drain_stops_at_the_cap():
    worker = Worker(10)

    assert len(drain(worker, max_jobs=4)) == 4
    assert worker.left == 6


def test_source_row_shows_the_job_status_error_and_last_run():
    row = {
        "enabled": True,
        "domain": "cerebras.ai",
        "document_count": 12,
        "active_job": "queued",
        "last_run_at": None,
        "status": "error",
        "last_error": "embedding deferred: Modal down",
    }

    line = format_source_row(row)

    assert "on " in line and "cerebras.ai" in line and "docs=12" in line
    assert "job=queued" in line and "last_run=never" in line
    assert "status=error" in line and "embedding deferred: Modal down" in line
