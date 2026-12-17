"""Message formatting for the Telegram bot (plain text: Telegram renders no Markdown here)."""

from typing import Any, Dict, List, Optional


def _ago(value: Optional[Any]) -> str:
    if value is None:
        return "never"
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d %H:%M UTC")
    return str(value)


def format_sources(sources: List[Dict[str, Any]]) -> str:
    """One block per source: state, size, last run, and the last error if any."""
    if not sources:
        return "No sources yet. Add one with /add <url> or 'add <company name>'."
    lines = []
    for source in sources:
        state = "on" if source.get("enabled") else "off"
        line = (
            f"- {source['domain']} ({source.get('name') or source['domain']}) {state}"
            f"  docs={source.get('document_count', 0)}  last run {_ago(source.get('last_run_at'))}"
        )
        job = source.get("active_job")
        if job:
            line += f"  job={job}"
        if source.get("last_error"):
            line += f"\n    error: {source['last_error']}"
        lines.append(line)
    return "\n".join(lines)


def format_jobs(jobs: List[Dict[str, Any]]) -> str:
    """Recent jobs, newest first: type, state, target, attempts, error."""
    if not jobs:
        return "No jobs yet."
    lines = []
    for job in jobs:
        where = job.get("source_domain") or "—"
        line = f"- {job['id'][:8]} {job['type']} {job['status']} {where} attempts={job.get('attempts', 0)}"
        if job.get("error"):
            line += f"\n    error: {job['error']}"
        lines.append(line)
    return "\n".join(lines)


def format_outcome(outcome: Any) -> str:
    """Completion notice for one finished job."""
    counts = " ".join(f"{key}={value}" for key, value in (outcome.counts or {}).items())
    text = f"Job {outcome.job_id[:8]} {outcome.status}"
    if counts:
        text += f": {counts}"
    if outcome.error:
        text += f"\nerror: {outcome.error}"
    return text


def format_add(result: Any) -> str:
    """Result of /add or a confirmed add by name."""
    if result.queued:
        return f"Added {result.domain}. Ingestion is queued; I will message you when it finishes."
    return f"{result.domain} already has an active ingestion job."
