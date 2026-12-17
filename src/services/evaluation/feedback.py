"""Turn negative feedback into candidate evaluation tasks.

The evaluation set lives in version control, so this only renders candidates
(or appends them with an explicit --append) and never edits ratings or guesses
what the right answer is. The owner still adds the expected sources/actions.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

DEFAULT_TASKS = Path("tests/eval/tasks.yaml")


def tasks_from_feedback(rows: Iterable[Dict[str, Any]], start: int = 1) -> List[Dict[str, Any]]:
    """One candidate task per rated-down answer that has a question."""
    tasks: List[Dict[str, Any]] = []
    for offset, row in enumerate(row for row in rows if row.get("question")):
        score = row.get("score")
        comment = row.get("comment") or "no comment"
        tasks.append(
            {
                "id": f"FB{start + offset:03d}",
                "set": "capability",
                "category": "feedback",
                "interface": "agentic_ask",
                "question": row["question"],
                "expect": {"min_hits": 1},
                "failure": f"rated {score} in {row.get('interface') or 'api'} on "
                           f"{row.get('created_at')}: {comment}",
            }
        )
    return tasks


def render_tasks_yaml(tasks: List[Dict[str, Any]]) -> str:
    return yaml.safe_dump(tasks, sort_keys=False, allow_unicode=True)


def append_tasks(path: Path, tasks: List[Dict[str, Any]]) -> None:
    """Append candidates under the existing `tasks:` list, keeping comments intact."""
    if not tasks:
        return
    block = "\n".join("  " + line for line in render_tasks_yaml(tasks).splitlines())
    existing = path.read_text()
    separator = "\n" if existing.endswith("\n") else "\n\n"
    path.write_text(f"{existing}{separator}{block}\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="feedback-to-eval")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--max-score", type=float, default=0.0,
                        help="only ratings at or below this score (default: thumbs down)")
    parser.add_argument("--append", action="store_true", help="append to tests/eval/tasks.yaml")
    parser.add_argument("--path", type=Path, default=DEFAULT_TASKS)
    args = parser.parse_args(argv)

    from src.config import get_settings
    from src.db.factory import make_database
    from src.repositories.knowledge import KnowledgeRepository

    database = make_database()
    try:
        repo = KnowledgeRepository(database.get_session)
        tasks = tasks_from_feedback(
            repo.list_feedback(limit=args.limit, max_score=args.max_score)
        )
        if not tasks:
            print("No negative feedback with a question to export.")
            return 0
        if args.append:
            append_tasks(args.path, tasks)
            print(f"Appended {len(tasks)} candidate task(s) to {args.path}.")
        else:
            print(render_tasks_yaml(tasks))
    finally:
        database.teardown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
