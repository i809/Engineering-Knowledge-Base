"""T023: run 10 real architecture diagrams through LlamaParse and print what it says.

    PYTHONPATH=. uv run python scripts/llamaparse_check.py

Needs INGESTION__LLAMAPARSE_API_KEY in .env. The pass test is human: does each description
explain how the components relate (flows, dependencies, roles), or only list labels?
Results are written to specs/001-engineering-knowledge-base/llamaparse-check.md.
"""

import time
from pathlib import Path

from src.config import get_settings
from src.services.ingestion.llamaparse import DescribeError, LlamaParseDescriber

IMAGES = [
    ("Google Cloud: GKE inference reference architecture", "https://storage.googleapis.com/gweb-cloudblog-publish/images/architecture_xZPaLzq.max-2200x2200.png"),
    ("Google Cloud: inference observability", "https://storage.googleapis.com/gweb-cloudblog-publish/images/observability.max-1000x1000.png"),
    ("Google Cloud: inference autoscaling", "https://storage.googleapis.com/gweb-cloudblog-publish/images/autoscaling_28X3OCc.max-1000x1000.png"),
    ("AWS: governed enterprise AI agent loop 1", "https://d2908q01vomqb2.cloudfront.net/fc074d501302eb2b93e2554793fcaf50b3bf7291/2026/11/10/1711-1.png"),
    ("AWS: governed enterprise AI agent loop 2", "https://d2908q01vomqb2.cloudfront.net/fc074d501302eb2b93e2554793fcaf50b3bf7291/2026/11/12/1711-2.png"),
    ("AWS: governed enterprise AI agent loop 3", "https://d2908q01vomqb2.cloudfront.net/fc074d501302eb2b93e2554793fcaf50b3bf7291/2026/11/12/1711-3.png"),
    ("AWS: governed enterprise AI agent loop 4", "https://d2908q01vomqb2.cloudfront.net/fc074d501302eb2b93e2554793fcaf50b3bf7291/2026/11/12/1711-4.png"),
    ("AWS: governed enterprise AI agent loop 5", "https://d2908q01vomqb2.cloudfront.net/fc074d501302eb2b93e2554793fcaf50b3bf7291/2026/11/12/1711-5.png"),
    ("AWS: RAG data ingestion pipeline 1", "https://d2908q01vomqb2.cloudfront.net/f1f836cb4ea6efb2a0b1b99f41ad8b103eff4b59/2024/01/16/BDB-3880_1.png"),
    ("AWS: RAG data ingestion pipeline 2", "https://d2908q01vomqb2.cloudfront.net/f1f836cb4ea6efb2a0b1b99f41ad8b103eff4b59/2024/01/16/BDB-3880_2.png"),
]


def main() -> None:
    key = get_settings().ingestion.llamaparse_api_key
    if not key:
        raise SystemExit("INGESTION__LLAMAPARSE_API_KEY is empty in .env")
    describer = LlamaParseDescriber(key, max_polls=90)
    lines = ["# LlamaParse 10-diagram check", "", "Judge each description: relationships explained, or labels only?", ""]
    for title, url in IMAGES:
        started = time.monotonic()
        try:
            text = describer.describe(url) or ""
            note = f"{len(text)} chars, {time.monotonic() - started:.0f}s"
        except DescribeError as exc:
            text, note = "", f"FAILED: {exc}"
        print(f"{title}: {note}")
        lines += [f"## {title}", f"{url}", f"_{note}_", "", text.strip() or "(nothing)", ""]
    out = Path("specs/001-engineering-knowledge-base/llamaparse-check.md")
    out.write_text("\n".join(lines))
    print("written", out)


if __name__ == "__main__":
    main()
