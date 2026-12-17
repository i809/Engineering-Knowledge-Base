"""Stress check for the deployed Modal service with REAL chunk lengths and concurrent requests.

The first benchmark used short synthetic passages and missed an out-of-memory in the
reranker. Run this after any change to modal_app/models_service.py (needs the database):

    PYTHONPATH=. uv run python modal_app/stress.py
"""

import concurrent.futures as cf
import time

import httpx
from sqlalchemy import text
from src.config import get_settings
from src.db.factory import make_database

QUERY = "how does inference latency depend on memory bandwidth"


def main() -> int:
    s = get_settings().modal
    headers = {"Authorization": f"Bearer {s.api_key}"}
    db = make_database()
    with db.get_session() as session:
        docs = [r[0] for r in session.execute(
            text("select chunk_text from chunks order by length(chunk_text) desc limit 50")
        )]
    longest = max(len(d) for d in docs)
    print(f"{len(docs)} longest real chunks (longest {longest} chars)")

    def call(path, payload):
        t = time.time()
        r = httpx.post(f"{s.base_url}{path}", json=payload, headers=headers, timeout=s.timeout_seconds)
        return path, r.status_code, time.time() - t, r

    jobs = [("/rerank", {"query": QUERY, "documents": docs})] * 4 + [("/embed", {"texts": docs, "is_query": False})] * 2
    failures = 0
    with cf.ThreadPoolExecutor(6) as pool:
        for path, status, dt, r in pool.map(lambda j: call(*j), jobs):
            ok = status == 200
            failures += not ok
            extra = ""
            if ok and path == "/rerank":
                sc = r.json()["scores"]
                extra = f"scores {min(sc):.3f}..{max(sc):.3f} ({len(sc)})"
                if not all(0.0 <= x <= 1.0 for x in sc):
                    failures += 1
            print(f"  {path:8} {status} {dt:5.1f}s {extra}")
    health = httpx.get(f"{s.base_url}/health", timeout=60).json()
    print(f"GPU memory peak {health['gpu_mem_peak_gb']} GB of {health['gpu_mem_total_gb']} GB")
    print("PASS" if failures == 0 else f"FAIL ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
