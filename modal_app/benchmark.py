"""Phase 2 check: cold start, latency, GPU memory and cost per 1,000 chunks.

Run against the DEPLOYED service (needs MODAL__BASE_URL and MODAL__API_KEY in .env):

    # wait > 5 minutes after the last request so the container has scaled to zero, then:
    uv run python modal_app/benchmark.py

The first request is the cold start. Cost uses the GPU time spent embedding passages;
pass your actual GPU price (FIXES.md assumes about $0.99/hour).
"""

import argparse
import statistics
import time

import httpx
from src.config import get_settings
from src.services.modal_models.client import ModalModelsClient

SENTENCE = (
    "Our inference stack batches requests across the cluster and keeps the key value "
    "cache resident in on-chip memory, which removes the memory bandwidth bottleneck "
    "that dominates latency for large language models at scale. "
)


def passage(i: int) -> str:
    return f"Section {i}. " + SENTENCE * 6  # roughly 250-300 tokens


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return time.perf_counter() - t, out


def _top5(scores):
    return [i for i, _ in sorted(enumerate(scores), key=lambda p: p[1], reverse=True)[:5]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-hourly", type=float, default=0.99, help="GPU price in USD per hour")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument(
        "--rerank-lengths",
        default="",
        help="comma-separated max_length values to compare, e.g. 1024,512 (benchmark-only)",
    )
    args = ap.parse_args()

    m = get_settings().modal
    if not (m.base_url and m.api_key):
        raise SystemExit("Set MODAL__BASE_URL and MODAL__API_KEY first")
    client = ModalModelsClient(m.base_url, m.api_key, timeout_seconds=m.timeout_seconds)

    cold, _ = timed(lambda: client.embed(["cold start probe"], is_query=True))
    print(f"first request (cold start if idle >5 min): {cold:6.1f} s")

    health = httpx.get(f"{m.base_url.rstrip('/')}/health", timeout=30).json()
    print(
        f"GPU memory: peak {health['gpu_mem_peak_gb']} GB, now {health['gpu_mem_allocated_gb']} GB "
        f"of {health['gpu_mem_total_gb']} GB (both models loaded)"
    )

    q = [timed(lambda: client.embed(["how do I reduce inference latency?"], is_query=True))[0] for _ in range(10)]
    q.sort()
    print(f"query embed  p50 {statistics.median(q)*1000:6.0f} ms   p95 {q[int(len(q)*0.95)-1]*1000:6.0f} ms")

    docs = [passage(i) for i in range(50)]
    rerank_query = "how do I reduce inference latency?"
    r = [timed(lambda: client.rerank(rerank_query, docs))[0] for _ in range(args.runs)]
    print(f"rerank 50 docs  mean {statistics.mean(r):5.2f} s")

    lengths = [int(v) for v in args.rerank_lengths.split(",") if v.strip()]
    if lengths:
        baseline_scores = None
        for length in lengths:
            times = [
                timed(lambda: client.rerank(rerank_query, docs, max_length=length))[0]
                for _ in range(args.runs)
            ]
            scores = client.rerank(rerank_query, docs, max_length=length)
            if baseline_scores is None:
                baseline_scores = scores
                overlap = 1.0
            else:
                overlap = len(set(_top5(baseline_scores)) & set(_top5(scores))) / 5.0
            print(
                f"rerank 50 docs max_length={length:4d}  mean {statistics.mean(times):5.2f} s  "
                f"top-5 overlap vs first {overlap:.2f}"
            )

    passages = [passage(i) for i in range(64)]
    e = [timed(lambda: client.embed(passages))[0] for _ in range(args.runs)]
    per_chunk = statistics.mean(e) / len(passages)
    print(f"embed 64 passages  mean {statistics.mean(e):5.2f} s  ({per_chunk*1000:.0f} ms/chunk)")

    cost_1000 = per_chunk * 1000 / 3600 * args.gpu_hourly
    print(f"cost per 1,000 chunks (GPU time only, excludes idle window): ${cost_1000:.4f}")
    print(f"idle window per cold start (5 min scaledown): ${300/3600*args.gpu_hourly:.3f}")
    client.close()


if __name__ == "__main__":
    main()
