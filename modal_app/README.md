# Modal models service

One Modal app serves both models on a single A10G: Qwen3-Embedding-4B (1024-dim) and
Qwen3-Reranker-4B. Endpoints are bearer-protected.

## Deploy (needs your Modal account)

```bash
uv run modal setup                                   # log in once
uv run modal secret create models-auth MODELS_API_KEY=$(openssl rand -hex 32)
uv run modal deploy modal_app/models_service.py      # prints the web URL
```

Put the URL and the same key in `.env`:

```
MODAL__BASE_URL=https://<workspace>--knowledge-models-models-web.modal.run
MODAL__API_KEY=<the MODELS_API_KEY value>
```

**Set a workspace spend limit** in the Modal dashboard (Settings > Usage). The service
scales to zero after 5 idle minutes and is capped at one container, but the limit is the
real backstop. Free credits are $30/month; at about $0.99/hour that is under 30 GPU hours.

## Phase 2 check

```bash
# wait > 5 minutes with no traffic so the container is cold, then:
uv run python modal_app/benchmark.py --gpu-hourly 0.99
# optional benchmark-only rerank cap comparison:
uv run python modal_app/benchmark.py --gpu-hourly 0.99 --rerank-lengths 1024,512
```

It prints cold-start time, GPU memory with both models loaded, query/rerank/embed latency
and cost per 1,000 chunks. Record the numbers in FIXES.md. The first deploy also downloads
the model weights into the `knowledge-model-weights` volume, so the very first request is
slower than later cold starts.

`POST /rerank` accepts the original `{"query": str, "documents": [...]}` payload or the
batched `{"queries": [{"query": str, "documents": [...]}, ...]}` shape (up to 8 groups;
response `scores` is a list of lists in request order). Both accept optional
`max_length` in 128..1024 for benchmark comparisons; omitting it keeps the service default
1024.

## When Modal is down or cold

Search degrades to BM25 only and says so (`degraded: true`); a cold container is waited for
within the configured Modal timeout rather than bypassed. Ingestion waits and retries.
Vectors from different models are never mixed.
