"""Modal service hosting Qwen3-Embedding-4B and Qwen3-Reranker-4B on one A10.

Deploy:
    modal secret create models-auth MODELS_API_KEY=<long-random-string>
    modal deploy modal_app/models_service.py

Endpoints (both require `Authorization: Bearer <MODELS_API_KEY>`):
    POST /embed   {"texts": [...], "is_query": bool}  -> {"embeddings": [[...]], "model", "dimension"}
    POST /rerank  {"query": str, "documents": [...]}   -> {"scores": [...], "model"}
    POST /rerank  {"queries": [{"query": str, "documents": [...]}, ...]}
                  -> {"scores": [[...], ...], "model"}
    /rerank also accepts optional `max_length` (128..RERANK_MAX_LENGTH) for
    benchmark-only comparisons; omission keeps the service default 1024.

Cost controls: weights cached in a Volume, scale to zero after 5 idle minutes,
capped at one container. Set the workspace spend limit in the Modal dashboard.
"""

import threading

import modal

EMBED_MODEL = "Qwen/Qwen3-Embedding-4B"
RERANK_MODEL = "Qwen/Qwen3-Reranker-4B"
EMBED_DIM = 1024  # Matryoshka truncation of the native 2560 dims
MAX_LENGTH = 2048  # chunks are 300-500 tokens; a low cap keeps both 4B models inside 24 GB
RERANK_MAX_LENGTH = 1024  # reranker reads at most this many tokens of a document
RERANK_BATCH_SIZE = 4  # worst case 4 x 1024 tokens; 8 x ~1100 peaked at 20.2 of 22.1 GB

app = modal.App("knowledge-models")

weights = modal.Volume.from_name("knowledge-model-weights", create_if_missing=True)
WEIGHTS_DIR = "/weights"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.51.3",
        "sentence-transformers==3.4.1",
        "fastapi[standard]==0.115.6",
        "pydantic>=2",
    )
    .env({"HF_HOME": WEIGHTS_DIR})
)

EMBED_QUERY_PROMPT = (
    "Instruct: Given a question about building or scaling software systems, "
    "retrieve engineering articles that answer it\nQuery:"
)
RERANK_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    'the Query and the Instruct provided. Note that the answer can only be "yes" or '
    '"no".<|im_end|>\n<|im_start|>user\n'
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RERANK_INSTRUCTION = (
    "Given an engineering question, judge whether the document helps answer it"
)


def _build_rerank_inputs(
    tokenizer, prefix: str, document: str, suffix: str, max_length: int
) -> list[int]:
    """Truncate only the document body, preserving the assistant ``yes``/``no`` suffix."""
    prefix_ids = list(tokenizer.encode(prefix, add_special_tokens=False))
    suffix_ids = list(tokenizer.encode(suffix, add_special_tokens=False))[:max_length]
    max_prefix = max(0, max_length - len(suffix_ids))
    prefix_ids = prefix_ids[:max_prefix]
    body_budget = max_length - len(prefix_ids) - len(suffix_ids)
    if body_budget <= 0:
        body_ids: list[int] = []
    else:
        body_ids = list(
            tokenizer.encode(
                document,
                add_special_tokens=False,
                truncation=True,
                max_length=body_budget,
            )
        )[:body_budget]
    return prefix_ids + body_ids + suffix_ids


@app.cls(
    gpu="A10G",
    image=image,
    volumes={WEIGHTS_DIR: weights},
    secrets=[modal.Secret.from_name("models-auth")],
    max_containers=1,
    min_containers=0,  # never keep a GPU warm: you pay for every second a container lives
    scaledown_window=180,  # the idle tail is billed too; 180 s rides out gaps between questions
    timeout=600,
)
@modal.concurrent(max_inputs=4)
class Models:
    @modal.enter()
    def load(self) -> None:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.embedder = SentenceTransformer(
            EMBED_MODEL,
            truncate_dim=EMBED_DIM,
            model_kwargs={"torch_dtype": torch.float16},
            device="cuda",
        )
        self.embedder.max_seq_length = MAX_LENGTH

        self.rr_tok = AutoTokenizer.from_pretrained(RERANK_MODEL, padding_side="left")
        self.rr_model = (
            AutoModelForCausalLM.from_pretrained(RERANK_MODEL, torch_dtype=torch.float16)
            .cuda()
            .eval()
        )
        self.yes_id = self.rr_tok.convert_tokens_to_ids("yes")
        self.no_id = self.rr_tok.convert_tokens_to_ids("no")
        # One GPU job at a time: concurrent requests would stack their activations and
        # run the 22 GB card out of memory. Requests still queue, they just do not overlap.
        self._gpu_lock = threading.Lock()
        weights.commit()  # persist downloaded weights for later cold starts

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        kwargs = {"prompt": EMBED_QUERY_PROMPT} if is_query else {}
        with self._gpu_lock:
            vecs = self.embedder.encode(
                texts,
                batch_size=16,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
                **kwargs,
            )
        return vecs.tolist()

    def _rerank_groups(
        self,
        groups: list[tuple[str, list[str]]],
        max_length: int = RERANK_MAX_LENGTH,
    ) -> list[list[float]]:
        import torch

        pairs: list[str] = []
        encoded: list[list[int]] = []
        spans: list[tuple[int, int, int]] = []
        for group_index, (query, documents) in enumerate(groups):
            start = len(pairs)
            prefix = (
                f"{RERANK_PREFIX}<Instruct>: {RERANK_INSTRUCTION}\n<Query>: {query}\n"
                "<Document>: "
            )
            for doc in documents:
                pairs.append(f"{prefix}{doc}{RERANK_SUFFIX}")
                encoded.append(
                    _build_rerank_inputs(
                        self.rr_tok, prefix, doc, RERANK_SUFFIX, max_length
                    )
                )
            spans.append((group_index, start, len(pairs)))
        results: list[list[float]] = [
            [0.0] * (end - start) for _, start, end in spans
        ]
        if not pairs:
            return results

        # Shortest first, so each batch pads to a similar length instead of to the longest
        # chunk in the request; scores are put back in the caller's order afterwards.
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i]))
        scores: list[float] = [0.0] * len(pairs)
        for start in range(0, len(order), RERANK_BATCH_SIZE):
            indexes = order[start : start + RERANK_BATCH_SIZE]
            batch = self.rr_tok.pad(
                [
                    {
                        "input_ids": encoded[i],
                        "attention_mask": [1] * len(encoded[i]),
                    }
                    for i in indexes
                ],
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            with self._gpu_lock, torch.no_grad():
                # Run the model body, keep only the last position, and apply the output
                # layer to that: calling the full model builds logits for every position
                # over the whole vocabulary (about 5 GB for 8 documents at 2048 tokens).
                hidden = self.rr_model.model(**batch).last_hidden_state[:, -1, :]
                logits = self.rr_model.lm_head(hidden)
                two = torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=1)
                probs = torch.nn.functional.softmax(two.float(), dim=1)[:, 1]
            for i, score in zip(indexes, probs.cpu().tolist()):
                scores[i] = score

        for group_index, start, end in spans:
            results[group_index] = scores[start:end]
        return results

    def _rerank(
        self, query: str, documents: list[str], max_length: int = RERANK_MAX_LENGTH
    ) -> list[float]:
        return self._rerank_groups([(query, documents)], max_length=max_length)[0]

    @modal.asgi_app()
    def web(self):
        import os

        from fastapi import Depends, FastAPI, HTTPException
        from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
        from pydantic import BaseModel, Field

        api = FastAPI(title="knowledge-models")
        bearer = HTTPBearer()

        def auth(cred: HTTPAuthorizationCredentials = Depends(bearer)) -> None:
            if cred.credentials != os.environ["MODELS_API_KEY"]:
                raise HTTPException(status_code=401, detail="invalid api key")

        class EmbedReq(BaseModel):
            texts: list[str] = Field(min_length=1, max_length=256)
            is_query: bool = False

        class RerankQuery(BaseModel):
            query: str
            documents: list[str] = Field(min_length=1, max_length=100)

        class RerankReq(BaseModel):
            query: str | None = None
            documents: list[str] | None = Field(default=None, min_length=1, max_length=100)
            queries: list[RerankQuery] | None = Field(default=None, min_length=1, max_length=8)
            max_length: int | None = Field(default=None, ge=128, le=RERANK_MAX_LENGTH)

        @api.get("/health")
        def health() -> dict:
            import torch

            gb = 1024**3
            return {
                "status": "ok",
                "embed_model": EMBED_MODEL,
                "rerank_model": RERANK_MODEL,
                # Phase 2 check: both models must fit on the A10G
                "gpu_mem_allocated_gb": round(torch.cuda.memory_allocated() / gb, 2),
                "gpu_mem_peak_gb": round(torch.cuda.max_memory_allocated() / gb, 2),
                "gpu_mem_total_gb": round(torch.cuda.get_device_properties(0).total_memory / gb, 2),
            }

        @api.post("/embed", dependencies=[Depends(auth)])
        def embed(req: EmbedReq) -> dict:
            return {
                "embeddings": self._embed(req.texts, req.is_query),
                "model": EMBED_MODEL,
                "dimension": EMBED_DIM,
            }

        @api.post("/rerank", dependencies=[Depends(auth)])
        def rerank(req: RerankReq) -> dict:
            max_length = req.max_length or RERANK_MAX_LENGTH
            if req.queries is not None:
                if req.query is not None or req.documents is not None:
                    raise HTTPException(
                        status_code=422,
                        detail="send either query/documents or queries, not both",
                    )
                scores = self._rerank_groups(
                    [(group.query, group.documents) for group in req.queries],
                    max_length=max_length,
                )
                return {"scores": scores, "model": RERANK_MODEL}
            if req.query is None or req.documents is None:
                raise HTTPException(
                    status_code=422, detail="query and documents are required"
                )
            return {
                "scores": self._rerank_groups(
                    [(req.query, req.documents)], max_length=max_length
                )[0],
                "model": RERANK_MODEL,
            }

        return api
