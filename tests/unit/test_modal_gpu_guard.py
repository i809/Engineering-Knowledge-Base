"""Guards for GPU memory safety in modal_app/models_service.py (it imports `modal`, so read
the source). These caught nothing in the benchmark because it used short passages: the
reranker went out of memory on real chunk lengths.
"""

import ast
from pathlib import Path

SOURCE = Path("modal_app/models_service.py")


def source() -> str:
    return SOURCE.read_text()


def test_the_reranker_never_materialises_logits_for_every_position():
    # `.logits[:, -1, :]` first builds batch x length x 152k-vocabulary values (about 5 GB
    # for 8 documents at 2048 tokens), then keeps one row of it.
    assert ".logits" not in source()


def test_the_reranker_scores_only_the_last_position_through_the_output_layer():
    text = source()
    assert "last_hidden_state[:, -1" in text
    assert "lm_head" in text


def test_gpu_work_is_serialised_so_concurrent_requests_cannot_stack_their_memory():
    tree = ast.parse(source())
    methods = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for name in ("_embed", "_rerank_groups"):
        withs = [n for n in ast.walk(methods[name]) if isinstance(n, ast.With)]
        assert any("_gpu_lock" in ast.unparse(w.items[0].context_expr) for w in withs), name
    assert "threading.Lock()" in source()


def constants() -> dict:
    tree = ast.parse(source())
    return {
        t.id: ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name) and isinstance(n.value, ast.Constant)
    }


def test_reranker_batches_and_length_are_capped_for_the_worst_case_chunk():
    # worst case = full batch of maximum-length documents; measured peak with 8 x ~1100 tokens
    # was 20.2 of 22.1 GB, so the worst case must be well below that
    c = constants()
    assert c["RERANK_BATCH_SIZE"] <= 4
    assert c["RERANK_MAX_LENGTH"] <= 1024


def test_rerank_batches_are_built_from_length_sorted_documents_to_limit_padding():
    text = source()
    assert "sorted(range(len(pairs))" in text
    assert "RERANK_BATCH_SIZE" in text and "RERANK_MAX_LENGTH" in text
