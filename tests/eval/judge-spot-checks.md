# Judge spot checks

The Ragas judge scores only faithfulness and answer relevancy. Code-based checks
(recall, nDCG, citations, tool/source actions) run first and stay authoritative.

Procedure, after any prompt/model change:

1. Run the regression set and sample 10 answers from the capability set.
2. Rate each answer yourself: faithful (claims supported by the retrieved
   contexts), relevant (answers the question asked), and note a one-line reason.
3. Record the judge score next to your rating. A disagreement of more than 0.3,
   or any hallucination the judge scored above 0.7, means tune the judge prompt
   before trusting it.
4. Keep the last reviewed table below. Do not compare scores across rows from
   different judge prompt versions.

| Date | Task | Faithfulness | My faithfulness | Relevancy | My relevancy | Notes |
|---|---|---|---|---|---|---|
| 2026-12-12 | seed set created | – | – | – | – | Judge wired; no live spot-check yet. |

Known limits:

- The judge is generative, not ground truth. Treat it as a second opinion.
- Relevancy embeds with the same model search uses; changing the embedding model
  invalidates comparability with older rows.
- Out-of-scope and no-answer tasks are checked by code (`answer_kind`), not by
  the judge.
