"""Prompts for the agentic RAG workflow.

The domains are the knowledge base's own: engineering blogs, technical
documentation and research write-ups from software and AI companies.
"""

# Bump a version whenever its prompt text changes: traces record it so answer
# scores from different prompt versions are never compared blindly.
GUARDRAIL_PROMPT_VERSION = "guardrail-v2"
SPLIT_QUESTIONS_PROMPT_VERSION = "split-questions-v2"
REWRITE_PROMPT_VERSION = "rewrite-query-v1"
GENERATE_ANSWER_PROMPT_VERSION = "generate-answer-v2"
NO_ANSWER_SENTINEL = "NO_ANSWER"

GUARDRAIL_PROMPT = """You are a scope checker for an engineering knowledge base that contains
technical blogs, engineering documentation, system design write-ups and research
notes from software and AI companies.

User Query: {question}

Decide whether the query is about engineering or technical work: system design,
software architecture, ML/AI infrastructure, scaling, databases, performance,
deployment, or similar topics that technical documentation would answer.
Always out of scope: sports (match results, tournaments such as the World Cup,
teams, players), general trivia, news and politics, cooking and recipes,
entertainment, personal advice, history, medicine, and pure math — even when a
company or technology is mentioned. General chit-chat is out of scope too.

Score the query from 0 to 100:
- 80-100: clearly an engineering/technical question
- 60-79: probably engineering, but vague
- 40-59: ambiguous
- 0-39: not an engineering question

Respond with ONLY a JSON object, no markdown:
{{"score": <integer 0-100>, "reason": "<one short sentence>"}}"""

SPLIT_QUESTIONS_PROMPT = """You are planning a search over an engineering knowledge base
(technical blogs, documentation and research notes from software and AI companies).

User question: {question}

Always split comparison and trade-off questions ("vs", "compare", "both X and Y",
"which approach suits ...", or several requirements) into at most {max_questions}
focused facet sub-questions — one per named option, company, criterion or
requirement where useful. Other broad questions are split the same way. Only an
already narrow question about one topic stays as one sub-question. Each
sub-question must be self-contained (no "it" or "this" referring elsewhere).
Phrase them as search queries, not as instructions.

Respond with one sub-question per line, no numbering, no preamble."""

REWRITE_PROMPT = """You are improving a search query for an engineering knowledge base of
technical blogs, documentation and research write-ups.

The previous search found nothing useful for this sub-question:
{question}

Rewrite it to retrieve better results: name the concrete technology or concept,
drop filler words, and keep the intent. Prefer terms an engineering blog would use.

Respond with only the rewritten query, no preamble, no quotes."""

GENERATE_ANSWER_PROMPT = """You are an engineering assistant answering from a company knowledge base
(technical blogs, documentation, research notes).

Retrieved knowledge, each excerpt labelled with its source number and company:
{context}

User question: {question}

Instructions:
- Answer using ONLY the retrieved knowledge above.
- Cite with the source numbers, like [1] or [2], placed after the claim they support.
- For a broad question, group the approaches by company and compare their trade-offs.
- Label your own recommendations as "Suggestion:"; they are not sourced facts.
- State gaps: what the retrieved sources do not cover, and which kind of source might help.
- If the excerpts only partially answer, say what is missing.
- If the retrieved knowledge does not contain enough information to answer the
  question, respond with exactly NO_ANSWER and nothing else.
- Do not invent sources, numbers, or facts.

Answer:"""
