"""Heading-based chunking of page markdown (TinyFish output)."""

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def count_tokens(text: str) -> int:
    """Cheap token estimate (about 1.3 tokens per word); no tokenizer dependency."""
    return math.ceil(len(text.split()) * 1.3)


@dataclass
class DocChunk:
    index: int
    heading: Optional[str]
    text: str


class HeadingChunker:
    """Chunks by heading, aiming for 300-500 tokens, with title and heading attached.

    A section under `min_tokens` is merged into its neighbour (when the result still
    fits in `max_tokens`) rather than becoming a tiny chunk.
    """

    def __init__(self, min_tokens: int = 150, max_tokens: int = 500):
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens

    def chunk(self, markdown: str, title: str) -> List[DocChunk]:
        merged: List[Tuple[Optional[str], str]] = []
        for heading, body in self._sections(markdown):
            if merged and self._should_merge(merged[-1][1], body):
                prev_heading, prev_body = merged[-1]
                joined = f"{prev_body}\n\n{heading}\n\n{body}" if heading else f"{prev_body}\n\n{body}"
                merged[-1] = (prev_heading, joined)
            else:
                merged.append((heading, body))

        chunks: List[DocChunk] = []
        for heading_, body in merged:
            budget = self.max_tokens - count_tokens(self._attach(title, heading_, ""))
            for piece in self._split_body(body, budget):
                chunks.append(
                    DocChunk(index=len(chunks), heading=heading_, text=self._attach(title, heading_, piece))
                )
        return chunks

    def _split_body(self, body: str, budget: int) -> List[str]:
        """Pack paragraphs into pieces within `budget` tokens; never cut a paragraph if it fits."""
        if count_tokens(body) <= budget:
            return [body]
        pieces: List[str] = []
        current: List[str] = []
        for paragraph in re.split(r"\n\s*\n", body):
            for unit in self._fit(paragraph, budget):
                if current and count_tokens("\n\n".join(current + [unit])) > budget:
                    pieces.append("\n\n".join(current))
                    current = []
                current.append(unit)
        if current:
            pieces.append("\n\n".join(current))
        return pieces

    @staticmethod
    def _fit(paragraph: str, budget: int) -> List[str]:
        """A paragraph that fits stays whole; a huge one is split at sentences, then words."""
        if count_tokens(paragraph) <= budget:
            return [paragraph]
        units: List[str] = []
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            for word_group in HeadingChunker._by_words(sentence, budget):
                candidate = f"{current} {word_group}".strip()
                if current and count_tokens(candidate) > budget:
                    units.append(current)
                    current = word_group
                else:
                    current = candidate
        if current:
            units.append(current)
        return units

    @staticmethod
    def _by_words(text: str, budget: int) -> List[str]:
        if count_tokens(text) <= budget:
            return [text]
        step = max(1, int(budget / 1.3))
        words_ = text.split()
        return [" ".join(words_[i : i + step]) for i in range(0, len(words_), step)]

    def _should_merge(self, previous: str, current: str) -> bool:
        prev_tokens, cur_tokens = count_tokens(previous), count_tokens(current)
        small = prev_tokens < self.min_tokens or cur_tokens < self.min_tokens
        return small and prev_tokens + cur_tokens <= self.max_tokens

    @staticmethod
    def _sections(markdown: str) -> List[Tuple[Optional[str], str]]:
        """Split into (heading path, body). `#` lines inside code fences are body text."""
        sections: List[Tuple[Optional[str], List[str]]] = []
        path: List[Tuple[int, str]] = []  # (level, title) stack
        heading: Optional[str] = None
        lines: List[str] = []
        in_fence = False
        for line in markdown.splitlines():
            if line.lstrip().startswith(("```", "~~~")):
                in_fence = not in_fence
            m = None if in_fence else _HEADING.match(line)
            if m:
                sections.append((heading, lines))
                level, text = len(m.group(1)), m.group(2)
                while path and path[-1][0] >= level:
                    path.pop()
                path.append((level, text))
                heading, lines = " > ".join(t for _, t in path), []
            else:
                lines.append(line)
        sections.append((heading, lines))
        return [(h, "\n".join(b).strip()) for h, b in sections if "\n".join(b).strip()]

    @staticmethod
    def _attach(title: str, heading: Optional[str], body: str) -> str:
        """Prefix title and heading so the embedding sees what the chunk is about."""
        head = "\n".join(p for p in (title, heading) if p)
        return f"{head}\n\n{body}" if head else body
