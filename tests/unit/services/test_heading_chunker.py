"""HeadingChunker turns a page's markdown into heading-scoped chunks of ~300-500 tokens."""

from src.services.ingestion.chunker import HeadingChunker, count_tokens


def words(n: int, word: str = "word") -> str:
    return " ".join(f"{word}{i}" for i in range(n))


def test_each_heading_section_becomes_its_own_chunk():
    md = f"## Latency\n\n{words(230)}\n\n## Throughput\n\n{words(230, 'tp')}"

    chunks = HeadingChunker().chunk(md, title="Scaling inference")

    assert [c.heading for c in chunks] == ["Latency", "Throughput"]
    assert "word5" in chunks[0].text and "tp5" not in chunks[0].text
    assert "tp5" in chunks[1].text


def test_chunk_text_carries_the_page_title_and_heading():
    md = f"## Latency\n\n{words(230)}"

    chunk = HeadingChunker().chunk(md, title="Scaling inference")[0]

    assert chunk.text.startswith("Scaling inference\nLatency\n\n")
    assert "word229" in chunk.text


def test_tiny_sections_are_merged_instead_of_becoming_tiny_chunks():
    md = f"## A\n\n{words(40, 'a')}\n\n## B\n\n{words(40, 'b')}\n\n## C\n\n{words(40, 'c')}"

    chunks = HeadingChunker().chunk(md, title="T")

    assert len(chunks) == 1
    assert chunks[0].heading == "A"
    for marker in ("a39", "b0", "b39", "c0", "c39"):
        assert marker in chunks[0].text


def test_a_document_shorter_than_any_minimum_still_produces_one_chunk():
    chunks = HeadingChunker().chunk(words(30), title="Short post")

    assert len(chunks) == 1
    assert "word29" in chunks[0].text


def test_an_oversized_section_is_split_at_paragraphs_within_the_token_limit():
    paragraphs = [words(120, f"p{i}x") for i in range(6)]  # ~156 tokens each, ~936 total
    md = "## Big section\n\n" + "\n\n".join(paragraphs)

    chunks = HeadingChunker().chunk(md, title="T")

    assert len(chunks) >= 2
    for c in chunks:
        assert count_tokens(c.text) <= 500
        assert c.heading == "Big section"
        assert c.text.startswith("T\nBig section\n\n")
    # every paragraph survives intact, in order, none cut in half
    joined = "\n\n".join(c.text.split("\n\n", 1)[1] for c in chunks)
    assert joined == "\n\n".join(paragraphs)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunk_text_uses_real_line_breaks_not_literal_backslash_n():
    md = f"## A\n\n{words(100, 'a')}\n\n{words(100, 'b')}"

    for c in HeadingChunker().chunk(md, title="T"):
        assert "\\n" not in c.text
        assert "\n" in c.text


def test_nested_headings_are_attached_as_a_path():
    md = f"## Latency\n\n{words(230, 'a')}\n\n### Caching\n\n{words(230, 'b')}\n\n## Cost\n\n{words(230, 'c')}"

    chunks = HeadingChunker().chunk(md, title="T")

    assert [c.heading for c in chunks] == ["Latency", "Latency > Caching", "Cost"]
    assert chunks[1].text.startswith("T\nLatency > Caching\n\n")


def test_a_hash_line_inside_a_code_fence_is_not_a_heading():
    md = "## Setup\n\n" + words(100, "s") + "\n\n```bash\n# install deps\npip install x\n```\n\n" + words(100, "t")

    chunks = HeadingChunker().chunk(md, title="T")

    assert [c.heading for c in chunks] == ["Setup"]
    assert "# install deps" in chunks[0].text


def test_empty_or_whitespace_markdown_yields_no_chunks():
    assert HeadingChunker().chunk("", title="T") == []
    assert HeadingChunker().chunk("  \n\n \n", title="T") == []


def test_one_giant_paragraph_is_split_at_sentences_within_the_limit():
    sentence = words(30, "s") + "."
    giant = " ".join(f"{sentence[:-1]}{i}." for i in range(40))  # ~1,560 tokens, no blank lines

    chunks = HeadingChunker().chunk(giant, title="T")

    assert len(chunks) >= 3
    for c in chunks:
        assert count_tokens(c.text) <= 500
        assert c.text.rstrip().endswith(".")  # cut at sentence ends, not mid-sentence
    assert sum(c.text.count("s0") for c in chunks) >= 40  # nothing lost


def test_text_before_the_first_heading_is_kept_without_a_heading():
    md = f"{words(120, 'intro')}\n\n## Details\n\n{words(230, 'd')}"

    chunks = HeadingChunker().chunk(md, title="T")

    assert chunks[0].heading is None
    assert "intro0" in chunks[0].text
    assert chunks[-1].heading == "Details"
