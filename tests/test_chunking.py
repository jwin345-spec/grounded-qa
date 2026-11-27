from __future__ import annotations

import itertools

import pytest

from grounded_qa.chunking import ChunkerConfig, chunk_text

DOC = """# Guide

Intro paragraph.

## Install

Step one.

Step two.

### Linux

Use the tarball.

```bash
# not a heading
make install
```

## Usage

Run it.
"""


def test_heading_paths_and_offsets() -> None:
    chunks = chunk_text(DOC)
    headings = [c.heading for c in chunks]
    assert headings == ["Guide", "Guide > Install", "Guide > Install > Linux", "Guide > Usage"]
    for c in chunks:
        assert DOC[c.start : c.end] == c.text
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_heading_inside_code_fence_is_not_a_section() -> None:
    linux = next(c for c in chunk_text(DOC) if c.heading.endswith("Linux"))
    assert "# not a heading" in linux.text
    assert "make install" in linux.text


def test_plain_text_without_headings() -> None:
    text = "first paragraph\n\nsecond paragraph\n"
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0].heading == ""
    assert chunks[0].text == "first paragraph\n\nsecond paragraph"


def test_packing_respects_max_chars_and_overlaps() -> None:
    paras = [f"Paragraph {i} " + "word " * 15 for i in range(12)]
    text = "# Long\n\n" + "\n\n".join(p.strip() for p in paras) + "\n"
    cfg = ChunkerConfig(max_chars=300, overlap_chars=100)
    chunks = chunk_text(text, cfg)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    for prev, nxt in itertools.pairwise(chunks):
        # The last paragraph of a chunk is repeated at the start of the next one.
        assert nxt.start < prev.end
        assert text[nxt.start : prev.end].strip()
    for p in paras:
        assert any(p.strip() in c.text for c in chunks)


def test_no_overlap_when_disabled() -> None:
    paras = [f"Paragraph {i} " + "word " * 15 for i in range(12)]
    text = "\n\n".join(p.strip() for p in paras)
    chunks = chunk_text(text, ChunkerConfig(max_chars=300, overlap_chars=0))
    for prev, nxt in itertools.pairwise(chunks):
        assert nxt.start > prev.end


def test_oversized_paragraph_is_split_into_windows() -> None:
    text = " ".join(f"token{i}" for i in range(400))
    cfg = ChunkerConfig(max_chars=500, overlap_chars=50)
    chunks = chunk_text(text, cfg)
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)
    assert all(text[c.start : c.end] == c.text for c in chunks)
    # Windows break at whitespace, so no token is cut in half.
    words = set(text.split())
    assert all(set(c.text.split()) <= words for c in chunks)
    assert "token399" in chunks[-1].text
    for prev, nxt in itertools.pairwise(chunks):
        assert nxt.start < prev.end


def test_empty_sections_are_skipped() -> None:
    chunks = chunk_text("# A\n\n# B\n\ntext\n")
    assert [c.heading for c in chunks] == ["B"]


@pytest.mark.parametrize(("max_chars", "overlap"), [(50, 0), (200, 100), (200, -1)])
def test_invalid_config(max_chars: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        ChunkerConfig(max_chars=max_chars, overlap_chars=overlap)


def test_fingerprint_changes_with_settings() -> None:
    assert ChunkerConfig(1200, 200).fingerprint() != ChunkerConfig(1000, 200).fingerprint()
