"""Split Markdown or plain text into retrieval chunks.

Chunks follow the document's structure: the text is first cut into sections at ATX
headings (``#`` to ``######``) and single-line setext headings (a line underlined with
``===`` or ``---``), each section into paragraphs, and paragraphs are packed
into chunks of at most ``max_chars``. Consecutive chunks of a section share up to
``overlap_chars`` of trailing paragraphs so a fact that straddles a boundary is still
retrievable from one chunk. A paragraph longer than ``max_chars`` is split into
overlapping windows at whitespace.

Every chunk is a contiguous span of the original text: ``text[start:end] == chunk.text``.
That keeps citations exact (a reader can jump to the character range) and makes the
splitter easy to test.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_SETEXT_RE = re.compile(r"^[ \t]{0,3}(=+|-+)[ \t]*$")
_NOT_SETEXT_TEXT_RE = re.compile(r"^[ \t]{0,3}(?:[-*+>|]|\d+[.)])(?:\s|$)|^[ \t]{4}")
_FENCE_RE = re.compile(r"^[ \t]{0,3}(```|~~~)")


@dataclass(frozen=True)
class ChunkerConfig:
    max_chars: int = 1200
    overlap_chars: int = 200

    def __post_init__(self) -> None:
        if self.max_chars < 100:
            raise ValueError("max_chars must be at least 100")
        if not 0 <= self.overlap_chars < self.max_chars // 2:
            raise ValueError("overlap_chars must be >= 0 and less than half of max_chars")

    def fingerprint(self) -> str:
        """Identifies the chunking behaviour; a change forces documents to be re-chunked."""
        raw = f"v2:{self.max_chars}:{self.overlap_chars}"
        return hashlib.sha256(raw.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class TextChunk:
    ordinal: int
    heading: str
    """Heading path of the enclosing section, e.g. ``"Retries > Backoff"``; empty if none."""
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class _Span:
    start: int
    end: int


def _lines(text: str, start: int, end: int) -> list[tuple[int, int, str]]:
    """(line_start, line_end_including_newline, line_without_newline) within [start, end)."""
    out: list[tuple[int, int, str]] = []
    pos = start
    for raw in text[start:end].splitlines(keepends=True):
        out.append((pos, pos + len(raw), raw.rstrip("\r\n")))
        pos += len(raw)
    return out


def _is_setext_title(lines: list[tuple[int, int, str]], i: int) -> bool:
    """True if line ``i`` is a one-line paragraph a setext underline can turn into a heading."""
    line = lines[i][2]
    if not line.strip() or _NOT_SETEXT_TEXT_RE.match(line) or _FENCE_RE.match(line):
        return False
    if _HEADING_RE.match(line) or _SETEXT_RE.match(line):
        return False
    return i == 0 or not lines[i - 1][2].strip()


def _sections(text: str) -> list[tuple[str, int, int]]:
    """Return (heading_path, body_start, body_end) for each section with content."""
    sections: list[tuple[str, int, int]] = []
    stack: list[tuple[int, str]] = []
    heading = ""
    body_start = 0
    in_fence = False
    lines = _lines(text, 0, len(text))
    for i, (line_start, line_end, line) in enumerate(lines):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        title_start = line_start
        match = _HEADING_RE.match(line)
        if match is not None:
            level, title = len(match.group(1)), match.group(2).strip()
        else:
            level, title = 0, ""
            underline = _SETEXT_RE.match(line)
            if underline is not None and i > 0 and _is_setext_title(lines, i - 1):
                level = 1 if underline.group(1)[0] == "=" else 2
                title_start, _, title_line = lines[i - 1]
                title = title_line.strip()
        if not level:
            continue
        sections.append((heading, body_start, title_start))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        heading = " > ".join(t for _, t in stack)
        body_start = line_end
    sections.append((heading, body_start, len(text)))
    return [s for s in sections if text[s[1] : s[2]].strip()]


def _paragraphs(text: str, start: int, end: int) -> list[_Span]:
    """Blank-line separated blocks; a fenced code block is never split at blank lines."""
    paras: list[_Span] = []
    para_start: int | None = None
    para_end = start
    in_fence = False
    for line_start, _, line in _lines(text, start, end):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if para_start is not None:
                paras.append(_Span(para_start, para_end))
                para_start = None
            continue
        if para_start is None:
            para_start = line_start + (len(line) - len(line.lstrip()))
        para_end = line_start + len(line.rstrip())
    if para_start is not None:
        paras.append(_Span(para_start, para_end))
    return [p for p in paras if p.end > p.start]


def _windows(text: str, span: _Span, max_chars: int, overlap: int) -> list[_Span]:
    """Split one over-long paragraph into overlapping windows, breaking at whitespace."""
    out: list[_Span] = []
    s = span.start
    while True:
        e = min(s + max_chars, span.end)
        if e < span.end:
            cut = text.rfind(" ", s + max_chars // 2, e)
            cut = max(cut, text.rfind("\n", s + max_chars // 2, e))
            if cut > s:
                e = cut
        out.append(_Span(s, e))
        if e >= span.end:
            return out
        nxt = max(e - overlap, s + 1)
        # Start the next window on a word boundary when one is close by.
        space = text.find(" ", nxt, e)
        s = space + 1 if space != -1 else nxt
        while s < span.end and text[s].isspace():
            s += 1


def chunk_text(text: str, config: ChunkerConfig | None = None) -> list[TextChunk]:
    cfg = config or ChunkerConfig()
    chunks: list[TextChunk] = []

    def emit(heading: str, spans: list[_Span]) -> None:
        start, end = spans[0].start, spans[-1].end
        chunks.append(TextChunk(len(chunks), heading, start, end, text[start:end]))

    for heading, body_start, body_end in _sections(text):
        units: list[_Span] = []
        for para in _paragraphs(text, body_start, body_end):
            if para.end - para.start > cfg.max_chars:
                units.extend(_windows(text, para, cfg.max_chars, cfg.overlap_chars))
            else:
                units.append(para)

        current: list[_Span] = []
        for unit in units:
            if current and unit.end - current[0].start > cfg.max_chars:
                emit(heading, current)
                carry: list[_Span] = []
                for prev in reversed(current):
                    if current[-1].end - prev.start > cfg.overlap_chars:
                        break
                    carry.insert(0, prev)
                fits = bool(carry) and unit.end - carry[0].start <= cfg.max_chars
                current = carry if fits else []
            current.append(unit)
        if current:
            emit(heading, current)
    return chunks
