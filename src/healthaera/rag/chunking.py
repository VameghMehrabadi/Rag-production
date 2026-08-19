"""Markdown-aware chunking.

Strategy: split on markdown headings to keep sections intact, then split
oversized sections into overlapping windows on paragraph boundaries. Every
chunk carries citation metadata (document id, title, section path) so the
model can cite sources per LIB-009 requirements.
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)

# Character-based limits (~4 chars/token heuristic; 1600 chars ~ 400 tokens).
MAX_CHUNK_CHARS = 1600
OVERLAP_CHARS = 200


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section_path: str  # e.g. "Hypertension Guideline > Treatment > First-line"
    text: str
    seq: int
    metadata: dict = field(default_factory=dict)


def _doc_id(source: str, text: str) -> str:
    return hashlib.sha256(f"{source}:{len(text)}".encode()).hexdigest()[:16]


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Return (section_path, section_text) pairs, tracking heading hierarchy."""
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("", text.strip())] if text.strip() else []

    sections: list[tuple[str, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("", preamble))

    stack: list[tuple[int, str]] = []  # (level, title)
    for i, match in enumerate(matches):
        level, title = len(match.group(1)), match.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        path = " > ".join(t for _, t in stack)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end(): end].strip()
        if body:
            sections.append((path, body))
    return sections


def _split_windows(text: str) -> list[str]:
    """Split oversized text into overlapping windows on paragraph boundaries."""
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    paragraphs = re.split(r"\n\s*\n", text)
    windows: list[str] = []
    current = ""
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) > MAX_CHUNK_CHARS and current:
            windows.append(current)
            # start next window with tail overlap for continuity
            current = current[-OVERLAP_CHARS:] + "\n\n" + para if OVERLAP_CHARS else para
        else:
            current = candidate
    if current.strip():
        windows.append(current)
    return windows


def chunk_document(source: Path | str, text: str, title: str | None = None) -> list[Chunk]:
    source = str(source)
    doc_id = _doc_id(source, text)
    doc_title = title or _infer_title(source, text)

    chunks: list[Chunk] = []
    seq = 0
    for section_path, section_text in _split_sections(text):
        for window in _split_windows(section_text):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}-{seq:04d}",
                    doc_id=doc_id,
                    doc_title=doc_title,
                    section_path=section_path or doc_title,
                    text=window,
                    seq=seq,
                    metadata={"source": source},
                )
            )
            seq += 1
    return chunks


def _infer_title(source: str, text: str) -> str:
    match = HEADING_RE.search(text)
    if match:
        return match.group(2).strip()
    return Path(source).stem.replace("_", " ").replace("-", " ").strip()
