"""Structure-aware bilingual ingestion for JSONL, Markdown, and PDF regulatory docs."""

import json
import re
from pathlib import Path
from typing import List

from pypdf import PdfReader

from src.arabic_nlp import detect_language
from src.schemas import DocumentChunk, GoldenExample

ARTICLE_HEADING_RE = re.compile(
    r"(?:^|\n)((?:Article|Section|§|المادة|القسم)\s+[\dA-Za-z.\-/\u0660-\u0669]+[^\n]*)",
    re.IGNORECASE,
)


def load_corpus_jsonl(path: Path) -> List[DocumentChunk]:
    """Load canonical bilingual document chunks from JSONL."""
    chunks: List[DocumentChunk] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            chunks.append(DocumentChunk.model_validate(json.loads(line)))
    return chunks


def load_golden_dataset(path: Path) -> List[GoldenExample]:
    """Load the 60-question bilingual golden evaluation dataset."""
    examples: List[GoldenExample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            examples.append(GoldenExample.model_validate(json.loads(line)))
    return examples


def chunk_text_structure_aware(
    text: str,
    doc_id: str,
    framework: str,
    title: str,
    page: int = 1,
    section: str = "General",
    max_chars: int = 900,
    overlap_chars: int = 120,
    chunk_id_prefix: str = "CUSTOM",
) -> List[DocumentChunk]:
    """Split bilingual text respecting Article/Section boundaries and sentence limits."""
    cleaned = re.sub(r"\s+\n", "\n", text.strip())
    if not cleaned:
        return []

    # Try splitting on regulatory headings first
    parts = ARTICLE_HEADING_RE.split(cleaned)
    sections_with_text = []
    if len(parts) > 1:
        preamble = parts[0].strip()
        if preamble:
            sections_with_text.append((section, preamble))
        for idx in range(1, len(parts), 2):
            heading = parts[idx].strip()
            body = parts[idx + 1].strip() if idx + 1 < len(parts) else ""
            if body:
                sections_with_text.append((heading[:140], f"{heading}\n{body}"))
    else:
        sections_with_text.append((section, cleaned))

    chunks: List[DocumentChunk] = []
    seq = 1
    for sec_name, block in sections_with_text:
        if len(block) <= max_chars:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{chunk_id_prefix}-{seq:03d}",
                    doc_id=doc_id,
                    framework=framework,
                    language=detect_language(block),
                    section=sec_name,
                    page=page,
                    title=title,
                    text=block,
                )
            )
            seq += 1
        else:
            start = 0
            while start < len(block):
                end = min(len(block), start + max_chars)
                if end < len(block):
                    boundary = max(
                        block.rfind(".", start, end),
                        block.rfind("،", start, end),
                        block.rfind(" ", start, end),
                    )
                    if boundary > start + max_chars // 2:
                        end = boundary + 1
                sub_text = block[start:end].strip()
                if sub_text:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{chunk_id_prefix}-{seq:03d}",
                            doc_id=doc_id,
                            framework=framework,
                            language=detect_language(sub_text),
                            section=sec_name,
                            page=page,
                            title=title,
                            text=sub_text,
                        )
                    )
                    seq += 1
                if end >= len(block):
                    break
                start = max(end - overlap_chars, start + 1)

    return chunks


def ingest_pdf(
    pdf_path: Path,
    doc_id: str,
    framework: str,
    title: str,
    max_chars: int = 900,
) -> List[DocumentChunk]:
    """Extract page-preserving structure-aware chunks from an Arabic/English PDF."""
    reader = PdfReader(str(pdf_path))
    all_chunks: List[DocumentChunk] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = (page.extract_text() or "").strip()
        if not raw_text:
            continue
        page_chunks = chunk_text_structure_aware(
            text=raw_text,
            doc_id=doc_id,
            framework=framework,
            title=title,
            page=page_num,
            section=f"Page {page_num}",
            max_chars=max_chars,
            chunk_id_prefix=f"{doc_id}-P{page_num}",
        )
        all_chunks.extend(page_chunks)
    return all_chunks
