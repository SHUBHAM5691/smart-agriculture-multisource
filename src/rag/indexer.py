"""PDF extraction, cleanup, token-aware chunking, and Chroma indexing."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.rag.config import RAGSettings
from src.rag.metadata import tag_chunk_metadata
from src.rag.vector_store import ChromaRetriever


@dataclass(frozen=True, slots=True)
class IndexReport:
    documents: int
    pages: int
    chunks: int
    skipped_empty_pages: int
    collection_count: int


def _normalized_margin_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().casefold()


def _repeated_margin_lines(page_lines: Sequence[list[str]]) -> set[str]:
    """Find repeated short headers/footers without removing body headings."""

    candidates: Counter[str] = Counter()
    for lines in page_lines:
        nonempty = [line for line in lines if line.strip()]
        margins = nonempty[:2] + nonempty[-2:]
        candidates.update(
            {
                normalized
                for line in margins
                if 2 < len(normalized := _normalized_margin_line(line)) < 120
            }
        )
    threshold = max(4, int(len(page_lines) * 0.20))
    return {line for line, count in candidates.items() if count >= threshold}


def clean_page_text(lines: Sequence[str], repeated_margins: set[str]) -> str:
    """Normalize PDF text while retaining paragraph and section boundaries."""

    kept: list[str] = []
    nonempty_indexes = [index for index, line in enumerate(lines) if line.strip()]
    margin_indexes = set(nonempty_indexes[:2] + nonempty_indexes[-2:])
    for index, line in enumerate(lines):
        normalized_line = unicodedata.normalize("NFKC", line).strip()
        if normalized_line and _normalized_margin_line(normalized_line) in repeated_margins:
            continue
        if index in margin_indexes and re.fullmatch(
            r"(?:page\s+)?(?:\d+|[ivxlcdm]+)", normalized_line, flags=re.IGNORECASE
        ):
            continue
        kept.append(normalized_line)

    text = "\n".join(kept)
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?<![.!?:;])\n(?=\S)", " ", text)
    return text.strip()


def extract_pdf_pages(path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(path)
    page_lines: list[list[str]] = []
    for page in reader.pages:
        raw_text = page.extract_text() or ""
        page_lines.append(raw_text.splitlines())
    repeated_margins = _repeated_margin_lines(page_lines)
    return [
        (page_number, clean_page_text(lines, repeated_margins))
        for page_number, lines in enumerate(page_lines, start=1)
    ]


@lru_cache(maxsize=4)
def _embedding_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def _splitter(settings: RAGSettings) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        _embedding_tokenizer(settings.embedding_model),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )


def _source_label(path: Path, data_dir: Path) -> str:
    return path.resolve().relative_to(data_dir.resolve()).as_posix()


def documents_from_pdf(
    path: Path, settings: RAGSettings
) -> tuple[list[Document], int, int]:
    """Create source- and page-preserving chunks for one PDF."""

    source = _source_label(path, settings.data_dir)
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    chunks: list[Document] = []
    empty_pages = 0
    pages = extract_pdf_pages(path)
    splitter = _splitter(settings)
    for page_number, page_text in pages:
        if not page_text:
            empty_pages += 1
            continue
        for chunk_index, content in enumerate(splitter.split_text(page_text)):
            searchable_metadata = tag_chunk_metadata(
                content=content,
                source=source,
                filename=path.name,
                document_sha256=file_hash,
            )
            chunks.append(
                Document(
                    page_content=content,
                    metadata={
                        **searchable_metadata,
                        "page": page_number,
                        "chunk_index": chunk_index,
                    },
                )
            )
    return chunks, len(pages), empty_pages


def documents_from_jsonl(
    path: Path, settings: RAGSettings
) -> tuple[list[Document], int, int, int]:
    """Create token-aware chunks from a pre-collected JSONL knowledge corpus."""

    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    splitter = _splitter(settings)
    chunks: list[Document] = []
    source_pages: set[tuple[str, int]] = set()
    sources: set[str] = set()
    source_page_chunk_counts: Counter[tuple[str, int]] = Counter()
    skipped = 0

    for row_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        content = str(payload.get("content") or "").strip()
        if not content:
            skipped += 1
            continue
        source = str(
            payload.get("source") or payload.get("source_id") or path.stem
        )
        page = int(payload.get("page") or row_number)
        sources.add(source)
        source_pages.add((source, page))
        page_key = (source, page)
        split_contents = splitter.split_text(content)
        starting_chunk_index = source_page_chunk_counts[page_key]
        for split_index, split_content in enumerate(split_contents):
            metadata = tag_chunk_metadata(
                content=split_content,
                source=source,
                filename=path.name,
                document_sha256=file_hash,
            )
            state = str(payload.get("state") or "").strip().casefold()
            if state:
                regions = list(metadata["regions"])
                if state not in regions:
                    regions.append(state)
                metadata.update(region=state, regions=regions)
            metadata.update(
                source_url=str(payload.get("source_url") or ""),
                publication_year=int(payload.get("publication_year") or 0),
                live=False,
            )
            chunks.append(
                Document(
                    page_content=split_content,
                    metadata={
                        **metadata,
                        "page": page,
                        "chunk_index": starting_chunk_index + split_index,
                    },
                )
            )
        source_page_chunk_counts[page_key] += len(split_contents)
    return chunks, len(sources), len(source_pages), skipped


def deterministic_chunk_id(document: Document) -> str:
    metadata = document.metadata
    identity = "|".join(
        [
            str(metadata["source"]),
            str(metadata["page"]),
            str(metadata["chunk_index"]),
            document.page_content,
        ]
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _batches(items: Sequence[Document], size: int) -> Iterable[Sequence[Document]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def index_documents(
    settings: RAGSettings,
    retriever: ChromaRetriever,
    *,
    rebuild: bool = False,
    batch_size: int = 64,
) -> IndexReport:
    """Index PDFs and collected JSONL knowledge below the configured directory."""

    if not settings.data_dir.is_dir():
        raise FileNotFoundError(f"RAG data directory does not exist: {settings.data_dir}")
    pdf_paths = sorted(settings.data_dir.rglob("*.pdf"))
    jsonl_paths = sorted(settings.data_dir.rglob("chunks.jsonl"))
    if not pdf_paths and not jsonl_paths:
        raise FileNotFoundError(
            f"No PDF files or chunks.jsonl were found below {settings.data_dir}"
        )
    if rebuild:
        retriever.reset()

    all_documents: list[Document] = []
    total_pages = 0
    total_documents = 0
    empty_pages = 0
    for path in pdf_paths:
        documents, pages, skipped = documents_from_pdf(path, settings)
        all_documents.extend(documents)
        total_documents += 1
        total_pages += pages
        empty_pages += skipped

    for path in jsonl_paths:
        documents, source_count, pages, skipped = documents_from_jsonl(path, settings)
        all_documents.extend(documents)
        total_documents += source_count
        total_pages += pages
        empty_pages += skipped

    for batch in _batches(all_documents, batch_size):
        retriever.add_documents(batch, [deterministic_chunk_id(doc) for doc in batch])

    return IndexReport(
        documents=total_documents,
        pages=total_pages,
        chunks=len(all_documents),
        skipped_empty_pages=empty_pages,
        collection_count=retriever.count(),
    )
