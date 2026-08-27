from __future__ import annotations

from langchain_core.documents import Document

from src.rag.config import RAGSettings
from src.rag.indexer import clean_page_text, deterministic_chunk_id, documents_from_jsonl
from src.rag.metadata import tag_chunk_metadata


def test_clean_page_text_removes_repeated_margin_and_repairs_hyphenation() -> None:
    lines = [
        "Natural Resource Management",
        "Balanced fertili-",
        "zation improves nutrient use.",
        "",
        "Use locally validated recommendations.",
        "42",
    ]

    cleaned = clean_page_text(lines, {"natural resource management", "42"})

    assert "Natural Resource Management" not in cleaned
    assert "fertilization" in cleaned
    assert "locally validated" in cleaned


def test_chunk_ids_are_deterministic_and_content_sensitive() -> None:
    metadata = {"source": "TNAU/AGRICULTURE.pdf", "page": 10, "chunk_index": 2}
    first = Document(page_content="Rice nursery guidance", metadata=metadata)
    same = Document(page_content="Rice nursery guidance", metadata=metadata.copy())
    changed = Document(page_content="Rice irrigation guidance", metadata=metadata.copy())

    assert deterministic_chunk_id(first) == deterministic_chunk_id(same)
    assert deterministic_chunk_id(first) != deterministic_chunk_id(changed)


def test_chunk_metadata_includes_filterable_agricultural_tags() -> None:
    metadata = tag_chunk_metadata(
        content="Rice is grown during the kharif season in Tamil Nadu.",
        source="TNAU/AGRICULTURE.pdf",
        filename="AGRICULTURE.pdf",
        document_sha256="a" * 64,
    )

    assert metadata["crop"] == "rice"
    assert metadata["crops"] == ["rice"]
    assert metadata["season"] == "kharif"
    assert "tamil nadu" in metadata["regions"]
    assert metadata["document_version"] == "sha256:aaaaaaaaaaaa"


def test_jsonl_corpus_keeps_source_location_and_url(tmp_path, monkeypatch) -> None:
    corpus = tmp_path / "chunks.jsonl"
    corpus.write_text(
        '{"content":"Rice irrigation guidance for Maharashtra",'
        '"source":"ICAR advisory","source_url":"https://icar.gov.in/advisory.pdf",'
        '"state":"Maharashtra","page":7}\n',
        encoding="utf-8",
    )

    class PassthroughSplitter:
        def split_text(self, text):
            return [text]

    monkeypatch.setattr("src.rag.indexer._splitter", lambda _settings: PassthroughSplitter())
    settings = RAGSettings.from_env(
        data_dir=tmp_path,
        persist_directory=tmp_path / "chroma",
    )

    documents, source_count, page_count, skipped = documents_from_jsonl(corpus, settings)

    assert (source_count, page_count, skipped) == (1, 1, 0)
    assert documents[0].metadata["region"] == "maharashtra"
    assert documents[0].metadata["source_url"].startswith("https://icar.gov.in")


def test_jsonl_passages_on_the_same_page_receive_unique_chunk_ids(tmp_path, monkeypatch) -> None:
    corpus = tmp_path / "chunks.jsonl"
    corpus.write_text(
        '{"content":"First rice passage","source":"Guide","page":5}\n'
        '{"content":"Second rice passage","source":"Guide","page":5}\n',
        encoding="utf-8",
    )

    class PassthroughSplitter:
        def split_text(self, text):
            return [text]

    monkeypatch.setattr("src.rag.indexer._splitter", lambda _settings: PassthroughSplitter())
    settings = RAGSettings.from_env(
        data_dir=tmp_path,
        persist_directory=tmp_path / "chroma",
    )

    documents, *_ = documents_from_jsonl(corpus, settings)

    assert [document.metadata["chunk_index"] for document in documents] == [0, 1]
    assert deterministic_chunk_id(documents[0]) != deterministic_chunk_id(documents[1])
