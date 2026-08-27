from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.rag.vector_store import (
    ChromaRetriever,
    RetrievedChunk,
    explicitly_supports_crop,
    rerank_chunks,
)


class StableTestEmbeddings(Embeddings):
    dimension = 24

    @classmethod
    def _embed(cls, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        values = [digest[index] / 255.0 for index in range(cls.dimension)]
        norm = sum(value * value for value in values) ** 0.5
        return [value / norm for value in values]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_chroma_persists_and_returns_source_metadata(tmp_path: Path) -> None:
    retriever = ChromaRetriever(
        persist_directory=tmp_path / "chroma",
        collection_name="agriculture-test",
        embeddings=StableTestEmbeddings(),
    )
    document = Document(
        page_content="groundnut seed treatment guidance",
        metadata={
            "source": "TNAU/AGRICULTURE.pdf",
            "page": 44,
            "chunk_index": 1,
            "crop": "groundnut",
            "crops": ["groundnut"],
            "region": "tamil nadu",
            "regions": ["india", "tamil nadu"],
            "season": "kharif",
            "seasons": ["kharif"],
            "organization": "tnau",
            "document_version": "sha256:test",
        },
    )

    retriever.add_documents([document], ["groundnut-44-1"])
    retriever.add_documents([document], ["groundnut-44-1"])
    matches = retriever.search("groundnut seed treatment guidance", k=1)

    # Re-indexing the same chunk should not create a duplicate.
    assert retriever.count() == 1
    assert matches[0].source == "TNAU/AGRICULTURE.pdf"
    assert matches[0].page == 44
    assert matches[0].relevance > 0.99
    assert matches[0].crops == ("groundnut",)


def test_chroma_applies_crop_region_and_season_filters(tmp_path: Path) -> None:
    retriever = ChromaRetriever(
        persist_directory=tmp_path / "chroma",
        collection_name="filter-test",
        embeddings=StableTestEmbeddings(),
    )
    documents = [
        Document(
            page_content="rice irrigation in Tamil Nadu",
            metadata={
                "source": "TNAU/AGRICULTURE.pdf",
                "source_key": "tnau/agriculture.pdf",
                "page": 10,
                "chunk_index": 0,
                "crop": "rice",
                "crops": ["rice"],
                "region": "tamil nadu",
                "regions": ["india", "tamil nadu"],
                "season": "kharif",
                "seasons": ["kharif"],
            },
        ),
        Document(
            page_content="wheat irrigation in Punjab",
            metadata={
                "source": "ICAR/NRM-2702.pdf",
                "source_key": "icar/nrm-2702.pdf",
                "page": 20,
                "chunk_index": 0,
                "crop": "wheat",
                "crops": ["wheat"],
                "region": "punjab",
                "regions": ["india", "punjab"],
                "season": "rabi",
                "seasons": ["rabi"],
            },
        ),
    ]
    retriever.add_documents(documents, ["rice", "wheat"])

    matches = retriever.search(
        "irrigation",
        k=5,
        filters={"crop": "rice", "region": "Tamil Nadu", "season": "kharif"},
    )

    assert len(matches) == 1
    assert matches[0].crop == "rice"
    assert matches[0].region == "tamil nadu"
    assert matches[0].season == "kharif"


def test_lexical_page_reranking_promotes_the_answer_chunk() -> None:
    chunks = [
        RetrievedChunk(
            content="general seed treatment for another crop",
            source="other.pdf",
            page=10,
            chunk_index=0,
            relevance=0.80,
        ),
        RetrievedChunk(
            content="tomato overview and nursery nematode management",
            source="tomato.pdf",
            page=75,
            chunk_index=1,
            relevance=0.72,
        ),
        RetrievedChunk(
            content="tomato seed Trichoderma treatment for nematode disease complex",
            source="tomato.pdf",
            page=75,
            chunk_index=0,
            relevance=0.68,
        ),
    ]

    reranked = rerank_chunks(
        "What tomato seed treatment is used for the nematode disease complex?",
        chunks,
        lexical_weight=0.4,
        page_weight=0.5,
    )

    assert reranked[0].source == "tomato.pdf"
    assert {chunk.chunk_index for chunk in reranked[:2]} == {0, 1}
    assert reranked[0].rerank_score is not None


def test_relevance_gate_rejects_a_weak_query(tmp_path: Path) -> None:
    retriever = ChromaRetriever(
        persist_directory=tmp_path / "chroma",
        collection_name="relevance-test",
        embeddings=StableTestEmbeddings(),
        min_relevance=0.99,
    )
    retriever.add_documents(
        [
            Document(
                page_content="rice irrigation after transplanting",
                metadata={"source": "rice.pdf", "page": 1, "chunk_index": 0},
            )
        ],
        ["rice-1-0"],
    )

    assert retriever.search("marine engine injector", k=1) == []


def test_rice_filter_rejects_incidental_rice_fallow_language(tmp_path: Path) -> None:
    retriever = ChromaRetriever(
        persist_directory=tmp_path / "chroma",
        collection_name="crop-evidence-test",
        embeddings=StableTestEmbeddings(),
    )
    shared = {
        "crop": "rice",
        "crops": ["rice"],
        "region": "tamil nadu",
        "regions": ["india", "tamil nadu"],
        "season": "all",
        "seasons": ["all"],
    }
    retriever.add_documents(
        [
            Document(
                page_content=(
                    "Rice-fallows pulse crop: broadcast seed before harvest of the "
                    "standing paddy crop, or before harvesting the paddy, and treat "
                    "the pulse seed for rice-weevil control with Rhizobium."
                ),
                metadata={**shared, "source": "pulse.pdf", "page": 1, "chunk_index": 0},
            ),
            Document(
                page_content=(
                    "For rice cultivation, treat paddy seed with Pseudomonas "
                    "before sowing."
                ),
                metadata={**shared, "source": "rice.pdf", "page": 2, "chunk_index": 0},
            ),
        ],
        ["pulse", "rice"],
    )

    matches = retriever.search("rice seed treatment", k=5, filters={"crop": "rice"})

    assert [match.source for match in matches] == ["rice.pdf"]
    assert not explicitly_supports_crop("Mix inoculant using rice kanji.", "rice")
    assert explicitly_supports_crop("Treat paddy seed before sowing.", "rice")
