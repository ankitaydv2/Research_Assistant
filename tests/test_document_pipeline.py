"""Tests for document loading, chunking, and ChromaDB indexing/retrieval."""

from pathlib import Path
import numpy as np
import pytest

from document_processor.chunker import chunk_documents
from document_processor.loader import load_document, load_pdf
from vectorstore.indexer import DocumentIndexer


class FakeEmbeddingModel:
    """Deterministic lightweight embedding stub for fast offline tests."""

    def encode(self, texts, normalize_embeddings=True):
        if isinstance(texts, str):
            texts = [texts]
        vecs = []
        for t in texts:
            low = t.lower()
            v = np.array(
                [
                    float(low.count("aws") + low.count("ec2") + 1),
                    float(low.count("azure") + low.count("microsoft") + 1),
                    float(low.count("security") + low.count("iam") + 1),
                    float(len(low) % 13 + 1),
                ],
                dtype=np.float32,
            )
            if normalize_embeddings:
                v = v / np.linalg.norm(v)
            vecs.append(v)
        result = np.vstack(vecs)
        return result[0] if len(texts) == 1 else result


def test_load_sample_pdfs():
    sample_dir = Path("data/documents")
    pdfs = sorted(sample_dir.glob("*.pdf"))
    assert len(pdfs) >= 2
    pages = load_pdf(pdfs[0])
    assert len(pages) >= 1
    assert "text" in pages[0] and pages[0]["source"] == pdfs[0].name


def test_load_text_and_chunking(tmp_path: Path):
    txt_file = tmp_path / "cloud_notes.md"
    txt_file.write_text(
        "AWS EC2 offers scalable virtual servers. " * 40,
        encoding="utf-8",
    )
    pages = load_document(txt_file)
    assert len(pages) == 1
    chunks = chunk_documents(pages, chunk_size=300, overlap=50)
    assert len(chunks) >= 3
    assert all(c["source"] == "cloud_notes.md" and c["page"] == 1 for c in chunks)


def test_chunk_invalid_params():
    with pytest.raises(ValueError):
        chunk_documents([], chunk_size=100, overlap=100)


def test_indexer_index_list_search_delete(tmp_path: Path):
    doc1 = tmp_path / "aws_brief.txt"
    doc1.write_text("AWS provides EC2 compute and S3 object storage.", encoding="utf-8")
    doc2 = tmp_path / "azure_brief.txt"
    doc2.write_text("Microsoft Azure provides Virtual Machines and Blob Storage.", encoding="utf-8")

    indexer = DocumentIndexer(
        persist_dir=tmp_path / "chroma_test",
        collection_name="test_collection",
        embedding_model=FakeEmbeddingModel(),
    )
    summary = indexer.index_documents(tmp_path)
    assert summary["files_indexed"] == 2
    assert summary["total_chunks"] == 2

    docs = indexer.list_documents()
    assert [d["source"] for d in docs] == ["aws_brief.txt", "azure_brief.txt"]

    hits = indexer.search("AWS EC2 compute", top_k=2)
    assert len(hits) == 2
    assert hits[0]["source"] in {"aws_brief.txt", "azure_brief.txt"}

    deleted = indexer.delete_document("aws_brief.txt")
    assert deleted == 1
    assert len(indexer.list_documents()) == 1
