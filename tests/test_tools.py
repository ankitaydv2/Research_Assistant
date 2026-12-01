"""Tests for LangChain document tools and the Mock Business Benchmark API."""

from pathlib import Path
from tools.document_tools import (
    list_indexed_documents_tool,
    search_documents_tool,
    set_tool_indexer,
    verify_citation_tool,
)
from tools.mock_business_api import MockBusinessAPI, fetch_business_benchmarks
from vectorstore.indexer import DocumentIndexer
from tests.test_document_pipeline import FakeEmbeddingModel


def test_mock_business_api():
    records = fetch_business_benchmarks.invoke({"topic": "Compare AWS and Azure pricing"})
    assert len(records) >= 2
    assert all(r["source"] == MockBusinessAPI.SOURCE_NAME for r in records)
    assert all(r["is_mock"] is True for r in records)


def test_document_tools_with_temp_indexer(tmp_path: Path):
    doc = tmp_path / "policy.txt"
    doc.write_text("Enterprise IAM policies enforce multi-factor authentication.", encoding="utf-8")

    indexer = DocumentIndexer(
        persist_dir=tmp_path / "chroma_tools",
        collection_name="tools_test",
        embedding_model=FakeEmbeddingModel(),
    )
    indexer.index_file(doc)
    set_tool_indexer(indexer)

    try:
        listed = list_indexed_documents_tool.invoke({})
        assert len(listed) == 1
        assert listed[0]["source"] == "policy.txt"

        hits = search_documents_tool.invoke({"query": "IAM multi-factor", "top_k": 2})
        assert len(hits) == 1
        assert hits[0]["source"] == "policy.txt"

        valid_check = verify_citation_tool.invoke({"source": "policy.txt", "page": 1})
        assert valid_check["valid"] is True

        invalid_page = verify_citation_tool.invoke({"source": "policy.txt", "page": 99})
        assert invalid_page["valid"] is False

        invalid_doc = verify_citation_tool.invoke({"source": "missing.pdf", "page": 1})
        assert invalid_doc["valid"] is False

        mock_check = verify_citation_tool.invoke(
            {"source": "Mock_Business_Benchmarks_API", "page": "Mock-API"}
        )
        assert mock_check["valid"] is True
    finally:
        set_tool_indexer(None)
