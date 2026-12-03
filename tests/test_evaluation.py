"""Tests for Phase 5 retrieval quality and report groundedness evaluation."""

from pathlib import Path
from evaluation.evaluator import evaluate_report_groundedness, evaluate_retrieval_quality
from tests.test_document_pipeline import FakeEmbeddingModel
from tools.document_tools import set_tool_indexer
from vectorstore.indexer import DocumentIndexer


def test_retrieval_and_groundedness_evaluation(tmp_path: Path):
    (tmp_path / "aws_doc.txt").write_text(
        "AWS provides Amazon EC2 compute, Amazon S3 object storage, IAM, and AWS Pricing Calculator.",
        encoding="utf-8",
    )
    (tmp_path / "azure_doc.txt").write_text(
        "Microsoft Azure provides Virtual Machines, Blob Storage, Entra ID, and Azure Cost Management.",
        encoding="utf-8",
    )
    indexer = DocumentIndexer(
        persist_dir=tmp_path / "chroma_eval",
        collection_name="eval_test",
        embedding_model=FakeEmbeddingModel(),
    )
    indexer.index_documents(tmp_path)
    set_tool_indexer(indexer)

    try:
        cases = [
            {
                "name": "AWS + Azure check",
                "query": "AWS EC2 Azure Virtual Machines",
                "expected_sources": ["aws_doc.txt", "azure_doc.txt"],
                "expected_terms": ["ec2", "virtual machines"],
            }
        ]
        retrieval_report = evaluate_retrieval_quality(indexer, eval_cases=cases, top_k=2)
        assert retrieval_report["cases_evaluated"] == 1
        assert retrieval_report["avg_source_recall"] == 1.0
        assert retrieval_report["avg_term_recall"] == 1.0

        fake_state = {
            "report_draft": (
                "## Executive Summary\n"
                "AWS uses EC2 [aws_doc.txt, p. 1] and Azure uses Virtual Machines [azure_doc.txt, p. 1]."
            ),
            "evidence": [
                {"source": "aws_doc.txt", "page": 1, "origin": "document", "text": "AWS EC2"},
                {"source": "azure_doc.txt", "page": 1, "origin": "document", "text": "Azure VM"},
            ],
            "indexed_documents": [
                {"source": "aws_doc.txt"},
                {"source": "azure_doc.txt"},
            ],
            "evidence_checklist": [
                {"finding_id": "F1", "support_status": "Supported"},
            ],
            "supervisor_review": {
                "approved": True,
                "grounding_score": 1.0,
                "escalation_required": False,
            },
        }
        grounded = evaluate_report_groundedness(fake_state)
        assert grounded["citation_precision"] == 1.0
        assert grounded["indexed_doc_coverage"] == 1.0
        assert grounded["checklist_support_ratio"] == 1.0
    finally:
        set_tool_indexer(None)
