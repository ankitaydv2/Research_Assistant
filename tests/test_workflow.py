"""End-to-end tests for the LangGraph multi-agent workflow and Supervisor revision loop."""

import json
from pathlib import Path
from types import SimpleNamespace

from schemas.models import ResearchRequest
from tests.test_document_pipeline import FakeEmbeddingModel
from tools.document_tools import set_tool_indexer
from vectorstore.indexer import DocumentIndexer
from workflow.graph import run_research_workflow


class ScriptedMockLLM:
    """Deterministic LLM stub returning role-specific responses for workflow tests."""

    def __init__(self, fabricate_first_draft: bool = False):
        self.fabricate_first_draft = fabricate_first_draft
        self.writer_calls = 0

    def invoke(self, prompt: str):
        if "Research Planning Agent" in prompt:
            payload = {
                "objective": "Compare AWS and Azure enterprise capabilities from reference docs.",
                "subtasks": [
                    {"id": 1, "title": "Compute comparison", "search_query": "AWS EC2 Azure VM compute"},
                    {"id": 2, "title": "Security & governance", "search_query": "AWS Azure IAM security"},
                ],
            }
            return SimpleNamespace(content=json.dumps(payload))

        if "Business Research Analysis Agent" in prompt:
            payload = {
                "key_findings": [
                    {
                        "finding": "AWS provides EC2 virtual compute and S3 storage.",
                        "supporting_sources": ["aws_overview.txt (p. 1)"],
                        "support_status": "Supported",
                        "notes": "Directly stated in document.",
                    },
                    {
                        "finding": "Azure integrates closely with Microsoft enterprise identity.",
                        "supporting_sources": ["azure_overview.txt (p. 1)"],
                        "support_status": "Supported",
                        "notes": "Directly stated in document.",
                    },
                ],
                "themes_and_comparisons": [
                    "Both platforms offer managed compute and object storage [aws_overview.txt, p. 1] [azure_overview.txt, p. 1]."
                ],
                "conflicts": ["No direct factual contradictions observed."],
                "missing_information": ["Exact enterprise negotiated discount contracts are absent."],
                "analysis_summary": "Both clouds cover core infrastructure with distinct ecosystem strengths.",
            }
            return SimpleNamespace(content=json.dumps(payload))

        if "Research Report Writer Agent" in prompt:
            self.writer_calls += 1
            if self.fabricate_first_draft and self.writer_calls == 1:
                # Deliberately cite a nonexistent file to trigger Supervisor rejection & revision
                return SimpleNamespace(
                    content=(
                        "# Research Report\n\n"
                        "## Executive Summary\n"
                        "AWS leads in compute [nonexistent_report.pdf, p. 9].\n\n"
                        "## Key Findings\n"
                        "Azure supports enterprise identity [azure_overview.txt, p. 1]."
                    )
                )
            return SimpleNamespace(
                content=(
                    "# Research Report\n\n"
                    "## Executive Summary\n"
                    "Both AWS [aws_overview.txt, p. 1] and Azure [azure_overview.txt, p. 1] offer enterprise cloud services.\n\n"
                    "## Key Findings\n"
                    "- AWS provides EC2 compute and S3 storage [aws_overview.txt, p. 1].\n"
                    "- Azure supports enterprise identity integration [azure_overview.txt, p. 1].\n"
                    "- Exact negotiated discount contracts are missing: Insufficient evidence in the supplied documents."
                )
            )

        if "Supervisor Agent auditing a research report" in prompt:
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "approved": True,
                        "unsupported_claims": [],
                        "feedback": "Verified against retrieved passages.",
                    }
                )
            )

        return SimpleNamespace(content="{}")


def _build_temp_indexer(tmp_path: Path) -> DocumentIndexer:
    (tmp_path / "aws_overview.txt").write_text(
        "AWS offers EC2 compute instances and S3 object storage for enterprise workloads.",
        encoding="utf-8",
    )
    (tmp_path / "azure_overview.txt").write_text(
        "Microsoft Azure offers Virtual Machines and Entra ID enterprise identity integration.",
        encoding="utf-8",
    )
    indexer = DocumentIndexer(
        persist_dir=tmp_path / "chroma_wf",
        collection_name="wf_test",
        embedding_model=FakeEmbeddingModel(),
    )
    indexer.index_documents(tmp_path)
    return indexer


def test_end_to_end_workflow_approved(tmp_path: Path):
    indexer = _build_temp_indexer(tmp_path)
    set_tool_indexer(indexer)
    try:
        req = ResearchRequest(
            question="Compare AWS and Azure compute and identity.",
            sections=["Executive Summary", "Key Findings"],
            top_k=3,
            max_revisions=1,
            include_mock_api=True,
        )
        llm = ScriptedMockLLM(fabricate_first_draft=False)
        state = run_research_workflow(request=req, llm=llm, indexer=indexer)

        assert len(state["subtasks"]) == 2
        assert len(state["evidence"]) >= 2
        assert len(state["evidence_checklist"]) == 2
        assert state["supervisor_review"]["approved"] is True
        assert state["revision_count"] == 0
        assert "## Executive Summary" in state["report_draft"]
        assert "## Key Findings" in state["report_draft"]
    finally:
        set_tool_indexer(None)


def test_supervisor_catches_fabricated_citation_and_triggers_revision(tmp_path: Path):
    indexer = _build_temp_indexer(tmp_path)
    set_tool_indexer(indexer)
    try:
        req = ResearchRequest(
            question="Compare AWS and Azure compute and identity.",
            sections=["Executive Summary", "Key Findings"],
            top_k=3,
            max_revisions=1,
            include_mock_api=False,
        )
        llm = ScriptedMockLLM(fabricate_first_draft=True)
        state = run_research_workflow(request=req, llm=llm, indexer=indexer)

        assert llm.writer_calls == 2
        assert state["revision_count"] == 1
        assert state["supervisor_review"]["approved"] is True
        assert "nonexistent_report.pdf" not in state["report_draft"]
    finally:
        set_tool_indexer(None)


def test_empty_index_triggers_escalation_safeguard(tmp_path: Path):
    indexer = DocumentIndexer(
        persist_dir=tmp_path / "chroma_empty",
        collection_name="empty_test",
        embedding_model=FakeEmbeddingModel(),
    )
    set_tool_indexer(indexer)
    try:
        req = ResearchRequest(
            question="Compare AWS and Azure compute and identity.",
            sections=["Executive Summary", "Key Findings"],
            top_k=3,
            max_revisions=1,
            include_mock_api=False,
        )
        llm = ScriptedMockLLM(fabricate_first_draft=False)
        state = run_research_workflow(request=req, llm=llm, indexer=indexer)

        assert state["evidence"] == []
        assert state["supervisor_review"]["approved"] is False
        assert state["supervisor_review"]["escalation_required"] is True
        assert "Insufficient evidence" in state["report_draft"]
    finally:
        set_tool_indexer(None)
