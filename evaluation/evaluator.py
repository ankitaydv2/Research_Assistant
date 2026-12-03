"""Phase 5 evaluation suite for RAG retrieval quality and report citation groundedness."""

from typing import Any
from agents.retriever import RetrieverAgent
from agents.supervisor import _CITATION_PATTERN
from tools.document_tools import verify_citation_tool
from vectorstore.indexer import DocumentIndexer


DEFAULT_EVAL_CASES = [
    {
        "name": "Multi-cloud compute & storage comparison",
        "query": "Compare AWS EC2 S3 and Microsoft Azure Virtual Machines Blob Storage",
        "expected_sources": ["AWS_Cloud_Overview_Sample.pdf", "Azure_Cloud_Overview_Sample.pdf"],
        "expected_terms": ["ec2", "s3", "virtual machines", "blob storage"],
    },
    {
        "name": "Cloud security & shared responsibility",
        "query": "shared responsibility model IAM Microsoft Entra ID Azure RBAC",
        "expected_sources": ["AWS_Cloud_Overview_Sample.pdf", "Azure_Cloud_Overview_Sample.pdf"],
        "expected_terms": ["shared responsibility", "iam", "entra id"],
    },
    {
        "name": "Pricing & cost management tools",
        "query": "AWS Pricing Calculator Azure Pricing Calculator Cost Management",
        "expected_sources": ["AWS_Cloud_Overview_Sample.pdf", "Azure_Cloud_Overview_Sample.pdf"],
        "expected_terms": ["pricing calculator", "cost management"],
    },
]


def evaluate_retrieval_quality(
    indexer: DocumentIndexer,
    eval_cases: list[dict[str, Any]] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Measure source coverage and expected-term recall across retrieval benchmark queries."""
    cases = eval_cases or DEFAULT_EVAL_CASES
    retriever = RetrieverAgent(indexer=indexer)
    case_results: list[dict[str, Any]] = []

    for case in cases:
        ret = retriever.retrieve_for_plan(
            question=case["query"],
            subtasks=[],
            top_k=top_k,
            include_mock_api=False,
        )
        evidence = ret["evidence"]
        retrieved_sources = {ev["source"] for ev in evidence}
        combined_text = " ".join(ev["text"].lower() for ev in evidence)

        expected_sources = case.get("expected_sources") or []
        matched_sources = [s for s in expected_sources if s in retrieved_sources]
        source_recall = (
            len(matched_sources) / len(expected_sources) if expected_sources else 1.0
        )

        expected_terms = [t.lower() for t in (case.get("expected_terms") or [])]
        matched_terms = [t for t in expected_terms if t in combined_text]
        term_recall = (
            len(matched_terms) / len(expected_terms) if expected_terms else 1.0
        )

        case_results.append(
            {
                "case": case["name"],
                "passages_retrieved": len(evidence),
                "source_recall": round(source_recall, 2),
                "term_recall": round(term_recall, 2),
                "retrieved_sources": sorted(retrieved_sources),
                "missing_terms": [t for t in expected_terms if t not in matched_terms],
            }
        )

    avg_source_recall = (
        round(sum(c["source_recall"] for c in case_results) / len(case_results), 2)
        if case_results
        else 0.0
    )
    avg_term_recall = (
        round(sum(c["term_recall"] for c in case_results) / len(case_results), 2)
        if case_results
        else 0.0
    )

    return {
        "cases_evaluated": len(case_results),
        "avg_source_recall": avg_source_recall,
        "avg_term_recall": avg_term_recall,
        "details": case_results,
    }


def evaluate_report_groundedness(
    workflow_state: dict[str, Any],
) -> dict[str, Any]:
    """Compute citation precision, checklist support ratio, and gap disclosure for a completed run."""
    report = workflow_state.get("report_draft") or ""
    evidence = workflow_state.get("evidence") or []
    checklist = workflow_state.get("evidence_checklist") or []
    review = workflow_state.get("supervisor_review") or {}

    raw_citations = _CITATION_PATTERN.findall(report)
    total_cites = len(raw_citations)
    verified_count = 0
    retrieved_pairs = {
        (str(ev["source"]).lower(), str(ev["page"]).lower()) for ev in evidence
    }

    for source_name, page_str in raw_citations:
        tool_res = verify_citation_tool.invoke({"source": source_name, "page": page_str or None})
        in_retrieved = (
            (source_name.lower(), (page_str or "").lower()) in retrieved_pairs
            if page_str
            else any(ev["source"].lower() == source_name.lower() for ev in evidence)
        )
        if tool_res.get("valid") and in_retrieved:
            verified_count += 1

    citation_precision = round(verified_count / total_cites, 2) if total_cites else 0.0
    supported_findings = sum(1 for item in checklist if item.get("support_status") == "Supported")
    checklist_support_ratio = (
        round(supported_findings / len(checklist), 2) if checklist else 0.0
    )

    indexed_docs = {d["source"] for d in (workflow_state.get("indexed_documents") or [])}
    cited_doc_sources = {
        ev["source"] for ev in evidence if ev.get("origin") == "document"
    }
    doc_coverage = (
        round(len(cited_doc_sources & indexed_docs) / len(indexed_docs), 2)
        if indexed_docs
        else 0.0
    )

    return {
        "total_inline_citations": total_cites,
        "verified_inline_citations": verified_count,
        "citation_precision": citation_precision,
        "checklist_findings": len(checklist),
        "supported_findings": supported_findings,
        "checklist_support_ratio": checklist_support_ratio,
        "indexed_doc_coverage": doc_coverage,
        "supervisor_grounding_score": review.get("grounding_score", 0.0),
        "supervisor_approved": review.get("approved", False),
        "escalation_required": review.get("escalation_required", False),
    }
