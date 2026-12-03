"""CLI entry point for running the Intelligent Research & Report Generation Assistant."""

import argparse
import sys

from pydantic import ValidationError

from agents.llm_factory import check_ollama_health
from config import DEFAULT_REPORT_SECTIONS, OLLAMA_MODEL
from evaluation.evaluator import evaluate_report_groundedness, evaluate_retrieval_quality
from exporter.report_exporter import export_docx, export_json, export_markdown
from schemas.models import ResearchRequest
from utils.logger import get_logger
from vectorstore.indexer import DocumentIndexer
from workflow.graph import run_research_workflow

logger = get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Intelligent Multi-Agent Research & Report Generation Assistant"
    )
    parser.add_argument(
        "--question",
        "-q",
        type=str,
        default="Compare AWS and Microsoft Azure for enterprise cloud computing, security, and pricing.",
        help="Research topic or business question.",
    )
    parser.add_argument(
        "--sections",
        "-s",
        nargs="+",
        default=DEFAULT_REPORT_SECTIONS,
        help="Report sections to generate.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-k passages per sub-task.")
    parser.add_argument("--max-revisions", type=int, default=1, help="Max supervisor revision loops.")
    parser.add_argument(
        "--no-mock-api",
        action="store_true",
        help="Disable Mock Business Benchmark API enrichment.",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Re-index all documents in data/documents before running.",
    )
    parser.add_argument(
        "--export",
        choices=["md", "docx", "json", "all"],
        default="md",
        help="Export format saved into outputs/.",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run Phase 5 retrieval quality and report groundedness evaluation.",
    )

    args = parser.parse_args()

    try:
        request = ResearchRequest(
            question=args.question,
            sections=args.sections,
            top_k=args.top_k,
            max_revisions=args.max_revisions,
            include_mock_api=not args.no_mock_api,
        )
    except ValidationError as exc:
        print(f"[Validation Error]\n{exc}", file=sys.stderr)
        return 2

    health = check_ollama_health()
    if not health["reachable"]:
        print(
            f"[Error] Ollama is not reachable at {health.get('error')}. "
            "Start Ollama (`ollama serve`) and ensure model "
            f"'{OLLAMA_MODEL}' is available.",
            file=sys.stderr,
        )
        return 1

    indexer = DocumentIndexer()
    if args.reindex or not indexer.list_documents():
        print("Indexing reference documents...")
        indexer.index_documents()

    print(f"\nRunning multi-agent research workflow for:\n  {request.question}\n")
    result = run_research_workflow(
        request=request,
        indexer=indexer,
        progress_callback=lambda agent, _: print(f"  -> Completed: {agent}"),
    )

    report_text = result.get("report_draft", "")
    checklist = result.get("evidence_checklist") or []
    review = result.get("supervisor_review") or {}

    print("\n================ GENERATED REPORT ================\n")
    print(report_text)
    print("\n================ SUPERVISOR AUDIT ================\n")
    print(
        f"Approved: {review.get('approved')} | Grounding Score: {review.get('grounding_score')} | "
        f"Verified Citations: {len(review.get('verified_citations') or [])} | "
        f"Escalation Required: {review.get('escalation_required', False)}"
    )
    print(f"Notes: {review.get('feedback')}")

    if args.eval:
        print("\n================ PHASE 5 EVALUATION ================\n")
        ret_eval = evaluate_retrieval_quality(indexer)
        rep_eval = evaluate_report_groundedness(dict(result))
        print("Retrieval Benchmark:", ret_eval)
        print("Report Groundedness:", rep_eval)

    if args.export in {"md", "all"}:
        md_path = export_markdown(report_text, checklist, review)
        print(f"\nSaved Markdown: {md_path}")
    if args.export in {"docx", "all"}:
        docx_path = export_docx(report_text, checklist, review)
        print(f"Saved DOCX: {docx_path}")
    if args.export in {"json", "all"}:
        json_path = export_json(dict(result))
        print(f"Saved JSON: {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
