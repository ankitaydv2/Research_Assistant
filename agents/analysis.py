"""Analysis Agent: compares retrieved evidence, surfaces themes, conflicts, gaps, and checklist."""

from typing import Any

from agents.llm_factory import get_llm
from schemas.models import AnalysisResult, EvidenceChecklistItem
from utils.json_parser import extract_json_from_text
from utils.logger import get_logger

logger = get_logger(__name__)


class AnalysisAgent:
    """Synthesizes evidence across sources, noting conflicts, gaps, and source-level support."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm or get_llm()

    def analyze_evidence(
        self,
        research_question: str,
        evidence: list[dict[str, Any]],
        subtasks: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Analyze retrieved evidence and return structured findings + evidence checklist."""
        if not evidence:
            empty_result = AnalysisResult(
                analysis_markdown="No relevant evidence was retrieved from the indexed documents.",
                key_findings=[],
                themes_and_comparisons=[],
                conflicts=[],
                missing_information=[
                    "No indexed documents matched the research question. Upload relevant documents and re-index."
                ],
            )
            return {
                **empty_result.model_dump(),
                "analysis": empty_result.analysis_markdown,
                "supported_findings": [],
            }

        evidence_block = self._format_evidence(evidence)
        subtask_block = (
            "\n".join(f"- {t.get('id')}. {t.get('title')}" for t in subtasks)
            if subtasks
            else "General investigation"
        )

        prompt = f"""You are an expert Business Research Analysis Agent.
Analyze ONLY the retrieved evidence below to answer the research question.

RESEARCH QUESTION:
{research_question}

PLANNED SUB-TASKS:
{subtask_block}

RETRIEVED EVIDENCE:
{evidence_block}

STRICT RULES:
1. Use ONLY facts present in the retrieved evidence above. Never invent facts or cite external knowledge.
2. Every finding must list the exact source filename and page from the evidence (e.g., "AWS_Cloud_Overview_Sample.pdf (p. 1)").
3. Identify similarities/differences across sources, any conflicting information, and any missing or insufficient information.
4. Set support_status to "Supported" (clearly backed by evidence), "Partial" (limited/indirect evidence), or "Unsupported".

Return ONLY valid JSON with this structure:
{{
  "key_findings": [
    {{
      "finding": "Concise factual finding grounded in evidence",
      "supporting_sources": ["filename.pdf (p. 1)"],
      "support_status": "Supported",
      "notes": "Brief note on evidence strength or scope"
    }}
  ],
  "themes_and_comparisons": [
    "Theme or cross-source comparison statement with source citations"
  ],
  "conflicts": [
    "Conflicting or differing detail between sources, or state none observed"
  ],
  "missing_information": [
    "Specific topic or metric requested/relevant that is absent from the retrieved sources"
  ],
  "analysis_summary": "2-4 sentence synthesis of the evidence"
}}"""

        raw_response = ""
        try:
            response = self.llm.invoke(prompt)
            raw_response = getattr(response, "content", str(response))
        except Exception as exc:
            logger.error("AnalysisAgent LLM invocation failed: %s", exc)
            raise RuntimeError(f"AnalysisAgent failed to contact LLM: {exc}") from exc

        parsed = extract_json_from_text(raw_response)
        structured = self._normalize_analysis(parsed, raw_response, evidence)

        logger.info(
            "AnalysisAgent produced %d findings, %d conflicts, %d missing items.",
            len(structured.key_findings),
            len(structured.conflicts),
            len(structured.missing_information),
        )
        return {
            **structured.model_dump(),
            "analysis": structured.analysis_markdown,
            "supported_findings": [
                f.model_dump()
                for f in structured.key_findings
                if f.support_status == "Supported"
            ],
        }

    def _format_evidence(self, evidence: list[dict[str, Any]]) -> str:
        blocks = []
        for item in evidence:
            origin_tag = " [MOCK API]" if item.get("origin") == "mock_api" else ""
            blocks.append(
                f"CITATION TAG: [{item['source']}, p. {item['page']}]{origin_tag}\n"
                f"EXCERPT: {item['text'][:900]}\n---"
            )
        return "\n".join(blocks)

    def _normalize_analysis(
        self,
        parsed: Any,
        raw_response: str,
        evidence: list[dict[str, Any]],
    ) -> AnalysisResult:
        findings: list[EvidenceChecklistItem] = []
        themes: list[str] = []
        conflicts: list[str] = []
        missing: list[str] = []
        summary_text = ""

        if isinstance(parsed, dict):
            raw_findings = parsed.get("key_findings") or []
            if isinstance(raw_findings, list):
                for idx, item in enumerate(raw_findings, start=1):
                    if isinstance(item, dict) and item.get("finding"):
                        status = str(item.get("support_status") or "Supported").strip()
                        if status not in {"Supported", "Partial", "Unsupported"}:
                            status = "Supported"
                        sources = item.get("supporting_sources") or []
                        if isinstance(sources, str):
                            sources = [sources]
                        sources = [str(s).strip() for s in sources if str(s).strip()]
                        findings.append(
                            EvidenceChecklistItem(
                                finding_id=f"F{idx}",
                                finding=str(item["finding"]).strip(),
                                supporting_sources=sources,
                                support_status=status,
                                notes=str(item.get("notes") or "").strip(),
                                approved_for_export=(status != "Unsupported"),
                            )
                        )

            themes = [str(x).strip() for x in (parsed.get("themes_and_comparisons") or []) if str(x).strip()]
            conflicts = [str(x).strip() for x in (parsed.get("conflicts") or []) if str(x).strip()]
            missing = [str(x).strip() for x in (parsed.get("missing_information") or []) if str(x).strip()]
            summary_text = str(parsed.get("analysis_summary") or "").strip()

        # Fallback if JSON parsing failed or returned no findings
        if not findings:
            for idx, ev in enumerate(evidence[:5], start=1):
                snippet = " ".join(ev["text"].split())[:220]
                findings.append(
                    EvidenceChecklistItem(
                        finding_id=f"F{idx}",
                        finding=f"Evidence snippet from {ev['source']}: {snippet}...",
                        supporting_sources=[f"{ev['source']} (p. {ev['page']})"],
                        support_status="Supported" if ev.get("origin") == "document" else "Partial",
                        notes="Fallback extraction from retrieved passage.",
                        approved_for_export=True,
                    )
                )
            if not summary_text:
                summary_text = raw_response.strip() or "Analysis generated from retrieved passages."

        if not missing:
            missing = ["Check whether additional primary documents (e.g., SLA contracts or exact enterprise pricing quotes) are needed."]

        md_parts = []
        if summary_text:
            md_parts.append(f"### Synthesis\n{summary_text}")
        if findings:
            md_parts.append(
                "### Key Findings\n"
                + "\n".join(
                    f"- **{f.finding_id}** [{f.support_status}]: {f.finding} "
                    f"*(Sources: {', '.join(f.supporting_sources) or 'None listed'})*"
                    for f in findings
                )
            )
        if themes:
            md_parts.append("### Comparison & Themes\n" + "\n".join(f"- {t}" for t in themes))
        if conflicts:
            md_parts.append("### Conflicting Information\n" + "\n".join(f"- {c}" for c in conflicts))
        if missing:
            md_parts.append("### Missing Information\n" + "\n".join(f"- {m}" for m in missing))

        return AnalysisResult(
            analysis_markdown="\n\n".join(md_parts),
            key_findings=findings,
            themes_and_comparisons=themes,
            conflicts=conflicts,
            missing_information=missing,
        )


if __name__ == "__main__":
    from agents.retriever import RetrieverAgent

    question = "Compare AWS and Microsoft Azure for enterprise cloud computing."
    retriever = RetrieverAgent()
    evidence = retriever.retrieve(question, top_k=5)
    analyzer = AnalysisAgent()
    result = analyzer.analyze_evidence(question, evidence)
    print(result["analysis"])
