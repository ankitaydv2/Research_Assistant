"""Analysis Agent: compares source-grouped evidence, themes, conflicts, gaps, and checklist."""

import re
from typing import Any

from agents.llm_factory import get_llm
from schemas.models import AnalysisResult, EvidenceChecklistItem
from utils.json_parser import extract_json_from_text
from utils.logger import get_logger

logger = get_logger(__name__)

_SRC_PAGE_RE = re.compile(r"^(.+?)\s*\(\s*p\.?\s*(\d+|Mock-API)\s*\)$", re.IGNORECASE)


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

        evidence_block = self._format_evidence_by_source(evidence)
        subtask_block = (
            "\n".join(f"- {t.get('id')}. {t.get('title')}" for t in subtasks)
            if subtasks
            else "General investigation"
        )

        prompt = f"""You are an expert Business Research Analysis Agent.
Analyze ONLY the retrieved evidence below, which is grouped by source file.

RESEARCH QUESTION:
{research_question}

PLANNED SUB-TASKS:
{subtask_block}

RETRIEVED EVIDENCE (GROUPED BY SOURCE):
{evidence_block}

STRICT GROUNDING RULES:
1. Keep facts from different sources strictly separate; never attribute one vendor's services to another vendor unless both sources state it.
2. Do NOT use external knowledge or make subjective claims (such as "better" or "slight edge") unless explicitly stated in the evidence.
3. Each key finding must cite exact source filename(s) and page(s) using format "filename.pdf (p. X)" or "Mock_Business_Benchmarks_API (p. Mock-API)".
4. Note any differences or conflicting information across sources, and explicitly list missing information (for example, live pricing rates, exact SLAs, compliance certifications, or workload-specific benchmarks not in the documents).
5. Limit to 5 to 7 distinct, high-value findings covering the main dimensions of the question.

Return ONLY valid JSON:
{{
  "key_findings": [
    {{
      "finding": "Specific factual finding grounded in one or both sources",
      "supporting_sources": ["filename.pdf (p. 1)"],
      "support_status": "Supported",
      "notes": "Brief note on evidence scope"
    }}
  ],
  "themes_and_comparisons": [
    "Explicit comparison across sources (e.g., AWS uses X while Azure uses Y)"
  ],
  "conflicts": [
    "Any conflicting or differing scope/detail across sources (e.g., primary docs lack live pricing while Mock API adds synthetic benchmark estimates)"
  ],
  "missing_information": [
    "Specific topic or metric requested or relevant that is absent from the supplied documents"
  ],
  "analysis_summary": "2-4 sentence neutral synthesis grounded strictly in the sources"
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

    def _format_evidence_by_source(self, evidence: list[dict[str, Any]]) -> str:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in evidence:
            grouped.setdefault(str(item["source"]), []).append(item)

        sections = []
        for source, items in grouped.items():
            origin_label = "SYNTHETIC MOCK API" if items[0].get("origin") == "mock_api" else "UPLOADED DOCUMENT"
            sections.append(f"=== SOURCE: {source} ({origin_label}) ===")
            for item in items:
                sections.append(
                    f"CITATION TAG: [{item['source']}, p. {item['page']}]\n"
                    f"EXCERPT: {item['text'][:750]}"
                )
        return "\n\n".join(sections)

    def _validate_supporting_sources(
        self,
        sources: list[str],
        valid_pairs: set[tuple[str, str]],
        valid_sources: set[str],
    ) -> tuple[list[str], bool]:
        cleaned: list[str] = []
        had_invalid = False
        for raw in sources:
            s = raw.strip()
            m = _SRC_PAGE_RE.match(s)
            if m:
                src_name, page_val = m.group(1).strip(), m.group(2).strip()
                if (src_name.lower(), page_val.lower()) in valid_pairs:
                    cleaned.append(f"{src_name} (p. {page_val})")
                elif src_name.lower() in valid_sources:
                    had_invalid = True
                else:
                    had_invalid = True
            elif s.lower() in valid_sources:
                cleaned.append(s)
            else:
                had_invalid = True
        return cleaned, had_invalid

    def _normalize_analysis(
        self,
        parsed: Any,
        raw_response: str,
        evidence: list[dict[str, Any]],
    ) -> AnalysisResult:
        valid_pairs = {
            (str(ev["source"]).lower(), str(ev["page"]).lower()) for ev in evidence
        }
        valid_sources = {str(ev["source"]).lower() for ev in evidence}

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
                        raw_src_list = [str(s).strip() for s in sources if str(s).strip()]
                        cleaned_sources, had_invalid = self._validate_supporting_sources(
                            raw_src_list, valid_pairs, valid_sources
                        )
                        notes = str(item.get("notes") or "").strip()
                        if not cleaned_sources and status != "Unsupported":
                            status = "Partial" if had_invalid else "Unsupported"
                            notes = (notes + " Citation page requires verification.").strip()

                        findings.append(
                            EvidenceChecklistItem(
                                finding_id=f"F{idx}",
                                finding=str(item["finding"]).strip(),
                                supporting_sources=cleaned_sources or raw_src_list,
                                support_status=status,
                                notes=notes,
                                approved_for_export=(status != "Unsupported"),
                            )
                        )

            themes = [str(x).strip() for x in (parsed.get("themes_and_comparisons") or []) if str(x).strip()]
            conflicts = [str(x).strip() for x in (parsed.get("conflicts") or []) if str(x).strip()]
            missing = [str(x).strip() for x in (parsed.get("missing_information") or []) if str(x).strip()]
            summary_text = str(parsed.get("analysis_summary") or "").strip()

        if not findings:
            for idx, ev in enumerate(evidence[:5], start=1):
                snippet = " ".join(ev["text"].split())[:200]
                findings.append(
                    EvidenceChecklistItem(
                        finding_id=f"F{idx}",
                        finding=f"From {ev['source']} (p. {ev['page']}): {snippet}...",
                        supporting_sources=[f"{ev['source']} (p. {ev['page']})"],
                        support_status="Supported" if ev.get("origin") == "document" else "Partial",
                        notes="Fallback extraction from retrieved passage.",
                        approved_for_export=True,
                    )
                )
            if not summary_text:
                summary_text = raw_response.strip() or "Analysis generated from retrieved passages."

        if not missing:
            missing = [
                "Live service pricing, negotiated enterprise discounts, SLA guarantees, and workload-specific benchmarks are not provided in the primary reference PDFs."
            ]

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
