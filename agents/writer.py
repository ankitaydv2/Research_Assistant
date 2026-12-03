"""Writer Agent: generates structured research reports with configurable sections and inline citations."""

from typing import Any

from agents.llm_factory import get_llm
from config import DEFAULT_REPORT_SECTIONS
from utils.logger import get_logger

logger = get_logger(__name__)


class WriterAgent:
    """Produces a structured Markdown report strictly grounded in source-grouped evidence."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm or get_llm()

    def write_report(
        self,
        research_question: str,
        sections: list[str] | None,
        analysis: dict[str, Any],
        evidence: list[dict[str, Any]],
        supervisor_feedback: str = "",
    ) -> str:
        """Draft or revise a structured Markdown report covering the configured sections."""
        target_sections = sections or list(DEFAULT_REPORT_SECTIONS)

        if not evidence:
            parts = [f"# Research Report: {research_question}\n"]
            for sec in target_sections:
                parts.append(
                    f"## {sec}\n"
                    "Insufficient evidence in the supplied documents to answer this section. "
                    "Please upload and index relevant reference documents before generating a report.\n"
                )
            return "\n".join(parts)

        section_headings = "\n".join(f"## {sec}" for sec in target_sections)

        findings = analysis.get("key_findings") or []
        findings_text = "\n".join(
            f"- [{f['finding_id']}] ({f['support_status']}) {f['finding']} | Sources: {', '.join(f.get('supporting_sources', []))}"
            for f in findings
        ) or "No key findings extracted."

        themes_text = "\n".join(f"- {t}" for t in (analysis.get("themes_and_comparisons") or [])) or "None noted."
        conflicts_text = "\n".join(f"- {c}" for c in (analysis.get("conflicts") or [])) or "No direct contradictions observed."
        missing_text = "\n".join(f"- {m}" for m in (analysis.get("missing_information") or [])) or "None identified."

        allowed_citations = []
        seen_cites = set()
        grouped_evidence: dict[str, list[dict[str, Any]]] = {}
        for ev in evidence:
            cite = f"[{ev['source']}, p. {ev['page']}]"
            if cite not in seen_cites:
                seen_cites.add(cite)
                allowed_citations.append(cite)
            grouped_evidence.setdefault(str(ev["source"]), []).append(ev)

        allowed_citations_str = ", ".join(allowed_citations) or "None"

        evidence_blocks = []
        for src, items in grouped_evidence.items():
            evidence_blocks.append(f"### SOURCE: {src}")
            for ev in items[:5]:
                clean_excerpt = " ".join(ev["text"].split())[:360]
                evidence_blocks.append(f"- [{ev['source']}, p. {ev['page']}]: {clean_excerpt}")
        evidence_summary = "\n".join(evidence_blocks)

        revision_note = (
            f"\nSUPERVISOR REVISION FEEDBACK TO FIX:\n{supervisor_feedback}\n"
            f"ONLY use citations from this exact list: {allowed_citations_str}\n"
            if supervisor_feedback
            else ""
        )

        prompt = f"""You are an expert Research Report Writer Agent.
Write a crisp, executive-ready Markdown report strictly grounded in the analyzed findings and source-grouped evidence below.

RESEARCH QUESTION:
{research_question}

REQUIRED REPORT SECTIONS (use these exact '## Section Title' headings in this exact order):
{section_headings}

VALID CITATIONS YOU MAY USE (DO NOT INVENT ANY OTHER FILENAME OR PAGE NUMBER):
{allowed_citations_str}

ANALYZED FINDINGS:
{findings_text}

THEMES & COMPARISONS:
{themes_text}

CONFLICTING INFORMATION:
{conflicts_text}

MISSING INFORMATION / GAPS:
{missing_text}

RETRIEVED EVIDENCE GROUPED BY SOURCE:
{evidence_summary}
{revision_note}
STRICT CITATION & GROUNDING RULES:
1. Include EVERY required `## Section Title` heading listed above.
2. Keep vendor-specific services strictly separated by source (do not attribute AWS services to Azure or Azure services to AWS).
3. Cite sources inline using ONLY exact tags from VALID CITATIONS above (e.g., `[AWS_Cloud_Overview_Sample.pdf, p. 1]`).
4. When referencing `[Mock_Business_Benchmarks_API, p. Mock-API]`, explicitly label those figures as synthetic mock benchmark API data rather than primary PDF facts.
5. NEVER add subjective rankings ("better", "slight edge", "superior") or external statistics not present in the evidence.
6. In `## Conflicting Information & Gaps` (or wherever gaps belong), clearly list what information is missing from the supplied documents.
7. In `## Evidence & Source References`, list each cited source and a concise 1-sentence summary of what it supports (do not paste broken text fragments)."""

        try:
            response = self.llm.invoke(prompt)
            draft = getattr(response, "content", str(response)).strip()
        except Exception as exc:
            logger.error("WriterAgent LLM invocation failed: %s", exc)
            raise RuntimeError(f"WriterAgent failed to contact LLM: {exc}") from exc

        if not draft.startswith("# "):
            draft = f"# Research Report: {research_question}\n\n{draft}"

        for sec in target_sections:
            heading = f"## {sec}"
            if heading.lower() not in draft.lower():
                draft += f"\n\n{heading}\nInsufficient evidence in the supplied documents for this section."

        logger.info("WriterAgent generated report (%d chars, %d sections).", len(draft), len(target_sections))
        return draft
