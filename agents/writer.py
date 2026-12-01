"""Writer Agent: generates structured research reports with configurable sections and inline citations."""

from typing import Any

from agents.llm_factory import get_llm
from config import DEFAULT_REPORT_SECTIONS
from utils.logger import get_logger

logger = get_logger(__name__)


class WriterAgent:
    """Produces a structured Markdown report strictly grounded in analyzed evidence."""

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
        section_headings = "\n".join(f"## {sec}" for sec in target_sections)

        findings = analysis.get("key_findings") or []
        findings_text = "\n".join(
            f"- [{f['finding_id']}] ({f['support_status']}) {f['finding']} | Sources: {', '.join(f.get('supporting_sources', []))}"
            for f in findings
        ) or "No key findings extracted."

        themes_text = "\n".join(f"- {t}" for t in (analysis.get("themes_and_comparisons") or [])) or "None noted."
        conflicts_text = "\n".join(f"- {c}" for c in (analysis.get("conflicts") or [])) or "No explicit conflicts observed."
        missing_text = "\n".join(f"- {m}" for m in (analysis.get("missing_information") or [])) or "None identified."

        allowed_citations = []
        seen_cites = set()
        for ev in evidence:
            cite = f"[{ev['source']}, p. {ev['page']}]"
            if cite not in seen_cites:
                seen_cites.add(cite)
                allowed_citations.append(cite)

        allowed_citations_str = ", ".join(allowed_citations) or "None"

        evidence_summary = "\n".join(
            f"- CITATION [{ev['source']}, p. {ev['page']}]: {ev['text'][:400]}"
            for ev in evidence[:12]
        )

        revision_note = (
            f"\nSUPERVISOR REVISION FEEDBACK TO ADDRESS:\n{supervisor_feedback}\n"
            f"Remember: ONLY use citations from this exact list: {allowed_citations_str}\n"
            if supervisor_feedback
            else ""
        )

        prompt = f"""You are an expert Research Report Writer Agent.
Write a clear, professional, evidence-grounded Markdown report answering the research question.

RESEARCH QUESTION:
{research_question}

REQUIRED REPORT SECTIONS (use these exact '## Section Title' headings in this exact order):
{section_headings}

VALID CITATIONS YOU MAY USE (DO NOT INVENT OTHER PAGE NUMBERS OR FILENAMES):
{allowed_citations_str}

ANALYZED FINDINGS:
{findings_text}

THEMES & COMPARISONS:
{themes_text}

CONFLICTING INFORMATION:
{conflicts_text}

MISSING INFORMATION / GAPS:
{missing_text}

RETRIEVED EVIDENCE EXCERPTS:
{evidence_summary}
{revision_note}
STRICT CITATION & GROUNDING RULES:
1. Include EVERY required `## Section Title` heading listed above.
2. Cite sources inline using ONLY exact tags from VALID CITATIONS above (for example `[AWS_Cloud_Overview_Sample.pdf, p. 1]`).
3. If referencing `[Mock_Business_Benchmarks_API, p. Mock-API]`, explicitly state that those figures come from synthetic mock benchmark API data, not uploaded PDFs.
4. NEVER fabricate citations, page numbers, statistics, or external claims not present in the retrieved evidence above.
5. If information for a section or sub-question is missing from the evidence, state clearly: "Insufficient evidence in the supplied documents..."
6. Keep the tone objective, concise, and executive-ready."""

        try:
            response = self.llm.invoke(prompt)
            draft = getattr(response, "content", str(response)).strip()
        except Exception as exc:
            logger.error("WriterAgent LLM invocation failed: %s", exc)
            raise RuntimeError(f"WriterAgent failed to contact LLM: {exc}") from exc

        # Ensure title & any accidentally omitted configured section headings exist
        if not draft.startswith("# "):
            draft = f"# Research Report: {research_question}\n\n{draft}"

        for sec in target_sections:
            heading = f"## {sec}"
            if heading.lower() not in draft.lower():
                draft += f"\n\n{heading}\nInsufficient evidence in the supplied documents for this section."

        logger.info("WriterAgent generated report (%d chars, %d sections).", len(draft), len(target_sections))
        return draft
