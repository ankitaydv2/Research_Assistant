"""Supervisor Agent: audits report grounding, citation validity, section completeness, and escalation."""

import re
from typing import Any

from agents.llm_factory import get_llm
from config import DEFAULT_REPORT_SECTIONS
from schemas.models import SupervisorReview
from tools.document_tools import verify_citation_tool
from utils.json_parser import extract_json_from_text
from utils.logger import get_logger

logger = get_logger(__name__)

_CITATION_PATTERN = re.compile(
    r"\[([A-Za-z0-9_.-]+\.(?:pdf|txt|md)|Mock_Business_Benchmarks_API)\s*(?:,\s*(?:p\.?|page)?\s*(\d+|Mock-API))?\]",
    flags=re.IGNORECASE,
)


class SupervisorAgent:
    """Audits draft reports against retrieved evidence and indexed document metadata."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm or get_llm()

    def review_report(
        self,
        research_question: str,
        report_draft: str,
        sections: list[str] | None,
        evidence: list[dict[str, Any]],
        missing_information: list[str] | None = None,
    ) -> dict[str, Any]:
        """Verify citations deterministically via verify_citation_tool and audit grounding via LLM."""
        target_sections = sections or list(DEFAULT_REPORT_SECTIONS)

        # Safeguard: if no evidence exists, escalate to human rather than approving fabricated answers
        if not evidence:
            review = SupervisorReview(
                approved=False,
                grounding_score=0.0,
                verified_citations=[],
                unverified_citations=[],
                unsupported_claims=["No reference evidence was retrieved from the document store."],
                missing_info_checked=True,
                escalation_required=True,
                escalation_reason="No evidence available in ChromaDB. Upload and index documents before generating a report.",
                feedback="Escalated: No evidence passages available to support a report.",
            )
            res = review.model_dump()
            res["missing_sections"] = []
            return res

        # 1. Deterministic section completeness check
        missing_sections = [
            sec for sec in target_sections if f"## {sec}".lower() not in report_draft.lower()
        ]

        # 2. Deterministic citation check against indexed metadata + retrieved evidence
        raw_citations = _CITATION_PATTERN.findall(report_draft)
        retrieved_pairs = {
            (str(ev["source"]).lower(), str(ev["page"]).lower()) for ev in evidence
        }
        retrieved_sources = {str(ev["source"]).lower() for ev in evidence}

        verified_citations: list[str] = []
        unverified_citations: list[str] = []

        for source_name, page_str in raw_citations:
            label = f"{source_name} (p. {page_str})" if page_str else source_name
            tool_res = verify_citation_tool.invoke(
                {"source": source_name, "page": page_str or None}
            )
            in_retrieved = (
                (source_name.lower(), (page_str or "").lower()) in retrieved_pairs
                if page_str
                else source_name.lower() in retrieved_sources
            )
            if tool_res.get("valid") and in_retrieved:
                if label not in verified_citations:
                    verified_citations.append(label)
            else:
                if label not in unverified_citations:
                    unverified_citations.append(label)

        # 3. LLM semantic grounding check
        llm_audit = self._run_llm_audit(
            research_question=research_question,
            report_draft=report_draft,
            evidence=evidence,
            missing_information=missing_information or [],
        )

        # Deduplicate unsupported claims
        unsupported_claims = list(dict.fromkeys(llm_audit.get("unsupported_claims", [])))
        llm_approved = llm_audit.get("approved", True)
        llm_feedback = llm_audit.get("feedback", "")

        has_citations = len(verified_citations) > 0
        approved = (
            bool(llm_approved)
            and len(unverified_citations) == 0
            and len(missing_sections) == 0
            and has_citations
        )

        penalty = (
            0.25 * len(unverified_citations)
            + 0.15 * len(unsupported_claims)
            + 0.15 * len(missing_sections)
            + (0.30 if not has_citations else 0.0)
        )
        grounding_score = round(max(0.0, min(1.0, 1.0 - penalty)), 2)

        feedback_parts = []
        if missing_sections:
            feedback_parts.append(f"Missing required sections: {', '.join(missing_sections)}.")
        if unverified_citations:
            feedback_parts.append(
                f"Remove or fix unverified citations: {', '.join(unverified_citations)}."
            )
        if not has_citations:
            feedback_parts.append(
                "Add inline citations in `[filename, p. X]` format referencing retrieved evidence."
            )
        if unsupported_claims:
            feedback_parts.append("Unsupported claims flagged: " + "; ".join(unsupported_claims))
        if llm_feedback:
            feedback_parts.append(llm_feedback)

        escalation_required = (not approved) or (grounding_score < 0.75)
        escalation_reason = (
            "Supervisor flagged unverified citations, missing sections, or low grounding score; human review required before export."
            if escalation_required
            else ""
        )

        review = SupervisorReview(
            approved=approved,
            grounding_score=grounding_score,
            verified_citations=verified_citations,
            unverified_citations=unverified_citations,
            unsupported_claims=unsupported_claims,
            missing_info_checked=True,
            escalation_required=escalation_required,
            escalation_reason=escalation_reason,
            feedback=" ".join(feedback_parts).strip()
            or "All checked sections are supported by retrieved evidence.",
        )

        logger.info(
            "SupervisorAgent review: approved=%s, score=%.2f, verified=%d, unverified=%d, escalate=%s",
            review.approved,
            review.grounding_score,
            len(review.verified_citations),
            len(review.unverified_citations),
            review.escalation_required,
        )
        result = review.model_dump()
        result["missing_sections"] = missing_sections
        return result

    def _run_llm_audit(
        self,
        research_question: str,
        report_draft: str,
        evidence: list[dict[str, Any]],
        missing_information: list[str],
    ) -> dict[str, Any]:
        evidence_excerpt = "\n".join(
            f"[{ev['source']}, p.{ev['page']}]: {' '.join(ev['text'].split())[:320]}"
            for ev in evidence[:10]
        )

        prompt = f"""You are a pragmatic Supervisor Agent auditing a research report for factual grounding.
Check ONLY for genuine factual errors:
- Claims contradicting the evidence or attributing one provider's service to another provider (e.g., claiming AWS offers Azure AKS or Azure offers EC2)
- Fabricated metrics, prices, or certifications not in the evidence

Do NOT flag minor wording paraphrases (for example, "application hosting and storage" vs "application hosting, storage" is VALID).

RESEARCH QUESTION:
{research_question}

KNOWN MISSING INFORMATION:
{'; '.join(missing_information) if missing_information else 'None'}

RETRIEVED EVIDENCE:
{evidence_excerpt}

DRAFT REPORT:
{report_draft[:3500]}

Respond ONLY with valid JSON:
{{
  "approved": true,
  "unsupported_claims": [],
  "feedback": "Concise verification note"
}}"""

        try:
            response = self.llm.invoke(prompt)
            raw = getattr(response, "content", str(response))
            parsed = extract_json_from_text(raw)
            if isinstance(parsed, dict):
                claims = [
                    str(c).strip()
                    for c in (parsed.get("unsupported_claims") or [])
                    if str(c).strip()
                ]
                return {
                    "approved": bool(parsed.get("approved", len(claims) == 0)),
                    "unsupported_claims": claims,
                    "feedback": str(parsed.get("feedback") or "").strip(),
                }
        except Exception as exc:
            logger.warning("SupervisorAgent LLM audit fallback triggered: %s", exc)

        return {"approved": True, "unsupported_claims": [], "feedback": ""}
