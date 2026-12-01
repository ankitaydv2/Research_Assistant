"""Report exporter generating Markdown (.md), Word (.docx), and JSON (.json) outputs."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.shared import Pt

from config import OUTPUTS_DIR
from utils.logger import get_logger

logger = get_logger(__name__)


def build_export_markdown(
    report_text: str,
    evidence_checklist: list[dict[str, Any]] | None = None,
    supervisor_review: dict[str, Any] | None = None,
    include_only_approved: bool = True,
) -> str:
    """Combine the draft report with the reviewed Evidence Checklist and Supervisor audit block."""
    parts = [report_text.strip()]

    checklist = evidence_checklist or []
    if include_only_approved:
        checklist = [item for item in checklist if item.get("approved_for_export", True)]

    if checklist:
        parts.append("\n---\n## Verified Evidence Checklist")
        parts.append("| ID | Key Finding | Supporting Sources | Status | Reviewer Approved |")
        parts.append("|---|---|---|---|---|")
        for item in checklist:
            fid = item.get("finding_id", "-")
            finding = str(item.get("finding", "")).replace("|", "\\|").replace("\n", " ")
            sources = ", ".join(item.get("supporting_sources") or ["None"]).replace("|", "\\|")
            status = item.get("support_status", "Supported")
            approved = "Yes" if item.get("approved_for_export", True) else "No"
            parts.append(f"| {fid} | {finding} | {sources} | {status} | {approved} |")

    if supervisor_review:
        parts.append("\n---\n## Supervisor Verification Summary")
        parts.append(f"- **Approved:** {supervisor_review.get('approved', False)}")
        parts.append(f"- **Grounding Score:** {supervisor_review.get('grounding_score', 0.0)}")
        verified = supervisor_review.get("verified_citations") or []
        unverified = supervisor_review.get("unverified_citations") or []
        parts.append(f"- **Verified Citations ({len(verified)}):** {', '.join(verified) or 'None'}")
        if unverified:
            parts.append(f"- **Unverified Citations ({len(unverified)}):** {', '.join(unverified)}")
        parts.append(f"- **Audit Notes:** {supervisor_review.get('feedback', '')}")

    parts.append(
        f"\n*Generated at {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}*"
    )
    return "\n".join(parts).strip() + "\n"


def export_markdown(
    report_text: str,
    evidence_checklist: list[dict[str, Any]] | None = None,
    supervisor_review: dict[str, Any] | None = None,
    output_path: str | Path | None = None,
    include_only_approved: bool = True,
) -> Path:
    """Write the compiled research report to a Markdown file."""
    target = Path(output_path) if output_path else (
        OUTPUTS_DIR / f"research_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    content = build_export_markdown(
        report_text=report_text,
        evidence_checklist=evidence_checklist,
        supervisor_review=supervisor_review,
        include_only_approved=include_only_approved,
    )
    target.write_text(content, encoding="utf-8")
    logger.info("Exported Markdown report to '%s'.", target)
    return target


def export_docx(
    report_text: str,
    evidence_checklist: list[dict[str, Any]] | None = None,
    supervisor_review: dict[str, Any] | None = None,
    output_path: str | Path | None = None,
    include_only_approved: bool = True,
) -> Path:
    """Write the research report, evidence checklist table, and audit summary to a .docx file."""
    target = Path(output_path) if output_path else (
        OUTPUTS_DIR / f"research_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    )
    target.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    for raw_line in report_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=1)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=2)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=3)
        elif line.startswith("- ") or line.startswith("* "):
            doc.add_paragraph(line[2:].strip(), style="List Bullet")
        else:
            doc.add_paragraph(line)

    checklist = evidence_checklist or []
    if include_only_approved:
        checklist = [item for item in checklist if item.get("approved_for_export", True)]

    if checklist:
        doc.add_heading("Verified Evidence Checklist", level=2)
        table = doc.add_table(rows=1, cols=5)
        table.style = "Table Grid"
        headers = ["ID", "Key Finding", "Supporting Sources", "Status", "Approved"]
        for idx, text in enumerate(headers):
            table.rows[0].cells[idx].text = text

        for item in checklist:
            row = table.add_row().cells
            row[0].text = str(item.get("finding_id", "-"))
            row[1].text = str(item.get("finding", ""))
            row[2].text = ", ".join(item.get("supporting_sources") or ["None"])
            row[3].text = str(item.get("support_status", "Supported"))
            row[4].text = "Yes" if item.get("approved_for_export", True) else "No"

    if supervisor_review:
        doc.add_heading("Supervisor Verification Summary", level=2)
        doc.add_paragraph(f"Approved: {supervisor_review.get('approved', False)}")
        doc.add_paragraph(f"Grounding Score: {supervisor_review.get('grounding_score', 0.0)}")
        verified = supervisor_review.get("verified_citations") or []
        doc.add_paragraph(f"Verified Citations ({len(verified)}): {', '.join(verified) or 'None'}")
        doc.add_paragraph(f"Audit Notes: {supervisor_review.get('feedback', '')}")

    doc.save(str(target))
    logger.info("Exported DOCX report to '%s'.", target)
    return target


def export_json(
    payload: dict[str, Any],
    output_path: str | Path | None = None,
) -> Path:
    """Export full structured research workflow results as JSON."""
    target = Path(output_path) if output_path else (
        OUTPUTS_DIR / f"research_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    logger.info("Exported JSON report to '%s'.", target)
    return target
