"""Tests for Markdown, DOCX, and JSON report exporters."""

import json
from pathlib import Path
from docx import Document

from exporter.report_exporter import export_docx, export_json, export_markdown


def test_exporters_respect_approved_checklist(tmp_path: Path):
    report = "# Research Report\n\n## Executive Summary\nAWS provides EC2 [aws.pdf, p. 1]."
    checklist = [
        {
            "finding_id": "F1",
            "finding": "Approved finding",
            "supporting_sources": ["aws.pdf (p. 1)"],
            "support_status": "Supported",
            "approved_for_export": True,
        },
        {
            "finding_id": "F2",
            "finding": "Excluded finding",
            "supporting_sources": ["unknown.pdf (p. 9)"],
            "support_status": "Unsupported",
            "approved_for_export": False,
        },
    ]
    review = {
        "approved": True,
        "grounding_score": 0.95,
        "verified_citations": ["aws.pdf (p. 1)"],
        "unverified_citations": [],
        "feedback": "Verified.",
    }

    md_path = export_markdown(report, checklist, review, output_path=tmp_path / "out.md")
    md_text = md_path.read_text(encoding="utf-8")
    assert "Approved finding" in md_text
    assert "Excluded finding" not in md_text

    docx_path = export_docx(report, checklist, review, output_path=tmp_path / "out.docx")
    assert docx_path.exists()
    doc = Document(str(docx_path))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Research Report" in full_text
    assert len(doc.tables) == 1
    table_text = "\n".join(cell.text for row in doc.tables[0].rows for cell in row.cells)
    assert "Approved finding" in table_text
    assert "Excluded finding" not in table_text

    json_path = export_json({"question": "Test", "report": report}, output_path=tmp_path / "out.json")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["question"] == "Test"
