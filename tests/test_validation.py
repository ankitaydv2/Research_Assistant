"""Tests for Pydantic input validation and upload sanitization."""

import pytest
from pydantic import ValidationError

from schemas.models import (
    ResearchRequest,
    sanitize_upload_filename,
    validate_upload_payload,
)


def test_valid_research_request():
    req = ResearchRequest(
        question="  Compare AWS   and Azure pricing models. ",
        sections=["Executive Summary", "executive summary", "Key Findings"],
        top_k=4,
        max_revisions=1,
    )
    assert req.question == "Compare AWS and Azure pricing models."
    assert req.sections == ["Executive Summary", "Key Findings"]
    assert req.top_k == 4


def test_rejects_short_or_blank_question():
    with pytest.raises(ValidationError):
        ResearchRequest(question="   hi ")


def test_rejects_empty_sections():
    with pytest.raises(ValidationError):
        ResearchRequest(question="Valid question about cloud", sections=["   ", ""])


def test_rejects_out_of_bounds_top_k():
    with pytest.raises(ValidationError):
        ResearchRequest(question="Valid question about cloud", top_k=0)
    with pytest.raises(ValidationError):
        ResearchRequest(question="Valid question about cloud", top_k=50)


def test_upload_sanitization_and_extension_check():
    assert sanitize_upload_filename("../../evil report (1).pdf") == "evil_report_1.pdf"
    assert validate_upload_payload("notes.md", 1024) == "notes.md"

    with pytest.raises(ValueError):
        sanitize_upload_filename("malware.exe")

    with pytest.raises(ValueError):
        validate_upload_payload("empty.txt", 0)

    with pytest.raises(ValueError):
        validate_upload_payload("huge.pdf", 50 * 1024 * 1024)
