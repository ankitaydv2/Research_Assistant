"""Resilient JSON extraction utilities for local LLM responses."""

import json
import re
from typing import Any


def extract_json_from_text(text: str) -> Any | None:
    """Extract the first valid JSON object or array from raw LLM text.

    Handles ```json ... ``` markdown code fences and surrounding prose.
    Returns None if no valid JSON payload can be parsed.
    """
    if not text or not isinstance(text, str):
        return None

    cleaned = text.strip()

    # 1. Direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # 2. Extract from fenced code blocks
    fenced_matches = re.findall(
        r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE
    )
    for block in fenced_matches:
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue

    # 3. Scan for outermost {...} or [...]
    for open_char, close_char in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_char)
        end = cleaned.rfind(close_char)
        if start != -1 and end != -1 and end > start:
            candidate = cleaned[start : end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    return None
