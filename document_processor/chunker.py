"""Sentence- and word-boundary-aware overlapping text chunker preserving source/page metadata."""

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE


def _snap_end(text: str, start: int, target_end: int) -> int:
    """Adjust chunk end to a clean newline or whitespace boundary when near target_end."""
    if target_end >= len(text):
        return len(text)

    window_start = max(start + (target_end - start) // 2, target_end - 120)
    # Prefer paragraph/line break near target_end
    nl = text.rfind("\n", window_start, target_end + 1)
    if nl > start:
        return nl

    # Otherwise snap to nearest whitespace
    ws = text.rfind(" ", window_start, target_end + 1)
    if ws > start:
        return ws

    return target_end


def _snap_start(text: str, raw_start: int, prev_end: int) -> int:
    """Advance overlap start to the beginning of a word/line so chunks never begin mid-word."""
    if raw_start <= 0:
        return 0
    if raw_start >= len(text):
        return len(text)
    if text[raw_start - 1].isspace():
        return raw_start

    # Move forward to the next whitespace within a reasonable span
    next_ws = text.find(" ", raw_start, min(len(text), raw_start + 80))
    if next_ws != -1 and next_ws + 1 < prev_end:
        return next_ws + 1
    return raw_start


def chunk_documents(
    documents: list[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """Split page-level documents into clean-boundary overlapping chunks with metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size.")

    chunks: list[dict] = []

    for document in documents:
        text = (document.get("text") or "").strip()
        if not text:
            continue

        start = 0
        chunk_index = 0
        while start < len(text):
            target_end = min(len(text), start + chunk_size)
            end = _snap_end(text, start, target_end)
            if end <= start:
                end = target_end

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "text": chunk_text,
                        "source": document["source"],
                        "page": document["page"],
                        "chunk_index": chunk_index,
                    }
                )
                chunk_index += 1

            if end >= len(text):
                break

            next_raw = max(start + 1, end - overlap)
            start = _snap_start(text, next_raw, end)

    return chunks
