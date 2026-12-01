"""Overlapping text chunker preserving document source and page metadata."""

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE


def chunk_documents(
    documents: list[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """Split page-level documents into overlapping chunks with metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size.")

    chunks: list[dict] = []
    step = chunk_size - overlap

    for document in documents:
        text = (document.get("text") or "").strip()
        if not text:
            continue

        start = 0
        chunk_index = 0
        while start < len(text):
            end = start + chunk_size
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
            start += step

    return chunks
