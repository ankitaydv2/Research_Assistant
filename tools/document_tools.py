"""Document search, inventory, and citation verification tools."""

from typing import Any
from langchain_core.tools import tool

from utils.logger import get_logger
from vectorstore.indexer import DocumentIndexer

logger = get_logger(__name__)

_TOOL_INDEXER: DocumentIndexer | None = None


def set_tool_indexer(indexer: DocumentIndexer | None) -> None:
    """Override the DocumentIndexer instance used by document tools (useful for tests)."""
    global _TOOL_INDEXER
    _TOOL_INDEXER = indexer


def get_tool_indexer() -> DocumentIndexer:
    """Return the active DocumentIndexer instance, initializing lazily if needed."""
    global _TOOL_INDEXER
    if _TOOL_INDEXER is None:
        _TOOL_INDEXER = DocumentIndexer()
    return _TOOL_INDEXER


@tool("search_documents")
def search_documents_tool(
    query: str,
    top_k: int = 5,
    source_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Search the indexed reference documents in ChromaDB and return relevant passages with source and page citations."""
    if not query or not query.strip():
        return []
    indexer = get_tool_indexer()
    results = indexer.search(query=query.strip(), top_k=top_k, source_filter=source_filter)
    logger.info(
        "search_documents_tool(query=%r, top_k=%d, filter=%r) -> %d hits",
        query[:60],
        top_k,
        source_filter,
        len(results),
    )
    return results


@tool("list_indexed_documents")
def list_indexed_documents_tool() -> list[dict[str, Any]]:
    """List all documents currently indexed in the vector store along with page and chunk counts."""
    indexer = get_tool_indexer()
    docs = indexer.list_documents()
    logger.info("list_indexed_documents_tool -> %d indexed document(s)", len(docs))
    return docs


@tool("verify_citation")
def verify_citation_tool(source: str, page: int | str | None = None) -> dict[str, Any]:
    """Verify whether a cited source filename and optional page exist in the indexed documents or Mock API."""
    source_clean = (source or "").strip()
    if source_clean == "Mock_Business_Benchmarks_API":
        return {
            "valid": True,
            "source": source_clean,
            "page": page,
            "reason": "Verified Mock Business Benchmark API source.",
        }

    docs = list_indexed_documents_tool.invoke({})
    doc_map = {d["source"].lower(): d for d in docs}
    matched = doc_map.get(source_clean.lower())
    if not matched:
        return {
            "valid": False,
            "source": source_clean,
            "page": page,
            "reason": f"Source '{source_clean}' not found in indexed documents.",
        }

    if page is not None and str(page).isdigit():
        page_num = int(page)
        if page_num not in matched["pages"]:
            return {
                "valid": False,
                "source": matched["source"],
                "page": page_num,
                "reason": (
                    f"Page {page_num} does not exist in indexed '{matched['source']}' "
                    f"(valid pages: {matched['pages']})."
                ),
            }

    return {
        "valid": True,
        "source": matched["source"],
        "page": page,
        "reason": "Verified against indexed vector store metadata.",
    }
