"""Retriever Agent: executes source-balanced RAG retrieval and optional Mock Business API lookup."""

from typing import Any

from tools.document_tools import (
    get_tool_indexer,
    list_indexed_documents_tool,
    search_documents_tool,
    set_tool_indexer,
)
from tools.mock_business_api import fetch_business_benchmarks
from utils.logger import get_logger
from vectorstore.indexer import DocumentIndexer

logger = get_logger(__name__)

MAX_RETRIEVAL_QUERIES = 6


class RetrieverAgent:
    """Executes deduplicated, source-balanced RAG retrieval across planned sub-tasks."""

    def __init__(self, indexer: DocumentIndexer | None = None):
        if indexer is not None:
            set_tool_indexer(indexer)
        self.indexer = indexer or get_tool_indexer()
        self.collection = self.indexer.get_collection()
        self.embedding_model = self.indexer.embedding_model

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k passages for a single query via search_documents_tool."""
        return search_documents_tool.invoke(
            {"query": query, "top_k": top_k, "source_filter": source_filter}
        )

    def retrieve_for_plan(
        self,
        question: str,
        subtasks: list[dict[str, Any]],
        top_k: int = 5,
        include_mock_api: bool = True,
    ) -> dict[str, Any]:
        """Run source-balanced retrieval for unique sub-task queries with safeguards on query count."""
        tool_calls_log: list[dict[str, Any]] = []
        indexed_docs = list_indexed_documents_tool.invoke({})
        tool_calls_log.append(
            {
                "tool": "list_indexed_documents",
                "args": {},
                "result_count": len(indexed_docs),
            }
        )

        # Build deduplicated query list (Phase 4 safeguard: cap total queries)
        queries: list[tuple[int | None, str]] = []
        seen_queries: set[str] = set()

        def _add_query(subtask_id: int | None, q_text: str) -> None:
            norm = " ".join(q_text.lower().split()).strip()
            if norm and norm not in seen_queries and len(queries) < MAX_RETRIEVAL_QUERIES:
                seen_queries.add(norm)
                queries.append((subtask_id, q_text.strip()))

        _add_query(None, question)
        for task in subtasks:
            q = task.get("search_query") or task.get("title") or ""
            _add_query(task.get("id"), q)

        seen_keys: set[tuple[str, int | str, str]] = set()
        per_source_hits: dict[str, list[dict[str, Any]]] = {}

        def _record_hits(hits: list[dict[str, Any]], subtask_id: int | None) -> None:
            for hit in hits:
                src = str(hit["source"])
                dedup_key = (src, hit["page"], hit["text"][:100])
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                per_source_hits.setdefault(src, []).append(
                    {
                        "text": hit["text"],
                        "source": src,
                        "page": hit["page"],
                        "distance": hit.get("distance"),
                        "origin": "document",
                        "subtask_id": subtask_id,
                    }
                )

        # 1. Global semantic search across unique queries
        for subtask_id, query in queries:
            hits = search_documents_tool.invoke({"query": query, "top_k": top_k})
            tool_calls_log.append(
                {
                    "tool": "search_documents",
                    "args": {"query": query, "top_k": top_k},
                    "result_count": len(hits),
                }
            )
            _record_hits(hits, subtask_id)

        # 2. Ensure balanced per-source coverage when <= 5 documents are indexed
        if 1 < len(indexed_docs) <= 5:
            per_doc_k = min(3, max(2, top_k // 2 + 1))
            for doc in indexed_docs:
                src_name = doc["source"]
                hits = search_documents_tool.invoke(
                    {"query": question, "top_k": per_doc_k, "source_filter": src_name}
                )
                tool_calls_log.append(
                    {
                        "tool": "search_documents",
                        "args": {"query": question, "top_k": per_doc_k, "source_filter": src_name},
                        "result_count": len(hits),
                    }
                )
                _record_hits(hits, None)

        # Sort each source's passages by distance, then round-robin interleave for balanced synthesis
        for src in per_source_hits:
            per_source_hits[src].sort(
                key=lambda item: item["distance"] if item["distance"] is not None else 999.0
            )

        selected_evidence: list[dict[str, Any]] = []
        max_doc_passages = max(top_k * 2, 8)
        idx_cursor = 0
        ordered_sources = sorted(per_source_hits.keys())
        while len(selected_evidence) < max_doc_passages:
            added_any = False
            for src in ordered_sources:
                bucket = per_source_hits[src]
                if idx_cursor < len(bucket) and len(selected_evidence) < max_doc_passages:
                    selected_evidence.append(bucket[idx_cursor])
                    added_any = True
            if not added_any:
                break
            idx_cursor += 1

        if include_mock_api:
            mock_records = fetch_business_benchmarks.invoke({"topic": question})
            tool_calls_log.append(
                {
                    "tool": "fetch_business_benchmarks",
                    "args": {"topic": question},
                    "result_count": len(mock_records),
                }
            )
            for rec in mock_records:
                selected_evidence.append(
                    {
                        "text": rec["text"],
                        "source": rec["source"],
                        "page": rec["page"],
                        "distance": None,
                        "origin": "mock_api",
                        "subtask_id": None,
                    }
                )

        for idx, item in enumerate(selected_evidence, start=1):
            item["evidence_id"] = f"E{idx}"

        logger.info(
            "RetrieverAgent collected %d balanced evidence items (%d indexed docs, mock_api=%s).",
            len(selected_evidence),
            len(indexed_docs),
            include_mock_api,
        )
        return {
            "evidence": selected_evidence,
            "indexed_documents": indexed_docs,
            "tool_calls": tool_calls_log,
        }
