"""Retriever Agent: searches indexed documents via RAG tools and optional Mock Business API."""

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


class RetrieverAgent:
    """Executes multi-query RAG retrieval across planned sub-tasks with source citations."""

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
        """Run retrieval for the main question and each planned sub-task, deduplicating passages."""
        tool_calls_log: list[dict[str, Any]] = []
        indexed_docs = list_indexed_documents_tool.invoke({})
        tool_calls_log.append(
            {
                "tool": "list_indexed_documents",
                "args": {},
                "result_count": len(indexed_docs),
            }
        )

        queries: list[tuple[int | None, str]] = [(None, question)]
        for task in subtasks:
            q = task.get("search_query") or task.get("title") or ""
            if q.strip():
                queries.append((task.get("id"), q.strip()))

        seen_keys: set[tuple[str, int | str, str]] = set()
        merged_evidence: list[dict[str, Any]] = []

        for subtask_id, query in queries:
            hits = search_documents_tool.invoke({"query": query, "top_k": top_k})
            tool_calls_log.append(
                {
                    "tool": "search_documents",
                    "args": {"query": query, "top_k": top_k},
                    "result_count": len(hits),
                }
            )
            for hit in hits:
                dedup_key = (
                    str(hit["source"]),
                    hit["page"],
                    hit["text"][:100],
                )
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                merged_evidence.append(
                    {
                        "text": hit["text"],
                        "source": hit["source"],
                        "page": hit["page"],
                        "distance": hit.get("distance"),
                        "origin": "document",
                        "subtask_id": subtask_id,
                    }
                )

        # Sort document passages by closest semantic distance first
        merged_evidence.sort(
            key=lambda item: item["distance"] if item["distance"] is not None else 999.0
        )

        # Keep top N*2 most relevant document passages to fit cleanly in small LLM context
        max_doc_passages = max(top_k * 2, 8)
        selected_evidence = merged_evidence[:max_doc_passages]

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

        # Assign stable E1..En IDs
        for idx, item in enumerate(selected_evidence, start=1):
            item["evidence_id"] = f"E{idx}"

        logger.info(
            "RetrieverAgent collected %d evidence items (%d indexed docs, mock_api=%s).",
            len(selected_evidence),
            len(indexed_docs),
            include_mock_api,
        )
        return {
            "evidence": selected_evidence,
            "indexed_documents": indexed_docs,
            "tool_calls": tool_calls_log,
        }


if __name__ == "__main__":
    retriever = RetrieverAgent()
    results = retriever.retrieve("What are the cloud computing services?")
    for index, item in enumerate(results, start=1):
        print(f"Evidence {index}: {item['source']} (p.{item['page']}) - {item['text'][:180]}")
