"""ChromaDB vector store indexer for local RAG with source-level metadata."""

import hashlib
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    ALLOWED_UPLOAD_EXTENSIONS,
    CHROMA_COLLECTION_NAME,
    DATA_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EMBEDDING_MODEL,
    VECTORSTORE_DIR,
)
from document_processor.chunker import chunk_documents
from document_processor.loader import load_document
from utils.logger import get_logger

logger = get_logger(__name__)

_EMBEDDING_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def _get_embedding_model(model_name: str) -> SentenceTransformer:
    if model_name not in _EMBEDDING_MODEL_CACHE:
        logger.info("Loading embedding model '%s'...", model_name)
        try:
            _EMBEDDING_MODEL_CACHE[model_name] = SentenceTransformer(
                model_name, local_files_only=True
            )
        except Exception:
            logger.info("Local cache miss for '%s'; fetching from HuggingFace Hub...", model_name)
            _EMBEDDING_MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDING_MODEL_CACHE[model_name]


class DocumentIndexer:
    """Manages document chunking, embedding, indexing, listing, and deletion in ChromaDB."""

    def __init__(
        self,
        persist_dir: str | Path = VECTORSTORE_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedding_model_name: str = EMBEDDING_MODEL,
        embedding_model: Any | None = None,
    ):
        self.persist_dir = str(persist_dir)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
        self.embedding_model = (
            embedding_model
            if embedding_model is not None
            else _get_embedding_model(embedding_model_name)
        )

    def _upsert_chunks(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0

        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedding_model.encode(
            texts, normalize_embeddings=True
        ).tolist()

        ids = [
            hashlib.sha256(
                f"{chunk['source']}_{chunk['page']}_{chunk.get('chunk_index', i)}_{chunk['text'][:64]}".encode(
                    "utf-8"
                )
            ).hexdigest()
            for i, chunk in enumerate(chunks)
        ]

        metadatas = [
            {
                "source": str(chunk["source"]),
                "page": int(chunk["page"]),
                "chunk_index": int(chunk.get("chunk_index", i)),
            }
            for i, chunk in enumerate(chunks)
        ]

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def index_file(
        self,
        file_path: str | Path,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> dict[str, Any]:
        """Index (or re-index) a single document file."""
        path = Path(file_path)
        pages = load_document(path)
        chunks = chunk_documents(pages, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            logger.warning("No text chunks extracted from '%s'.", path.name)
            return {"source": path.name, "pages": len(pages), "chunks": 0}

        # Remove older chunks for this source so re-indexing stays clean
        self.delete_document(path.name)
        count = self._upsert_chunks(chunks)
        logger.info("Indexed '%s': %d pages, %d chunks.", path.name, len(pages), count)
        return {"source": path.name, "pages": len(pages), "chunks": count}

    def index_documents(
        self,
        folder: str | Path = DATA_DIR,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> dict[str, Any]:
        """Index all supported documents in a folder."""
        folder_path = Path(folder)
        if not folder_path.exists():
            raise FileNotFoundError(f"Documents folder not found: {folder_path}")

        files_summary: list[dict[str, Any]] = []
        total_chunks = 0

        for doc_file in sorted(folder_path.iterdir()):
            if (
                doc_file.is_file()
                and doc_file.suffix.lower() in ALLOWED_UPLOAD_EXTENSIONS
            ):
                result = self.index_file(
                    doc_file, chunk_size=chunk_size, overlap=overlap
                )
                files_summary.append(result)
                total_chunks += result["chunks"]

        logger.info(
            "Completed folder indexing for '%s': %d files, %d chunks.",
            folder_path,
            len(files_summary),
            total_chunks,
        )
        return {
            "files_indexed": len(files_summary),
            "total_chunks": total_chunks,
            "details": files_summary,
        }

    def delete_document(self, source_name: str) -> int:
        """Delete all chunks belonging to a source filename."""
        existing = self.collection.get(where={"source": source_name})
        ids = existing.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)
            logger.info("Deleted %d chunks for source '%s'.", len(ids), source_name)
        return len(ids)

    def clear_index(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
        logger.info("Cleared ChromaDB collection '%s'.", self.collection_name)

    def list_documents(self) -> list[dict[str, Any]]:
        """Return indexed source filenames, page counts, and chunk counts."""
        data = self.collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        summary: dict[str, dict[str, Any]] = {}
        for meta in metadatas:
            if not meta:
                continue
            source = str(meta.get("source", "unknown"))
            page = int(meta.get("page", 1))
            if source not in summary:
                summary[source] = {"source": source, "pages": set(), "chunks": 0}
            summary[source]["pages"].add(page)
            summary[source]["chunks"] += 1

        return [
            {
                "source": item["source"],
                "pages": sorted(item["pages"]),
                "page_count": len(item["pages"]),
                "chunk_count": item["chunks"],
            }
            for item in sorted(summary.values(), key=lambda x: x["source"].lower())
        ]

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query the ChromaDB collection for top-k matching chunks."""
        total = self.collection.count()
        if total == 0:
            return []

        n_results = min(max(1, top_k), total)
        query_embedding = self.embedding_model.encode(
            query, normalize_embeddings=True
        ).tolist()

        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
        }
        if source_filter:
            kwargs["where"] = {"source": source_filter}

        results = self.collection.query(**kwargs)
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        passages: list[dict[str, Any]] = []
        for text, meta, dist in zip(docs, metas, dists):
            passages.append(
                {
                    "text": text,
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page", 1),
                    "chunk_index": meta.get("chunk_index", 0),
                    "distance": float(dist),
                }
            )
        return passages

    def get_collection(self):
        return self.collection


if __name__ == "__main__":
    indexer = DocumentIndexer()
    summary = indexer.index_documents()
    print(f"Indexed {summary['files_indexed']} files, {summary['total_chunks']} chunks.")
