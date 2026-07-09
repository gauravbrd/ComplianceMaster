from typing import Optional

from sentence_transformers import SentenceTransformer

from config.settings import EMBEDDING_MODEL, TOP_K_RESULTS
from src.ingestion.indexer import get_collection, get_embedding_model


def search_documents(
    query: str,
    top_k: int = TOP_K_RESULTS,
    category_filter: Optional[str] = None,
) -> list[dict]:
    """Semantic search across indexed FDA documents."""
    model = get_embedding_model()
    query_embedding = model.encode([query], show_progress_bar=False).tolist()

    collection = get_collection()
    fetch_k = top_k * 3 if category_filter and category_filter != "all" else top_k

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=fetch_k,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    if not results["ids"] or not results["ids"][0]:
        return hits

    for i, chunk_id in enumerate(results["ids"][0]):
        metadata = results["metadatas"][0][i]
        categories = metadata.get("categories", "").split(",")
        if category_filter and category_filter != "all":
            if category_filter not in categories:
                continue

        distance = results["distances"][0][i]
        hits.append({
            "chunk_id": chunk_id,
            "content": results["documents"][0][i],
            "filename": metadata.get("filename", "Unknown"),
            "doc_id": metadata.get("doc_id", ""),
            "chunk_index": metadata.get("chunk_index", 0),
            "categories": categories,
            "relevance_score": round(1 - distance, 4),
        })

        if len(hits) >= top_k:
            break

    return hits


def format_context(hits: list[dict]) -> str:
    """Format retrieval hits into context for the LLM."""
    if not hits:
        return "No relevant documents found in the knowledge base."

    parts = []
    for i, hit in enumerate(hits, 1):
        parts.append(
            f"--- Source {i}: {hit['filename']} (relevance: {hit['relevance_score']}) ---\n"
            f"{hit['content']}"
        )
    return "\n\n".join(parts)
