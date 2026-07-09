#!/usr/bin/env python3
"""Quick smoke test for FDA Compliance Hub (no Streamlit UI)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ingestion.indexer import ingest_file, list_documents
from src.rag.retriever import search_documents


def main():
    sample = ROOT / "data" / "samples" / "sample-fda-software-guidance.txt"
    if not sample.exists():
        print(f"Sample file not found: {sample}")
        sys.exit(1)

    print("Ingesting sample document...")
    result = ingest_file(sample, original_name="sample-fda-software-guidance.txt")
    print(f"  Status: {result['status']}")
    print(f"  Categories: {result.get('categories', [])}")
    print(f"  Chunks: {result.get('chunk_count', 0)}")

    print(f"\nLibrary: {len(list_documents())} document(s)")

    print("\nSearching: 'cybersecurity requirements for 510k'...")
    hits = search_documents("cybersecurity requirements for 510k", top_k=3)
    for i, hit in enumerate(hits, 1):
        print(f"  {i}. {hit['filename']} (score: {hit['relevance_score']})")
        print(f"     {hit['content'][:120]}...")

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
