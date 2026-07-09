import re
from collections import Counter
from datetime import datetime

import pandas as pd

from src.categories import FDA_CATEGORIES
from src.ingestion.indexer import list_documents


def get_library_stats() -> dict:
    docs = list_documents()
    if not docs:
        return {
            "total_documents": 0,
            "total_chunks": 0,
            "total_words": 0,
            "categories": {},
            "recent_uploads": [],
            "top_terms": [],
        }

    category_counts: Counter = Counter()
    all_categories: set[str] = set()
    total_chunks = 0
    total_words = 0

    for doc in docs:
        total_chunks += doc.get("chunk_count", 0)
        total_words += doc.get("word_count", 0)
        for cat in doc.get("categories", []):
            category_counts[cat] += 1
            all_categories.add(cat)

    recent = sorted(docs, key=lambda d: d.get("ingested_at", ""), reverse=True)[:5]

    return {
        "total_documents": len(docs),
        "total_chunks": total_chunks,
        "total_words": total_words,
        "categories": dict(category_counts),
        "category_coverage": len(all_categories),
        "total_category_types": len(FDA_CATEGORIES),
        "recent_uploads": recent,
        "top_terms": _extract_top_terms(docs),
    }


def _extract_top_terms(docs: list[dict], top_n: int = 25) -> list[tuple[str, int]]:
    """Extract frequent regulatory terms from document filenames and metadata."""
    regulatory_terms = [
        "510(k)", "pma", "qsr", "capa", "design control", "risk management",
        "cybersecurity", "samd", "biocompatibility", "sterilization", "udi",
        "labeling", "clinical", "postmarket", "predicate", "substantial equivalence",
        "iso 14971", "iso 10993", "iec 62304", "21 cfr 820", "de novo",
        "software validation", "human factors", "usability", "mdr", "recall",
    ]

    combined_text = " ".join(
        d.get("filename", "") + " " + " ".join(d.get("categories", []))
        for d in docs
    ).lower()

    counts = []
    for term in regulatory_terms:
        count = combined_text.count(term.lower())
        if count > 0:
            counts.append((term, count))

    counts.sort(key=lambda x: x[1], reverse=True)
    return counts[:top_n]


def get_category_dataframe() -> pd.DataFrame:
    stats = get_library_stats()
    rows = []
    for cat_id, count in stats["categories"].items():
        label = FDA_CATEGORIES.get(cat_id, {}).get("label", cat_id)
        color = FDA_CATEGORIES.get(cat_id, {}).get("color", "#6B7280")
        rows.append({"category": label, "count": count, "color": color, "id": cat_id})
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["category", "count", "color", "id"])


def get_documents_dataframe() -> pd.DataFrame:
    docs = list_documents()
    if not docs:
        return pd.DataFrame()

    rows = []
    for doc in docs:
        cats = ", ".join(
            FDA_CATEGORIES.get(c, {}).get("label", c)
            for c in doc.get("categories", [])
        )
        ingested = doc.get("ingested_at", "")
        try:
            dt = datetime.fromisoformat(ingested.replace("Z", "+00:00"))
            ingested_display = dt.strftime("%Y-%m-%d %H:%M")
        except (ValueError, AttributeError):
            ingested_display = ingested

        rows.append({
            "ID": doc["doc_id"],
            "Filename": doc["filename"],
            "Categories": cats,
            "Chunks": doc.get("chunk_count", 0),
            "Words": doc.get("word_count", 0),
            "Ingested": ingested_display,
        })

    return pd.DataFrame(rows)


def get_coverage_matrix() -> pd.DataFrame:
    """Compliance area coverage matrix — which areas have documents."""
    stats = get_library_stats()
    rows = []
    for cat_id, cat in FDA_CATEGORIES.items():
        if cat_id == "general":
            continue
        count = stats["categories"].get(cat_id, 0)
        rows.append({
            "Area": cat["label"],
            "Documents": count,
            "Status": "Covered" if count > 0 else "Gap",
            "color": cat["color"],
        })
    return pd.DataFrame(rows)
