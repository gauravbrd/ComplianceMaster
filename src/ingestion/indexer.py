import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from config.settings import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCUMENTS_DIR,
    EMBEDDING_MODEL,
)
from src.categories import classify_document
from src.ingestion.parser import chunk_text, extract_text

COLLECTION_NAME = "fda_documents"
METADATA_FILE = DOCUMENTS_DIR / "library.json"

_embedding_model: Optional[SentenceTransformer] = None
_chroma_client: Optional[chromadb.ClientAPI] = None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


def get_chroma_client() -> chromadb.ClientAPI:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _chroma_client


def get_collection():
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _load_library() -> dict:
    if METADATA_FILE.exists():
        return json.loads(METADATA_FILE.read_text())
    return {"documents": {}}


def _save_library(library: dict) -> None:
    METADATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    METADATA_FILE.write_text(json.dumps(library, indent=2))


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ingest_file(uploaded_path: Path, original_name: Optional[str] = None) -> dict:
    """Ingest a document: save, parse, chunk, embed, and index."""
    filename = original_name or uploaded_path.name
    file_hash = _file_hash(uploaded_path)

    library = _load_library()
    for doc_id, meta in library["documents"].items():
        if meta.get("file_hash") == file_hash:
            return {"status": "duplicate", "doc_id": doc_id, "filename": meta["filename"]}

    doc_id = str(uuid.uuid4())[:8]
    dest = DOCUMENTS_DIR / f"{doc_id}_{filename}"
    dest.write_bytes(uploaded_path.read_bytes())

    text = extract_text(dest)
    if not text.strip():
        dest.unlink(missing_ok=True)
        raise ValueError(f"Could not extract text from {filename}")

    categories = classify_document(text, filename)
    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

    if not chunks:
        dest.unlink(missing_ok=True)
        raise ValueError(f"No content chunks produced from {filename}")

    model = get_embedding_model()
    embeddings = model.encode(chunks, show_progress_bar=False).tolist()

    collection = get_collection()
    chunk_ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "doc_id": doc_id,
            "filename": filename,
            "chunk_index": i,
            "total_chunks": len(chunks),
            "categories": ",".join(categories),
        }
        for i in range(len(chunks))
    ]

    collection.add(
        ids=chunk_ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )

    word_count = len(text.split())
    library["documents"][doc_id] = {
        "doc_id": doc_id,
        "filename": filename,
        "file_hash": file_hash,
        "stored_path": str(dest),
        "categories": categories,
        "chunk_count": len(chunks),
        "word_count": word_count,
        "char_count": len(text),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_library(library)

    return {
        "status": "success",
        "doc_id": doc_id,
        "filename": filename,
        "categories": categories,
        "chunk_count": len(chunks),
        "word_count": word_count,
    }


def delete_document(doc_id: str) -> bool:
    library = _load_library()
    if doc_id not in library["documents"]:
        return False

    meta = library["documents"][doc_id]
    stored = Path(meta.get("stored_path", ""))
    stored.unlink(missing_ok=True)

    collection = get_collection()
    results = collection.get(where={"doc_id": doc_id})
    if results["ids"]:
        collection.delete(ids=results["ids"])

    del library["documents"][doc_id]
    _save_library(library)
    return True


def list_documents() -> list[dict]:
    library = _load_library()
    docs = list(library["documents"].values())
    docs.sort(key=lambda d: d.get("ingested_at", ""), reverse=True)
    return docs


def get_document(doc_id: str) -> Optional[dict]:
    library = _load_library()
    return library["documents"].get(doc_id)
