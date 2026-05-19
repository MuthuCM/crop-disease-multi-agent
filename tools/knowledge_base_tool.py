from __future__ import annotations
import json
import os
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

_KB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "crop_disease_kb.json")
_COLLECTION_NAME = "crop_diseases"

_embed_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
_chroma = chromadb.Client()


def _get_collection() -> chromadb.Collection:
    existing = [c.name for c in _chroma.list_collections()]
    if _COLLECTION_NAME in existing:
        return _chroma.get_collection(_COLLECTION_NAME, embedding_function=_embed_fn)

    collection = _chroma.create_collection(_COLLECTION_NAME, embedding_function=_embed_fn)
    with open(_KB_PATH, encoding="utf-8") as f:
        entries = json.load(f)

    collection.add(
        ids=[e["id"] for e in entries],
        documents=[e["content"] for e in entries],
        metadatas=[
            {
                "crop": e["crop"],
                "disease": e["disease"],
                "type": e["type"],
                "source": e["source"],
                "safety_class": e["safety_class"],
            }
            for e in entries
        ],
    )
    return collection


def retrieve(query: str, n_results: int = 4) -> list[dict]:
    """Return top-n relevant disease KB chunks with metadata."""
    collection = _get_collection()
    results = collection.query(query_texts=[query], n_results=n_results)
    output = []
    for i, doc in enumerate(results["documents"][0]):
        meta = results["metadatas"][0][i]
        output.append(
            {
                "source": meta.get("source", "Unknown"),
                "crop": meta.get("crop", ""),
                "disease": meta.get("disease", ""),
                "type": meta.get("type", ""),
                "content": doc,
            }
        )
    return output
