from __future__ import annotations

from rag.embeddings import build_index, search


def retrieve(query: str, k: int = 3) -> list[dict]:
    return search(query, k=k)


def ensure_index() -> None:
    build_index()
