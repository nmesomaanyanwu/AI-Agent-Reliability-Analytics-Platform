from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import settings

_index = None
_documents: list[dict] = []


def _load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embedding_model)


def build_index(corpus_dir: Path | None = None) -> None:
    import faiss

    global _index, _documents

    corpus_dir = corpus_dir or settings.corpus_dir
    model = _load_model()
    _documents = []
    texts = []

    for md_file in sorted(corpus_dir.glob("*.md")):
        content = md_file.read_text()
        chunks = _chunk_document(content, md_file.stem)
        _documents.extend(chunks)
        texts.extend([c["text"] for c in chunks])

    if not texts:
        raise ValueError(f"No documents found in {corpus_dir}")

    embeddings = model.encode(texts, normalize_embeddings=True)
    dim = embeddings.shape[1]
    _index = faiss.IndexFlatIP(dim)
    _index.add(np.array(embeddings, dtype=np.float32))


def search(query: str, k: int | None = None) -> list[dict]:
    import faiss  # noqa: F401

    global _index, _documents

    if _index is None:
        build_index()

    k = k or settings.rag_top_k
    model = _load_model()
    q_emb = model.encode([query], normalize_embeddings=True)
    scores, indices = _index.search(np.array(q_emb, dtype=np.float32), k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < len(_documents):
            doc = _documents[idx].copy()
            doc["score"] = float(score)
            results.append(doc)
    return results


def _chunk_document(content: str, source: str, max_chars: int = 500) -> list[dict]:
    sections = content.split("\n## ")
    chunks = []

    for i, section in enumerate(sections):
        if i > 0:
            section = "## " + section
        text = section.strip()
        if len(text) > max_chars:
            paragraphs = text.split("\n\n")
            for para in paragraphs:
                para = para.strip()
                if para:
                    chunks.append({"text": para, "source": source, "chunk_id": len(chunks)})
        elif text:
            chunks.append({"text": text, "source": source, "chunk_id": len(chunks)})

    return chunks
