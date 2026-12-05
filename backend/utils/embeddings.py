"""
Embedding helper for the RAG pipeline.

Uses sentence-transformers (local, no API key needed) to embed chunk text
and query text, and plain numpy cosine similarity for retrieval. This keeps
the project runnable without any external vector DB — for larger scale,
swap `search_similar` below for a FAISS / pgvector / Pinecone index.
"""
import json
import threading
from collections import OrderedDict

import numpy as np

_model = None

# Parsing every chunk's JSON embedding on every question is wasteful, so parsed
# vectors are cached by chunk id (chunks are immutable; re-indexing creates new ids).
_VECTOR_CACHE = OrderedDict()
_VECTOR_CACHE_MAX = 50000
_CACHE_LOCK = threading.Lock()


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        from flask import current_app
        _model = SentenceTransformer(current_app.config["EMBEDDING_MODEL"])
    return _model


def embed_texts(texts):
    model = get_model()
    vectors = model.encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vectors]


def embed_query(text):
    model = get_model()
    vector = model.encode([text], normalize_embeddings=True)[0]
    return vector


def cosine_search(query_vector, chunks, top_k=5):
    """
    chunks: list of Chunk model instances (already filtered to the right user/document).
    Returns the top_k chunks sorted by similarity, each paired with its score.
    """
    if not chunks:
        return []

    matrix = np.array([json.loads(c.embedding_json) for c in chunks])
    query = np.array(query_vector)

    # vectors are already normalized at embed time -> dot product = cosine similarity
    scores = matrix @ query
    order = np.argsort(-scores)[:top_k]

    return [(chunks[i], float(scores[i])) for i in order]


def chunk_matrix(chunks):
    """Stack the (cached) embedding vectors of `chunks` into an (n, dim) float32 matrix."""
    rows = []
    for c in chunks:
        with _CACHE_LOCK:
            vec = _VECTOR_CACHE.get(c.id)
            if vec is not None:
                _VECTOR_CACHE.move_to_end(c.id)
        if vec is None:
            vec = np.asarray(json.loads(c.embedding_json), dtype=np.float32)
            with _CACHE_LOCK:
                _VECTOR_CACHE[c.id] = vec
                if len(_VECTOR_CACHE) > _VECTOR_CACHE_MAX:
                    _VECTOR_CACHE.popitem(last=False)
        rows.append(vec)
    return np.vstack(rows) if rows else np.zeros((0, 0), dtype=np.float32)


def dense_scores(query_vector, chunks):
    """Cosine similarity of the query against every chunk (vectors are pre-normalised)."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return chunk_matrix(chunks) @ np.asarray(query_vector, dtype=np.float32)
