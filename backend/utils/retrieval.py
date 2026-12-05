"""
Hybrid retrieval for the RAG pipeline.

    question ──┬─► dense search  (sentence-transformer cosine similarity)  ─┐
               └─► keyword search (BM25, implemented here, no extra deps)  ─┴─► Reciprocal Rank
                                                                              Fusion ─► (optional
                                                                              cross-encoder rerank)
                                                                              ─► top-k chunks

Dense search finds paraphrases ("fees" vs "charges"); BM25 finds exact terms,
names and numbers that embeddings tend to blur. Fusing both is more robust than
either alone.

`retrieve()` also decides whether the document set actually contains anything
relevant, so the caller can answer "I don't know" instead of letting the LLM guess.
"""
import math
import re
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

import numpy as np

from utils.embeddings import dense_scores

# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

STOPWORDS = frozenset("""
a about above after again all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers him his how i if in into is it its itself just me more most my no nor not
now of off on once only or other our out over own same she should so some such than that the their
them then there these they this those through to too under until up very was we were what when
where which while who whom why will with would you your yours tell please explain say says said
document documents pdf file page
""".split())


def _stem(token: str) -> str:
    """Very light stemming so 'fees'/'fee' and 'payments'/'payment' match."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 3 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str):
    return [
        _stem(t)
        for t in (m.lower() for m in _TOKEN_RE.findall(text))
        if t not in STOPWORDS and (len(t) > 1 or t.isdigit())
    ]


# chunk id -> token list (chunks are immutable, so this never goes stale)
_TOKEN_CACHE = OrderedDict()
_TOKEN_CACHE_MAX = 50000
_TOKEN_LOCK = threading.Lock()


def _chunk_tokens(chunk):
    with _TOKEN_LOCK:
        toks = _TOKEN_CACHE.get(chunk.id)
    if toks is None:
        toks = tokenize(chunk.text)
        with _TOKEN_LOCK:
            _TOKEN_CACHE[chunk.id] = toks
            if len(_TOKEN_CACHE) > _TOKEN_CACHE_MAX:
                _TOKEN_CACHE.popitem(last=False)
    return toks


# ---------------------------------------------------------------------------
# BM25 (Okapi)
# ---------------------------------------------------------------------------

def bm25_scores(query_tokens, doc_tokens, k1=1.5, b=0.75):
    """Okapi BM25 score of every document (token list) for the query tokens."""
    n_docs = len(doc_tokens)
    scores = np.zeros(n_docs, dtype=np.float64)
    if n_docs == 0 or not query_tokens:
        return scores

    avg_len = (sum(len(d) for d in doc_tokens) / n_docs) or 1.0
    term_freqs = [Counter(d) for d in doc_tokens]
    doc_lens = [len(d) for d in doc_tokens]

    for term in set(query_tokens):
        df = sum(1 for tf in term_freqs if term in tf)
        if df == 0:
            continue
        idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        for i, tf in enumerate(term_freqs):
            f = tf.get(term, 0)
            if f:
                scores[i] += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * doc_lens[i] / avg_len))
    return scores


# ---------------------------------------------------------------------------
# Optional cross-encoder reranker
# ---------------------------------------------------------------------------

_reranker = None


def _get_reranker(model_name):
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(model_name)
    return _reranker


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@dataclass
class Hit:
    chunk: object
    dense: float          # cosine similarity (0-1 for normal text)
    keyword: float        # raw BM25 score
    fused: float          # reciprocal-rank-fusion score
    rerank: float = None  # cross-encoder score, if reranking was used


@dataclass
class RetrievalResult:
    hits: list = field(default_factory=list)
    grounded: bool = False       # False -> nothing relevant: answer "I don't know"
    best_similarity: float = 0.0
    keyword_coverage: float = 0.0
    reranked: bool = False


def _rank_map(scores, indices):
    """index -> 1-based rank, for the given (already sorted) indices."""
    return {int(i): rank for rank, i in enumerate(indices, start=1)}


def retrieve(query, query_vector, chunks, *, top_k=5, candidates=20, rrf_k=60,
             min_similarity=0.25, min_keyword_coverage=0.6,
             rerank=False, rerank_model=None, method="hybrid"):
    """
    Hybrid search over `chunks` (already filtered to the right user / document).
    Returns a RetrievalResult; `grounded` tells the caller whether the best
    evidence is strong enough to be worth sending to the LLM at all.

    `method` is "hybrid" (default, used by the app), or "dense" / "keyword" to use only
    one of the two retrievers - the evaluation harness uses these to measure what
    each one contributes.
    """
    result = RetrievalResult()
    if not chunks:
        return result

    # --- dense ---
    dense = dense_scores(query_vector, chunks)
    dense_order = np.argsort(-dense)[:candidates]

    # --- keyword (BM25) ---
    q_tokens = tokenize(query)
    bm25 = bm25_scores(q_tokens, [_chunk_tokens(c) for c in chunks])
    bm25_order = [int(i) for i in np.argsort(-bm25)[:candidates] if bm25[i] > 0]

    # --- reciprocal rank fusion ---
    dense_rank = _rank_map(dense, dense_order) if method in ("hybrid", "dense") else {}
    bm25_rank = _rank_map(bm25, bm25_order) if method in ("hybrid", "keyword") else {}
    fused = {}
    for idx in set(dense_rank) | set(bm25_rank):
        fused[idx] = (1 / (rrf_k + dense_rank[idx]) if idx in dense_rank else 0.0) + \
                     (1 / (rrf_k + bm25_rank[idx]) if idx in bm25_rank else 0.0)
    ordered = sorted(fused, key=fused.get, reverse=True)

    hits = [Hit(chunks[i], float(dense[i]), float(bm25[i]), fused[i]) for i in ordered[:candidates]]

    # --- optional rerank ---
    if rerank and len(hits) > 1:
        try:
            model = _get_reranker(rerank_model)
            scores = model.predict([(query, h.chunk.text) for h in hits])
            for h, s in zip(hits, scores):
                h.rerank = float(s)
            hits.sort(key=lambda h: h.rerank, reverse=True)
            result.reranked = True
        except Exception:
            pass  # reranking is a bonus; fall back to the fused order

    result.hits = hits[:top_k]

    # --- "is there anything relevant at all?" gate ---
    result.best_similarity = float(dense.max())
    if q_tokens and bm25_order:
        best_tokens = set(_chunk_tokens(chunks[bm25_order[0]]))
        wanted = set(q_tokens)
        result.keyword_coverage = len(wanted & best_tokens) / len(wanted)

    result.grounded = (
        result.best_similarity >= min_similarity
        or result.keyword_coverage >= min_keyword_coverage
    )
    return result
