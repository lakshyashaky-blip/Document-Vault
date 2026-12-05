"""
Tests for the RAG retrieval layer:
  - cosine_search  (pure-Python, no DB)
  - /api/rag/ask   (Flask endpoint, embeddings + LLM mocked)
"""
import io
import json
import numpy as np
import pytest

from conftest import _register, _make_pdf_bytes


# ---------------------------------------------------------------------------
# Unit tests for cosine_search
# ---------------------------------------------------------------------------

class TestCosineSearch:
    """Test the retrieval function in isolation (no Flask context needed)."""

    def _make_chunk(self, embedding, doc_id="doc1"):
        """Build a minimal Chunk-like object."""
        class FakeChunk:
            def __init__(self, emb, did):
                self.embedding_json = json.dumps(emb)
                self.document_id = did
        return FakeChunk(embedding, doc_id)

    def test_returns_top_k_results(self):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
        from utils.embeddings import cosine_search

        query = [1.0, 0.0, 0.0]
        chunks = [
            self._make_chunk([1.0, 0.0, 0.0]),   # score = 1.0  (perfect match)
            self._make_chunk([0.0, 1.0, 0.0]),   # score = 0.0
            self._make_chunk([0.0, 0.0, 1.0]),   # score = 0.0
        ]
        results = cosine_search(np.array(query), chunks, top_k=1)
        assert len(results) == 1
        chunk, score = results[0]
        assert abs(score - 1.0) < 1e-6

    def test_scores_sorted_descending(self):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
        from utils.embeddings import cosine_search

        query = [1.0, 0.0]
        chunks = [
            self._make_chunk([0.6, 0.8]),  # score = 0.6
            self._make_chunk([1.0, 0.0]),  # score = 1.0
            self._make_chunk([0.0, 1.0]),  # score = 0.0
        ]
        results = cosine_search(np.array(query), chunks, top_k=3)
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    def test_empty_chunks_returns_empty(self):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
        from utils.embeddings import cosine_search

        results = cosine_search(np.array([1.0, 0.0]), [], top_k=5)
        assert results == []

    def test_top_k_larger_than_chunks(self):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
        from utils.embeddings import cosine_search

        query = [1.0, 0.0]
        chunks = [self._make_chunk([1.0, 0.0]), self._make_chunk([0.0, 1.0])]
        results = cosine_search(np.array(query), chunks, top_k=10)
        # Should return all chunks, not crash
        assert len(results) == 2


# ---------------------------------------------------------------------------
# Integration tests for /api/rag/ask  (embeddings + LLM mocked)
# ---------------------------------------------------------------------------

FAKE_PAGES = [{"page": 1, "text": "The capital of France is Paris."}]
FAKE_VECTOR = [0.1] * 384


def _upload_doc(client, monkeypatch):
    monkeypatch.setattr("documents.extract_pages", lambda path: (FAKE_PAGES, 1))
    monkeypatch.setattr("documents.embed_texts", lambda texts: [FAKE_VECTOR for _ in texts])
    pdf = _make_pdf_bytes()
    return client.post(
        "/api/documents",
        data={"file": (io.BytesIO(pdf), "france.pdf")},
        content_type="multipart/form-data",
    )


def _use_fake_llm(monkeypatch, app, reply="Paris is the capital of France [1]."):
    import utils.llm as llm
    monkeypatch.setitem(app.config, "GROQ_API_KEY", "test-key")
    monkeypatch.setitem(llm.PROVIDER_FUNCS, "groq", lambda *a, **k: iter([reply]))


class TestRagAsk:
    def test_ask_requires_auth(self, client):
        resp = client.post("/api/rag/ask", json={"question": "What is the capital?"})
        assert resp.status_code == 401

    def test_ask_missing_question(self, client):
        _register(client)
        resp = client.post("/api/rag/ask", json={})
        assert resp.status_code == 400
        assert "question" in resp.get_json()["error"].lower()

    def test_ask_no_documents(self, client, monkeypatch, app):
        """With no uploaded docs the endpoint should return a friendly message."""
        _register(client)
        _use_fake_llm(monkeypatch, app)
        resp = client.post("/api/rag/ask", json={"question": "What is the capital?"})
        assert resp.status_code == 200
        body = resp.get_json()
        assert "upload" in body["answer"].lower() or body["sources"] == []

    def test_ask_no_llm_configured(self, client, monkeypatch):
        """When no API keys are set the endpoint returns 503."""
        _register(client)
        _upload_doc(client, monkeypatch)
        monkeypatch.setattr("rag.embed_query", lambda text: np.array(FAKE_VECTOR))

        resp = client.post("/api/rag/ask", json={"question": "Capital of France?"})
        # No LLM key configured in TestingConfig -> 503
        assert resp.status_code == 503

    def test_ask_with_mocked_llm(self, client, monkeypatch, app):
        """Full happy path: upload doc, ask question, get answer with a source."""
        _register(client)
        _upload_doc(client, monkeypatch)
        monkeypatch.setattr("rag.embed_query", lambda text: np.array(FAKE_VECTOR))
        _use_fake_llm(monkeypatch, app)

        resp = client.post("/api/rag/ask", json={"question": "Capital of France?"})
        assert resp.status_code == 200
        body = resp.get_json()
        assert "Paris" in body["answer"]
        assert len(body["sources"]) >= 1
        assert body["sources"][0]["page"] == 1 and "Paris" in body["sources"][0]["excerpt"]

    def test_ask_scoped_to_document(self, client, monkeypatch, app):
        """document_id filter must be accepted; a small document is read in full."""
        _register(client)
        upload_resp = _upload_doc(client, monkeypatch)
        doc_id = upload_resp.get_json()["document"]["id"]
        monkeypatch.setattr("rag.embed_query", lambda text: np.array(FAKE_VECTOR))
        _use_fake_llm(monkeypatch, app)

        resp = client.post("/api/rag/ask", json={"question": "test?", "document_id": doc_id})
        assert resp.status_code == 200
        assert resp.get_json()["mode"] == "full"
