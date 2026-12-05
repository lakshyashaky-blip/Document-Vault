"""
Tests for /api/documents  (upload, list, get, delete, download)

PDF extraction + sentence-transformer embeddings are mocked so tests run
quickly without GPU or internet access.
"""
import io
import json
import os
from unittest.mock import patch, MagicMock

import pytest

from conftest import _register, _make_pdf_bytes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _auth_client(client):
    """Register + login; returns client with cookie set."""
    _register(client)
    return client


def _upload(client, pdf_bytes=None, filename="sample.pdf"):
    if pdf_bytes is None:
        pdf_bytes = _make_pdf_bytes()
    data = {"file": (io.BytesIO(pdf_bytes), filename)}
    return client.post(
        "/api/documents",
        data=data,
        content_type="multipart/form-data",
    )


# ---------------------------------------------------------------------------
# Mock helpers — patch heavy deps once at module level
# ---------------------------------------------------------------------------

FAKE_PAGES = [{"page": 1, "text": "Hello world. This is a test document."}]
FAKE_CHUNKS = [{"page": 1, "chunk_index": 0, "text": "Hello world. This is a test document."}]
FAKE_VECTOR = [0.1] * 384  # all-MiniLM-L6-v2 output size


def _mock_pdf_and_embed(monkeypatch):
    monkeypatch.setattr(
        "documents.extract_pages",
        lambda path: (FAKE_PAGES, len(FAKE_PAGES)),
    )
    monkeypatch.setattr(
        "documents.chunk_text",
        lambda pages, chunk_size, overlap: FAKE_CHUNKS,
    )
    monkeypatch.setattr(
        "documents.embed_texts",
        lambda texts: [FAKE_VECTOR for _ in texts],
    )


# ---------------------------------------------------------------------------
# Upload tests
# ---------------------------------------------------------------------------

class TestUpload:
    def test_upload_requires_auth(self, client):
        resp = _upload(client)
        assert resp.status_code == 401

    def test_upload_success(self, client, monkeypatch):
        _mock_pdf_and_embed(monkeypatch)
        _auth_client(client)
        resp = _upload(client)
        assert resp.status_code == 201
        doc = resp.get_json()["document"]
        assert doc["filename"] == "sample.pdf"
        assert doc["page_count"] == 1

    def test_upload_no_file(self, client):
        _auth_client(client)
        resp = client.post("/api/documents", data={}, content_type="multipart/form-data")
        assert resp.status_code == 400

    def test_upload_non_pdf_extension(self, client):
        _auth_client(client)
        resp = _upload(client, pdf_bytes=b"some text", filename="resume.txt")
        assert resp.status_code == 400

    def test_upload_fake_pdf_magic(self, client):
        """File has .pdf extension but wrong magic bytes — must be rejected."""
        _auth_client(client)
        resp = _upload(client, pdf_bytes=b"NOTPDF fake content", filename="evil.pdf")
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# List documents
# ---------------------------------------------------------------------------

class TestListDocuments:
    def test_list_empty(self, client):
        _auth_client(client)
        resp = client.get("/api/documents")
        assert resp.status_code == 200
        assert resp.get_json()["documents"] == []

    def test_list_after_upload(self, client, monkeypatch):
        _mock_pdf_and_embed(monkeypatch)
        _auth_client(client)
        _upload(client)
        resp = client.get("/api/documents")
        assert resp.status_code == 200
        assert len(resp.get_json()["documents"]) == 1

    def test_list_requires_auth(self, client):
        resp = client.get("/api/documents")
        assert resp.status_code == 401

    def test_list_isolation_between_users(self, client, monkeypatch):
        """User A's documents must not appear for User B."""
        _mock_pdf_and_embed(monkeypatch)

        # User A uploads
        _register(client, email="a@example.com")
        _upload(client)

        # Switch to User B
        client.post("/api/auth/logout")
        _register(client, email="b@example.com")
        resp = client.get("/api/documents")
        assert resp.get_json()["documents"] == []


# ---------------------------------------------------------------------------
# Get single document
# ---------------------------------------------------------------------------

class TestGetDocument:
    def test_get_own_document(self, client, monkeypatch):
        _mock_pdf_and_embed(monkeypatch)
        _auth_client(client)
        upload_resp = _upload(client)
        doc_id = upload_resp.get_json()["document"]["id"]

        resp = client.get(f"/api/documents/{doc_id}")
        assert resp.status_code == 200
        data = resp.get_json()["document"]
        assert data["id"] == doc_id
        assert "pages" in data  # include_text=True

    def test_get_other_users_document_returns_404(self, client, monkeypatch):
        _mock_pdf_and_embed(monkeypatch)

        _register(client, email="owner@example.com")
        upload_resp = _upload(client)
        doc_id = upload_resp.get_json()["document"]["id"]

        client.post("/api/auth/logout")
        _register(client, email="attacker@example.com")

        resp = client.get(f"/api/documents/{doc_id}")
        assert resp.status_code == 404

    def test_get_nonexistent_document(self, client):
        _auth_client(client)
        resp = client.get("/api/documents/does-not-exist")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Delete document
# ---------------------------------------------------------------------------

class TestDeleteDocument:
    def test_delete_own_document(self, client, monkeypatch):
        _mock_pdf_and_embed(monkeypatch)
        _auth_client(client)
        upload_resp = _upload(client)
        doc_id = upload_resp.get_json()["document"]["id"]

        resp = client.delete(f"/api/documents/{doc_id}")
        assert resp.status_code == 200

        # Should no longer appear in list
        list_resp = client.get("/api/documents")
        assert list_resp.get_json()["documents"] == []

    def test_delete_other_users_document(self, client, monkeypatch):
        _mock_pdf_and_embed(monkeypatch)

        _register(client, email="owner@example.com")
        upload_resp = _upload(client)
        doc_id = upload_resp.get_json()["document"]["id"]

        client.post("/api/auth/logout")
        _register(client, email="attacker@example.com")

        resp = client.delete(f"/api/documents/{doc_id}")
        assert resp.status_code == 404
