"""
Tests for /api/auth  (signup, login, logout, /me)
"""
import pytest
from conftest import _register, _login


class TestSignup:
    def test_signup_success(self, client):
        resp = _register(client)
        assert resp.status_code == 201
        data = resp.get_json()
        assert "user" in data
        assert data["user"]["email"] == "test@example.com"
        # Auth cookie must be set
        assert "vault_token" in resp.headers.get("Set-Cookie", "")

    def test_signup_duplicate_email(self, client):
        _register(client)
        resp = _register(client)
        assert resp.status_code == 409
        assert "already exists" in resp.get_json()["error"].lower()

    def test_signup_invalid_email(self, client):
        resp = client.post("/api/auth/signup", json={"email": "not-an-email", "password": "password123"})
        assert resp.status_code == 400

    def test_signup_short_password(self, client):
        resp = client.post("/api/auth/signup", json={"email": "a@b.com", "password": "short"})
        assert resp.status_code == 400

    def test_signup_missing_body(self, client):
        resp = client.post("/api/auth/signup", data="", content_type="application/json")
        assert resp.status_code == 400


class TestLogin:
    def test_login_success(self, client):
        _register(client)
        resp = _login(client)
        assert resp.status_code == 200
        assert "vault_token" in resp.headers.get("Set-Cookie", "")

    def test_login_wrong_password(self, client):
        _register(client)
        resp = client.post("/api/auth/login", json={"email": "test@example.com", "password": "wrongpass"})
        assert resp.status_code == 401

    def test_login_unknown_email(self, client):
        resp = client.post("/api/auth/login", json={"email": "ghost@example.com", "password": "password123"})
        assert resp.status_code == 401

    def test_login_case_insensitive_email(self, client):
        _register(client, email="user@example.com")
        resp = client.post("/api/auth/login", json={"email": "USER@EXAMPLE.COM", "password": "password123"})
        assert resp.status_code == 200


class TestLogout:
    def test_logout_clears_cookie(self, client):
        _register(client)
        resp = client.post("/api/auth/logout")
        assert resp.status_code == 200
        # Cookie should be expired/cleared
        cookie_header = resp.headers.get("Set-Cookie", "")
        assert "vault_token=" in cookie_header


class TestMe:
    def test_me_authenticated(self, client):
        _register(client)
        resp = client.get("/api/auth/me")
        assert resp.status_code == 200
        assert resp.get_json()["user"]["email"] == "test@example.com"

    def test_me_unauthenticated(self, client):
        # Fresh client, no cookie
        resp = client.get("/api/auth/me")
        assert resp.status_code == 401
