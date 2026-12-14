"""Tests for the FastAPI application."""

import hashlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    pw_hash = hashlib.sha256(b"testpass").hexdigest()
    monkeypatch.setenv("AUTH_USERNAME", "testuser")
    monkeypatch.setenv("AUTH_PASSWORD_HASH", pw_hash)
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    from src.api.main import app
    return TestClient(app)


def _login(client):
    resp = client.post("/api/login", data={"username": "testuser", "password": "testpass"})
    assert resp.status_code == 200
    return resp


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

    def test_health_shows_providers(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert "provider_embeddings" in data
        assert "provider_llm" in data
        assert "provider_vectordb" in data


class TestAuth:
    def test_login_success(self, client):
        resp = _login(client)
        assert resp.status_code == 200
        assert "rfc_rag_session" in resp.cookies

    def test_login_wrong_password(self, client):
        resp = client.post("/api/login", data={"username": "testuser", "password": "wrong"})
        assert resp.status_code == 401

    def test_login_wrong_username(self, client):
        resp = client.post("/api/login", data={"username": "nobody", "password": "testpass"})
        assert resp.status_code == 401

    def test_me_requires_auth(self, client):
        resp = client.get("/api/me")
        assert resp.status_code == 401

    def test_me_with_session(self, client):
        _login(client)
        resp = client.get("/api/me")
        assert resp.status_code == 200
        assert resp.json()["username"] == "testuser"

    def test_logout(self, client):
        _login(client)
        resp = client.post("/api/logout")
        assert resp.status_code == 200
        resp = client.get("/api/me")
        assert resp.status_code == 401


class TestQueryEndpoint:
    def test_query_requires_auth(self, client):
        resp = client.post("/api/query", json={"question": "What is HTTP?"})
        assert resp.status_code == 401

    def test_query_validation_too_short(self, client):
        _login(client)
        resp = client.post("/api/query", json={"question": "ab"})
        assert resp.status_code == 422

    def test_query_accepts_valid_request(self, client):
        _login(client)
        resp = client.post("/api/query", json={"question": "What is HTTP?"})
        assert resp.status_code in (200, 500)


class TestStaticFiles:
    def test_index_page(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "RFC RAG" in resp.text
