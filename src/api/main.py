"""FastAPI application for the RFC RAG system."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import Cookie, Depends, FastAPI, Form, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.api.auth import (
    create_session,
    end_session,
    hash_password,
    validate_session,
    verify_password,
)
from src.config import get_settings
from src.retrieval.citations import query_with_citations
from src.retrieval.engine import retrieve

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="RFC RAG",
    description="Retrieval-Augmented Generation over IETF RFCs with inline citations",
    version="0.1.0",
)


# --- Models ---

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    include_obsolete: bool = False
    rfc_filter: list[int] | None = None


class SourceNode(BaseModel):
    rfc_number: int
    rfc_title: str
    section_number: str
    section_title: str
    text: str
    score: float


class CitationInfo(BaseModel):
    rfc_number: int
    section: str
    verified: bool


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationInfo]
    unverified_citations: list[str]
    sources: list[SourceNode]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    provider_embeddings: str
    provider_llm: str
    provider_vectordb: str


# --- Public endpoints ---

@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
def health():
    s = get_settings()
    return HealthResponse(
        status="ok",
        provider_embeddings=s.provider_embeddings.value,
        provider_llm=s.provider_llm.value,
        provider_vectordb=s.provider_vectordb.value,
    )


# --- Auth endpoints ---

@app.post("/api/login")
def login(response: Response, username: str = Form(...), password: str = Form(...)):
    s = get_settings()
    if not s.auth_password_hash:
        raise HTTPException(status_code=500, detail="AUTH_PASSWORD_HASH not configured")
    if username != s.auth_username or not verify_password(password, s.auth_password_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    create_session(response)
    return {"status": "ok"}


@app.get("/api/me")
def me(session: str = Depends(validate_session)):
    s = get_settings()
    return {"username": s.auth_username}


@app.post("/api/logout")
def logout(response: Response, rfc_rag_session: str | None = Cookie(None)):
    end_session(response, rfc_rag_session)
    return {"status": "ok"}


# --- Protected endpoints ---

@app.post("/api/query", response_model=QueryResponse)
def query(req: QueryRequest, session: str = Depends(validate_session)):
    t0 = time.monotonic()

    try:
        nodes = retrieve(
            query=req.question,
            include_obsolete=req.include_obsolete,
            rfc_filter=req.rfc_filter,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")

    if not nodes:
        return QueryResponse(
            answer="No relevant RFC sections found for this query.",
            citations=[],
            unverified_citations=[],
            sources=[],
            latency_ms=(time.monotonic() - t0) * 1000,
        )

    try:
        result = query_with_citations(query=req.question, nodes=nodes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    sources = [
        SourceNode(
            rfc_number=n.rfc_number,
            rfc_title=n.rfc_title,
            section_number=n.section_number,
            section_title=n.section_title,
            text=n.text[:500],
            score=n.score,
        )
        for n in nodes
    ]

    citations = [
        CitationInfo(
            rfc_number=c.rfc_number,
            section=c.section,
            verified=c.verified,
        )
        for c in result.citations
    ]

    return QueryResponse(
        answer=result.answer,
        citations=citations,
        unverified_citations=result.unverified_citations,
        sources=sources,
        latency_ms=(time.monotonic() - t0) * 1000,
    )
