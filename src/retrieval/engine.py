"""Hybrid retrieval engine with deprecation filtering and reranking."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from src.config import Settings, get_settings
from src.providers.base import BaseEmbedding, BaseReranker, BaseVectorStore
from src.providers.factory import create_embedding, create_reranker, create_vector_store

logger = logging.getLogger(__name__)


@dataclass
class RetrievedNode:
    id: str
    text: str
    rfc_number: int
    rfc_title: str
    section_number: str
    section_title: str
    is_obsolete: bool
    obsoleted_by: list[int]
    score: float


def _parse_obsoleted_by(raw: str) -> list[int]:
    if not raw:
        return []
    return [int(n) for n in raw.split(",") if n.strip()]


def retrieve(
    query: str,
    include_obsolete: bool = False,
    rfc_filter: list[int] | None = None,
    settings: Settings | None = None,
) -> list[RetrievedNode]:
    """Retrieve and rerank RFC chunks for a query.

    Returns up to `rerank_top_n` nodes, sorted by relevance.
    """
    s = settings or get_settings()

    emb = create_embedding(s)
    store = create_vector_store(s)

    collection_name = (
        s.chroma_collection if s.provider_vectordb.value == "chroma" else s.qdrant_collection
    )

    query_embedding = emb.get_text_embedding(query)

    filters: dict[str, Any] | None = None
    if not include_obsolete:
        filters = {"is_obsolete": False}

    raw_results = store.query(
        collection=collection_name,
        query_embedding=query_embedding,
        top_k=s.retrieval_top_k,
        filters=filters,
    )

    if rfc_filter:
        raw_results = [r for r in raw_results if r["metadata"].get("rfc_number") in rfc_filter]

    texts = [r["text"] for r in raw_results]

    try:
        reranker = create_reranker(s)
        reranked = reranker.rerank(query, texts, top_n=s.rerank_top_n)
        top_indices = [idx for idx, _ in reranked]
    except Exception as exc:
        logger.warning("Reranker unavailable (%s), using vector similarity scores", exc)
        top_indices = list(range(min(s.rerank_top_n, len(raw_results))))

    nodes: list[RetrievedNode] = []
    for rank, idx in enumerate(top_indices):
        if idx >= len(raw_results):
            continue
        r = raw_results[idx]
        meta = r["metadata"]
        nodes.append(
            RetrievedNode(
                id=r["id"],
                text=r["text"],
                rfc_number=meta.get("rfc_number", 0),
                rfc_title=meta.get("rfc_title", ""),
                section_number=meta.get("section_number", ""),
                section_title=meta.get("section_title", ""),
                is_obsolete=meta.get("is_obsolete", False),
                obsoleted_by=_parse_obsoleted_by(meta.get("obsoleted_by", "")),
                score=r.get("score", 0.0),
            )
        )

    return nodes
