"""Abstract base interfaces for pluggable RAG providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence


class BaseEmbedding(ABC):
    @abstractmethod
    def get_text_embedding(self, text: str) -> list[float]:
        ...

    @abstractmethod
    def get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...


class BaseLLM(ABC):
    @abstractmethod
    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...


class BaseReranker(ABC):
    @abstractmethod
    def rerank(
        self,
        query: str,
        texts: list[str],
        top_n: int = 5,
    ) -> list[tuple[int, float]]:
        """Return list of (original_index, score) sorted by relevance."""
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...


class BaseVectorStore(ABC):
    @abstractmethod
    def create_collection(self, name: str, dimension: int) -> None:
        ...

    @abstractmethod
    def add_nodes(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        ...

    @abstractmethod
    def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return list of dicts with keys: id, text, metadata, score."""
        ...

    @abstractmethod
    def collection_count(self, collection: str) -> int:
        ...

    @abstractmethod
    def get_existing_ids(self, collection: str) -> set[str]:
        """Return all document IDs currently stored in the collection."""
        ...

    @abstractmethod
    def delete_collection(self, name: str) -> None:
        ...
