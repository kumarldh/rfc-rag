"""Local (free) provider implementations: sentence-transformers, Ollama, ChromaDB."""

from __future__ import annotations

import os
from typing import Any

from src.providers.base import BaseEmbedding, BaseLLM, BaseReranker, BaseVectorStore


class LocalEmbedding(BaseEmbedding):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            # import os
            # import ssl
            # import urllib3
            # import requests
            # from huggingface_hub import configure_http_backend

            # os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            # os.environ["CURL_CA_BUNDLE"] = ""
            # os.environ["REQUESTS_CA_BUNDLE"] = ""
            # urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

            # def backend_factory() -> requests.Session:
            #     session = requests.Session()
            #     session.verify = False
            #     return session

            # configure_http_backend(backend_factory=backend_factory)

            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for local embeddings. "
                "Install with: uv sync --extra local"
            )
        self._model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._dimension = self._model.get_sentence_embedding_dimension()

    def get_text_embedding(self, text: str) -> list[float]:
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        embeddings = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        return embeddings.tolist()

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name


class LocalLLM(BaseLLM):
    def __init__(self, model_name: str = "llama3.2", base_url: str = "http://localhost:11434"):
        self._model_name = model_name
        self._base_url = base_url

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        import httpx

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        resp = httpx.post(
            f"{self._base_url}/api/chat",
            json={"model": self._model_name, "messages": messages, "stream": False},
            timeout=120.0,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    @property
    def model_name(self) -> str:
        return self._model_name


class LocalReranker(BaseReranker):
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for local reranker. "
                "Install with: uv sync --extra local"
            )
        self._model_name = model_name
        self._model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        texts: list[str],
        top_n: int = 5,
    ) -> list[tuple[int, float]]:
        pairs = [(query, text) for text in texts]
        scores = self._model.predict(pairs)
        indexed_scores = list(enumerate(scores.tolist()))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        return indexed_scores[:top_n]

    @property
    def model_name(self) -> str:
        return self._model_name


class ChromaVectorStore(BaseVectorStore):
    def __init__(self, persist_dir: str = "data/chroma_db"):
        try:
            import chromadb
        except ImportError:
            raise ImportError(
                "chromadb is required for local vector store. "
                "Install with: uv sync --extra local"
            )
        self._client = chromadb.PersistentClient(path=persist_dir)

    def create_collection(self, name: str, dimension: int) -> None:
        self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_nodes(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        col = self._client.get_collection(collection)
        batch_size = 500
        for i in range(0, len(ids), batch_size):
            end = min(i + batch_size, len(ids))
            col.upsert(
                ids=ids[i:end],
                embeddings=embeddings[i:end],
                documents=texts[i:end],
                metadatas=metadatas[i:end],
            )

    def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        col = self._client.get_collection(collection)
        where = None
        if filters:
            conditions = []
            for key, value in filters.items():
                conditions.append({key: {"$eq": value}})
            if len(conditions) == 1:
                where = conditions[0]
            else:
                where = {"$and": conditions}

        results = col.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        nodes = []
        for i in range(len(results["ids"][0])):
            nodes.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i],  # cosine distance -> similarity
            })
        return nodes

    def collection_count(self, collection: str) -> int:
        col = self._client.get_collection(collection)
        return col.count()

    def get_existing_ids(self, collection: str) -> set[str]:
        col = self._client.get_collection(collection)
        result = col.get(include=[])
        return set(result["ids"])

    def delete_collection(self, name: str) -> None:
        self._client.delete_collection(name)
