"""Tests for provider factory and base interfaces."""

import pytest

from src.config import Provider, Settings, VectorDBProvider
from src.providers.base import BaseEmbedding, BaseLLM, BaseReranker, BaseVectorStore


def _can_load_embedding():
    """Check if the sentence-transformers model is cached locally."""
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("all-MiniLM-L6-v2")
        return True
    except Exception:
        return False


needs_embedding_model = pytest.mark.skipif(
    not _can_load_embedding(),
    reason="sentence-transformers model not cached (HuggingFace may be blocked)",
)


class TestFactory:
    @needs_embedding_model
    def test_create_local_embedding(self):
        from src.providers.factory import create_embedding

        settings = Settings(provider_embeddings=Provider.LOCAL)
        emb = create_embedding(settings)
        assert isinstance(emb, BaseEmbedding)
        assert emb.model_name == "all-MiniLM-L6-v2"
        assert emb.dimension == 384

    @needs_embedding_model
    def test_create_local_embedding_produces_vectors(self):
        from src.providers.factory import create_embedding

        settings = Settings(provider_embeddings=Provider.LOCAL)
        emb = create_embedding(settings)
        vec = emb.get_text_embedding("test query about HTTP methods")
        assert len(vec) == 384
        assert all(isinstance(v, float) for v in vec)

    @needs_embedding_model
    def test_create_local_embedding_batch(self):
        from src.providers.factory import create_embedding

        settings = Settings(provider_embeddings=Provider.LOCAL)
        emb = create_embedding(settings)
        vecs = emb.get_text_embeddings(["hello", "world"])
        assert len(vecs) == 2
        assert len(vecs[0]) == 384

    def test_create_chroma_vector_store(self, tmp_path):
        from src.providers.factory import create_vector_store

        settings = Settings(
            provider_vectordb=VectorDBProvider.CHROMA,
            chroma_persist_dir=str(tmp_path / "chroma_test"),
        )
        store = create_vector_store(settings)
        assert isinstance(store, BaseVectorStore)

    def test_chroma_basic_operations(self, tmp_path):
        from src.providers.factory import create_vector_store

        settings = Settings(
            provider_vectordb=VectorDBProvider.CHROMA,
            chroma_persist_dir=str(tmp_path / "chroma_ops"),
        )
        store = create_vector_store(settings)
        dim = 4

        store.create_collection("test_col", dim)
        assert store.collection_count("test_col") == 0

        store.add_nodes(
            collection="test_col",
            ids=["id1", "id2", "id3"],
            embeddings=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            texts=["HTTP GET method", "OAuth 2.0 token", "TLS handshake"],
            metadatas=[
                {"rfc_number": 9110, "is_obsolete": False},
                {"rfc_number": 6749, "is_obsolete": False},
                {"rfc_number": 8446, "is_obsolete": False},
            ],
        )
        assert store.collection_count("test_col") == 3

        results = store.query("test_col", [1.0, 0.0, 0.0, 0.0], top_k=2)
        assert len(results) == 2
        assert all("text" in r for r in results)
        assert all("metadata" in r for r in results)
        assert results[0]["id"] == "id1"

        store.delete_collection("test_col")

    def test_chroma_query_with_filter(self, tmp_path):
        from src.providers.factory import create_vector_store

        settings = Settings(
            provider_vectordb=VectorDBProvider.CHROMA,
            chroma_persist_dir=str(tmp_path / "chroma_filter"),
        )
        store = create_vector_store(settings)
        dim = 4

        store.create_collection("filter_col", dim)
        store.add_nodes(
            collection="filter_col",
            ids=["old", "new"],
            embeddings=[[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0]],
            texts=["old HTTP method", "new HTTP method"],
            metadatas=[
                {"rfc_number": 7230, "is_obsolete": True},
                {"rfc_number": 9110, "is_obsolete": False},
            ],
        )

        results = store.query(
            "filter_col", [1.0, 0.0, 0.0, 0.0], top_k=10, filters={"is_obsolete": False}
        )
        assert len(results) == 1
        assert results[0]["metadata"]["rfc_number"] == 9110

        store.delete_collection("filter_col")

    def test_chroma_upsert_idempotent(self, tmp_path):
        from src.providers.factory import create_vector_store

        settings = Settings(
            provider_vectordb=VectorDBProvider.CHROMA,
            chroma_persist_dir=str(tmp_path / "chroma_upsert"),
        )
        store = create_vector_store(settings)
        store.create_collection("upsert_col", 4)

        for _ in range(3):
            store.add_nodes(
                collection="upsert_col",
                ids=["id1"],
                embeddings=[[1.0, 0.0, 0.0, 0.0]],
                texts=["same doc"],
                metadatas=[{"rfc_number": 9110, "is_obsolete": False}],
            )
        assert store.collection_count("upsert_col") == 1

        store.delete_collection("upsert_col")

    def test_bedrock_embedding_needs_boto3(self):
        settings = Settings(provider_embeddings=Provider.BEDROCK)
        try:
            from src.providers.factory import create_embedding

            create_embedding(settings)
        except ImportError as e:
            assert "boto3" in str(e)

    def test_qdrant_not_implemented(self):
        settings = Settings(provider_vectordb=VectorDBProvider.QDRANT)
        from src.providers.factory import create_vector_store

        with pytest.raises(NotImplementedError):
            create_vector_store(settings)

    def test_local_llm_factory(self):
        from src.providers.factory import create_llm
        from src.providers.local import LocalLLM

        settings = Settings(provider_llm=Provider.LOCAL)
        llm = create_llm(settings)
        assert isinstance(llm, LocalLLM)
        assert llm.model_name == "llama3.2"

    def test_factory_provider_selection(self):
        from src.providers.factory import create_llm
        from src.providers.local import LocalLLM

        settings = Settings(provider_llm=Provider.LOCAL, local_llm_model="mistral")
        llm = create_llm(settings)
        assert isinstance(llm, LocalLLM)
        assert llm.model_name == "mistral"
