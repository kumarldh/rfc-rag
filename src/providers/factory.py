"""Factory for creating provider instances based on configuration."""

from __future__ import annotations

from src.config import Provider, Settings, VectorDBProvider, get_settings
from src.providers.base import BaseEmbedding, BaseLLM, BaseReranker, BaseVectorStore


def _aws_kwargs(s: Settings) -> dict:
    return {
        "region": s.aws_region,
        "access_key_id": s.aws_access_key_id,
        "secret_access_key": s.aws_secret_access_key,
        "profile": s.aws_profile,
    }


def create_embedding(settings: Settings | None = None) -> BaseEmbedding:
    s = settings or get_settings()
    if s.provider_embeddings == Provider.BEDROCK:
        from src.providers.bedrock import BedrockEmbedding

        return BedrockEmbedding(
            model_id=s.bedrock_embedding_model,
            dim=s.bedrock_embedding_dim,
            **_aws_kwargs(s),
        )
    from src.providers.local import LocalEmbedding

    return LocalEmbedding(model_name=s.local_embedding_model)


def create_llm(settings: Settings | None = None) -> BaseLLM:
    s = settings or get_settings()
    if s.provider_llm == Provider.BEDROCK:
        from src.providers.bedrock import BedrockLLM

        return BedrockLLM(
            model_id=s.bedrock_llm_model,
            **_aws_kwargs(s),
        )
    from src.providers.local import LocalLLM

    return LocalLLM(model_name=s.local_llm_model, base_url=s.ollama_base_url)


def create_reranker(settings: Settings | None = None) -> BaseReranker:
    s = settings or get_settings()
    if s.provider_reranker == Provider.BEDROCK:
        from src.providers.bedrock import BedrockReranker

        return BedrockReranker(
            model_id=s.bedrock_reranker_model,
            **_aws_kwargs(s),
        )
    from src.providers.local import LocalReranker

    return LocalReranker(model_name=s.local_reranker_model)


def create_vector_store(settings: Settings | None = None) -> BaseVectorStore:
    s = settings or get_settings()
    if s.provider_vectordb == VectorDBProvider.QDRANT:
        raise NotImplementedError(
            "Qdrant provider not yet implemented. Use chroma (default) for now."
        )
    from src.providers.local import ChromaVectorStore

    return ChromaVectorStore(persist_dir=s.chroma_persist_dir)
