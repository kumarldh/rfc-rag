from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Provider(str, Enum):
    LOCAL = "local"
    BEDROCK = "bedrock"


class VectorDBProvider(str, Enum):
    CHROMA = "chroma"
    QDRANT = "qdrant"


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RFC_DIR = DATA_DIR / "rfcs"
EVAL_DIR = DATA_DIR / "eval"
CHROMA_DIR = DATA_DIR / "chroma_db"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Provider selection ---
    provider_embeddings: Provider = Provider.LOCAL
    provider_llm: Provider = Provider.LOCAL
    provider_reranker: Provider = Provider.LOCAL
    provider_vectordb: VectorDBProvider = VectorDBProvider.CHROMA

    # Local settings assume Ollama has been set up with the specified models. 
    # Bedrock settings assume AWS credentials are configured in the environment or via a profile.
    # --- Local model names ---
    local_embedding_model: str = "all-MiniLM-L6-v2"
    local_embedding_dim: int = 384
    local_llm_model: str = "llama3.2"
    local_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ollama_base_url: str = "http://localhost:11434"

    # --- Bedrock / AWS ---
    bedrock_embedding_model: str = "amazon.titan-embed-text-v2:0"
    bedrock_embedding_dim: int = 1024
    bedrock_llm_model: str = "global.amazon.ergo-1.0"
    bedrock_reranker_model: str = "amazon.rerank-v1:0"
    aws_region: str = "us-west-2"
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_profile: str | None = None

    # --- Vector DB ---
    chroma_collection: str = "rfc_hybrid_v1"
    chroma_persist_dir: str = str(CHROMA_DIR)
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "rfc_hybrid_v1"

    # --- Retrieval ---
    retrieval_top_k: int = 20
    rerank_top_n: int = 5
    chunk_max_tokens: int = 1500

    # --- Auth ---
    auth_username: str = "admin"
    auth_password_hash: str = ""
    session_secret: str = "my-super-secret-session-key-😈"

    # --- Paths ---
    rfc_dir: str = str(RFC_DIR)
    eval_dir: str = str(EVAL_DIR)

    @property
    def embedding_dim(self) -> int:
        if self.provider_embeddings == Provider.BEDROCK:
            return self.bedrock_embedding_dim
        return self.local_embedding_dim

    @property
    def embedding_model_name(self) -> str:
        if self.provider_embeddings == Provider.BEDROCK:
            return self.bedrock_embedding_model
        return self.local_embedding_model

    @property
    def llm_model_name(self) -> str:
        if self.provider_llm == Provider.BEDROCK:
            return self.bedrock_llm_model
        return self.local_llm_model


def get_settings() -> Settings:
    return Settings()
