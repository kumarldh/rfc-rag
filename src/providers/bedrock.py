"""AWS Bedrock provider implementations: Titan Embed, Claude, Cohere Rerank."""

from __future__ import annotations

import json
from typing import Any
from unittest import result

from tenacity import retry, stop_after_attempt, wait_exponential

from src.providers.base import BaseEmbedding, BaseLLM, BaseReranker


def _get_bedrock_client(
    region: str = "us-east-1",
    access_key_id: str | None = None,
    secret_access_key: str | None = None,
    profile: str | None = None,
):
    try:
        import boto3
    except ImportError:
        raise ImportError(
            "boto3 is required for Bedrock providers. "
            "Install with: uv sync --extra bedrock"
        )
    session_kwargs: dict = {"region_name": region}
    if profile:
        session_kwargs["profile_name"] = profile
    if access_key_id and secret_access_key:
        session_kwargs["aws_access_key_id"] = access_key_id
        session_kwargs["aws_secret_access_key"] = secret_access_key
    session = boto3.Session(**session_kwargs)
    return session.client("bedrock-runtime")


class BedrockEmbedding(BaseEmbedding):
    def __init__(
        self,
        model_id: str = "amazon.titan-embed-text-v2:0",
        region: str = "us-east-1",
        dim: int = 1024,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        profile: str | None = None,
    ):
        self._model_id = model_id
        self._dim = dim
        self._client = _get_bedrock_client(region, access_key_id, secret_access_key, profile)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    def _invoke(self, text: str) -> list[float]:
        body = json.dumps({"inputText": text, "dimensions": self._dim, "normalize": True})
        resp = self._client.invoke_model(modelId=self._model_id, body=body)
        result = json.loads(resp["body"].read())
        return result["embedding"]

    def get_text_embedding(self, text: str) -> list[float]:
        return self._invoke(text)

    def get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return [self._invoke(t) for t in texts]

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_id


class BedrockLLM(BaseLLM):
    def __init__(
        self,
        model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0",
        region: str = "us-east-1",
        max_tokens: int = 4096,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        profile: str | None = None,
    ):
        self._model_id = model_id
        self._region = region
        self._max_tokens = max_tokens
        self._client = _get_bedrock_client(region, access_key_id, secret_access_key, profile)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        body: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": self._max_tokens,
            "messages": messages,
        }
        if system_prompt:
            body["system"] = system_prompt

        resp = self._client.invoke_model(
            modelId=self._model_id,
            body=json.dumps(body),
        )
        result = json.loads(resp["body"].read())
        return result["choices"][0]["message"]["content"]

    @property
    def model_name(self) -> str:
        return self._model_id


class BedrockReranker(BaseReranker):
    def __init__(
        self,
        # Bhai pata nahi RBI and AISPL ka locha hai, not using cohere
        # model_id: str = "cohere.rerank-v3-5:0",
        model_id: str = "amazon.rerank-v1:0",
        region: str = "us-east-1",
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        profile: str | None = None,
    ):
        self._model_id = model_id
        self._client = _get_bedrock_client(region, access_key_id, secret_access_key, profile)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    def rerank(
        self,
        query: str,
        texts: list[str],
        top_n: int = 5,
    ) -> list[tuple[int, float]]:
        body = json.dumps({
            "query": query,
            "documents": texts,
            "top_n": top_n,
        })
        resp = self._client.invoke_model(modelId=self._model_id, body=body)
        result = json.loads(resp["body"].read())
        return [(r["index"], r["relevance_score"]) for r in result["results"]]

    @property
    def model_name(self) -> str:
        return self._model_id
