import logging
import os
from collections.abc import Sequence
from typing import Protocol

from openai import OpenAI, OpenAIError

from backend.app.core.settings import (
    OPENAI_MAX_RETRIES,
    OPENAI_REQUEST_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)

EMBEDDING_BATCH_SIZE = 64


class EmbeddingConfigurationError(RuntimeError):
    pass


class EmbeddingProviderError(RuntimeError):
    pass


class EmbeddingService(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class OpenAIEmbeddingService:
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.error("OpenAI embeddings unavailable: API key is not configured")
            raise EmbeddingConfigurationError(
                "OPENAI_API_KEY is not set. Configure it in the API environment."
            )

        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        embeddings: list[list[float]] = []
        try:
            with OpenAI(
                api_key=api_key,
                timeout=OPENAI_REQUEST_TIMEOUT_SECONDS,
                max_retries=OPENAI_MAX_RETRIES,
            ) as client:
                for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
                    batch = texts[start : start + EMBEDDING_BATCH_SIZE]
                    response = client.embeddings.create(model=model, input=list(batch))
                    ordered = sorted(response.data, key=lambda item: item.index)
                    if len(ordered) != len(batch):
                        raise EmbeddingProviderError(
                            "OpenAI returned an unexpected number of embeddings."
                        )
                    embeddings.extend(item.embedding for item in ordered)
        except OpenAIError as error:
            logger.error(
                "OpenAI embedding request failed: model=%s error_type=%s "
                "status_code=%s request_id=%s",
                model,
                type(error).__name__,
                getattr(error, "status_code", None),
                getattr(error, "request_id", None),
            )
            raise EmbeddingProviderError("The OpenAI embedding request failed.") from error

        return embeddings
