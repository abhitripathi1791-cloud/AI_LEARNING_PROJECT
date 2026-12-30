import logging
import os
from collections.abc import Sequence
from time import perf_counter
from typing import Protocol

from openai import OpenAI, OpenAIError

from backend.app.api.schemas import ChatMessage
from backend.app.core.settings import (
    OPENAI_MAX_RETRIES,
    OPENAI_REQUEST_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)


class ChatConfigurationError(RuntimeError):
    pass


class ChatProviderError(RuntimeError):
    pass


class ChatService(Protocol):
    def reply(
        self, messages: Sequence[ChatMessage], system_prompt: str | None = None
    ) -> str: ...


class OpenAIChatService:
    def reply(
        self, messages: Sequence[ChatMessage], system_prompt: str | None = None
    ) -> str:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.error("OpenAI chat unavailable: OPENAI_API_KEY is not configured")
            raise ChatConfigurationError(
                "OPENAI_API_KEY is not set. Configure it in the API environment."
            )

        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        started_at = perf_counter()
        logger.info(
            "OpenAI chat request started: model=%s message_count=%d",
            model,
            len(messages),
        )
        try:
            provider_messages = []
            if system_prompt:
                provider_messages.append(
                    {"role": "system", "content": system_prompt}
                )
            provider_messages.extend(
                {"role": message.role, "content": message.content}
                for message in messages
            )
            with OpenAI(
                api_key=api_key,
                timeout=OPENAI_REQUEST_TIMEOUT_SECONDS,
                max_retries=OPENAI_MAX_RETRIES,
            ) as client:
                completion = client.chat.completions.create(
                    model=model,
                    messages=provider_messages,
                    max_completion_tokens=500,
                )
        except OpenAIError as error:
            logger.error(
                "OpenAI chat request failed: model=%s error_type=%s "
                "status_code=%s request_id=%s",
                model,
                type(error).__name__,
                getattr(error, "status_code", None),
                getattr(error, "request_id", None),
            )
            raise ChatProviderError("The OpenAI request failed.") from error

        elapsed_ms = round((perf_counter() - started_at) * 1000)
        logger.info(
            "OpenAI chat request completed: model=%s elapsed_ms=%d",
            model,
            elapsed_ms,
        )
        if not completion.choices:
            logger.warning("OpenAI returned no chat completion: model=%s", model)
            raise ChatProviderError("OpenAI returned no chat completion.")

        reply = completion.choices[0].message.content
        if not reply:
            logger.warning("OpenAI returned an empty chat reply: model=%s", model)
            raise ChatProviderError("OpenAI returned an empty reply.")
        return reply
