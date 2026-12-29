import logging
import os

from fastapi import APIRouter, Depends, HTTPException

from backend.app.api.schemas import ChatMessage, ChatRequest, ChatResponse
from backend.app.services.chat import (
    ChatConfigurationError,
    ChatProviderError,
    ChatService,
    OpenAIChatService,
)

router = APIRouter()
logger = logging.getLogger(__name__)
CHAT_LOG_CONTENT_LIMIT = 500


def get_chat_service() -> ChatService:
    return OpenAIChatService()


def _chat_content_logging_enabled() -> bool:
    return os.getenv("LOG_CHAT_CONTENT", "").strip().casefold() in {
        "1",
        "true",
        "yes",
    }


def _content_preview(content: str) -> str:
    if len(content) <= CHAT_LOG_CONTENT_LIMIT:
        return content
    return f"{content[:CHAT_LOG_CONTENT_LIMIT]}... [truncated]"


@router.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
def create_chat_reply(
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    logger.info("Chat request received: message_count=%d", len(request.messages))
    log_content = _chat_content_logging_enabled()
    if log_content:
        request_preview = [
            {"role": message.role, "content": _content_preview(message.content)}
            for message in request.messages
        ]
        logger.info("Chat request payload preview: messages=%s", request_preview)

    try:
        reply = chat_service.reply(request.messages)
    except ChatConfigurationError as error:
        logger.error("Chat request unavailable: provider configuration is missing")
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ChatProviderError as error:
        logger.warning("Chat request failed: returning HTTP 502")
        raise HTTPException(
            status_code=502,
            detail="The AI provider could not generate a reply. Please try again.",
        ) from error
    logger.info("Chat request completed successfully")
    response = ChatResponse(reply=reply)
    if log_content:
        logger.info("Chat response payload preview: reply=%s", _content_preview(reply))
    return response
