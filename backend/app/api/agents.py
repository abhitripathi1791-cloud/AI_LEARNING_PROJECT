import logging

from fastapi import APIRouter, Depends, HTTPException

from backend.app.api.documents import get_rag_service
from backend.app.api.schemas import (
    AgentTaskRequest,
    AgentTaskResponse,
    AgentToolTrace,
    SourceCitation,
)
from backend.app.services.agent import (
    AgentConfigurationError,
    AgentExecutionError,
    AgentModelClient,
    AgentProviderError,
    DocumentResearchAgent,
    OpenAIAgentModelClient,
)
from backend.app.services.chat import (
    ChatConfigurationError,
)
from backend.app.services.document_store import RetrievedChunk
from backend.app.services.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingProviderError,
)
from backend.app.services.rag import DocumentNotFoundError, RagService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agent", tags=["agents"])


def get_agent_model_client() -> AgentModelClient:
    return OpenAIAgentModelClient()


def get_document_agent(
    rag_service: RagService = Depends(get_rag_service),
    model_client: AgentModelClient = Depends(get_agent_model_client),
) -> DocumentResearchAgent:
    return DocumentResearchAgent(rag_service, model_client)


def _sources_from_chunks(
    chunks: list[tuple[str, RetrievedChunk]],
) -> list[SourceCitation]:
    return [
        SourceCitation(
            reference=reference,
            filename=chunk.filename,
            chunk_index=chunk.chunk_index,
            score=round(chunk.score, 4),
            excerpt=chunk.content[:300],
        )
        for reference, chunk in chunks
    ]


@router.post("/tasks", response_model=AgentTaskResponse)
def run_document_agent(
    request: AgentTaskRequest,
    agent: DocumentResearchAgent = Depends(get_document_agent),
) -> AgentTaskResponse:
    try:
        result = agent.run(request.document_id, request.task)
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail="Document not found.") from error
    except (
        AgentConfigurationError,
        ChatConfigurationError,
        EmbeddingConfigurationError,
    ) as error:
        logger.error("Document agent unavailable: provider configuration missing")
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (
        AgentExecutionError,
        AgentProviderError,
        EmbeddingProviderError,
    ) as error:
        logger.warning("Document agent task failed: %s", type(error).__name__)
        raise HTTPException(
            status_code=502,
            detail="The document agent could not complete this task.",
        ) from error

    return AgentTaskResponse(
        answer=result.answer,
        sources=_sources_from_chunks(
            [(source.reference, source.chunk) for source in result.sources]
        ),
        trace=[
            AgentToolTrace(
                step=step.step,
                tool_name=step.tool_name,
                result_count=step.result_count,
            )
            for step in result.trace
        ],
    )
