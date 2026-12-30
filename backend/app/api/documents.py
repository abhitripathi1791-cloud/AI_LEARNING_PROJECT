import logging
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile

from backend.app.api.schemas import (
    DocumentQuestionRequest,
    DocumentQuestionResponse,
    DocumentResponse,
    SourceCitation,
)
from backend.app.services.chat import (
    ChatConfigurationError,
    ChatProviderError,
    OpenAIChatService,
)
from backend.app.services.document_store import DocumentRecord, DocumentStore
from backend.app.services.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingProviderError,
    OpenAIEmbeddingService,
)
from backend.app.services.rag import (
    DocumentNotFoundError,
    DocumentTooLargeError,
    RagService,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])

ALLOWED_EXTENSIONS = {".txt", ".md"}
MAX_UPLOAD_BYTES = 512 * 1024


def get_rag_service() -> RagService:
    return RagService(
        document_store=DocumentStore(),
        embedding_service=OpenAIEmbeddingService(),
        chat_service=OpenAIChatService(),
    )


def _document_response(record: DocumentRecord) -> DocumentResponse:
    return DocumentResponse(
        document_id=record.document_id,
        filename=record.filename,
        chunk_count=record.chunk_count,
        created_at=record.created_at,
    )


@router.post("", response_model=DocumentResponse, status_code=201)
def upload_document(
    file: UploadFile = File(...),
    rag_service: RagService = Depends(get_rag_service),
) -> DocumentResponse:
    raw_filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not raw_filename or raw_filename in {".", ".."}:
        raise HTTPException(status_code=400, detail="A valid filename is required.")
    if len(raw_filename) > 255:
        raise HTTPException(
            status_code=400,
            detail="Filename must be 255 characters or fewer.",
        )

    if Path(raw_filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Only UTF-8 .txt and .md documents are supported.",
        )

    original_content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(original_content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Document exceeds the {MAX_UPLOAD_BYTES // 1024} KiB upload limit.",
        )

    try:
        text = original_content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise HTTPException(
            status_code=422,
            detail="Document must contain valid UTF-8 text.",
        ) from error
    if not text.strip():
        raise HTTPException(status_code=422, detail="Document contains no text.")

    try:
        record = rag_service.index_document(raw_filename, original_content, text)
    except EmbeddingConfigurationError as error:
        logger.error("Document indexing unavailable: embedding configuration missing")
        raise HTTPException(status_code=503, detail=str(error)) from error
    except EmbeddingProviderError as error:
        logger.warning("Document indexing failed: embedding provider error")
        raise HTTPException(
            status_code=502,
            detail="The embedding provider could not index this document.",
        ) from error
    except DocumentTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error

    return _document_response(record)


@router.get("", response_model=list[DocumentResponse])
def list_documents(
    rag_service: RagService = Depends(get_rag_service),
) -> list[DocumentResponse]:
    return [
        _document_response(record)
        for record in rag_service.list_documents()
    ]


@router.delete("/{document_id}", status_code=204)
def delete_document(
    document_id: str,
    rag_service: RagService = Depends(get_rag_service),
) -> Response:
    if not rag_service.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    logger.info("Deleted document: document_id=%s", document_id)
    return Response(status_code=204)


@router.post(
    "/{document_id}/questions",
    response_model=DocumentQuestionResponse,
)
def ask_document_question(
    document_id: str,
    request: DocumentQuestionRequest,
    rag_service: RagService = Depends(get_rag_service),
) -> DocumentQuestionResponse:
    try:
        result = rag_service.answer_question(document_id, request.question)
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail="Document not found.") from error
    except (EmbeddingConfigurationError, ChatConfigurationError) as error:
        logger.error("Document question unavailable: provider configuration missing")
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (EmbeddingProviderError, ChatProviderError) as error:
        logger.warning("Document question failed: AI provider error")
        raise HTTPException(
            status_code=502,
            detail="The AI provider could not answer this document question.",
        ) from error

    sources = [
        SourceCitation(
            reference=f"[{index}]",
            filename=source.filename,
            chunk_index=source.chunk_index,
            score=round(source.score, 4),
            excerpt=source.content[:300],
        )
        for index, source in enumerate(result.sources, start=1)
    ]
    return DocumentQuestionResponse(answer=result.answer, sources=sources)
