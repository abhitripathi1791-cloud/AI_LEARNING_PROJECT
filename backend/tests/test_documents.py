from collections.abc import Sequence
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.api.documents import get_rag_service
from backend.app.api.schemas import ChatMessage
from backend.app.main import app
from backend.app.services.document_store import DocumentStore
from backend.app.services.rag import RagService, split_text


class KeywordEmbeddingService:
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [
            [1.0, 0.0]
            if "cat" in text.casefold()
            else [0.0, 1.0]
            for text in texts
        ]


class StubChatService:
    def __init__(self) -> None:
        self.system_prompt: str | None = None
        self.messages: list[ChatMessage] = []

    def reply(
        self, messages: Sequence[ChatMessage], system_prompt: str | None = None
    ) -> str:
        self.messages = list(messages)
        self.system_prompt = system_prompt
        return "Cats need clean water and food. [1]"


@pytest.fixture
def rag_client(
    tmp_path: Path,
) -> Iterator[tuple[TestClient, DocumentStore, StubChatService, Path, Path]]:
    database_path = tmp_path / "rag.sqlite3"
    upload_directory = tmp_path / "uploads"
    document_store = DocumentStore(database_path, upload_directory)
    chat_service = StubChatService()
    rag_service = RagService(
        document_store=document_store,
        embedding_service=KeywordEmbeddingService(),
        chat_service=chat_service,
    )
    app.dependency_overrides[get_rag_service] = lambda: rag_service
    with TestClient(app) as client:
        yield client, chat_service, database_path, upload_directory
    app.dependency_overrides.clear()


def test_document_upload_question_citations_and_delete(rag_client) -> None:
    client, chat_service, database_path, upload_directory = rag_client
    original_content = b"Cats need clean water and daily food."

    upload = client.post(
        "/documents",
        files={"file": ("facts.txt", original_content, "text/plain")},
    )

    assert upload.status_code == 201
    document = upload.json()
    assert document["filename"] == "facts.txt"
    assert document["chunk_count"] == 1
    stored_file = upload_directory / f"{document['document_id']}.txt"
    assert stored_file.read_bytes() == original_content

    question = client.post(
        f"/documents/{document['document_id']}/questions",
        json={"question": "What do cats need?"},
    )

    assert question.status_code == 200
    assert question.json()["answer"] == "Cats need clean water and food. [1]"
    assert question.json()["sources"][0]["reference"] == "[1]"
    assert question.json()["sources"][0]["excerpt"] == (
        "Cats need clean water and daily food."
    )
    assert chat_service.system_prompt is not None
    assert "untrusted data" in chat_service.system_prompt

    persisted_store = DocumentStore(database_path, upload_directory)
    assert persisted_store.get_document(document["document_id"]) is not None
    assert client.delete(f"/documents/{document['document_id']}").status_code == 204
    assert not stored_file.exists()
    assert client.get("/documents").json() == []


def test_question_without_relevant_chunks_does_not_call_chat(rag_client) -> None:
    client, chat_service, _, _ = rag_client
    upload = client.post(
        "/documents",
        files={
            "file": (
                "facts.txt",
                b"Cats need clean water and daily food.",
                "text/plain",
            )
        },
    )
    document_id = upload.json()["document_id"]

    response = client.post(
        f"/documents/{document_id}/questions",
        json={"question": "Tell me about Mars"},
    )

    assert response.status_code == 200
    assert response.json()["sources"] == []
    assert "could not find relevant information" in response.json()["answer"]
    assert chat_service.messages == []


@pytest.mark.parametrize(
    ("filename", "content", "expected_status"),
    [
        ("report.pdf", b"not supported yet", 415),
        ("report.txt", b"\xff", 422),
        ("empty.md", b" \n\t", 422),
    ],
)
def test_document_upload_rejects_unsupported_or_invalid_files(
    rag_client, filename: str, content: bytes, expected_status: int
) -> None:
    client, *_ = rag_client

    response = client.post(
        "/documents",
        files={"file": (filename, content, "application/octet-stream")},
    )

    assert response.status_code == expected_status


def test_split_text_creates_overlapping_chunks() -> None:
    chunks = split_text("abcdefghijklmno", chunk_size=10, overlap=3)

    assert chunks == ["abcdefghij", "hijklmno"]
