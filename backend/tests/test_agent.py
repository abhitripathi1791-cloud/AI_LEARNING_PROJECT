from collections import deque
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.api.agents import get_agent_model_client
from backend.app.api.documents import get_rag_service
from backend.app.main import app
from backend.app.services.agent import (
    AgentExecutionError,
    AgentModelResponse,
    AgentToolCall,
    DocumentResearchAgent,
)
from backend.app.api.schemas import ChatMessage
from backend.app.services.document_store import DocumentStore
from backend.app.services.rag import RagService


class KeywordEmbeddingService:
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [
            [1.0, 0.0] if "cat" in text.casefold() else [0.0, 1.0]
            for text in texts
        ]


class StubChatService:
    def reply(
        self, messages: Sequence[ChatMessage], system_prompt: str | None = None
    ) -> str:
        return "unused by document agent"


class ScriptedAgentModel:
    def __init__(self, *responses: AgentModelResponse) -> None:
        self.responses = deque(responses)
        self.calls: list[tuple[list[dict[str, object]], str]] = []

    def complete(
        self,
        messages: list[dict[str, object]],
        tool_choice: str,
    ) -> AgentModelResponse:
        self.calls.append((messages, tool_choice))
        if not self.responses:
            raise AssertionError("Unexpected additional agent model call.")
        return self.responses.popleft()


def _search_response(arguments: str) -> AgentModelResponse:
    return AgentModelResponse(
        content=None,
        tool_calls=[
            AgentToolCall(
                call_id="search-call-1",
                name="search_document",
                arguments=arguments,
            )
        ],
        finish_reason="tool_calls",
    )


@pytest.fixture
def agent_environment(
    tmp_path: Path,
) -> Iterator[tuple[TestClient, ScriptedAgentModel]]:
    document_store = DocumentStore(
        tmp_path / "agent.sqlite3",
        tmp_path / "uploads",
    )
    rag_service = RagService(
        document_store=document_store,
        embedding_service=KeywordEmbeddingService(),
        chat_service=StubChatService(),
    )
    model = ScriptedAgentModel(
        _search_response('{"query":"cat food"}'),
        AgentModelResponse(
            content="The document says cats need food and water [1].",
            tool_calls=[],
            finish_reason="stop",
        ),
    )
    app.dependency_overrides[get_rag_service] = lambda: rag_service
    app.dependency_overrides[get_agent_model_client] = lambda: model
    with TestClient(app) as client:
        yield client, model
    app.dependency_overrides.clear()


def test_agent_searches_one_document_and_returns_citations(
    agent_environment: tuple[TestClient, ScriptedAgentModel],
) -> None:
    client, model = agent_environment
    upload = client.post(
        "/documents",
        files={
            "file": (
                "cat-care.txt",
                b"Cats need clean water and daily food.",
                "text/plain",
            )
        },
    )
    assert upload.status_code == 201
    document_id = upload.json()["document_id"]

    response = client.post(
        "/agent/tasks",
        json={
            "document_id": document_id,
            "task": "Summarize what cats need.",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["answer"] == "The document says cats need food and water [1]."
    assert result["sources"][0]["reference"] == "[1]"
    assert result["sources"][0]["filename"] == "cat-care.txt"
    assert result["trace"] == [
        {
            "step": 1,
            "tool_name": "search_document",
            "result_count": 1,
        }
    ]
    assert model.calls[0][1] == "required"
    assert model.calls[1][1] == "auto"
    tool_messages = [
        message
        for message in model.calls[1][0]
        if message.get("role") == "tool"
    ]
    assert len(tool_messages) == 1
    assert "Cats need clean water" in str(tool_messages[0]["content"])


def test_agent_rejects_unapproved_tools_and_extra_arguments(
    tmp_path: Path,
) -> None:
    document_store = DocumentStore(tmp_path / "agent.sqlite3", tmp_path / "uploads")
    rag_service = RagService(
        document_store,
        KeywordEmbeddingService(),
        StubChatService(),
    )
    document = rag_service.index_document(
        "facts.txt",
        b"Cats need clean water and daily food.",
        "Cats need clean water and daily food.",
    )

    for name, arguments in [
        ("run_shell", '{"query":"anything"}'),
        ("search_document", '{"query":"cats","document_id":"other-doc"}'),
    ]:
        response = AgentModelResponse(
            content=None,
            tool_calls=[AgentToolCall("unsafe-call", name, arguments)],
            finish_reason="tool_calls",
        )
        agent = DocumentResearchAgent(rag_service, ScriptedAgentModel(response))

        with pytest.raises(AgentExecutionError):
            agent.run(document.document_id, "Summarize the document.")


def test_agent_passes_low_similarity_candidates_to_model(tmp_path: Path) -> None:
    document_store = DocumentStore(tmp_path / "agent.sqlite3", tmp_path / "uploads")
    rag_service = RagService(
        document_store,
        KeywordEmbeddingService(),
        StubChatService(),
    )
    document = rag_service.index_document(
        "facts.txt",
        b"Cats need clean water and daily food.",
        "Cats need clean water and daily food.",
    )
    model = ScriptedAgentModel(
        _search_response('{"query":"Mars"}'),
        AgentModelResponse(
            content="The document does not contain relevant information about Mars.",
            tool_calls=[],
            finish_reason="stop",
        ),
    )

    result = DocumentResearchAgent(rag_service, model).run(
        document.document_id,
        "Find information about Mars.",
    )

    assert result.trace[0].result_count == 1
    assert result.sources[0].chunk.content == "Cats need clean water and daily food."
