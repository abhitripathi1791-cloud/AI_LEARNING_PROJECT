from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)

    @field_validator("content")
    @classmethod
    def content_must_not_be_blank(cls, value: str) -> str:
        content = value.strip()
        if not content:
            raise ValueError("Message content cannot be blank.")
        return content


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def latest_message_must_be_from_user(self) -> "ChatRequest":
        if self.messages[-1].role != "user":
            raise ValueError("The latest message must be from the user.")
        return self


class ChatResponse(BaseModel):
    reply: str


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    created_at: datetime


class DocumentQuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("Question cannot be blank.")
        return question


class SourceCitation(BaseModel):
    reference: str
    filename: str
    chunk_index: int
    score: float
    excerpt: str


class DocumentQuestionResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]


class AgentTaskRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=36)
    task: str = Field(min_length=1, max_length=1000)

    @field_validator("document_id", "task")
    @classmethod
    def values_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("This value cannot be blank.")
        return normalized


class AgentToolTrace(BaseModel):
    step: int
    tool_name: str
    result_count: int


class AgentTaskResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]
    trace: list[AgentToolTrace]
