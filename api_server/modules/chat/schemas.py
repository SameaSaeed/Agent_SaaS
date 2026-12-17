"""Chat domain request and response schemas."""

from pydantic import BaseModel, Field


class ChatSource(BaseModel):
    """One cited source returned by chatbot retrieval."""

    upload_id: str
    filename: str | None = None
    source_name: str | None = None
    score: float


class ChatRequest(BaseModel):
    """Request to send a message to a chatbot."""

    chatbot_id: str = Field(min_length=1, max_length=128)
    conversation_id: str | None = None
    message: str = Field(min_length=1, max_length=12000)


class ChatResponse(BaseModel):
    """Chat answer and source references."""

    conversation_id: str
    answer: str
    sources: list[ChatSource] = Field(default_factory=list)
