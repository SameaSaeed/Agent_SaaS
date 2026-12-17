"""Public chatbot retrieval and generation service."""

import logging
import uuid
from typing import Any

from starlette.concurrency import run_in_threadpool

from shared.schemas.models import ChatMessage, TenantContext
from infrastructure.llm.base import ChatModel, GenerationRequest
from modules.retrieval.base import RetrievedChunk, Retriever
from modules.chat.schemas import ChatRequest, ChatResponse, ChatSource
from shared.config.config import Settings, settings
from infrastructure.database.training_models import ChatbotRecord

logger = logging.getLogger(__name__)


class ChatExecutionError(Exception):
    """Raised when a public chatbot request fails with a safe API code."""

    def __init__(self, code: str, message: str, status_code: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class ChatService:
    """Retrieve a chatbot's own trained knowledge and answer the prompt."""

    def __init__(
        self,
        session: Any,
        retriever: Retriever,
        chat_model: ChatModel,
        config: Settings = settings,
    ) -> None:
        self._session = session
        self._retriever = retriever
        self._chat_model = chat_model
        self._config = config

    async def send_message(self, request: ChatRequest) -> ChatResponse:
        """Answer using only the specified chatbot's knowledge embeddings."""
        chatbot_id = request.chatbot_id
        chatbot = await run_in_threadpool(self._session.get, ChatbotRecord, chatbot_id)
        if chatbot is None:
            raise ChatExecutionError("chatbot_not_found", "Chatbot was not found", 404)
        if chatbot.status != "trained":
            raise ChatExecutionError("chatbot_not_ready", "Chatbot is not trained yet", 409)

        context = TenantContext(tenant_id=chatbot.tenant_id, user_id=chatbot.user_id, roles=(chatbot.role,))
        try:
            chunks = await self._retriever.retrieve(
                context,
                chatbot_id,
                request.message,
                top_k=self._config.CHAT_RETRIEVAL_TOP_K,
            )
        except Exception as exc:
            logger.exception("Chat retrieval failed", extra={"chatbot_id": chatbot_id})
            raise ChatExecutionError(
                "retrieval_unavailable",
                "Chatbot knowledge is temporarily unavailable",
                503,
            ) from exc

        selected = self._select_chunks(chunks)
        if not selected:
            return ChatResponse(
                conversation_id=request.conversation_id or str(uuid.uuid4()),
                answer="I couldn't find relevant information in this chatbot's knowledge base.",
                sources=[],
            )

        context_text = self._build_context(selected)
        try:
            generation_result = await self._chat_model.generate(
                GenerationRequest(
                    messages=(
                        ChatMessage(
                            role="system",
                            content=(
                                "Answer using only the supplied reference excerpts. Do not invent facts. "
                                "If the excerpts do not answer the question, say you could not find the answer in the knowledge base.\n\n"
                                f"Reference excerpts:\n{context_text}"
                            ),
                        ),
                        ChatMessage(role="user", content=request.message),
                    ),
                    metadata={"chatbot_id": chatbot_id, "retrieved_chunks": len(selected)},
                )
            )
        except Exception as exc:
            logger.exception("Chat generation failed", extra={"chatbot_id": chatbot_id})
            raise ChatExecutionError(
                "generation_unavailable",
                "Chatbot answer generation is temporarily unavailable",
                503,
            ) from exc

        return ChatResponse(
            conversation_id=request.conversation_id or str(uuid.uuid4()),
            answer=generation_result.message.content,
            sources=self._sources(selected),
        )

    def _select_chunks(self, chunks: tuple[RetrievedChunk, ...]) -> tuple[RetrievedChunk, ...]:
        """Bound retrieved chunk count to the configured context window."""
        selected: list[RetrievedChunk] = []
        used = 0
        seen: set[tuple[str, str, int]] = set()
        for chunk in chunks:
            content = chunk.content.strip()
            if not content:
                continue
            key = (chunk.document_id, str(chunk.metadata.get("source_name", "")), int(chunk.metadata.get("chunk_index", -1)))
            if key in seen:
                continue
            if used + len(content) > self._config.CHAT_CONTEXT_MAX_CHARS:
                continue
            selected.append(chunk)
            used += len(content)
            seen.add(key)
        return tuple(selected)

    @staticmethod
    def _build_context(chunks: tuple[RetrievedChunk, ...]) -> str:
        """Render source-labeled excerpts for the system prompt."""
        return "\n\n".join(
            f"[Source {index}] {chunk.metadata.get('source_name', chunk.document_id)}\n{chunk.content}"
            for index, chunk in enumerate(chunks, start=1)
        )

    @staticmethod
    def _sources(chunks: tuple[RetrievedChunk, ...]) -> list[ChatSource]:
        """Return concise source citations for the response."""
        unique: list[ChatSource] = []
        seen: set[tuple[str, str | None]] = set()
        for chunk in chunks:
            key = (chunk.document_id, chunk.metadata.get("source_name"))
            if key in seen:
                continue
            seen.add(key)
            unique.append(
                ChatSource(
                    upload_id=chunk.document_id,
                    filename=str(chunk.metadata.get("source_filename") or chunk.metadata.get("filename") or "document"),
                    source_name=str(chunk.metadata.get("source_name") or ""),
                    score=chunk.score,
                )
            )
        return unique
