"""Public chatbot route."""

import logging

from fastapi import APIRouter, Depends, HTTPException

from app.factories import get_chat_service
from api.v1.chat.schemas import ChatRequest, ChatResponse
from modules.chat.chat import ChatExecutionError, ChatService

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)


@router.post("", response_model=ChatResponse)
async def send_message(
    payload: ChatRequest,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Send a message to a chatbot using only the public chatbot_id."""
    try:
        return await service.send_message(payload)
    except ChatExecutionError as exc:
        if exc.status_code >= 500:
            logger.error(
                "Chat request failed with server error",
                extra={"code": exc.code, "chatbot_id": payload.chatbot_id, "status_code": exc.status_code},
            )
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message}) from exc
