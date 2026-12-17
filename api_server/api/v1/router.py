"""Aggregate version 1 routers."""

from fastapi import APIRouter

from api.v1.chat.router import router as chat_router
from api.v1.chatbots.management import router as chatbot_management_router
from api.v1.chatbots.router import router as chatbots_router
from api.v1.conversations.router import router as conversations_router
from api.v1.dashboard.router import router as dashboard_router
from api.v1.failed_queries.router import router as failed_queries_router
from api.v1.health.router import router as health_router
from api.v1.upload.router import router as upload_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(dashboard_router)
api_router.include_router(chatbot_management_router)
api_router.include_router(chatbots_router)
api_router.include_router(failed_queries_router)
api_router.include_router(upload_router)
api_router.include_router(conversations_router)
api_router.include_router(chat_router)
