"""Request-scoped service factories for API dependency injection."""

import logging

from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from app.dependencies import get_db_session
from infrastructure.database.upload_repository import UploadRepository
from infrastructure.llm.factory import ChatModelFactory
from infrastructure.storage.adapters import BackblazeStorageAdapter
from infrastructure.storage.base import ObjectStorage
from modules.chat.chat import ChatService
from infrastructure.messaging.celery_dispatcher import get_celery_dispatcher
from modules.chatbots.training import JobDispatcher, TrainingService, TrainingWorkerCoordinator
from modules.chatbots.uploads import UploadService
from modules.embeddings import EmbeddingProviderRegistry
from modules.retrieval.hybrid import HybridRetriever
from modules.vector_store.adapters import QdrantVectorStore
from shared.config.config import settings
from shared.exceptions.exceptions import ConfigurationError

logger = logging.getLogger(__name__)


def get_object_storage() -> ObjectStorage:
    """Build the configured object-storage adapter."""
    try:
        return BackblazeStorageAdapter()
    except ConfigurationError as exc:
        logger.exception("Object storage is not configured")
        raise HTTPException(
            status_code=503,
            detail={"code": "storage_not_configured", "message": "Object storage is not configured"},
        ) from exc


def get_upload_service(
    session: Session = Depends(get_db_session),
    storage: ObjectStorage = Depends(get_object_storage),
) -> UploadService:
    """Build a request-scoped upload service."""
    return UploadService(UploadRepository(session), storage)


def get_job_dispatcher() -> JobDispatcher:
    """Celery producer that hands jobs to the Celery server through Redis."""
    return get_celery_dispatcher()


def get_training_service(dispatcher: JobDispatcher = Depends(get_job_dispatcher)) -> TrainingService:
    """Build a training service that queues jobs and sends them to the Celery server."""
    return TrainingService(dispatcher)


def get_training_worker_coordinator() -> TrainingWorkerCoordinator:
    """Apply progress reported by the Celery server to the database."""
    return TrainingWorkerCoordinator()


def get_chat_service(session: Session = Depends(get_db_session)) -> ChatService:
    """Build the public chatbot service with configured embeddings, vectors, and LLM."""
    try:
        embeddings = EmbeddingProviderRegistry().default(
            config=settings,
            provider_name=settings.EMBEDDING_PROVIDER,
            model=settings.VLLM_EMBEDDING_MODEL,
            base_url=settings.VLLM_API_URL,
            timeout=settings.VLLM_API_TIMEOUT_SECONDS,
            dimensions=settings.QDRANT_VECTOR_SIZE,
        )
        return ChatService(
            session=session,
            retriever=HybridRetriever(
                embeddings,
                QdrantVectorStore(),
                prefetch_limit=settings.CHAT_HYBRID_PREFETCH_LIMIT,
            ),
            chat_model=ChatModelFactory.create(settings),
        )
    except Exception as exc:
        logger.exception("Chat service could not be configured")
        raise HTTPException(
            status_code=503,
            detail={"code": "chat_not_configured", "message": "Chat service is not configured"},
        ) from exc
