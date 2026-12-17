"""Tests for incremental, user-scoped chatbot training records."""

from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from shared.schemas.models import TenantContext
from infrastructure.database.training_models import ChatbotDocumentRecord, ChatbotRecord, TrainingJobDocumentRecord, TrainingJobRecord
from infrastructure.database.training_repository import TrainingRepository, TrainingRepositoryError
from infrastructure.database.upload_models import Base, UploadRecord


@pytest.fixture

def training_repository():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine, expire_on_commit=False)
    yield TrainingRepository(session), session
    session.close()
    engine.dispose()


def _upload(session: Session, *, upload_id: str, user_id: str, tenant_id: str) -> UploadRecord:
    record = UploadRecord(
        id=upload_id,
        tenant_id=tenant_id,
        user_id=user_id,
        source_type="file",
        filename=f"{upload_id}.txt",
        content_type="text/plain",
        size_bytes=10,
        storage_key=f"tenants/{tenant_id}/uploads/{upload_id}",
        status="completed",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    session.add(record)
    session.commit()
    return record


def test_first_training_queues_all_owner_uploads_and_creates_chatbot(training_repository):
    repository, session = training_repository
    context = TenantContext("tenant-user-1", "user-1", ("provider",))
    _upload(session, upload_id="upload-1", user_id="user-1", tenant_id="tenant-user-1")
    _upload(session, upload_id="upload-2", user_id="user-1", tenant_id="tenant-user-1")
    _upload(session, upload_id="other-upload", user_id="user-2", tenant_id="tenant-user-2")

    job, job_document_ids = repository.create_job(
        context,
        chatbot_id="chatbot-1",
        role="provider",
        strategy_config={"strategy": "recursive", "chunk_size": None, "overlap": None},
    )

    assert job.status == "queued"
    assert job.total_documents == 2
    assert len(job_document_ids) == 2
    assert session.get(ChatbotRecord, "chatbot-1").user_id == "user-1"
    assert {item.upload_id for item in session.query(TrainingJobDocumentRecord).filter_by(job_id=job.id)} == {
        "upload-1",
        "upload-2",
    }


def test_repeat_training_skips_already_completed_uploads(training_repository):
    repository, session = training_repository
    context = TenantContext("tenant-user-1", "user-1", ("admin",))
    _upload(session, upload_id="upload-1", user_id="user-1", tenant_id="tenant-user-1")
    job, _ = repository.create_job(
        context,
        chatbot_id="chatbot-1",
        role="admin",
        strategy_config={"strategy": "recursive"},
    )
    chatbot_document = session.query(ChatbotDocumentRecord).filter_by(chatbot_id="chatbot-1").one()
    chatbot_document.status = "completed"
    session.commit()

    with pytest.raises(TrainingRepositoryError) as error:
        repository.create_job(
            context,
            chatbot_id="chatbot-1",
            role="admin",
            strategy_config={"strategy": "recursive"},
        )
    assert error.value.code == "no_new_documents"
    assert session.get(TrainingJobRecord, job.id) is not None


def test_chatbot_cannot_be_claimed_by_another_user(training_repository):
    repository, session = training_repository
    owner = TenantContext("tenant-user-1", "user-1", ("admin",))
    _upload(session, upload_id="upload-1", user_id="user-1", tenant_id="tenant-user-1")
    repository.create_job(owner, chatbot_id="chatbot-1", role="admin", strategy_config={"strategy": "recursive"})

    other_user = TenantContext("tenant-user-2", "user-2", ("admin",))
    with pytest.raises(TrainingRepositoryError) as error:
        repository.create_job(other_user, chatbot_id="chatbot-1", role="admin", strategy_config={"strategy": "recursive"})
    assert error.value.code == "chatbot_forbidden"


def test_auto_chatbot_id_created_then_reused_for_same_user(training_repository):
    repository, session = training_repository
    context = TenantContext("tenant-user-1", "user-1", ("provider",))
    _upload(session, upload_id="upload-1", user_id="user-1", tenant_id="tenant-user-1")

    first_job, _ = repository.create_job(
        context,
        role="provider",
        strategy_config={"strategy": "recursive"},
    )
    chatbot_id = first_job.chatbot_id
    assert session.get(ChatbotRecord, chatbot_id) is not None

    chatbot_document = session.query(ChatbotDocumentRecord).filter_by(chatbot_id=chatbot_id).one()
    chatbot_document.status = "completed"
    session.commit()
    _upload(session, upload_id="upload-2", user_id="user-1", tenant_id="tenant-user-1")

    second_job, _ = repository.create_job(
        context,
        role="provider",
        strategy_config={"strategy": "recursive"},
    )
    assert second_job.chatbot_id == chatbot_id
    assert second_job.total_documents == 1
