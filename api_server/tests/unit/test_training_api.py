"""API tests for queuing and reading training jobs."""

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app import app
from shared.schemas.models import TenantContext
from app.dependencies import get_db_session
from app.factories import get_training_service
from shared.config.config import settings
from infrastructure.database.training_models import ChatbotRecord, TrainingJobRecord
from infrastructure.database.training_repository import TrainingRepository
from infrastructure.database.upload_models import Base, UploadRecord
from modules.chatbots.training import TrainingService
from modules.chunking.markdown import DEFAULT_MAX_TOKENS, DEFAULT_MIN_TOKENS, DEFAULT_OVERLAP_TOKENS, DEFAULT_TARGET_TOKENS


class FakeDispatcher:
    """Records jobs instead of sending them to Redis."""

    def __init__(self) -> None:
        self.jobs: list[str] = []

    def dispatch_training_job(self, job_id: str) -> str:
        self.jobs.append(job_id)
        return f"task-{len(self.jobs)}"


@pytest.fixture
def training_api_client(monkeypatch):
    monkeypatch.setattr(settings, "APP_ENV", "development")
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine, expire_on_commit=False)
    original_overrides = app.dependency_overrides.copy()
    dispatcher = FakeDispatcher()
    app.dependency_overrides[get_db_session] = lambda: session
    app.dependency_overrides[get_training_service] = lambda: TrainingService(dispatcher)
    try:
        yield TestClient(app), session, dispatcher.jobs
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)
        session.close()
        engine.dispose()


def _add_upload(session: Session, upload_id: str = "upload-1") -> None:
    now = datetime.now(timezone.utc)
    session.add(
        UploadRecord(
            id=upload_id,
            tenant_id="user-owner",
            user_id="owner",
            source_type="file",
            filename="guide.txt",
            content_type="text/plain",
            size_bytes=12,
            storage_key=f"tenants/user-owner/uploads/{upload_id}",
            status="completed",
            created_at=now,
            updated_at=now,
        )
    )
    session.commit()


def test_train_creates_random_chatbot_id_on_first_visit(training_api_client):
    client, session, jobs = training_api_client
    _add_upload(session)

    response = client.post(
        "/api/v1/train",
        json={"userid": "owner", "role": "provider"},
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["status"] == "queued"
    assert payload["total_documents"] == 1
    assert jobs == [payload["job_id"]]
    chatbot_id = payload["chatbot_id"]
    assert chatbot_id
    assert session.get(ChatbotRecord, chatbot_id).user_id == "owner"


@pytest.mark.parametrize(
    ("chunking", "expected"),
    [
        ({"strategy": "fixed"}, {"chunk_size": 1000, "overlap": 0}),
        ({"strategy": "recursive"}, {"chunk_size": 500, "overlap": 100}),
        (
            {"strategy": "semantic"},
            {"min_chunk_size": 1500, "max_chunk_size": 10000, "breakpoint_percentile": 95.0},
        ),
        ({"strategy": "agentic"}, {"min_chunk_size": 200, "max_chunk_size": 1000}),
        (
            {"strategy": "hierarchical"},
            {"chunk_size": 1200, "overlap": 100, "min_chunk_size": 200, "max_chunk_size": 1200},
        ),
        ({"strategy": "sentence"}, {"chunk_size": 500}),
        (
            {"strategy": "markdown"},
            {
                "chunk_size": DEFAULT_TARGET_TOKENS,
                "max_chunk_size": DEFAULT_MAX_TOKENS,
                "overlap": DEFAULT_OVERLAP_TOKENS,
                "min_chunk_size": DEFAULT_MIN_TOKENS,
            },
        ),
    ],
)
def test_training_accepts_each_chunking_strategy_with_defaults(training_api_client, chunking, expected):
    client, session, _ = training_api_client
    _add_upload(session)

    response = client.post(
        "/api/v1/train",
        json={"userid": "owner", "role": "admin", "chunking": chunking},
    )

    assert response.status_code == 202
    job = session.get(TrainingJobRecord, response.json()["job_id"])
    assert job.strategy_config["strategy"] == chunking["strategy"]
    for field, value in expected.items():
        assert job.strategy_config[field] == value


def test_training_openapi_exposes_chunking_strategies_as_discriminated_union(training_api_client):
    client, _, _ = training_api_client

    openapi = client.get("/openapi.json").json()
    schema = openapi["components"]["schemas"]["TrainRequest"]["properties"]["chunking"]

    assert "oneOf" in schema
    assert schema["discriminator"]["propertyName"] == "strategy"
    assert set(schema["discriminator"]["mapping"]) == {
        "fixed",
        "recursive",
        "semantic",
        "agentic",
        "hierarchical",
        "sentence",
        "markdown",
    }
    semantic_schema = openapi["components"]["schemas"]["SemanticChunkingRequest"]["properties"]
    assert semantic_schema["min_chunk_size"]["default"] == 1500
    assert semantic_schema["max_chunk_size"]["default"] == 10000
    assert semantic_schema["breakpoint_percentile"]["default"] == 95.0
    examples = openapi["paths"]["/api/v1/train"]["post"]["requestBody"]["content"]["application/json"]["examples"]
    assert set(examples) == set(schema["discriminator"]["mapping"])
    assert examples["semantic"]["value"]["chunking"] == {
        "strategy": "semantic",
        "min_chunk_size": 1500,
        "max_chunk_size": 10000,
        "breakpoint_percentile": 95,
    }


def test_semantic_strategy_rejects_incompatible_minimum_and_maximum(training_api_client):
    client, _, _ = training_api_client

    response = client.post(
        "/api/v1/train",
        json={
            "userid": "owner",
            "role": "admin",
            "chunking": {"strategy": "semantic", "min_chunk_size": 6000, "max_chunk_size": 10000},
        },
    )

    assert response.status_code == 422


def test_training_playground_serves_dynamic_strategy_form(training_api_client):
    client, _, _ = training_api_client

    response = client.get("/training-playground")

    assert response.status_code == 200
    assert "strategyDefinitions" in response.text
    assert 'value="hierarchical"' in response.text
    assert "Start document training" in response.text


def test_train_reuses_existing_chatbot_and_appends_new_uploads(training_api_client):
    from infrastructure.database.training_models import ChatbotDocumentRecord

    client, session, _ = training_api_client
    _add_upload(session, "upload-1")
    first = client.post("/api/v1/train", json={"userid": "owner", "role": "admin"})
    assert first.status_code == 202
    chatbot_id = first.json()["chatbot_id"]

    for doc in session.query(ChatbotDocumentRecord).filter_by(chatbot_id=chatbot_id):
        doc.status = "completed"
    session.commit()

    _add_upload(session, "upload-2")
    second = client.post("/api/v1/train", json={"userid": "owner", "role": "admin"})
    assert second.status_code == 202
    assert second.json()["chatbot_id"] == chatbot_id
    assert second.json()["total_documents"] == 1


def test_train_rejects_missing_new_uploads(training_api_client):
    client, session, _ = training_api_client
    _add_upload(session)
    TrainingRepository(session).create_job(
        context=TenantContext("user-owner", "owner", ("provider",)),
        role="provider",
        strategy_config={"strategy": "recursive"},
    )

    response = client.post(
        "/api/v1/train",
        json={"userid": "owner", "role": "provider"},
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "no_new_documents"


def test_training_status_is_owner_scoped(training_api_client):
    client, session, _ = training_api_client
    _add_upload(session)
    response = client.post(
        "/api/v1/train",
        json={"userid": "owner", "role": "admin"},
    )
    job_id = response.json()["job_id"]

    owner_response = client.get(f"/api/v1/train/{job_id}?userid=owner&role=admin")
    other_response = client.get(f"/api/v1/train/{job_id}?userid=other&role=admin")

    assert owner_response.status_code == 200
    assert owner_response.json()["documents"][0]["upload_id"] == "upload-1"
    assert other_response.status_code == 404
