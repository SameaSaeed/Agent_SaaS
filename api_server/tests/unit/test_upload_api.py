"""API boundary tests for upload authentication and URL schemas."""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from shared.schemas.models import TenantContext
from app.dependencies import get_identity_context, get_upload_context
from app.factories import get_upload_service
from shared.config.config import settings
from infrastructure.database.upload_models import Base
from infrastructure.database.upload_repository import UploadRepository
from app import app
from modules.chatbots.uploads import UploadError, UploadService


@pytest.fixture
def test_app():
    original_overrides = app.dependency_overrides.copy()
    app.dependency_overrides.clear()
    yield app
    app.dependency_overrides.clear()
    app.dependency_overrides.update(original_overrides)


def test_upload_api_fails_closed_without_authentication(test_app, monkeypatch):
    monkeypatch.setattr(settings, "APP_ENV", "production")
    client = TestClient(test_app)
    response = client.post(
        "/api/v1/uploads",
        data={"userid": "user-1", "role": "admin"},
        files={"files": ("notes.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "authentication_not_configured"


def test_upload_post_accepts_form_payload_and_files(test_app):
    class FakeRecord:
        def to_dict(self):
            return {
                "id": "upload-test",
                "source_type": "file",
                "source_url": None,
                "filename": "notes.txt",
                "content_type": "text/plain",
                "size_bytes": 5,
                "status": "completed",
                "failure_code": None,
                "created_at": datetime.now(timezone.utc),
            }

    class FakeUploadService:
        async def upload_file(self, context, *, filename, content_type, content, original_size_bytes=None):
            assert context.tenant_id == "tenant-test"
            assert filename == "notes.txt"
            assert content == b"hello"
            return FakeRecord()

    application = test_app
    application.dependency_overrides[get_upload_context] = lambda: TenantContext(
        tenant_id="tenant-test",
        user_id="user-test",
        roles=("admin",),
    )
    application.dependency_overrides[get_upload_service] = lambda: FakeUploadService()
    client = TestClient(application)
    response = client.post(
        "/api/v1/uploads",
        data={"userid": "user-test", "role": "admin"},
        files={"files": ("notes.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 201
    assert response.json()["uploaded_count"] == 1
    assert response.json()["items"][0]["id"] == "upload-test"


def test_guest_uploads_are_rejected(test_app, monkeypatch):
    monkeypatch.setattr(settings, "APP_ENV", "development")
    client = TestClient(test_app)
    response = client.post(
        "/api/v1/uploads",
        data={"userid": "guest-user", "role": "guest"},
        files={"files": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "role_not_allowed"


def test_post_continues_after_one_file_fails(test_app):
    class FakeRecord:
        def to_dict(self):
            return {
                "id": "good-upload",
                "source_type": "file",
                "source_url": None,
                "filename": "good.txt",
                "content_type": "text/plain",
                "size_bytes": 4,
                "status": "completed",
                "failure_code": None,
                "created_at": datetime.now(timezone.utc),
            }

    class FakeUploadService:
        async def upload_file(self, context, *, filename, content_type, content, original_size_bytes=None):
            if filename == "bad.txt":
                raise UploadError("invalid_file", "File is invalid")
            return FakeRecord()

    context = TenantContext(tenant_id="tenant-test", user_id="user-test", roles=("admin",))
    test_app.dependency_overrides[get_upload_context] = lambda: context
    test_app.dependency_overrides[get_upload_service] = lambda: FakeUploadService()
    client = TestClient(test_app)
    response = client.post(
        "/api/v1/uploads",
        data={"userid": "user-test", "role": "admin"},
        files=[
            ("files", ("bad.txt", b"bad", "text/plain")),
            ("files", ("good.txt", b"good", "text/plain")),
        ],
    )

    assert response.status_code == 201
    assert response.json()["uploaded_count"] == 1
    assert response.json()["failed_count"] == 1
    assert [item["failure_code"] for item in response.json()["items"]] == ["invalid_file", None]


def test_get_and_delete_are_tenant_scoped_and_soft_delete_only(test_app):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine, expire_on_commit=False)
    context = TenantContext(tenant_id="tenant-test", user_id="user-test", roles=("admin",))
    record = UploadRepository(session).create(
        context,
        source_type="file",
        filename="notes.txt",
        content_type="text/plain",
        size_bytes=5,
        storage_key="tenants/tenant-test/documents/item-1-notes.txt",
        status="completed",
    )

    application = test_app
    application.dependency_overrides[get_identity_context] = lambda: context
    application.dependency_overrides[get_upload_service] = lambda: UploadService(
        UploadRepository(session),
        MagicMock(),
    )
    client = TestClient(application)
    get_response = client.get(f"/api/v1/uploads/{record.id}?userid=user-test&role=admin")
    delete_response = client.delete(f"/api/v1/uploads/{record.id}?userid=user-test&role=admin")
    missing_response = client.get(f"/api/v1/uploads/{record.id}?userid=user-test&role=admin")

    assert get_response.status_code == 200
    assert delete_response.status_code == 204
    assert missing_response.status_code == 404
    assert record.storage_key == "tenants/tenant-test/documents/item-1-notes.txt"
    assert session.get(type(record), record.id).deleted_at is not None
    session.close()
    engine.dispose()
