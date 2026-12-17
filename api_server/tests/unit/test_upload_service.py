"""Focused tests for upload orchestration and tenant isolation."""

import asyncio

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from shared.schemas.models import TenantContext
from modules.chatbots.uploads import UploadError, UploadService
from shared.config.config import Settings
from infrastructure.database.upload_models import Base
from infrastructure.database.upload_repository import UploadRepository
from infrastructure.storage.base import ObjectMetadata


class FakeObjectStorage:
    """In-memory object-storage fake for upload service tests."""

    def __init__(self) -> None:
        self.objects: dict[str, ObjectMetadata] = {}
        self.prefixes: dict[str, bytes] = {}
        self.last_key: str | None = None
        self.last_content_type: str | None = None
        self.deleted: list[str] = []

    async def create_upload_url(
        self,
        key: str,
        expires_in_seconds: int,
        content_type: str,
        content_length: int,
    ) -> str:
        self.last_key = key
        self.last_content_type = content_type
        return f"https://storage.invalid/{key}?signature=secret"

    async def get_metadata(self, key: str) -> ObjectMetadata:
        return self.objects[key]

    async def read_prefix(self, key: str, byte_count: int) -> bytes:
        return self.prefixes.get(key, b"")[:byte_count]

    async def delete(self, key: str) -> None:
        self.deleted.append(key)
        self.objects.pop(key, None)

    async def copy(self, source_key: str, destination_key: str) -> ObjectMetadata:
        source = self.objects[source_key]
        promoted = ObjectMetadata(
            key=destination_key,
            size_bytes=source.size_bytes,
            content_type=source.content_type,
            etag="promoted-etag",
        )
        self.objects[destination_key] = promoted
        self.prefixes[destination_key] = self.prefixes.get(source_key, b"")
        return promoted

    async def upload(self, key: str, content: bytes, content_type: str) -> ObjectMetadata:
        metadata = ObjectMetadata(key, len(content), content_type, "etag")
        self.objects[key] = metadata
        return metadata


@pytest.fixture

def upload_dependencies():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine, expire_on_commit=False)
    repository = UploadRepository(session)
    storage = FakeObjectStorage()
    config = Settings(
        UPLOAD_MAX_FILE_BYTES=1024,
        UPLOAD_MAX_BATCH_ITEMS=5,
        B2_UPLOAD_URL_TTL_SECONDS=300,
        URL_FETCH_MAX_ATTEMPTS=3,
    )
    yield UploadService(repository, storage, config), repository, storage
    session.close()
    engine.dispose()


def test_presign_and_complete_regular_file(upload_dependencies):
    service, repository, storage = upload_dependencies
    context = TenantContext(tenant_id="tenant-a", user_id="user-a")

    presigned = asyncio.run(
        service.create_presigned_upload(
            context,
            filename="guide.pdf",
            content_type="application/pdf",
            size_bytes=12,
        )
    )
    record = repository.get_for_tenant(context, presigned.upload_id)
    assert record is not None
    staging_key = record.storage_key
    assert staging_key.startswith("tenants/tenant-a/documents/pending/")
    assert staging_key.endswith("/guide.pdf")
    assert record.status == "pending"
    assert presigned.required_headers == {
        "Content-Type": "application/pdf",
        "Content-Length": "12",
    }
    assert "secret" in presigned.upload_url

    storage.objects[staging_key] = ObjectMetadata(
        key=staging_key,
        size_bytes=12,
        content_type="application/pdf",
        etag="etag-1",
    )
    completed = asyncio.run(service.complete_upload(context, record.id))
    assert completed.status == "completed"
    assert completed.etag == "promoted-etag"
    assert completed.storage_key != staging_key
    assert completed.storage_key == f"tenants/tenant-a/documents/{record.id}-guide.pdf"
    assert staging_key in storage.deleted


def test_tenant_cannot_read_other_tenant_upload(upload_dependencies):
    service, repository, _ = upload_dependencies
    owner = TenantContext(tenant_id="tenant-a", user_id="user-a")
    other = TenantContext(tenant_id="tenant-b", user_id="user-b")

    presigned = asyncio.run(
        service.create_presigned_upload(
            owner,
            filename="data.csv",
            content_type="text/csv",
            size_bytes=10,
        )
    )
    assert repository.get_for_tenant(other, presigned.upload_id) is None


def test_zip_completion_rejects_non_zip_object(upload_dependencies):
    service, repository, storage = upload_dependencies
    context = TenantContext(tenant_id="tenant-a", user_id="user-a")
    presigned = asyncio.run(
        service.create_presigned_upload(
            context,
            filename="archive.zip",
            content_type="application/zip",
            size_bytes=8,
        )
    )
    record = repository.get_for_tenant(context, presigned.upload_id)
    assert record is not None
    storage.objects[record.storage_key] = ObjectMetadata(
        record.storage_key,
        8,
        "application/zip",
        "etag",
    )
    storage.prefixes[record.storage_key] = b"notzip!!"

    with pytest.raises(UploadError, match="not a valid ZIP"):
        asyncio.run(service.complete_upload(context, record.id))
    assert repository.get_for_tenant(context, record.id).status == "failed"
    assert record.storage_key in storage.deleted


def test_direct_file_upload_uses_tenant_documents_prefix(upload_dependencies):
    service, repository, storage = upload_dependencies
    context = TenantContext(tenant_id="tenant-a", user_id="user-a")

    record = asyncio.run(
        service.upload_file(
            context,
            filename="employee.pdf",
            content_type="application/pdf",
            content=b"pdf-content",
        )
    )

    assert record.status == "completed"
    assert record.storage_key.startswith("tenants/tenant-a/documents/")
    assert record.storage_key.endswith("-employee.pdf")
    assert record.storage_key in storage.objects
    assert repository.get_for_tenant(context, record.id) is record


def test_private_url_is_rejected_before_fetch():
    with pytest.raises(UploadError) as error:
        UploadService._validate_public_url("http://127.0.0.1/admin")
    assert error.value.code == "url_not_public"


def test_url_failure_is_persisted_after_three_attempts(upload_dependencies, monkeypatch):
    service, repository, _ = upload_dependencies
    context = TenantContext(tenant_id="tenant-a", user_id="user-a")
    attempts = 0

    def fail_fetch(url: str):
        nonlocal attempts
        attempts += 1
        raise UploadError("url_fetch_retryable", "temporary failure", 503)

    async def no_wait(_: float) -> None:
        return None

    monkeypatch.setattr(service, "_fetch_url", fail_fetch)
    monkeypatch.setattr("modules.chatbots.uploads.asyncio.sleep", no_wait)
    records = asyncio.run(service.ingest_urls(context, ["https://example.com/data.csv?token=hidden"]))

    assert attempts == 3
    assert records[0].status == "failed"
    assert records[0].failure_code == "url_fetch_retryable"
    assert "hidden" not in records[0].source_url


def test_invalid_file_is_persisted_as_a_failed_item(upload_dependencies):
    service, repository, storage = upload_dependencies
    context = TenantContext(tenant_id="tenant-a", user_id="user-a")

    record = asyncio.run(
        service.upload_file(
            context,
            filename="notes.txt",
            content_type="not-a-mime-type",
            content=b"hello",
        )
    )

    assert record.status == "failed"
    assert record.failure_code == "invalid_content_type"
    assert record.storage_key is None
    assert storage.objects == {}
    assert repository.get_for_tenant(context, record.id) is record


def test_oversized_file_records_declared_size(upload_dependencies):
    service, _, _ = upload_dependencies
    record = asyncio.run(
        service.upload_file(
            TenantContext(tenant_id="tenant-a", user_id="user-a"),
            filename="large.bin",
            content_type="application/octet-stream",
            content=b"x" * 1025,
            original_size_bytes=4096,
        )
    )

    assert record.status == "failed"
    assert record.failure_code == "file_too_large"
    assert record.size_bytes == 4096


def test_storage_failure_is_reported_per_file(upload_dependencies, monkeypatch):
    service, _, storage = upload_dependencies

    async def fail_upload(key: str, content: bytes, content_type: str):
        raise RuntimeError("provider details should not leak")

    monkeypatch.setattr(storage, "upload", fail_upload)
    record = asyncio.run(
        service.upload_file(
            TenantContext(tenant_id="tenant-a", user_id="user-a"),
            filename="notes.txt",
            content_type="text/plain",
            content=b"hello",
        )
    )

    assert record.status == "failed"
    assert record.failure_code == "storage_unavailable"
    assert record.storage_key is None


def test_database_failure_cleans_up_uploaded_object(upload_dependencies, monkeypatch):
    service, repository, storage = upload_dependencies

    def fail_create(*args, **kwargs):
        raise RuntimeError("database credentials must not leak")

    monkeypatch.setattr(repository, "create", fail_create)
    with pytest.raises(UploadError) as error:
        asyncio.run(
            service.upload_file(
                TenantContext(tenant_id="tenant-a", user_id="user-a"),
                filename="notes.txt",
                content_type="text/plain",
                content=b"hello",
            )
        )

    assert error.value.code == "database_unavailable"
    assert len(storage.deleted) == 1
    assert storage.objects == {}


def test_malformed_url_is_recorded_without_retry(upload_dependencies, monkeypatch):
    service, _, _ = upload_dependencies

    def should_not_fetch(url: str):
        raise AssertionError("malformed URL must fail validation before network access")

    monkeypatch.setattr(service, "_fetch_url", should_not_fetch)
    records = asyncio.run(service.ingest_urls(
        TenantContext(tenant_id="tenant-a", user_id="user-a"),
        ["http://["],
    ))

    assert len(records) == 1
    assert records[0].status == "failed"
    assert records[0].failure_code == "invalid_url"


def test_url_length_limit_is_enforced_before_network_access(upload_dependencies, monkeypatch):
    service, _, _ = upload_dependencies
    service._config.URL_FETCH_MAX_URL_LENGTH = 256

    def should_not_fetch(url: str):
        raise AssertionError("overlong URL must be rejected before network access")

    monkeypatch.setattr(service, "_fetch_url", should_not_fetch)
    records = asyncio.run(
        service.ingest_urls(
            TenantContext(tenant_id="tenant-a", user_id="user-a"),
            ["https://example.com/" + "a" * 300],
        )
    )

    assert records[0].status == "failed"
    assert records[0].failure_code == "url_too_long"
    assert len(records[0].source_url) <= 2048
