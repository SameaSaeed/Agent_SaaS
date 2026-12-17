"""Tests for the Backblaze S3-compatible adapter contract."""

import asyncio
from urllib.parse import parse_qs, urlsplit

from shared.config.config import settings
from infrastructure.storage.adapters import BackblazeStorageAdapter


def test_presigned_put_binds_object_content_type_and_length(monkeypatch):
    monkeypatch.setattr(settings, "B2_KEY_ID", "test-key-id")
    monkeypatch.setattr(settings, "B2_APPLICATION_KEY", "test-application-key")
    monkeypatch.setattr(settings, "B2_BUCKET_NAME", "private-test-bucket")
    monkeypatch.setattr(settings, "B2_BUCKET_REGION", "us-east-005")
    monkeypatch.setattr(settings, "B2_ENDPOINT_URL", "https://s3.us-east-005.backblazeb2.com")
    adapter = BackblazeStorageAdapter()

    url = asyncio.run(
        adapter.create_upload_url(
            "tenants/tenant-1/uploads/upload-1",
            expires_in_seconds=300,
            content_type="application/pdf",
            content_length=1234,
        )
    )
    query = parse_qs(urlsplit(url).query)
    signed_headers = query["X-Amz-SignedHeaders"][0].split(";")

    assert urlsplit(url).scheme == "https"
    assert "content-type" in signed_headers
    assert "content-length" in signed_headers
    assert "X-Amz-Signature" in query
