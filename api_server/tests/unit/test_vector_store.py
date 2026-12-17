"""User-level Qdrant collection naming tests."""

import pytest

from modules.vector_store.adapters import QdrantVectorStore
from shared.schemas.models import TenantContext
from modules.chatbots.uploads import UploadService


def test_qdrant_collection_name_uses_user_id():
    assert QdrantVectorStore.collection_name("alice") == "collection_alice"
    assert QdrantVectorStore.collection_name("bob") == "collection_bob"


def test_qdrant_collection_name_is_safe_and_deterministic():
    first = QdrantVectorStore.collection_name("alice@example.com")
    second = QdrantVectorStore.collection_name("alice@example.com")
    assert first == second
    assert first.startswith("collection_alice_example_com_")
    assert "/" not in first


def test_qdrant_collection_requires_user_id():
    with pytest.raises(ValueError, match="verified user ID"):
        QdrantVectorStore.collection_name(" ")


def test_backblaze_object_key_is_grouped_by_tenant():
    context = TenantContext(tenant_id="tenant-a", user_id="alice")
    assert UploadService._object_key(context, "upload-1", "employee.pdf") == (
        "tenants/tenant-a/documents/upload-1-employee.pdf"
    )


def test_backblaze_document_key_preserves_tenant_boundary_and_safe_filename():
    context = TenantContext(tenant_id="tenant/a", user_id="alice")
    key = UploadService._object_key(context, "upload-2", "../policy.pdf")
    assert key == "tenants/tenant%2Fa/documents/upload-2-policy.pdf"


def test_presigned_object_key_stays_under_tenant_documents_prefix():
    context = TenantContext(tenant_id="tenant-a", user_id="alice")
    key = UploadService._object_key(context, "pending/upload-3", "employee.pdf")
    assert key == "tenants/tenant-a/documents/pending/upload-3/employee.pdf"
