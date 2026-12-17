"""Authenticated upload, lookup, and metadata deletion endpoints."""

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.dependencies import get_identity_context, get_upload_context
from app.factories import get_upload_service
from api.v1.upload.schemas import UploadBatchResponse, UploadItemResponse
from modules.chatbots.uploads import UploadError, UploadService
from shared.config.config import settings
from shared.schemas.models import TenantContext

router = APIRouter(prefix="/uploads", tags=["uploads"])
logger = logging.getLogger(__name__)


def _raise_http_error(error: UploadError) -> None:
    raise HTTPException(status_code=error.status_code, detail={"code": error.code, "message": error.message})


@router.post("", response_model=UploadBatchResponse, status_code=status.HTTP_201_CREATED)
async def upload(
    userid: str = Form(..., min_length=1, max_length=128),
    role: str = Form(..., min_length=1, max_length=64),
    url: list[str] | None = Form(default=None),
    files: list[UploadFile] | None = File(default=None),
    context: TenantContext = Depends(get_upload_context),
    service: UploadService = Depends(get_upload_service),
) -> UploadBatchResponse:
    """Upload files/ZIPs and fetch URLs from one multipart request."""
    if userid.strip() != context.user_id or role.strip().lower() not in context.roles:
        raise HTTPException(
            status_code=403,
            detail={"code": "identity_mismatch", "message": "Request identity does not match the permitted role context"},
        )

    urls = [item.strip() for item in (url or []) if item and item.strip()]
    uploaded_files = [item for item in (files or []) if item.filename]
    if not urls and not uploaded_files:
        raise HTTPException(
            status_code=422,
            detail={"code": "empty_upload", "message": "Provide at least one URL or file"},
        )
    if len(urls) + len(uploaded_files) > settings.UPLOAD_MAX_BATCH_ITEMS:
        raise HTTPException(
            status_code=413,
            detail={"code": "too_many_items", "message": "Too many items in one request"},
        )

    items: list[UploadItemResponse] = []
    for upload_file in uploaded_files:
        filename = upload_file.filename or "upload.bin"
        content_type = upload_file.content_type or "application/octet-stream"
        content = b""
        try:
            content = await upload_file.read(settings.UPLOAD_MAX_FILE_BYTES + 1)
            record = await service.upload_file(
                context,
                filename=filename,
                content_type=content_type,
                content=content,
                original_size_bytes=upload_file.size,
            )
            items.append(UploadItemResponse.model_validate(record.to_dict()))
        except UploadError as exc:
            if exc.code in {"invalid_tenant_context", "database_unavailable"}:
                _raise_http_error(exc)
            items.append(
                _failed_item(
                    "zip" if filename.lower().endswith(".zip") else "file",
                    filename,
                    content_type,
                    len(content),
                    exc.code,
                )
            )
        except Exception:
            logger.exception("Unexpected failure while processing an uploaded file")
            items.append(
                _failed_item(
                    "zip" if filename.lower().endswith(".zip") else "file",
                    filename,
                    content_type,
                    len(content),
                    "upload_failed",
                )
            )
        finally:
            try:
                await upload_file.close()
            except Exception:
                logger.warning("Failed to close temporary multipart upload file")

    for source_url in urls:
        try:
            records = await service.ingest_urls(context, [source_url])
            items.extend(UploadItemResponse.model_validate(record.to_dict()) for record in records)
        except UploadError as exc:
            if exc.code in {"invalid_tenant_context", "database_unavailable"}:
                _raise_http_error(exc)
            items.append(_failed_item("url", "download", "application/octet-stream", 0, exc.code, source_url))
        except Exception:
            logger.error(
                "Unexpected failure while processing a submitted URL",
                extra={"failure_code": "url_processing_failed"},
            )
            items.append(_failed_item("url", "download", "application/octet-stream", 0, "url_processing_failed", source_url))

    return UploadBatchResponse(
        uploaded_count=sum(item.status == "completed" for item in items),
        failed_count=sum(item.status == "failed" for item in items),
        items=items,
    )


def _failed_item(
    source_type: str,
    filename: str,
    content_type: str,
    size_bytes: int,
    failure_code: str,
    source_url: str | None = None,
) -> UploadItemResponse:
    """Create a sanitized item outcome when a record could not be persisted."""
    return UploadItemResponse(
        id=None,
        source_type=source_type,
        source_url=_safe_redacted_url(source_url),
        filename=UploadService._safe_filename(filename) or "upload.bin",
        content_type=content_type,
        size_bytes=size_bytes,
        status="failed",
        failure_code=failure_code,
        created_at=datetime.now(timezone.utc),
    )


def _safe_redacted_url(source_url: str | None) -> str | None:
    """Redact URL credentials and query data without raising on malformed input."""
    if not source_url:
        return None
    try:
        return UploadService._redact_url(source_url)
    except (TypeError, ValueError):
        return None


@router.get("/{upload_id}", response_model=UploadItemResponse)
def get_upload(
    upload_id: str,
    context: TenantContext = Depends(get_identity_context),
    service: UploadService = Depends(get_upload_service),
) -> UploadItemResponse:
    """Get one upload record scoped to the verified tenant and user."""
    try:
        record = service.get_for_tenant(context, upload_id)
    except UploadError as exc:
        _raise_http_error(exc)
        raise
    return UploadItemResponse.model_validate(record.to_dict())


@router.delete("/{upload_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_upload(
    upload_id: str,
    context: TenantContext = Depends(get_identity_context),
    service: UploadService = Depends(get_upload_service),
) -> None:
    """Soft-delete upload metadata while retaining the Backblaze object."""
    try:
        service.soft_delete(context, upload_id)
    except UploadError as exc:
        _raise_http_error(exc)
        raise
