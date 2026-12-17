"""Application service for Backblaze uploads and URL ingestion."""

import asyncio
import http.client
import ipaddress
import logging
import mimetypes
import re
import socket
import ssl
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import quote, urljoin, urlsplit, urlunsplit
from uuid import uuid4

from starlette.concurrency import run_in_threadpool

from shared.schemas.models import TenantContext
from shared.config.config import Settings, settings
from infrastructure.database.upload_repository import UploadRepository
from infrastructure.database.upload_models import UploadRecord
from infrastructure.storage.base import ObjectMetadata, ObjectStorage

logger = logging.getLogger(__name__)

# Longest object key the uploads.storage_key column accepts (unique-index limit on MySQL/SQL Server).
MAX_STORAGE_KEY_LENGTH = 768


class UploadError(Exception):
    """Safe upload failure with an HTTP status and stable error code."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.message = message


@dataclass(frozen=True)
class PresignedUpload:
    """Presigned upload instructions and pending metadata."""

    upload_id: str
    upload_url: str
    expires_in_seconds: int
    required_headers: dict[str, str]


@dataclass(frozen=True)
class FetchedUrl:
    """Fetched URL response ready for object storage."""

    source_url: str
    filename: str
    content_type: str
    content: bytes


class UploadService:
    """Coordinate upload validation, Backblaze storage, and DB metadata."""

    def __init__(
        self,
        repository: UploadRepository,
        object_storage: ObjectStorage,
        config: Settings = settings,
    ) -> None:
        self._repository = repository
        self._object_storage = object_storage
        self._config = config

    async def upload_file(
        self,
        context: TenantContext,
        *,
        filename: str,
        content_type: str,
        content: bytes,
        original_size_bytes: int | None = None,
    ) -> UploadRecord:
        """Store one bounded file or opaque ZIP archive and persist its record."""
        if not context.tenant_id or not context.user_id:
            raise UploadError("invalid_tenant_context", "Verified tenant context is required", 401)
        safe_name = self._safe_filename(filename) or "upload.bin"
        safe_content_type = "application/octet-stream"
        size_bytes = original_size_bytes if original_size_bytes is not None else len(content)
        try:
            safe_content_type = self._normalize_content_type(content_type)
            safe_name = self._validate_file_request(safe_name, safe_content_type, size_bytes)
        except UploadError as error:
            return await self._create_record(
                context,
                source_type="zip" if safe_name.lower().endswith(".zip") else "file",
                filename=safe_name,
                content_type=safe_content_type,
                size_bytes=size_bytes,
                storage_key=None,
                status="failed",
                failure_code=error.code,
            )

        is_zip = safe_name.lower().endswith(".zip")
        if is_zip and content[:4] not in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
            return await self._create_record(
                context,
                source_type="zip",
                filename=safe_name,
                content_type=safe_content_type,
                size_bytes=size_bytes,
                storage_key=None,
                status="failed",
                failure_code="invalid_zip",
            )

        upload_id = str(uuid4())
        key = self._object_key(context, upload_id, safe_name)
        try:
            metadata = await self._object_storage.upload(key, content, safe_content_type)
        except Exception:
            logger.exception(
                "Object storage upload failed for file",
                extra={"tenant_id": context.tenant_id, "source_filename": safe_name},
            )
            await self._cleanup_object(key, context, "file object upload failed")
            return await self._create_record(
                context,
                source_type="zip" if is_zip else "file",
                filename=safe_name,
                content_type=safe_content_type,
                size_bytes=size_bytes,
                storage_key=None,
                status="failed",
                failure_code="storage_unavailable",
            )

        if metadata.size_bytes != size_bytes:
            await self._cleanup_object(key, context, "upload size mismatch")
            return await self._create_record(
                context,
                source_type="zip" if is_zip else "file",
                filename=safe_name,
                content_type=safe_content_type,
                size_bytes=size_bytes,
                storage_key=None,
                status="failed",
                failure_code="storage_size_mismatch",
            )

        try:
            return await self._create_record(
                context,
                source_type="zip" if is_zip else "file",
                filename=safe_name,
                content_type=safe_content_type,
                size_bytes=metadata.size_bytes,
                storage_key=key,
                status="completed",
            )
        except UploadError:
            await self._cleanup_object(key, context, "database write failed")
            raise

    async def _create_record(self, context: TenantContext, **record_fields: object) -> UploadRecord:
        """Persist one record and normalize database failures for the API layer."""
        try:
            return await run_in_threadpool(self._repository.create, context, **record_fields)
        except Exception as exc:
            raise UploadError("database_unavailable", "Upload metadata could not be saved", 503) from exc

    async def _cleanup_object(self, key: str, context: TenantContext, reason: str) -> None:
        """Attempt best-effort compensation and log a sanitized failure."""
        try:
            await self._object_storage.delete(key)
        except Exception as cleanup_error:
            logger.warning(
                "Object cleanup failed after %s",
                reason,
                extra={"tenant_id": context.tenant_id, "object_key": key},
                exc_info=cleanup_error,
            )

    async def create_presigned_upload(
        self,
        context: TenantContext,
        *,
        filename: str,
        content_type: str,
        size_bytes: int,
    ) -> PresignedUpload:
        """Create a tenant-scoped pending upload and short-lived PUT URL."""
        if not context.tenant_id or not context.user_id:
            raise UploadError("invalid_tenant_context", "Verified tenant context is required", 401)
        safe_name = self._validate_file_request(filename, content_type, size_bytes)
        is_zip = safe_name.lower().endswith(".zip")
        upload_id = str(uuid4())
        key = self._object_key(context, f"pending/{upload_id}", safe_name)
        record = await run_in_threadpool(
            self._repository.create,
            context,
            source_type="zip" if is_zip else "file",
            filename=safe_name,
            content_type=content_type,
            size_bytes=size_bytes,
            storage_key=key,
            status="pending",
        )
        try:
            upload_url = await self._object_storage.create_upload_url(
                key,
                self._config.B2_UPLOAD_URL_TTL_SECONDS,
                content_type,
                size_bytes,
            )
        except Exception as exc:
            await run_in_threadpool(self._repository.mark_failed, record, "storage_unavailable")
            raise UploadError("storage_unavailable", "Object storage is unavailable", 503) from exc
        return PresignedUpload(
            upload_id=record.id,
            upload_url=upload_url,
            expires_in_seconds=self._config.B2_UPLOAD_URL_TTL_SECONDS,
            required_headers={"Content-Type": content_type, "Content-Length": str(size_bytes)},
        )

    async def complete_upload(
        self,
        context: TenantContext,
        upload_id: str,
    ) -> UploadRecord:
        """Verify the uploaded object and mark its database record complete."""
        record = await run_in_threadpool(self._repository.get_for_tenant, context, upload_id)
        if record is None:
            raise UploadError("upload_not_found", "Upload was not found", 404)
        if record.status != "pending":
            raise UploadError("upload_not_pending", "Upload is not awaiting completion", 409)

        try:
            metadata = await self._object_storage.get_metadata(record.storage_key)
            if metadata.size_bytes != record.size_bytes:
                await self._reject_object(record, "size_mismatch")
                raise UploadError("size_mismatch", "Uploaded object size does not match", 400)
            if metadata.content_type != record.content_type:
                await self._reject_object(record, "content_type_mismatch")
                raise UploadError("content_type_mismatch", "Uploaded content type does not match", 400)
            if record.source_type == "zip":
                signature = await self._object_storage.read_prefix(record.storage_key, 4)
                if signature[:4] not in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
                    await self._reject_object(record, "invalid_zip")
                    raise UploadError("invalid_zip", "Uploaded file is not a valid ZIP archive", 400)
            final_key = self._object_key(context, record.id, record.filename)
            promoted = await self._object_storage.copy(record.storage_key, final_key)
            if promoted.size_bytes != record.size_bytes:
                await self._object_storage.delete(final_key)
                raise UploadError("promotion_size_mismatch", "Uploaded object could not be finalized", 502)
            staging_key = record.storage_key
        except UploadError:
            raise
        except Exception as exc:
            raise UploadError("storage_verification_failed", "Uploaded object could not be verified", 502) from exc

        try:
            completed = await run_in_threadpool(
                self._repository.mark_completed,
                record,
                promoted.etag,
                final_key,
            )
        except Exception as exc:
            try:
                await self._object_storage.delete(final_key)
            except Exception as cleanup_error:
                logger.warning(
                    "Failed to clean up finalized object after database error",
                    extra={"tenant_id": context.tenant_id, "upload_id": record.id},
                    exc_info=cleanup_error,
                )
            raise UploadError("database_unavailable", "Upload metadata could not be saved", 503) from exc

        try:
            await self._object_storage.delete(staging_key)
        except Exception as cleanup_error:
            logger.warning(
                "Failed to delete upload staging object after promotion",
                extra={"tenant_id": context.tenant_id, "upload_id": record.id},
                exc_info=cleanup_error,
            )
        return completed

    async def ingest_urls(
        self,
        context: TenantContext,
        urls: list[str],
    ) -> list[UploadRecord]:
        """Fetch, store, and record URLs independently; continue after failures."""
        if not urls:
            raise UploadError("empty_url_list", "Provide at least one URL")
        if len(urls) > self._config.UPLOAD_MAX_BATCH_ITEMS:
            raise UploadError("too_many_items", "Too many URLs in one request", 413)
        if not context.tenant_id or not context.user_id:
            raise UploadError("invalid_tenant_context", "Verified tenant context is required", 401)

        records: list[UploadRecord] = []
        for submitted_url in urls:
            records.append(await self._ingest_one_url(context, submitted_url))
        return records

    def get_for_tenant(self, context: TenantContext, upload_id: str) -> UploadRecord:
        """Return one upload owned by the verified tenant and user."""
        if not context.tenant_id or not context.user_id:
            raise UploadError("invalid_tenant_context", "Verified tenant context is required", 401)
        try:
            record = self._repository.get_for_tenant(context, upload_id)
        except Exception as exc:
            logger.exception("Database query failed while retrieving an upload")
            raise UploadError("database_unavailable", "Upload metadata is temporarily unavailable", 503) from exc
        if record is None:
            raise UploadError("upload_not_found", "Upload was not found", 404)
        return record

    def soft_delete(self, context: TenantContext, upload_id: str) -> UploadRecord:
        """Soft-delete upload metadata while retaining the object in storage."""
        if not context.tenant_id or not context.user_id:
            raise UploadError("invalid_tenant_context", "Verified tenant context is required", 401)
        try:
            record = self._repository.soft_delete(context, upload_id)
        except Exception as exc:
            logger.exception("Database update failed while deleting an upload")
            raise UploadError("database_unavailable", "Upload metadata is temporarily unavailable", 503) from exc
        if record is None:
            raise UploadError("upload_not_found", "Upload was not found", 404)
        return record

    async def _ingest_one_url(self, context: TenantContext, submitted_url: str) -> UploadRecord:
        source_url = self._redact_url(submitted_url)
        if len(submitted_url) > self._config.URL_FETCH_MAX_URL_LENGTH:
            return await self._create_url_failure_record(
                context,
                submitted_url,
                source_url,
                "url_too_long",
            )
        try:
            self._parse_public_url(submitted_url)
        except UploadError as error:
            return await self._create_url_failure_record(
                context,
                submitted_url,
                source_url,
                error.code,
            )

        last_failure = UploadError("url_fetch_failed", "URL could not be fetched", 502)
        attempts = max(1, self._config.URL_FETCH_MAX_ATTEMPTS)
        for attempt in range(attempts):
            try:
                fetched = await run_in_threadpool(self._fetch_url, submitted_url)
            except UploadError as exc:
                last_failure = exc
                if exc.status_code < 500 or attempt + 1 >= attempts:
                    break
                await asyncio.sleep(min(0.25 * (2**attempt), 2.0))
                continue
            except Exception as exc:
                logger.exception(
                    "Unexpected URL fetch failure",
                    extra={"tenant_id": context.tenant_id, "attempt": attempt + 1},
                )
                last_failure = UploadError("url_fetch_failed", "URL could not be fetched", 502)
                if attempt + 1 < attempts:
                    await asyncio.sleep(min(0.25 * (2**attempt), 2.0))
                    continue
                break

            if len(fetched.content) > self._config.UPLOAD_MAX_FILE_BYTES:
                last_failure = UploadError("file_too_large", "Fetched URL exceeds the upload size limit", 413)
                break

            key = self._object_key(context, str(uuid4()), fetched.filename)
            try:
                metadata = await self._object_storage.upload(
                    key,
                    fetched.content,
                    fetched.content_type,
                )
            except Exception:
                logger.exception(
                    "Object storage upload failed for URL content",
                    extra={"tenant_id": context.tenant_id, "attempt": attempt + 1},
                )
                await self._cleanup_object(key, context, "URL object upload failed")
                last_failure = UploadError("url_storage_failed", "URL content could not be stored", 502)
                if attempt + 1 < attempts:
                    await asyncio.sleep(min(0.25 * (2**attempt), 2.0))
                    continue
                break

            if metadata.size_bytes != len(fetched.content):
                await self._cleanup_object(key, context, "URL object size mismatch")
                last_failure = UploadError("storage_size_mismatch", "Stored URL content size did not match", 502)
                if attempt + 1 < attempts:
                    await asyncio.sleep(min(0.25 * (2**attempt), 2.0))
                    continue
                break

            try:
                return await self._create_record(
                    context,
                    source_type="url",
                    filename=fetched.filename,
                    content_type=fetched.content_type,
                    size_bytes=metadata.size_bytes,
                    storage_key=key,
                    status="completed",
                    source_url=source_url,
                )
            except UploadError:
                await self._cleanup_object(key, context, "database write failed")
                raise

        return await self._create_url_failure_record(
            context,
            submitted_url,
            source_url,
            last_failure.code,
        )

    async def _create_url_failure_record(
        self,
        context: TenantContext,
        submitted_url: str,
        redacted_url: str,
        failure_code: str,
    ) -> UploadRecord:
        """Persist a sanitized failed URL item without an object key."""
        failed_name = self._filename_from_url(submitted_url)
        return await self._create_record(
            context,
            source_type="url",
            filename=failed_name,
            content_type="application/octet-stream",
            size_bytes=0,
            storage_key=None,
            status="failed",
            source_url=redacted_url,
            failure_code=failure_code,
        )

    async def _reject_object(self, record: UploadRecord, failure_code: str) -> None:
        await run_in_threadpool(self._repository.mark_failed, record, failure_code)
        try:
            await self._object_storage.delete(record.storage_key)
        except Exception:
            logger.warning(
                "Failed to delete rejected upload object",
                extra={"upload_id": record.id, "failure_code": failure_code, "storage_key": record.storage_key},
                exc_info=True,
            )

    def _validate_file_request(self, filename: str, content_type: str, size_bytes: int) -> str:
        safe_name = self._safe_filename(filename)
        if not safe_name or len(safe_name) > 255:
            raise UploadError("invalid_filename", "Filename is invalid")
        if size_bytes < 1:
            raise UploadError("empty_file", "Empty files are not allowed")
        if size_bytes > self._config.UPLOAD_MAX_FILE_BYTES:
            raise UploadError("file_too_large", "File exceeds the configured size limit", 413)
        if safe_name.lower().endswith(".zip") and content_type not in {
            "application/zip",
            "application/x-zip-compressed",
            "application/octet-stream",
        }:
            raise UploadError("invalid_zip_content_type", "ZIP content type is not supported")
        return safe_name

    @staticmethod
    def _normalize_content_type(content_type: str) -> str:
        """Normalize a MIME type and reject malformed media-type values."""
        media_type = content_type.split(";", 1)[0].strip().lower()
        if (
            not media_type
            or len(media_type) > 255
            or not re.fullmatch(r"[a-z0-9!#$&^_.+-]+/[a-z0-9!#$&^_.+-]+", media_type)
        ):
            raise UploadError("invalid_content_type", "Content type is invalid")
        return media_type

    def _fetch_url(self, url: str) -> FetchedUrl:
        current_url = url
        for redirect_count in range(self._config.URL_FETCH_MAX_REDIRECTS + 1):
            if len(current_url) > self._config.URL_FETCH_MAX_URL_LENGTH:
                raise UploadError("url_too_long", "URL exceeds the configured length limit", 413)
            parsed, family, socket_type, protocol, sockaddr, port = self._resolve_public_url(current_url)
            connection: http.client.HTTPConnection
            if parsed.scheme == "https":
                connection = http.client.HTTPSConnection(
                    parsed.hostname,
                    port,
                    timeout=self._config.URL_FETCH_TIMEOUT_SECONDS,
                )
            else:
                connection = http.client.HTTPConnection(
                    parsed.hostname,
                    port,
                    timeout=self._config.URL_FETCH_TIMEOUT_SECONDS,
                )
            try:
                raw_socket = socket.socket(family, socket_type, protocol)
                raw_socket.settimeout(self._config.URL_FETCH_TIMEOUT_SECONDS)
                raw_socket.connect(sockaddr)
                if parsed.scheme == "https":
                    raw_socket = ssl.create_default_context().wrap_socket(
                        raw_socket,
                        server_hostname=parsed.hostname,
                    )
                connection.sock = raw_socket
                request_target = parsed.path or "/"
                if parsed.query:
                    request_target = f"{request_target}?{parsed.query}"
                connection.request(
                    "GET",
                    request_target,
                    headers={
                        "Host": parsed.netloc,
                        "Accept": "*/*",
                        "Accept-Encoding": "identity",
                        "Connection": "close",
                    },
                )
                response = connection.getresponse()
                if response.status in {301, 302, 303, 307, 308}:
                    location = response.getheader("Location")
                    response.close()
                    if not location or redirect_count >= self._config.URL_FETCH_MAX_REDIRECTS:
                        raise UploadError("redirect_limit", "URL redirect limit exceeded", 400)
                    current_url = urljoin(current_url, location)
                    continue
                if response.status == 429 or response.status >= 500:
                    raise UploadError("url_fetch_retryable", "Source URL temporarily unavailable", 503)
                if response.status >= 400:
                    raise UploadError("url_fetch_rejected", "Source URL returned an error", 400)
                content_length = response.getheader("Content-Length")
                if content_length:
                    try:
                        declared_length = int(content_length)
                    except ValueError as exc:
                        raise UploadError("invalid_content_length", "URL response length is invalid", 502) from exc
                    if declared_length > self._config.URL_FETCH_MAX_BYTES:
                        raise UploadError("url_too_large", "URL response exceeds the configured limit", 413)
                body = bytearray()
                while True:
                    chunk = response.read(min(64 * 1024, self._config.URL_FETCH_MAX_BYTES + 1 - len(body)))
                    if not chunk:
                        break
                    body.extend(chunk)
                    if len(body) > self._config.URL_FETCH_MAX_BYTES:
                        raise UploadError("url_too_large", "URL response exceeds the configured limit", 413)
                content_type = response.getheader("Content-Type", "application/octet-stream")
                try:
                    content_type = self._normalize_content_type(content_type)
                except UploadError:
                    content_type = "application/octet-stream"
                filename = self._filename_from_url(current_url)
                if filename == "download":
                    extension = mimetypes.guess_extension(content_type) or ".bin"
                    filename = f"download{extension}"
                return FetchedUrl(
                    source_url=self._redact_url(url),
                    filename=filename,
                    content_type=content_type,
                    content=bytes(body),
                )
            except UploadError:
                raise
            except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
                raise UploadError("url_fetch_retryable", "Source URL could not be reached", 503) from exc
            finally:
                connection.close()
        raise UploadError("redirect_limit", "URL redirect limit exceeded", 400)

    @staticmethod
    def _validate_public_url(url: str) -> None:
        UploadService._resolve_public_url(url)

    @staticmethod
    def _resolve_public_url(url: str):
        parsed, port = UploadService._parse_public_url(url)
        try:
            resolved = socket.getaddrinfo(
                parsed.hostname,
                port or (443 if parsed.scheme == "https" else 80),
                type=socket.SOCK_STREAM,
            )
        except OSError as exc:
            raise UploadError("url_dns_failed", "URL host could not be resolved", 503) from exc
        if not resolved:
            raise UploadError("url_dns_failed", "URL host could not be resolved", 503)
        for item in resolved:
            try:
                ip = ipaddress.ip_address(item[4][0])
            except ValueError as exc:
                raise UploadError("url_dns_failed", "URL host resolved to an invalid address", 503) from exc
            if not ip.is_global:
                raise UploadError("url_not_public", "URL must resolve to a public address")
        return (
            parsed,
            resolved[0][0],
            resolved[0][1],
            resolved[0][2],
            resolved[0][4],
            port or (443 if parsed.scheme == "https" else 80),
        )

    @staticmethod
    def _parse_public_url(url: str):
        """Validate URL syntax and allowed protocol/port without doing DNS I/O."""
        try:
            parsed = urlsplit(url)
        except ValueError as exc:
            raise UploadError("invalid_url", "URL is malformed") from exc
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise UploadError("invalid_url", "Only valid HTTP and HTTPS URLs are allowed")
        if parsed.username or parsed.password:
            raise UploadError("invalid_url", "Credentials in URLs are not allowed")
        try:
            port = parsed.port
        except ValueError as exc:
            raise UploadError("invalid_url", "URL port is invalid") from exc
        if port not in {None, 80, 443}:
            raise UploadError("invalid_url", "Only standard HTTP and HTTPS ports are allowed")
        return parsed, port

    @staticmethod
    def _safe_filename(filename: str) -> str:
        name = filename.replace("\\", "/").split("/")[-1]
        name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip(" .")
        return name[:255]

    @staticmethod
    def _object_key(context: TenantContext, identifier: str, filename: str) -> str:
        """Build a unique object key under the verified tenant's documents prefix."""
        tenant_segment = quote(context.tenant_id, safe="")
        safe_name = UploadService._safe_filename(filename) or "document"
        if identifier.startswith("pending/"):
            pending_id = quote(identifier.removeprefix("pending/"), safe="")
            prefix = f"tenants/{tenant_segment}/documents/pending/{pending_id}/"
        else:
            prefix = f"tenants/{tenant_segment}/documents/{quote(identifier, safe='')}-"
        return prefix + UploadService._fit_filename_segment(safe_name, MAX_STORAGE_KEY_LENGTH - len(prefix))

    @staticmethod
    def _fit_filename_segment(name: str, budget: int) -> str:
        """URL-encode ``name`` within ``budget`` characters, shortening the stem but keeping the extension.

        Non-ASCII names grow up to 9x when encoded; the key must fit the database column.
        """
        encoded = quote(name, safe="")
        if len(encoded) <= budget:
            return encoded
        stem, dot, extension = name.rpartition(".")
        if not dot or len(extension) > 16:
            stem, extension = name, ""
        suffix = quote(f".{extension}", safe="") if extension else ""
        while stem and len(quote(stem, safe="")) + len(suffix) > budget:
            stem = stem[:-1]
        return (quote(stem, safe="") or "document") + suffix

    @classmethod
    def _filename_from_url(cls, url: str) -> str:
        try:
            path_name = PurePosixPath(urlsplit(url).path).name
        except ValueError:
            return "download"
        return cls._safe_filename(path_name) or "download"

    @staticmethod
    def _redact_url(url: str) -> str:
        try:
            parsed = urlsplit(url)
        except ValueError:
            return ""
        host = parsed.hostname or ""
        try:
            port = parsed.port
        except ValueError:
            port = None
        if port:
            host = f"{host}:{port}"
        query = "REDACTED" if parsed.query else ""
        return urlunsplit((parsed.scheme, host, parsed.path, query, ""))[:2048]
