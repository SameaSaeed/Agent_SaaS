"""Backblaze B2 S3-compatible object storage adapter."""

import asyncio
import logging
from typing import Any
from urllib.parse import urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from shared.config.config import settings
from shared.exceptions.exceptions import ConfigurationError, ProviderError
from infrastructure.storage.base import ObjectMetadata, ObjectStorage

logger = logging.getLogger(__name__)


class BackblazeStorageAdapter(ObjectStorage):
    """Perform private B2 object operations using the S3-compatible API."""

    def __init__(self) -> None:
        if not settings.B2_KEY_ID or not settings.B2_APPLICATION_KEY or not settings.B2_BUCKET_NAME:
            logger.error("Backblaze object storage is not configured")
            raise ConfigurationError("Backblaze object storage is not configured")

        endpoint_url = settings.B2_ENDPOINT_URL or (
            f"https://s3.{settings.B2_BUCKET_REGION}.backblazeb2.com"
        )
        try:
            parsed_endpoint = urlsplit(endpoint_url)
        except ValueError as exc:
            logger.exception("Backblaze endpoint URL is invalid")
            raise ConfigurationError("Backblaze endpoint URL is invalid") from exc
        if parsed_endpoint.scheme != "https" or not parsed_endpoint.hostname:
            logger.error("Backblaze endpoint must be a valid HTTPS URL")
            raise ConfigurationError("Backblaze endpoint must be a valid HTTPS URL")
        self._bucket = settings.B2_BUCKET_NAME
        try:
            self._client = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                region_name=settings.B2_BUCKET_REGION,
                aws_access_key_id=settings.B2_KEY_ID,
                aws_secret_access_key=settings.B2_APPLICATION_KEY,
                config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
            )
        except (BotoCoreError, ValueError, TypeError) as exc:
            logger.exception("Backblaze client configuration is invalid")
            raise ConfigurationError("Backblaze client configuration is invalid") from exc

    async def upload(self, key: str, content: bytes, content_type: str) -> ObjectMetadata:
        """Upload bytes to a generated private object key."""
        try:
            response = await asyncio.to_thread(
                self._client.put_object,
                Bucket=self._bucket,
                Key=key,
                Body=content,
                ContentType=content_type,
            )
            return ObjectMetadata(
                key=key,
                size_bytes=len(content),
                content_type=content_type,
                etag=response.get("ETag", "").strip('"') or None,
            )
        except Exception as exc:
            logger.exception("Backblaze upload failed", extra={"object_key": key})
            raise ProviderError("Backblaze upload failed") from exc

    async def download(self, key: str) -> bytes:
        """Download an object body."""
        try:
            response = await asyncio.to_thread(
                self._client.get_object,
                Bucket=self._bucket,
                Key=key,
            )
            return await asyncio.to_thread(response["Body"].read)
        except Exception as exc:
            logger.exception("Backblaze download failed", extra={"object_key": key})
            raise ProviderError("Backblaze download failed") from exc

    async def create_upload_url(
        self,
        key: str,
        expires_in_seconds: int,
        content_type: str,
        content_length: int,
    ) -> str:
        """Create a short-lived URL restricted to one object and content type."""
        try:
            return await asyncio.to_thread(
                self._client.generate_presigned_url,
                "put_object",
                Params={
                    "Bucket": self._bucket,
                    "Key": key,
                    "ContentType": content_type,
                    "ContentLength": content_length,
                },
                ExpiresIn=expires_in_seconds,
                HttpMethod="PUT",
            )
        except Exception as exc:
            logger.exception("Backblaze upload URL creation failed", extra={"object_key": key})
            raise ProviderError("Backblaze upload URL creation failed") from exc

    async def create_download_url(self, key: str, expires_in_seconds: int) -> str:
        """Create a short-lived private download URL."""
        try:
            return await asyncio.to_thread(
                self._client.generate_presigned_url,
                "get_object",
                Params={"Bucket": self._bucket, "Key": key},
                ExpiresIn=expires_in_seconds,
                HttpMethod="GET",
            )
        except Exception as exc:
            logger.exception("Backblaze download URL creation failed", extra={"object_key": key})
            raise ProviderError("Backblaze download URL creation failed") from exc

    async def delete(self, key: str) -> None:
        """Delete an object, supporting idempotent compensation."""
        try:
            await asyncio.to_thread(self._client.delete_object, Bucket=self._bucket, Key=key)
        except Exception as exc:
            logger.exception("Backblaze object deletion failed", extra={"object_key": key})
            raise ProviderError("Backblaze object deletion failed") from exc

    async def copy(self, source_key: str, destination_key: str) -> ObjectMetadata:
        """Promote a completed staging upload to an immutable final key."""
        try:
            await asyncio.to_thread(
                self._client.copy_object,
                Bucket=self._bucket,
                Key=destination_key,
                CopySource={"Bucket": self._bucket, "Key": source_key},
                MetadataDirective="COPY",
            )
            return await self.get_metadata(destination_key)
        except Exception as exc:
            logger.exception(
                "Backblaze object promotion failed",
                extra={"source_key": source_key, "destination_key": destination_key},
            )
            raise ProviderError("Backblaze object promotion failed") from exc

    async def exists(self, key: str) -> bool:
        """Check whether an object exists."""
        try:
            await asyncio.to_thread(self._client.head_object, Bucket=self._bucket, Key=key)
            return True
        except ClientError as exc:
            if exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
                return False
            logger.exception("Backblaze object check failed", extra={"object_key": key})
            raise ProviderError("Backblaze object check failed") from exc

    async def get_metadata(self, key: str) -> ObjectMetadata:
        """Read object metadata without exposing a public URL."""
        try:
            response: dict[str, Any] = await asyncio.to_thread(
                self._client.head_object,
                Bucket=self._bucket,
                Key=key,
            )
            return ObjectMetadata(
                key=key,
                size_bytes=int(response["ContentLength"]),
                content_type=response.get("ContentType"),
                etag=response.get("ETag", "").strip('"') or None,
            )
        except Exception as exc:
            logger.exception("Backblaze metadata lookup failed", extra={"object_key": key})
            raise ProviderError("Backblaze metadata lookup failed") from exc

    async def read_prefix(self, key: str, byte_count: int) -> bytes:
        """Read a bounded prefix, used to validate uploaded archive signatures."""
        if byte_count < 1:
            return b""
        try:
            response = await asyncio.to_thread(
                self._client.get_object,
                Bucket=self._bucket,
                Key=key,
                Range=f"bytes=0-{byte_count - 1}",
            )
            return await asyncio.to_thread(response["Body"].read, byte_count)
        except Exception as exc:
            logger.exception("Backblaze object validation failed", extra={"object_key": key})
            raise ProviderError("Backblaze object validation failed") from exc
