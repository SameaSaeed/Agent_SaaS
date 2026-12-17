"""AWS S3 storage adapter for document-processing architecture."""

import os
from typing import Any

import boto3

from modules.document_processing.storage.base import StorageAdapter


class S3StorageAdapter(StorageAdapter):
    """Read and write object data from an AWS-compatible S3 bucket."""

    def __init__(self) -> None:
        self.bucket_name = os.getenv("AWS_S3_BUCKET", "")
        self.region = os.getenv("AWS_REGION", "us-east-1")
        self.client = boto3.client(
            "s3",
            region_name=self.region,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        )

    async def download(self, key: str) -> bytes:
        response = self.client.get_object(Bucket=self.bucket_name, Key=key)
        return response["Body"].read()

    async def upload(self, key: str, content: bytes, content_type: str) -> dict[str, Any]:
        self.client.put_object(Bucket=self.bucket_name, Key=key, Body=content, ContentType=content_type)
        return {"key": key, "size": len(content), "content_type": content_type}
