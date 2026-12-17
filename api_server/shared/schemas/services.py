"""Core ingestion and retrieval orchestration services."""

from dataclasses import dataclass
from typing import Any

from shared.schemas.repositories import UnitOfWork


@dataclass
class IngestionService:
    uow: UnitOfWork

    def ingest_document(self, document_id: str, name: str, content: str) -> dict[str, Any]:
        payload = {"id": document_id, "name": name, "content": content, "status": "stored"}
        with self.uow.transaction():
            if self.uow.document_repository is not None:
                return self.uow.document_repository.save(payload)
        return payload


@dataclass
class RetrievalService:
    providers: list[Any]

    async def retrieve(self, *, query: str, tenant_id: str, top_k: int = 5) -> list[Any]:
        results: list[Any] = []
        for provider in self.providers:
            if hasattr(provider, "retrieve"):
                results.extend(await provider.retrieve(query=query, tenant_id=tenant_id, top_k=top_k))
        return results
