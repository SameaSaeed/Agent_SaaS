"""Qdrant vector-store adapter with tenant and chatbot payload scoping.

New collections hold two named vectors per point: a dense embedding (``dense``)
and a BM25 sparse vector (``bm25``, IDF applied by Qdrant). ``hybrid_search``
runs both and merges them with Reciprocal Rank Fusion. Collections created
before hybrid search (one unnamed dense vector) keep working in dense-only mode
until they are deleted and retrained.
"""

import hashlib
import logging
import re
from typing import Any
from urllib.parse import quote
from uuid import uuid5, NAMESPACE_URL

import httpx

from shared.exceptions.exceptions import ProviderError
from shared.schemas.models import TenantContext
from modules.retrieval.base import RetrievedChunk
from modules.retrieval.sparse import BM25SparseEncoder
from modules.chunking.base import TextChunk
from shared.config.config import Settings, settings
from shared.utils.retry import retry_async

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
MODE_HYBRID = "hybrid"
MODE_LEGACY_DENSE = "legacy_dense"


class QdrantVectorStore:
    """Persist vectors to Qdrant using its HTTP API and per-point ownership."""

    def __init__(
        self,
        config: Settings = settings,
        *,
        sparse_encoder: BM25SparseEncoder | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self._base_url = config.QDRANT_URL.rstrip("/")
        self._sparse = sparse_encoder or BM25SparseEncoder()
        self._transport = transport
        self._collection_modes: dict[str, str] = {}

    @staticmethod
    def collection_name(user_id: str) -> str:
        """Return a stable Qdrant collection name for the verified user ID."""
        normalized = user_id.strip()
        if not normalized:
            raise ValueError("A verified user ID is required for vector storage")
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", normalized)
        if safe_id != normalized:
            suffix = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
            safe_id = f"{safe_id[:110]}_{suffix}"
        return f"collection_{safe_id[:128]}"

    @classmethod
    def _collection_path(cls, user_id: str) -> str:
        return quote(cls.collection_name(user_id), safe="")

    def _client(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout,
            trust_env=False,
            transport=self._transport,
        )

    async def ensure_collection(self, user_id: str) -> str:
        """Ensure collection/index setup and return its mode, retrying transient timeouts."""
        return await retry_async(
            lambda: self._ensure_collection_once(user_id),
            operation_name="qdrant_ensure_collection",
            logger=logger,
        )

    async def _ensure_collection_once(self, user_id: str) -> str:
        """Create the user-scoped hybrid collection and required tenant filter indexes."""
        collection = self._collection_path(user_id)
        cached = self._collection_modes.get(collection)
        if cached is not None:
            return cached
        headers = self._headers()
        async with self._client(30) as client:
            response = await client.get(f"/collections/{collection}", headers=headers)
            if response.status_code == 404:
                response = await client.put(
                    f"/collections/{collection}",
                    headers=headers,
                    json={
                        "vectors": {
                            DENSE_VECTOR_NAME: {"size": self._config.QDRANT_VECTOR_SIZE, "distance": "Cosine"},
                        },
                        "sparse_vectors": {SPARSE_VECTOR_NAME: {"modifier": "idf"}},
                    },
                )
                if response.status_code == 409:
                    # Created concurrently; read back whatever schema won.
                    response = await client.get(f"/collections/{collection}", headers=headers)
                    self._raise_response(response, "Qdrant collection lookup failed")
                    mode = self._detect_mode(response.json())
                elif response.status_code in {200, 201}:
                    mode = MODE_HYBRID
                else:
                    self._raise_response(response, "Qdrant collection creation failed")
                    raise ProviderError("Qdrant collection creation returned an unexpected status")
            elif response.status_code != 200:
                self._raise_response(response, "Qdrant collection lookup failed")
            else:
                mode = self._detect_mode(response.json())

            for field_name in ("tenant_id", "user_id", "chatbot_id", "upload_id"):
                response = await client.put(
                    f"/collections/{collection}/index?wait=true",
                    headers=headers,
                    json={"field_name": field_name, "field_schema": "keyword"},
                )
                if response.is_error and "already exists" in response.text.lower():
                    continue
                self._raise_response(response, f"Qdrant payload index creation failed for {field_name}")

        if mode == MODE_LEGACY_DENSE:
            logger.warning(
                "Qdrant collection predates hybrid search; using dense-only retrieval until it is recreated and retrained",
                extra={"collection": collection},
            )
        self._collection_modes[collection] = mode
        return mode

    @staticmethod
    def _detect_mode(body: dict[str, Any]) -> str:
        params = body.get("result", {}).get("config", {}).get("params", {})
        vectors = params.get("vectors")
        sparse_vectors = params.get("sparse_vectors") or {}
        if isinstance(vectors, dict) and DENSE_VECTOR_NAME in vectors and SPARSE_VECTOR_NAME in sparse_vectors:
            return MODE_HYBRID
        if isinstance(vectors, dict) and "size" in vectors:
            return MODE_LEGACY_DENSE
        raise ProviderError("Qdrant collection has an unsupported vector schema")

    async def upsert(
        self,
        context: TenantContext,
        chunks: tuple[TextChunk, ...],
        vectors: list[list[float]],
    ) -> tuple[str, ...]:
        """Upsert dense (and, in hybrid collections, BM25 sparse) vectors with ownership payloads."""
        if len(chunks) != len(vectors):
            logger.error(
                "chunk and vector counts do not match",
                extra={"chunk_count": len(chunks), "vector_count": len(vectors), "user_id": context.user_id},
            )
            raise ValueError("chunk and vector counts do not match")
        collection = self._collection_path(context.user_id)
        try:
            mode = await self.ensure_collection(context.user_id)
        except Exception:
            logger.exception("Qdrant ensure_collection failed during upsert", extra={"user_id": context.user_id})
            raise
        points: list[dict[str, Any]] = []
        point_ids: list[str] = []
        for chunk, vector in zip(chunks, vectors):
            if len(vector) != self._config.QDRANT_VECTOR_SIZE:
                logger.error(
                    "embedding dimensions do not match Qdrant collection",
                    extra={
                        "vector_size": len(vector),
                        "expected": self._config.QDRANT_VECTOR_SIZE,
                        "user_id": context.user_id,
                    },
                )
                raise ValueError("embedding dimensions do not match Qdrant collection")
            payload = dict(chunk.metadata)
            required = {"tenant_id", "user_id", "chatbot_id", "upload_id"}
            if not required.issubset(payload):
                logger.error("chunk metadata is missing tenant/chatbot/upload scope", extra={"user_id": context.user_id})
                raise ValueError("chunk metadata is missing tenant/chatbot/upload scope")
            if payload["tenant_id"] != context.tenant_id or payload["user_id"] != context.user_id:
                logger.error("chunk ownership does not match verified context", extra={"user_id": context.user_id})
                raise ValueError("chunk ownership does not match verified context")
            source_name = str(payload.get("source_name", ""))
            point_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"{payload['chatbot_id']}:{payload['upload_id']}:{source_name}:{chunk.index}",
                )
            )
            point_ids.append(point_id)
            points.append(
                {
                    "id": point_id,
                    "vector": self._point_vector(mode, vector, chunk.content),
                    "payload": {**payload, "text": chunk.content, "chunk_index": chunk.index},
                }
            )
        try:
            async def upsert_points() -> None:
                async with self._client(60) as client:
                    response = await client.put(
                        f"/collections/{collection}/points?wait=true",
                        headers=self._headers(),
                        json={"points": points},
                    )
                    self._raise_response(response, "Qdrant vector upsert failed")

            await retry_async(
                upsert_points,
                operation_name="qdrant_vector_upsert",
                logger=logger,
            )
        except Exception:
            logger.exception("Qdrant vector upsert failed", extra={"user_id": context.user_id, "point_count": len(points)})
            raise
        return tuple(point_ids)

    def _point_vector(self, mode: str, dense: list[float], text: str) -> Any:
        if mode == MODE_LEGACY_DENSE:
            return dense
        named: dict[str, Any] = {DENSE_VECTOR_NAME: dense}
        sparse = self._sparse.encode_document(text)
        if not sparse.is_empty:
            named[SPARSE_VECTOR_NAME] = sparse.to_qdrant()
        return named

    async def search(
        self,
        context: TenantContext,
        chatbot_id: str,
        vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> tuple[RetrievedChunk, ...]:
        """Dense-only search over vectors belonging to the verified user and chatbot."""
        collection = self._collection_path(context.user_id)
        mode = await self.ensure_collection(context.user_id)
        query_vector: Any = vector if mode == MODE_LEGACY_DENSE else {"name": DENSE_VECTOR_NAME, "vector": vector}
        try:
            async with self._client(30) as client:
                response = await client.post(
                    f"/collections/{collection}/points/search",
                    headers=self._headers(),
                    json={
                        "vector": query_vector,
                        "limit": top_k,
                        "with_payload": True,
                        "filter": self._owner_filter(context, chatbot_id, filters),
                    },
                )
                self._raise_response(response, "Qdrant vector search failed")
        except Exception:
            logger.exception(
                "Qdrant vector search failed",
                extra={"user_id": context.user_id, "chatbot_id": chatbot_id},
            )
            raise
        return self._to_chunks(response.json().get("result", []))

    async def hybrid_search(
        self,
        context: TenantContext,
        chatbot_id: str,
        vector: list[float],
        query_text: str,
        top_k: int,
        *,
        prefetch_limit: int,
        filters: dict[str, Any] | None = None,
    ) -> tuple[RetrievedChunk, ...]:
        """Dense + BM25 search fused with Reciprocal Rank Fusion, scoped to the user and chatbot.

        Falls back to dense-only search for legacy collections or queries with no keyword terms.
        """
        collection = self._collection_path(context.user_id)
        mode = await self.ensure_collection(context.user_id)
        sparse = self._sparse.encode_query(query_text)
        if mode == MODE_LEGACY_DENSE or sparse.is_empty:
            return await self.search(context, chatbot_id, vector, top_k, filters)

        owner_filter = self._owner_filter(context, chatbot_id, filters)
        limit = max(prefetch_limit, top_k)
        body = {
            "prefetch": [
                {"query": vector, "using": DENSE_VECTOR_NAME, "limit": limit, "filter": owner_filter},
                {"query": sparse.to_qdrant(), "using": SPARSE_VECTOR_NAME, "limit": limit, "filter": owner_filter},
            ],
            "query": {"fusion": "rrf"},
            "filter": owner_filter,
            "limit": top_k,
            "with_payload": True,
        }
        try:
            async with self._client(30) as client:
                response = await client.post(
                    f"/collections/{collection}/points/query",
                    headers=self._headers(),
                    json=body,
                )
                self._raise_response(response, "Qdrant hybrid search failed")
        except Exception:
            logger.exception(
                "Qdrant hybrid search failed",
                extra={"user_id": context.user_id, "chatbot_id": chatbot_id},
            )
            raise
        result = response.json().get("result", {})
        points = result.get("points", []) if isinstance(result, dict) else result
        return self._to_chunks(points)

    @staticmethod
    def _owner_filter(
        context: TenantContext,
        chatbot_id: str,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        must = [
            {"key": "tenant_id", "match": {"value": context.tenant_id}},
            {"key": "user_id", "match": {"value": context.user_id}},
            {"key": "chatbot_id", "match": {"value": chatbot_id}},
        ]
        for key, value in (filters or {}).items():
            must.append({"key": key, "match": {"value": value}})
        return {"must": must}

    @staticmethod
    def _to_chunks(points: list[dict[str, Any]]) -> tuple[RetrievedChunk, ...]:
        results: list[RetrievedChunk] = []
        for item in points:
            payload = item.get("payload") or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(item["id"]),
                    document_id=str(payload.get("upload_id", "")),
                    tenant_id=str(payload.get("tenant_id", "")),
                    content=str(payload.get("text", "")),
                    score=float(item.get("score", 0)),
                    metadata=payload,
                )
            )
        return tuple(results)

    async def delete_upload(self, context: TenantContext, chatbot_id: str, upload_id: str) -> None:
        """Delete upload vectors, retrying transient network timeouts."""
        await retry_async(
            lambda: self._delete_upload_once(context, chatbot_id, upload_id),
            operation_name="qdrant_delete_upload",
            logger=logger,
        )

    async def _delete_upload_once(self, context: TenantContext, chatbot_id: str, upload_id: str) -> None:
        """Delete vectors using all ownership keys, never by client ID alone."""
        collection = self._collection_path(context.user_id)
        await self.ensure_collection(context.user_id)
        try:
            async with self._client(30) as client:
                response = await client.post(
                    f"/collections/{collection}/points/delete?wait=true",
                    headers=self._headers(),
                    json={
                        "filter": {
                            "must": [
                                {"key": "tenant_id", "match": {"value": context.tenant_id}},
                                {"key": "user_id", "match": {"value": context.user_id}},
                                {"key": "chatbot_id", "match": {"value": chatbot_id}},
                                {"key": "upload_id", "match": {"value": upload_id}},
                            ]
                        }
                    },
                )
                self._raise_response(response, "Qdrant vector deletion failed")
        except Exception:
            logger.exception(
                "Qdrant vector deletion failed",
                extra={"user_id": context.user_id, "chatbot_id": chatbot_id, "upload_id": upload_id},
            )
            raise

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._config.QDRANT_API_KEY:
            headers["api-key"] = self._config.QDRANT_API_KEY
        return headers

    @staticmethod
    def _raise_response(response: httpx.Response, message: str) -> None:
        if response.is_error:
            logger.error(
                message,
                extra={"status_code": response.status_code, "response_text": response.text[:500]},
            )
            raise ProviderError(message)
