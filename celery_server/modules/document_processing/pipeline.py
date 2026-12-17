"""Document pipeline for parsing, chunking, embedding, and vector persistence."""

import logging

from modules.embeddings.base import EmbeddingProvider
from modules.chunking.base import ChunkingConfig
from modules.document_processing.parsers import DocumentParseError, DocumentParserRegistry, normalize_document_text
from modules.chunking.legacy_pipeline import ChunkingPipeline
from modules.vector_store.adapters import QdrantVectorStore
from shared.schemas.models import TenantContext

logger = logging.getLogger(__name__)


class DocumentProcessingPipeline:
    """Provide the full document-processing pipeline: parse -> chunk -> embed -> persist."""

    def __init__(
        self,
        *,
        parser_registry: DocumentParserRegistry,
        chunking_pipeline: ChunkingPipeline,
        embedding_provider: EmbeddingProvider,
        vector_store: QdrantVectorStore,
    ) -> None:
        self._parsers = parser_registry
        self._chunks = chunking_pipeline
        self._embeddings = embedding_provider
        self._vectors = vector_store

    async def process(
        self,
        *,
        filename: str,
        content: bytes,
        context: TenantContext,
        chatbot_id: str,
        upload_id: str,
        chunking: ChunkingConfig,
        source_name: str,
    ) -> list[dict[str, object]]:
        """Run the configured document-processing pipeline for one source document."""
        parsed = await self._parsers.parse(filename, content)
        normalized = normalize_document_text(parsed.text)
        if not normalized.strip():
            logger.error(
                "Document contains no extractable text",
                extra={"source_filename": filename, "upload_id": upload_id, "chatbot_id": chatbot_id},
            )
            raise DocumentParseError("Document contains no extractable text")

        metadata = {
            "tenant_id": context.tenant_id,
            "user_id": context.user_id,
            "chatbot_id": chatbot_id,
            "upload_id": upload_id,
            "source_name": source_name,
            "source_filename": filename,
            "source_type": "file",
            "parser_metadata": parsed.metadata,
            "chunk_strategy": chunking.strategy,
        }
        rows: list[dict[str, object]] = []
        chunks: list = []

        async for chunk in self._chunks.stream(normalized, metadata, strategy=chunking):
            chunks.append(chunk)
            log_context = {
                "tenant_id": context.tenant_id,
                "user_id": context.user_id,
                "chatbot_id": chatbot_id,
                "upload_id": upload_id,
                "source_filename": filename,
                "chunk_index": chunk.index,
                "chunk_count": len(chunks),
                "chunk_char_count": len(chunk.content),
                "chunk_strategy": chunking.strategy,
            }
            logger.info(
                f"Training chunk created: filename={filename} chunk_index={chunk.index} chars={len(chunk.content)}",
                extra=log_context,
            )

        batch_size = 1
        for offset in range(0, len(chunks), batch_size):
            batch = tuple(chunks[offset:offset + batch_size])
            embeddings = await self._embeddings.embed_documents([chunk.content for chunk in batch])
            if len(embeddings) != len(batch):
                logger.error(
                    "Embedding provider returned an invalid vector count",
                    extra={"source_filename": filename, "upload_id": upload_id, "vector_count": len(embeddings), "chunk_count": len(batch)},
                )
                raise DocumentParseError("Embedding provider returned an invalid vector count")

            vector_ids = await self._vectors.upsert(context, batch, embeddings)
            if len(vector_ids) != len(batch):
                logger.error(
                    "Vector store returned an invalid point count",
                    extra={"source_filename": filename, "upload_id": upload_id, "vector_count": len(vector_ids), "chunk_count": len(batch)},
                )
                raise DocumentParseError("Vector store returned an invalid point count")

            for batch_index, (chunk, vector_id) in enumerate(zip(batch, vector_ids)):
                embedded_chunk_count = offset + batch_index + 1
                logger.info(
                    "Training chunk embedded",
                    extra={
                        "tenant_id": context.tenant_id,
                        "user_id": context.user_id,
                        "chatbot_id": chatbot_id,
                        "upload_id": upload_id,
                        "source_filename": filename,
                        "chunk_index": chunk.index,
                        "embedded_chunk_count": embedded_chunk_count,
                        "embedding_model": self._embeddings.metadata.model_name,
                        "embedding_dimensions": len(embeddings[batch_index]),
                    },
                )
                logger.info(
                    "Training chunk indexed",
                    extra={
                        "tenant_id": context.tenant_id,
                        "user_id": context.user_id,
                        "chatbot_id": chatbot_id,
                        "upload_id": upload_id,
                        "source_filename": filename,
                        "chunk_index": chunk.index,
                        "embedded_chunk_count": embedded_chunk_count,
                        "vector_id": vector_id,
                    },
                )
                rows.append(
                    {
                        "tenant_id": context.tenant_id,
                        "user_id": context.user_id,
                        "source_name": source_name,
                        "chunk_index": chunk.index,
                        "content": chunk.content,
                        "metadata": dict(chunk.metadata),
                        "embedding_model": self._embeddings.metadata.model_name,
                        "vector_id": vector_id,
                    }
                )
        logger.info(
            "Document chunk processing finished",
            extra={
                "tenant_id": context.tenant_id,
                "user_id": context.user_id,
                "chatbot_id": chatbot_id,
                "upload_id": upload_id,
                "source_filename": filename,
                "chunk_strategy": chunking.strategy,
                "chunk_count": len(chunks),
                "embedded_chunk_count": len(rows),
            },
        )
        return rows
