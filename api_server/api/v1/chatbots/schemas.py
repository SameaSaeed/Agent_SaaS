"""Training request and response schemas."""

from datetime import datetime
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, model_validator

from modules.chunking.markdown import DEFAULT_MAX_TOKENS, DEFAULT_MIN_TOKENS, DEFAULT_OVERLAP_TOKENS, DEFAULT_TARGET_TOKENS


class FixedChunkingRequest(BaseModel):
    """Fixed-size windows; split every 1000 characters by default."""

    strategy: Literal["fixed"] = "fixed"
    chunk_size: int = Field(default=1000, gt=0, le=10000, description="Maximum characters per chunk.")
    overlap: int = Field(default=0, ge=0, le=9999, description="Characters repeated between adjacent chunks.")


class RecursiveChunkingRequest(BaseModel):
    """Boundary-aware recursive chunks; defaults to 500 characters and 100 overlap."""

    strategy: Literal["recursive"] = "recursive"
    chunk_size: int = Field(default=500, gt=0, le=10000, description="Target maximum characters per chunk.")
    overlap: int = Field(default=100, ge=0, le=9999, description="Characters repeated between adjacent chunks.")

    @model_validator(mode="after")
    def validate_overlap(self) -> "RecursiveChunkingRequest":
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self


class SemanticChunkingRequest(BaseModel):
    """Semantic boundaries with a 1,500-character minimum and 10,000 maximum."""

    strategy: Literal["semantic"] = "semantic"
    min_chunk_size: int = Field(default=1500, gt=0, le=10000, description="Minimum semantic chunk length in characters; a shorter whole document remains one chunk.")
    max_chunk_size: int = Field(default=10000, gt=0, le=10000, description="Maximum semantic chunk length in characters.")
    breakpoint_percentile: float = Field(default=95.0, ge=0, le=100)

    @model_validator(mode="after")
    def validate_chunk_size_range(self) -> "SemanticChunkingRequest":
        if self.min_chunk_size > self.max_chunk_size:
            raise ValueError("min_chunk_size must not exceed max_chunk_size")
        if self.min_chunk_size * 2 > self.max_chunk_size + 1:
            raise ValueError("max_chunk_size must be large enough to keep every split chunk above min_chunk_size")
        return self


class AgenticChunkingRequest(BaseModel):
    """Selector-based boundaries constrained by minimum and maximum sizes."""

    strategy: Literal["agentic"] = "agentic"
    min_chunk_size: int = Field(default=200, gt=0, le=10000)
    max_chunk_size: int = Field(default=1000, gt=0, le=10000)

    @model_validator(mode="after")
    def validate_chunk_size_range(self) -> "AgenticChunkingRequest":
        if self.min_chunk_size > self.max_chunk_size:
            raise ValueError("min_chunk_size must not exceed max_chunk_size")
        return self


class HierarchicalChunkingRequest(BaseModel):
    """Hierarchical sections, subdivided when they exceed the configured maximum."""

    strategy: Literal["hierarchical"] = "hierarchical"
    chunk_size: int = Field(default=1200, gt=0, le=10000)
    overlap: int = Field(default=100, ge=0, le=9999)
    min_chunk_size: int = Field(default=200, gt=0, le=10000)
    max_chunk_size: int = Field(default=1200, gt=0, le=10000)

    @model_validator(mode="after")
    def validate_chunk_size_range(self) -> "HierarchicalChunkingRequest":
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        if self.min_chunk_size > self.max_chunk_size:
            raise ValueError("min_chunk_size must not exceed max_chunk_size")
        return self


class SentenceChunkingRequest(BaseModel):
    """Sentence-boundary chunks with a 500-character target by default."""

    strategy: Literal["sentence"] = "sentence"
    chunk_size: int = Field(default=500, gt=0, le=10000)


class MarkdownChunkingRequest(BaseModel):
    """Heading-aware Markdown chunks sized in tokens: target, hard maximum, overlap, and merge threshold."""

    strategy: Literal["markdown"] = "markdown"
    chunk_size: int = Field(
        default=DEFAULT_TARGET_TOKENS,
        gt=0,
        le=128000,
        description="Target tokens per chunk. Whole sections and small sibling sections are packed up to this size.",
    )
    max_chunk_size: int = Field(
        default=DEFAULT_MAX_TOKENS,
        gt=0,
        le=128000,
        description="Hard ceiling in tokens. A single code block, table, or list may grow to this before it is split.",
    )
    overlap: int = Field(
        default=DEFAULT_OVERLAP_TOKENS,
        ge=0,
        le=127999,
        description="Tokens of trailing prose repeated between consecutive pieces of one split section.",
    )
    min_chunk_size: int = Field(
        default=DEFAULT_MIN_TOKENS,
        ge=0,
        le=128000,
        description="Sections smaller than this many tokens are merged with related sibling sections.",
    )

    @model_validator(mode="after")
    def validate_token_sizes(self) -> "MarkdownChunkingRequest":
        if self.chunk_size > self.max_chunk_size:
            raise ValueError("chunk_size must not exceed max_chunk_size")
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        if self.min_chunk_size > self.chunk_size:
            raise ValueError("min_chunk_size must not exceed chunk_size")
        return self


ChunkingRequest = Annotated[
    Union[
        FixedChunkingRequest,
        RecursiveChunkingRequest,
        SemanticChunkingRequest,
        AgenticChunkingRequest,
        HierarchicalChunkingRequest,
        SentenceChunkingRequest,
        MarkdownChunkingRequest,
    ],
    Field(discriminator="strategy"),
]


class TrainRequest(BaseModel):
    """Start incremental training for the caller's chatbot.

    ``chatbot_id`` is optional: omit it to reuse the user's existing chatbot or
    create a random one on first train. New uploads are appended to that chatbot.
    """

    userid: str = Field(min_length=1, max_length=128)
    role: Literal["admin", "provider", "network"]
    chatbot_id: str | None = Field(default=None, min_length=1, max_length=128)
    chunking: ChunkingRequest = Field(default_factory=RecursiveChunkingRequest)


class TrainingDocumentResult(BaseModel):
    """One upload's training outcome."""

    upload_id: str
    status: Literal["queued", "processing", "completed", "failed", "cancelled"]
    chunk_count: int = 0
    failure_code: str | None = None


class TrainAcceptedResponse(BaseModel):
    """Accepted asynchronous training job."""

    job_id: str
    chatbot_id: str
    status: str
    total_documents: int
    message: str


TrainingJobStatusFilter = Literal[
    "queued",
    "processing",
    "cancelling",
    "completed",
    "completed_with_errors",
    "failed",
    "cancelled",
]


class TrainingJobSummary(BaseModel):
    """Job state without per-document results."""

    job_id: str
    chatbot_id: str
    status: str
    total_documents: int
    completed_documents: int
    failed_documents: int
    error_code: str | None = None
    attempts: int = 0
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    cancel_requested_at: datetime | None = None


class TrainingJobResponse(TrainingJobSummary):
    """Persisted background job progress and per-upload states."""

    documents: list[TrainingDocumentResult]


class TrainingJobListResponse(BaseModel):
    """One page of the caller's training jobs."""

    items: list[TrainingJobSummary]
    total: int
    limit: int
    offset: int
