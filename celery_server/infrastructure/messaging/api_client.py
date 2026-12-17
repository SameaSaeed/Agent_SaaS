"""HTTP client the Celery server uses to report to the API server.

The worker has no database. It claims jobs, reports per-document progress, and
finishes jobs through the API's internal routes (``/internal/v1/training/jobs``).

Error mapping:
* network error / timeout / 5xx  -> ``TrainingApiUnavailableError`` (transient; Celery retries the job)
* 409                            -> ``JobNotOwnedError`` (stop: cancelled, recovered, or owned elsewhere)
* other 4xx                      -> ``TrainingApiRejectedError`` (permanent; our request was invalid)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx

from shared.config.config import Settings, settings
from shared.contracts.tasks import INTERNAL_TOKEN_HEADER
from shared.utils.retry import RETRYABLE_TIMEOUTS, retry_async

logger = logging.getLogger(__name__)

JOBS_PATH = "/internal/v1/training/jobs"


class TrainingApiUnavailableError(RuntimeError):
    """The API server could not be reached or failed; safe to retry later."""


class JobNotOwnedError(RuntimeError):
    """The API says this task no longer owns the job; the worker must stop."""


class TrainingApiRejectedError(RuntimeError):
    """The API rejected the request as invalid (not retryable)."""

    def __init__(self, status_code: int, code: str | None, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


@dataclass(frozen=True)
class ClaimedDocument:
    job_document_id: str
    upload_id: str
    filename: str
    source_type: str
    storage_key: str | None = None
    source_url: str | None = None


@dataclass(frozen=True)
class ClaimedJob:
    job_id: str
    tenant_id: str
    user_id: str
    chatbot_id: str
    strategy_config: dict[str, Any]
    total_documents: int
    documents: tuple[ClaimedDocument, ...]


class TrainingApiClient:
    """Async client bound to one Celery task (``task_id`` fences stale workers)."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        task_id: str | None = None,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_attempts: int = 3,
    ) -> None:
        self._task_id = task_id
        self._max_attempts = max_attempts
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={INTERNAL_TOKEN_HEADER: token},
            timeout=timeout,
            transport=transport,
        )

    @classmethod
    def from_settings(cls, *, task_id: str | None = None, config: Settings = settings) -> TrainingApiClient:
        if not config.INTERNAL_API_TOKEN:
            raise TrainingApiRejectedError(0, "internal_api_not_configured", "INTERNAL_API_TOKEN is not set on the Celery server")
        return cls(
            base_url=config.API_INTERNAL_URL,
            token=config.INTERNAL_API_TOKEN,
            task_id=task_id,
            timeout=config.API_CALLBACK_TIMEOUT_SECONDS,
        )

    async def __aenter__(self) -> TrainingApiClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    # ----------------------------------------------------------------- calls

    async def claim(self, job_id: str, *, worker_id: str) -> ClaimedJob | None:
        """Claim the job; None means another worker owns it or it must not run."""
        try:
            data = await self._post(f"{JOBS_PATH}/{job_id}/claim", {"task_id": self._require_task_id(), "worker_id": worker_id})
        except JobNotOwnedError:
            return None
        except TrainingApiRejectedError as exc:
            if exc.status_code == 404:
                logger.warning("Training job no longer exists; dropping task", extra={"job_id": job_id})
                return None
            raise
        return ClaimedJob(
            job_id=data["job_id"],
            tenant_id=data["tenant_id"],
            user_id=data["user_id"],
            chatbot_id=data["chatbot_id"],
            strategy_config=dict(data["strategy_config"]),
            total_documents=int(data["total_documents"]),
            documents=tuple(ClaimedDocument(**document) for document in data["documents"]),
        )

    async def heartbeat(self, job_id: str) -> bool:
        data = await self._post(f"{JOBS_PATH}/{job_id}/heartbeat", {"task_id": self._require_task_id()})
        return bool(data["cancel_requested"])

    async def document_processing(self, job_id: str, job_document_id: str) -> bool:
        data = await self._post(
            f"{JOBS_PATH}/{job_id}/documents/{job_document_id}/processing",
            {"task_id": self._require_task_id()},
        )
        return bool(data["cancel_requested"])

    async def document_completed(self, job_id: str, job_document_id: str, chunks: list[dict[str, object]]) -> bool:
        data = await self._post(
            f"{JOBS_PATH}/{job_id}/documents/{job_document_id}/completed",
            {"task_id": self._require_task_id(), "chunks": chunks},
        )
        return bool(data["cancel_requested"])

    async def document_failed(self, job_id: str, job_document_id: str, failure_code: str) -> bool:
        data = await self._post(
            f"{JOBS_PATH}/{job_id}/documents/{job_document_id}/failed",
            {"task_id": self._require_task_id(), "failure_code": failure_code[:64]},
        )
        return bool(data["cancel_requested"])

    async def finish(self, job_id: str, outcome: str, error_code: str | None = None) -> str:
        data = await self._post(
            f"{JOBS_PATH}/{job_id}/finish",
            {"task_id": self._require_task_id(), "outcome": outcome, "error_code": error_code},
        )
        return str(data["status"])

    async def sweep(self) -> dict[str, list[str]]:
        return await self._post(f"{JOBS_PATH}/sweep", {})

    # ---------------------------------------------------------------- helpers

    def _require_task_id(self) -> str:
        if not self._task_id:
            raise ValueError("task_id is required for job callbacks")
        return self._task_id

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        async def send() -> httpx.Response:
            try:
                response = await self._client.post(path, json=payload)
            except httpx.HTTPError as exc:
                raise TrainingApiUnavailableError(f"API server unreachable: {type(exc).__name__}") from exc
            if response.status_code >= 500:
                raise TrainingApiUnavailableError(f"API server returned {response.status_code}")
            return response

        response = await retry_async(
            send,
            retry_on=RETRYABLE_TIMEOUTS + (TrainingApiUnavailableError,),
            operation_name="training_api_callback",
            logger=logger,
            max_attempts=self._max_attempts,
            context={"path": path},
        )
        if response.status_code == 409:
            raise JobNotOwnedError(self._error_message(response))
        if response.status_code >= 400:
            code, message = self._error_detail(response)
            raise TrainingApiRejectedError(response.status_code, code, message)
        return response.json()

    @staticmethod
    def _error_detail(response: httpx.Response) -> tuple[str | None, str]:
        try:
            detail = response.json().get("detail")
        except ValueError:
            return None, f"API server returned {response.status_code}"
        if isinstance(detail, dict):
            return detail.get("code"), str(detail.get("message", ""))
        return None, str(detail)

    @classmethod
    def _error_message(cls, response: httpx.Response) -> str:
        code, message = cls._error_detail(response)
        return f"{code}: {message}" if code else message
