"""Worker -> API callback client: auth header, payloads, and error mapping."""

import asyncio
import json

import httpx
import pytest

from infrastructure.messaging.api_client import (
    JobNotOwnedError,
    TrainingApiClient,
    TrainingApiRejectedError,
    TrainingApiUnavailableError,
)


def _client(handler) -> TrainingApiClient:
    return TrainingApiClient(
        base_url="http://api.test",
        token="secret",
        task_id="task-1",
        transport=httpx.MockTransport(handler),
        max_attempts=2,
    )


async def _call(handler, method: str, *args, **kwargs):
    async with _client(handler) as api:
        return await getattr(api, method)(*args, **kwargs)


def test_claim_sends_token_and_task_and_parses_documents():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["token"] = request.headers["X-Internal-Token"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "job_id": "job-1",
                "tenant_id": "t",
                "user_id": "u",
                "chatbot_id": "c",
                "strategy_config": {"strategy": "recursive"},
                "total_documents": 1,
                "documents": [
                    {"job_document_id": "d1", "upload_id": "up1", "filename": "a.txt", "source_type": "file", "storage_key": "k", "source_url": None}
                ],
            },
        )

    job = asyncio.run(_call(handler, "claim", "job-1", worker_id="w1"))

    assert seen == {
        "path": "/internal/v1/training/jobs/job-1/claim",
        "token": "secret",
        "body": {"task_id": "task-1", "worker_id": "w1"},
    }
    assert job.documents[0].storage_key == "k"


def test_claim_conflict_means_not_claimable():
    def handler(request):
        return httpx.Response(409, json={"detail": {"code": "job_not_claimable", "message": "no"}})

    assert asyncio.run(_call(handler, "claim", "job-1", worker_id="w1")) is None


def test_progress_conflict_means_job_is_owned_elsewhere():
    def handler(request):
        return httpx.Response(409, json={"detail": {"code": "job_not_owned", "message": "no"}})

    with pytest.raises(JobNotOwnedError):
        asyncio.run(_call(handler, "heartbeat", "job-1"))


def test_server_errors_are_retried_then_reported_as_unavailable():
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(503)

    with pytest.raises(TrainingApiUnavailableError):
        asyncio.run(_call(handler, "heartbeat", "job-1"))
    assert len(attempts) == 2


def test_network_errors_are_unavailable():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(TrainingApiUnavailableError):
        asyncio.run(_call(handler, "finish", "job-1", "finished"))


def test_invalid_requests_are_rejected_without_retry():
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(422, json={"detail": {"code": "chunk_owner_mismatch", "message": "bad"}})

    with pytest.raises(TrainingApiRejectedError) as raised:
        asyncio.run(_call(handler, "document_completed", "job-1", "d1", [{"x": 1}]))
    assert raised.value.code == "chunk_owner_mismatch"
    assert len(attempts) == 1
