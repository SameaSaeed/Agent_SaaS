"""Tests for registered placeholder API routes."""

import pytest
from fastapi.testclient import TestClient

from app import app


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/v1/dashboard"),
        ("get", "/api/v1/dashboard/analytics"),
        ("get", "/api/v1/chatbots"),
        ("post", "/api/v1/chatbots"),
        ("get", "/api/v1/chatbots/bot-1"),
        ("patch", "/api/v1/chatbots/bot-1"),
        ("delete", "/api/v1/chatbots/bot-1"),
        ("post", "/api/v1/chatbots/bot-1/activate"),
        ("post", "/api/v1/chatbots/bot-1/deactivate"),
        ("get", "/api/v1/failed-queries"),
        ("post", "/api/v1/failed-queries"),
        ("get", "/api/v1/failed-queries/query-1"),
        ("patch", "/api/v1/failed-queries/query-1"),
        ("delete", "/api/v1/failed-queries/query-1"),
    ],
)
def test_planned_routes_return_consistent_501_response(method: str, path: str):
    client = TestClient(app)

    response = getattr(client, method)(path)

    assert response.status_code == 501
    assert response.json()["code"] == "coming_soon"
    assert "coming soon" in response.json()["message"].lower()
