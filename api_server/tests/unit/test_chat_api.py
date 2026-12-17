"""Public chatbot API tests."""

from fastapi.testclient import TestClient

from app import app
from app.factories import get_chat_service


class FakeChatService:
    async def send_message(self, request):
        return {
            "conversation_id": request.conversation_id or "conv-123",
            "answer": "Here is the answer.",
            "sources": [{"upload_id": "upload-1", "filename": "guide.txt", "source_name": "readme.txt", "score": 0.9}],
        }


def test_public_chat_endpoint_accepts_chatbot_id_without_auth():
    app.dependency_overrides[get_chat_service] = lambda: FakeChatService()
    client = TestClient(app)

    response = client.post(
        "/api/v1/chat",
        json={"chatbot_id": "bot-1", "message": "What is the answer?"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Here is the answer."
    app.dependency_overrides.clear()


def test_public_chat_endpoint_uses_chatbot_id_and_returns_sources():
    app.dependency_overrides[get_chat_service] = lambda: FakeChatService()
    client = TestClient(app)

    response = client.post(
        "/api/v1/chat",
        json={"chatbot_id": "bot-2", "conversation_id": "conv-abc", "message": "Explain this."},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["conversation_id"] == "conv-abc"
    assert payload["sources"][0]["upload_id"] == "upload-1"
    app.dependency_overrides.clear()
