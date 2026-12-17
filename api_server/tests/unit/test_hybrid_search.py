"""Hybrid (dense + BM25) retrieval tests."""

import asyncio
import json
from types import SimpleNamespace

import httpx

from modules.chat.chat import ChatService
from modules.chat.schemas import ChatRequest
from modules.chunking.base import ChunkItem
from modules.retrieval.base import RetrievedChunk
from modules.retrieval.hybrid import HybridRetriever
from modules.retrieval.sparse import BM25SparseEncoder
from modules.vector_store.adapters import QdrantVectorStore
from shared.config.config import settings
from shared.schemas.models import TenantContext

CONTEXT = TenantContext(tenant_id="user-alice", user_id="alice")
DIMS = 4


def _config(**overrides):
    return settings.model_copy(update={"QDRANT_URL": "http://qdrant.test", "QDRANT_VECTOR_SIZE": DIMS, **overrides})


class QdrantRecorder:
    """httpx mock transport handler that records requests and serves canned Qdrant responses."""

    def __init__(self, collection_params=None, query_points=None, search_points=None):
        self.requests: list[tuple[str, str, dict]] = []
        self.collection_params = collection_params
        self.query_points = query_points or []
        self.search_points = search_points or []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        path = request.url.path
        self.requests.append((request.method, path, body))
        if request.method == "GET" and path.startswith("/collections/"):
            if self.collection_params is None:
                return httpx.Response(404, json={"status": {"error": "Not found"}})
            return httpx.Response(200, json={"result": {"config": {"params": self.collection_params}}})
        if path.endswith("/points/query"):
            return httpx.Response(200, json={"result": {"points": self.query_points}})
        if path.endswith("/points/search"):
            return httpx.Response(200, json={"result": self.search_points})
        return httpx.Response(200, json={"result": True, "status": "ok"})

    def find(self, suffix: str, method: str | None = None) -> list[dict]:
        return [body for m, path, body in self.requests if path.endswith(suffix) and (method is None or m == method)]


def _store(recorder: QdrantRecorder) -> QdrantVectorStore:
    return QdrantVectorStore(_config(), transport=httpx.MockTransport(recorder))


HYBRID_PARAMS = {"vectors": {"dense": {"size": DIMS, "distance": "Cosine"}}, "sparse_vectors": {"bm25": {"modifier": "idf"}}}
LEGACY_PARAMS = {"vectors": {"size": DIMS, "distance": "Cosine"}}


def _point(point_id: str, text: str, score: float = 0.5) -> dict:
    return {
        "id": point_id,
        "score": score,
        "payload": {"tenant_id": "user-alice", "user_id": "alice", "chatbot_id": "bot-1", "upload_id": "up-1", "text": text},
    }


# --- BM25 encoder -----------------------------------------------------------------


def test_tokenizer_lowercases_and_drops_stopwords():
    assert BM25SparseEncoder.tokenize("The Refund POLICY is 30 days, and x") == ["refund", "policy", "30", "days"]


def test_document_vector_is_sorted_unique_and_rewards_repeated_terms():
    encoder = BM25SparseEncoder()
    vector = encoder.encode_document("refund refund refund policy")
    assert list(vector.indices) == sorted(set(vector.indices))
    weights = dict(zip(vector.indices, vector.values))
    assert weights[encoder.term_index("refund")] > weights[encoder.term_index("policy")] > 0


def test_query_vector_uses_unit_weights_and_stable_indices():
    encoder = BM25SparseEncoder()
    first = encoder.encode_query("refund policy refund")
    second = BM25SparseEncoder().encode_query("Policy REFUND")
    assert first == second
    assert set(first.values) == {1.0}
    assert len(first.indices) == 2


def test_empty_or_stopword_only_text_produces_empty_vector():
    encoder = BM25SparseEncoder()
    assert encoder.encode_document("").is_empty
    assert encoder.encode_query("what is the").is_empty


# --- Qdrant adapter ---------------------------------------------------------------


def test_new_collection_is_created_with_dense_and_idf_sparse_vectors():
    recorder = QdrantRecorder(collection_params=None)
    mode = asyncio.run(_store(recorder).ensure_collection("alice"))
    assert mode == "hybrid"
    create = [body for method, path, body in recorder.requests if method == "PUT" and path == "/collections/collection_alice"]
    assert create == [
        {"vectors": {"dense": {"size": DIMS, "distance": "Cosine"}}, "sparse_vectors": {"bm25": {"modifier": "idf"}}}
    ]


def test_upsert_writes_named_dense_and_bm25_vectors_in_hybrid_collection():
    recorder = QdrantRecorder(collection_params=HYBRID_PARAMS)
    chunk = ChunkItem(
        index=0,
        text="Refund policy: refunds within 30 days",
        metadata={"tenant_id": "user-alice", "user_id": "alice", "chatbot_id": "bot-1", "upload_id": "up-1"},
    )
    asyncio.run(_store(recorder).upsert(CONTEXT, (chunk,), [[0.1, 0.2, 0.3, 0.4]]))
    (body,) = recorder.find("/points", method="PUT")
    vector = body["points"][0]["vector"]
    assert vector["dense"] == [0.1, 0.2, 0.3, 0.4]
    assert vector["bm25"]["indices"] and len(vector["bm25"]["indices"]) == len(vector["bm25"]["values"])


def test_hybrid_search_fuses_dense_and_sparse_with_owner_filters():
    recorder = QdrantRecorder(
        collection_params=HYBRID_PARAMS,
        query_points=[_point("p1", "refunds within 30 days", 0.9), _point("p2", "contact support", 0.4)],
    )
    chunks = asyncio.run(
        _store(recorder).hybrid_search(CONTEXT, "bot-1", [0.1] * DIMS, "refund policy", 7, prefetch_limit=30)
    )
    (body,) = recorder.find("/points/query")
    assert body["query"] == {"fusion": "rrf"}
    assert body["limit"] == 7
    assert [arm["using"] for arm in body["prefetch"]] == ["dense", "bm25"]
    assert all(arm["limit"] == 30 for arm in body["prefetch"])
    expected_filter = {
        "must": [
            {"key": "tenant_id", "match": {"value": "user-alice"}},
            {"key": "user_id", "match": {"value": "alice"}},
            {"key": "chatbot_id", "match": {"value": "bot-1"}},
        ]
    }
    assert body["filter"] == expected_filter
    assert all(arm["filter"] == expected_filter for arm in body["prefetch"])
    assert [chunk.chunk_id for chunk in chunks] == ["p1", "p2"]
    assert chunks[0].content == "refunds within 30 days"


def test_legacy_dense_collection_falls_back_to_dense_search():
    recorder = QdrantRecorder(collection_params=LEGACY_PARAMS, search_points=[_point("p1", "old content")])
    chunks = asyncio.run(
        _store(recorder).hybrid_search(CONTEXT, "bot-1", [0.1] * DIMS, "refund policy", 7, prefetch_limit=30)
    )
    assert recorder.find("/points/query") == []
    (body,) = recorder.find("/points/search")
    assert body["vector"] == [0.1] * DIMS
    assert body["limit"] == 7
    assert [chunk.chunk_id for chunk in chunks] == ["p1"]


def test_query_without_keywords_uses_named_dense_search():
    recorder = QdrantRecorder(collection_params=HYBRID_PARAMS, search_points=[])
    asyncio.run(_store(recorder).hybrid_search(CONTEXT, "bot-1", [0.1] * DIMS, "what is it", 7, prefetch_limit=30))
    assert recorder.find("/points/query") == []
    (body,) = recorder.find("/points/search")
    assert body["vector"] == {"name": "dense", "vector": [0.1] * DIMS}


# --- Retriever and chat wiring ----------------------------------------------------


class FakeEmbeddings:
    async def embed_query(self, text):
        return [0.5] * DIMS


class FakeHybridStore:
    def __init__(self, chunks=()):
        self.calls = []
        self.chunks = tuple(chunks)

    async def hybrid_search(self, context, chatbot_id, vector, query_text, top_k, *, prefetch_limit):
        self.calls.append((chatbot_id, vector, query_text, top_k, prefetch_limit))
        return self.chunks[:top_k]


def test_hybrid_retriever_embeds_query_and_never_prefetches_fewer_than_top_k():
    store = FakeHybridStore()
    retriever = HybridRetriever(FakeEmbeddings(), store, prefetch_limit=5)
    asyncio.run(retriever.retrieve(CONTEXT, "bot-1", "refund policy", 7))
    assert store.calls == [("bot-1", [0.5] * DIMS, "refund policy", 7, 7)]


class FakeSession:
    def get(self, model, chatbot_id):
        return SimpleNamespace(status="trained", tenant_id="user-alice", user_id="alice", role="admin")


class CapturingChatModel:
    def __init__(self):
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        return SimpleNamespace(message=SimpleNamespace(content="answer"))


def _chunk(index: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"c{index}",
        document_id=f"up-{index}",
        tenant_id="user-alice",
        content=f"excerpt number {index}",
        score=1.0 / (index + 1),
        metadata={"source_name": f"doc{index}.txt", "chunk_index": index},
    )


def test_chat_sends_top_seven_hybrid_chunks_to_the_llm():
    assert settings.CHAT_RETRIEVAL_TOP_K == 7
    store = FakeHybridStore(_chunk(i) for i in range(10))
    model = CapturingChatModel()
    service = ChatService(
        session=FakeSession(),
        retriever=HybridRetriever(FakeEmbeddings(), store, prefetch_limit=30),
        chat_model=model,
    )
    response = asyncio.run(service.send_message(ChatRequest(chatbot_id="bot-1", message="refund policy")))

    assert store.calls[0][3] == 7
    system_prompt = model.requests[0].messages[0].content
    assert [f"[Source {n}]" in system_prompt for n in range(1, 9)] == [True] * 7 + [False]
    assert "excerpt number 6" in system_prompt and "excerpt number 7" not in system_prompt
    assert model.requests[0].metadata["retrieved_chunks"] == 7
    assert len(response.sources) == 7
