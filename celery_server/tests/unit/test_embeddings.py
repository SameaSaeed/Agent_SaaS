from modules.embeddings.factory import EmbeddingFactory
from modules.embeddings.registry import EmbeddingRegistry


def test_registry_contains_supported_providers():
    registry = EmbeddingRegistry()
    names = registry.list()
    expected = {"openai", "huggingface", "cohere", "voyage", "ollama", "vllm"}
    assert expected.issubset(names)


def test_factory_creates_ollama_provider_without_network_call():
    provider = EmbeddingFactory.create("ollama", model="nomic-embed-text")
    assert provider.name == "ollama"
    assert provider.model_name == "nomic-embed-text"


def test_factory_creates_vllm_api_embedding_provider():
    provider = EmbeddingFactory.create("vllm", model="test-embedding")

    assert provider.name == "vllm"
    assert provider.model_name == "test-embedding"


def test_factory_rejects_unknown_provider():
    try:
        EmbeddingFactory.create("unknown-provider", model="demo")
        assert False, "Expected ValueError for unsupported provider"
    except ValueError:
        pass


def test_vllm_embedding_requests_are_serial():
    import asyncio

    provider = EmbeddingFactory.create("vllm", model="test-embedding")
    events = []

    async def fake_embed(text, task):
        events.append("start:" + text)
        await asyncio.sleep(0)
        events.append("done:" + text)
        return [1.0, 2.0]

    provider._embed = fake_embed

    result = asyncio.run(provider.embed_documents(["first", "second", "third"]))

    assert len(result) == 3
    assert events == [
        "start:first", "done:first",
        "start:second", "done:second",
        "start:third", "done:third",
    ]


def test_vllm_long_text_is_embedded_in_windows_within_the_server_limit():
    import asyncio
    import math

    import httpx

    from modules.embeddings.providers.vllm_api import VLLMAPIEmbeddingAdapter

    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        text = json.loads(request.content)["text"]
        sent.append(text)
        if len(text) > 8192:
            return httpx.Response(422, json={"detail": "text too long"})
        return httpx.Response(200, json={"embedding": [1.0, 0.0] if len(sent) == 1 else [0.0, 1.0]})

    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient
    httpx.AsyncClient = lambda **kwargs: real_client(transport=transport, **kwargs)
    try:
        provider = VLLMAPIEmbeddingAdapter(base_url="http://embed.test")
        paragraph = "word " * 900
        text = "\n\n".join([paragraph.strip()] * 3)  # ~13.5k chars
        vector = asyncio.run(provider._embed(text, "search_document"))
    finally:
        httpx.AsyncClient = real_client

    # Three ~4.5k-char paragraphs: windows break at paragraph boundaries, never mid-paragraph.
    assert len(sent) == 3 and all(len(piece) <= 8192 for piece in sent)
    assert all(piece.strip() == paragraph.strip() for piece in sent)
    assert abs(math.hypot(*vector) - 1.0) < 1e-9 and vector[0] > 0 and vector[1] > 0


def test_vllm_rejected_input_raises_specific_error():
    import asyncio

    import httpx
    import pytest

    from modules.chatbots.training import TrainingService
    from modules.embeddings.providers.vllm_api import EmbeddingInputRejectedError, VLLMAPIEmbeddingAdapter

    transport = httpx.MockTransport(lambda request: httpx.Response(422, json={"detail": "bad"}))
    real_client = httpx.AsyncClient
    httpx.AsyncClient = lambda **kwargs: real_client(transport=transport, **kwargs)
    try:
        with pytest.raises(EmbeddingInputRejectedError) as raised:
            asyncio.run(VLLMAPIEmbeddingAdapter(base_url="http://embed.test")._embed("hi", "search_query"))
    finally:
        httpx.AsyncClient = real_client
    assert TrainingService._failure_code(raised.value) == "embedding_input_rejected"


def test_windows_prefer_paragraph_breaks_and_respect_the_limit():
    from modules.embeddings.providers.vllm_api import split_into_windows

    text = "\n\n".join(["a" * 3000, "b" * 3000, "c" * 3000])
    windows = split_into_windows(text, 8192)
    assert windows == ["a" * 3000 + "\n\n" + "b" * 3000, "c" * 3000]
    assert all(len(window) <= 100 for window in split_into_windows("x" * 1000, 100))
