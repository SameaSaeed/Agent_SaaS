"""LangChain chat provider selection and adapter tests."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from infrastructure.llm.base import GenerationRequest
from infrastructure.llm.factory import ChatModelFactory, LangChainChatModelAdapter
import infrastructure.llm.providers as llm_providers
from shared.config.config import Settings
from shared.exceptions.exceptions import ConfigurationError, ProviderError
from shared.schemas.models import ChatMessage


def test_factory_builds_ollama_provider():
    model = ChatModelFactory.create(Settings(LLM_PROVIDER="ollama", OLLAMA_CHAT_MODEL="test-chat"))

    assert isinstance(model, LangChainChatModelAdapter)
    assert model._provider == "ollama"
    assert model._model_name == "test-chat"
    assert model._model.model == "test-chat"


def test_factory_builds_vllm_openai_compatible_provider(monkeypatch):
    monkeypatch.setattr(
        llm_providers,
        "ChatOpenAI",
        lambda **kwargs: SimpleNamespace(**kwargs, openai_api_base=kwargs["base_url"]),
    )
    model = ChatModelFactory.create(
        Settings(
            LLM_PROVIDER="vllm-direct",
            VLLM_BASE_URL="http://localhost:8000/v1",
            VLLM_API_KEY="EMPTY",
            VLLM_MODEL="local-instruct-model",
        )
    )

    assert model._provider == "vllm"
    assert model._model_name == "local-instruct-model"
    assert model._model.openai_api_base == "http://localhost:8000/v1"


def test_factory_builds_vllm_api_provider():
    model = ChatModelFactory.create(Settings(LLM_PROVIDER="vllm"))

    assert isinstance(model, llm_providers.VLLMAPIChatModel)
    assert model._base_url.endswith("ngrok-free.dev")


def test_factory_builds_grok_openai_compatible_provider(monkeypatch):
    monkeypatch.setattr(
        llm_providers,
        "ChatOpenAI",
        lambda **kwargs: SimpleNamespace(**kwargs, openai_api_base=kwargs["base_url"]),
    )
    model = ChatModelFactory.create(
        Settings(LLM_PROVIDER="grok", GROK_API_KEY="test-key", GROK_MODEL="grok-test")
    )

    assert model._provider == "grok"
    assert model._model_name == "grok-test"
    assert model._model.openai_api_base == "https://api.x.ai/v1"


def test_grok_requires_api_key():
    with pytest.raises(ConfigurationError, match="GROK_API_KEY is required"):
        ChatModelFactory.create(Settings(LLM_PROVIDER="grok", GROK_API_KEY=None))


def test_factory_rejects_unknown_provider():
    with pytest.raises(ConfigurationError, match="Available providers:.*grok.*ollama.*vllm"):
        ChatModelFactory.create(Settings(LLM_PROVIDER="unsupported"))


def test_registry_can_select_an_added_provider_without_factory_branch():
    class CustomChatModel:
        async def generate(self, request):
            raise NotImplementedError

        async def stream(self, request):
            raise NotImplementedError

    ChatModelFactory.register("custom-test", lambda _config: CustomChatModel())
    try:
        result = ChatModelFactory.create(Settings(LLM_PROVIDER="custom-test"))
        assert isinstance(result, CustomChatModel)
    finally:
        ChatModelFactory.unregister("custom-test")


def test_registry_rejects_duplicate_provider_registration():
    with pytest.raises(ValueError, match="already registered"):
        ChatModelFactory.register("ollama", lambda _config: None)


def test_langchain_adapter_normalizes_generation_and_usage():
    class FakeModel:
        async def ainvoke(self, messages, **kwargs):
            assert messages == [{"role": "user", "content": "Hello"}]
            assert kwargs == {"temperature": 0.2, "max_tokens": 30}
            return SimpleNamespace(
                content="Hello from the model",
                usage_metadata={"input_tokens": 12, "output_tokens": 5, "total_tokens": 17},
            )

    adapter = LangChainChatModelAdapter(
        FakeModel(), provider="test", model_name="test-model", max_token_parameter="max_tokens"
    )
    result = asyncio.run(
        adapter.generate(
            GenerationRequest(
                messages=(ChatMessage(role="user", content="Hello"),),
                max_tokens=30,
                temperature=0.2,
            )
        )
    )

    assert result.message.content == "Hello from the model"
    assert result.provider == "test"
    assert result.model_name == "test-model"
    assert result.usage == {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17}


def test_langchain_adapter_wraps_provider_errors():
    class BrokenModel:
        async def ainvoke(self, *_args, **_kwargs):
            raise RuntimeError("network detail should not leak")

    adapter = LangChainChatModelAdapter(
        BrokenModel(), provider="grok", model_name="grok-test", max_token_parameter="max_tokens"
    )
    with pytest.raises(ProviderError, match="grok chat service is unavailable"):
        asyncio.run(adapter.generate(GenerationRequest(messages=(ChatMessage(role="user", content="Hi"),))))


def test_langchain_adapter_retries_chat_timeout_then_returns_response():
    class FlakyModel:
        attempts = 0

        async def ainvoke(self, *_args, **_kwargs):
            self.attempts += 1
            if self.attempts == 1:
                raise httpx.ReadTimeout("temporary model timeout")
            return SimpleNamespace(content="Recovered response", usage_metadata={})

    model = FlakyModel()
    adapter = LangChainChatModelAdapter(
        model, provider="ollama", model_name="gpt-oss", max_token_parameter="num_predict"
    )

    result = asyncio.run(adapter.generate(GenerationRequest(messages=(ChatMessage(role="user", content="Hi"),))))

    assert model.attempts == 2
    assert result.message.content == "Recovered response"
