"""LangChain-backed and direct HTTP chat providers."""

import httpx

from infrastructure.llm.adapter import LangChainChatModelAdapter
from shared.config.config import Settings, settings
from shared.exceptions.exceptions import ConfigurationError
from infrastructure.llm.base import GenerationRequest, GenerationResult
from shared.schemas.models import ChatMessage
from shared.utils.retry import retry_async
import logging

logger = logging.getLogger(__name__)


class VLLMAPIChatModel:
    """Generate text through the vLLM-backed POST /generate API."""

    def __init__(self, config: Settings = settings) -> None:
        self._base_url = config.VLLM_API_URL.rstrip("/")
        self._timeout = config.VLLM_API_TIMEOUT_SECONDS
        self._model_name = "vllm-generation"

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        system_parts = [message.content for message in request.messages if message.role == "system"]
        prompt_parts = [message.content for message in request.messages if message.role != "system"]
        payload: dict[str, object] = {
            "prompt": "\n".join(prompt_parts),
            "max_tokens": request.max_tokens or 512,
            "temperature": request.temperature if request.temperature is not None else 1.0,
        }
        if system_parts:
            payload["system_prompt"] = "\n".join(system_parts)

        async def call() -> dict:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/generate",
                    headers={"ngrok-skip-browser-warning": "true"},
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict) or not isinstance(data.get("response"), str):
                    raise RuntimeError("vLLM API returned an invalid generation response")
                return data

        data = await retry_async(call, operation_name="vllm_api_generation", logger=logger)
        model_name = str(data.get("model") or self._model_name)
        usage = {
            key: int(value)
            for key, value in {
                "prompt_tokens": data.get("prompt_tokens", 0),
                "output_tokens": data.get("completion_tokens", 0),
            }.items()
            if isinstance(value, int)
        }
        return GenerationResult(
            message=ChatMessage(role="assistant", content=data["response"].strip()),
            provider="vllm",
            model_name=request.model_name or model_name,
            usage=usage,
        )

    async def stream(self, request: GenerationRequest):
        result = await self.generate(request)
        yield result.message.content

try:
    from langchain_ollama import ChatOllama
except ImportError:  # Provider remains optional when Ollama is not selected.
    ChatOllama = None

try:
    from langchain_openai import ChatOpenAI
except ImportError:  # Shared by vLLM and Grok; checked when either is selected.
    ChatOpenAI = None


class OllamaChatModel(LangChainChatModelAdapter):
    """Generate chat responses with LangChain's Ollama integration."""

    def __init__(self, config: Settings = settings) -> None:
        if ChatOllama is None:
            raise ConfigurationError("Install langchain-ollama to use the Ollama chat provider")
        model_name = config.OLLAMA_CHAT_MODEL
        model = ChatOllama(
            model=model_name,
            base_url=config.OLLAMA_BASE_URL,
            client_kwargs={"timeout": config.OLLAMA_TIMEOUT_SECONDS},
        )
        super().__init__(
            model,
            provider="ollama",
            model_name=model_name,
            max_token_parameter="num_predict",
        )


class VLLMChatModel(LangChainChatModelAdapter):
    """Connect to a local/remote vLLM OpenAI-compatible chat endpoint."""

    def __init__(self, config: Settings = settings) -> None:
        if ChatOpenAI is None:
            raise ConfigurationError("Install langchain-openai to use the vLLM chat provider")
        model_name = config.VLLM_MODEL
        model = ChatOpenAI(
            model=model_name,
            base_url=config.VLLM_BASE_URL,
            api_key=config.VLLM_API_KEY,
            timeout=config.LLM_TIMEOUT_SECONDS,
        )
        super().__init__(
            model,
            provider="vllm",
            model_name=model_name,
            max_token_parameter="max_tokens",
        )


class GrokChatModel(LangChainChatModelAdapter):
    """Connect to xAI Grok's OpenAI-compatible chat API."""

    def __init__(self, config: Settings = settings) -> None:
        if not config.GROK_API_KEY:
            raise ConfigurationError("GROK_API_KEY is required when LLM_PROVIDER=grok")
        if ChatOpenAI is None:
            raise ConfigurationError("Install langchain-openai to use the Grok chat provider")
        model_name = config.GROK_MODEL
        model = ChatOpenAI(
            model=model_name,
            base_url=config.GROK_BASE_URL,
            api_key=config.GROK_API_KEY,
            timeout=config.LLM_TIMEOUT_SECONDS,
        )
        super().__init__(
            model,
            provider="grok",
            model_name=model_name,
            max_token_parameter="max_tokens",
        )
