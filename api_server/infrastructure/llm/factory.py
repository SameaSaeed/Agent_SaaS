"""Registry-based factory for configured chat model providers."""

from collections.abc import Callable

from infrastructure.llm.adapter import LangChainChatModelAdapter
from infrastructure.llm.base import ChatModel
from infrastructure.llm.providers import GrokChatModel, OllamaChatModel, VLLMAPIChatModel, VLLMChatModel
from shared.config.config import Settings, settings
from shared.exceptions.exceptions import ConfigurationError

ProviderConstructor = Callable[[Settings], ChatModel]


class ChatModelFactory:
    """Resolve the configured provider through a registry, without provider branches."""

    _providers: dict[str, ProviderConstructor] = {
        "vllm": VLLMAPIChatModel,
        "ollama": OllamaChatModel,
        "vllm-direct": VLLMChatModel,
        "grok": GrokChatModel,
    }

    @classmethod
    def register(cls, provider_name: str, constructor: ProviderConstructor, *, replace: bool = False) -> None:
        """Register a provider constructor; replacing one requires explicit opt-in."""
        name = provider_name.strip().lower()
        if not name:
            raise ValueError("Provider name cannot be empty")
        if name in cls._providers and not replace:
            raise ValueError(f"LLM provider '{name}' is already registered")
        cls._providers[name] = constructor

    @classmethod
    def unregister(cls, provider_name: str) -> None:
        """Remove a registered provider, primarily for plugins and tests."""
        cls._providers.pop(provider_name.strip().lower(), None)

    @classmethod
    def providers(cls) -> tuple[str, ...]:
        """Return registered provider names."""
        return tuple(sorted(cls._providers))

    @classmethod
    def create(cls, config: Settings = settings) -> ChatModel:
        """Construct the configured ChatModel implementation."""
        provider_name = config.LLM_PROVIDER.strip().lower()
        constructor = cls._providers.get(provider_name)
        if constructor is None:
            available = ", ".join(cls.providers())
            raise ConfigurationError(
                f"Unsupported LLM_PROVIDER '{provider_name}'. Available providers: {available}"
            )
        return constructor(config)
