"""Concrete embedding adapters for supported providers."""

from modules.embeddings.providers.cohere import CohereEmbeddingAdapter
from modules.embeddings.providers.huggingface import HuggingFaceEmbeddingAdapter
from modules.embeddings.providers.vllm_api import VLLMAPIEmbeddingAdapter
from modules.embeddings.providers.ollama import OllamaEmbeddingAdapter
from modules.embeddings.providers.openai import OpenAIEmbeddingAdapter
from modules.embeddings.providers.voyage import VoyageEmbeddingAdapter

__all__ = [
    "CohereEmbeddingAdapter",
    "HuggingFaceEmbeddingAdapter",
    "VLLMAPIEmbeddingAdapter",
    "OllamaEmbeddingAdapter",
    "OpenAIEmbeddingAdapter",
    "VoyageEmbeddingAdapter",
]
