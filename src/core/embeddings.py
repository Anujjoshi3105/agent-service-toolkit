from functools import cache

from langchain_community.embeddings import FakeEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings

from core.settings import settings
from schema.embeddings import (
    AllEmbeddingModelEnum,
    AzureOpenAIEmbeddingModelName,
    FakeEmbeddingModelName,
    GoogleEmbeddingModelName,
    OllamaEmbeddingModelName,
    OpenAIEmbeddingModelName,
    VertexAIEmbeddingModelName,
)

_EMBEDDING_MODEL_TABLE = (
    {m: m.value for m in OpenAIEmbeddingModelName}
    | {m: m.value for m in AzureOpenAIEmbeddingModelName}
    | {m: m.value for m in GoogleEmbeddingModelName}
    | {m: m.value for m in VertexAIEmbeddingModelName}
    | {m: m.value for m in OllamaEmbeddingModelName}
    | {m: m.value for m in FakeEmbeddingModelName}
)


@cache
def get_embedding_model(model_name: AllEmbeddingModelEnum, /) -> Embeddings:
    api_model_name = _EMBEDDING_MODEL_TABLE.get(model_name)
    if not api_model_name:
        raise ValueError(f"Unsupported embedding model: {model_name}")

    if model_name in OpenAIEmbeddingModelName:
        return OpenAIEmbeddings(model=api_model_name)

    if model_name in AzureOpenAIEmbeddingModelName:
        if not settings.AZURE_OPENAI_API_KEY or not settings.AZURE_OPENAI_ENDPOINT:
            raise ValueError("Azure OpenAI API key and endpoint must be configured")

        return AzureOpenAIEmbeddings(
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
            deployment=api_model_name,
            api_version=settings.AZURE_OPENAI_API_VERSION,
        )

    if model_name in GoogleEmbeddingModelName:
        return GoogleGenerativeAIEmbeddings(model=f"models/{api_model_name}")

    if model_name in VertexAIEmbeddingModelName:
        return VertexAIEmbeddings(model_name=api_model_name)

    if model_name in OllamaEmbeddingModelName:
        if settings.OLLAMA_BASE_URL:
            return OllamaEmbeddings(
                model=api_model_name,
                base_url=settings.OLLAMA_BASE_URL,
            )
        return OllamaEmbeddings(model=api_model_name)

    if model_name in FakeEmbeddingModelName:
        return FakeEmbeddings(size=1536)

    raise ValueError(f"Unsupported embedding model: {model_name}")
