from unittest.mock import patch

import pytest
from langchain_community.embeddings import FakeEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings
from pydantic import SecretStr

from core.embeddings import get_embedding_model
from schema.embeddings import (
    AzureOpenAIEmbeddingModelName,
    FakeEmbeddingModelName,
    GoogleEmbeddingModelName,
    OllamaEmbeddingModelName,
    OpenAIEmbeddingModelName,
    VertexAIEmbeddingModelName,
)


@pytest.fixture(autouse=True)
def mock_settings():
    """Mock settings for all tests to avoid environment variable issues."""
    with patch("core.embeddings.settings") as mock_settings:
        mock_settings.AZURE_OPENAI_API_KEY = SecretStr("fake-key")
        mock_settings.AZURE_OPENAI_ENDPOINT = "https://fake.openai.azure.com/"
        mock_settings.AZURE_OPENAI_API_VERSION = "2024-02-15-preview"
        mock_settings.OLLAMA_BASE_URL = "http://localhost:11434"
        mock_settings.OLLAMA_MODEL = "llama2"
        yield mock_settings


def test_get_openai_embedding_model():
    model = get_embedding_model(OpenAIEmbeddingModelName.TEXT_EMBEDDING_3_SMALL)
    assert isinstance(model, OpenAIEmbeddings)
    assert model.model == OpenAIEmbeddingModelName.TEXT_EMBEDDING_3_SMALL.value


def test_get_azure_openai_embedding_model():
    model = get_embedding_model(AzureOpenAIEmbeddingModelName.AZURE_TEXT_EMBEDDING_3_SMALL)
    assert isinstance(model, AzureOpenAIEmbeddings)
    assert model.deployment == AzureOpenAIEmbeddingModelName.AZURE_TEXT_EMBEDDING_3_SMALL.value


def test_get_google_embedding_model():
    model = get_embedding_model(GoogleEmbeddingModelName.TEXT_EMBEDDING_004)
    assert isinstance(model, GoogleGenerativeAIEmbeddings)
    assert model.model == f"models/{GoogleEmbeddingModelName.TEXT_EMBEDDING_004.value}"


def test_get_vertexai_embedding_model():
    model = get_embedding_model(VertexAIEmbeddingModelName.TEXT_EMBEDDING_004)
    assert isinstance(model, VertexAIEmbeddings)
    assert model.model_name == VertexAIEmbeddingModelName.TEXT_EMBEDDING_004.value


def test_get_ollama_embedding_model():
    model = get_embedding_model(OllamaEmbeddingModelName.NOMIC_EMBED_TEXT)
    assert isinstance(model, OllamaEmbeddings)
    assert model.model == OllamaEmbeddingModelName.NOMIC_EMBED_TEXT.value
    assert model.base_url == "http://localhost:11434"


def test_get_fake_embedding_model():
    model = get_embedding_model(FakeEmbeddingModelName.FAKE)
    assert isinstance(model, FakeEmbeddings)
