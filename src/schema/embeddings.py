from enum import StrEnum, auto
from typing import TypeAlias


class EmbeddingProvider(StrEnum):
    OPENAI = auto()
    AZURE_OPENAI = auto()
    GOOGLE = auto()
    VERTEXAI = auto()
    OLLAMA = auto()
    FAKE = auto()


class OpenAIEmbeddingModelName(StrEnum):
    """https://platform.openai.com/docs/guides/embeddings"""

    TEXT_EMBEDDING_3_SMALL = "text-embedding-3-small"
    TEXT_EMBEDDING_3_LARGE = "text-embedding-3-large"
    TEXT_EMBEDDING_ADA_002 = "text-embedding-ada-002"


class AzureOpenAIEmbeddingModelName(StrEnum):
    """Azure OpenAI embedding model names"""

    AZURE_TEXT_EMBEDDING_3_SMALL = "text-embedding-3-small"
    AZURE_TEXT_EMBEDDING_3_LARGE = "text-embedding-3-large"
    AZURE_TEXT_EMBEDDING_ADA_002 = "text-embedding-ada-002"


class GoogleEmbeddingModelName(StrEnum):
    """https://ai.google.dev/gemini-api/docs/models/embeddings"""

    TEXT_EMBEDDING_004 = "text-embedding-004"


class VertexAIEmbeddingModelName(StrEnum):
    """https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/text-embeddings"""

    TEXT_EMBEDDING_004 = "text-embedding-004"
    TEXT_MULTILINGUAL_EMBEDDING_002 = "text-multilingual-embedding-002"


class OllamaEmbeddingModelName(StrEnum):
    """https://ollama.com/search?c=embedding"""

    NOMIC_EMBED_TEXT = "nomic-embed-text"
    MXBAI_EMBED_LARGE = "mxbai-embed-large"
    ALL_MINILM = "all-minilm"
    MISTRAL = "mistral"


class FakeEmbeddingModelName(StrEnum):
    """Fake embedding model for testing."""

    FAKE = "fake"


AllEmbeddingModelEnum: TypeAlias = (
    OpenAIEmbeddingModelName
    | AzureOpenAIEmbeddingModelName
    | GoogleEmbeddingModelName
    | VertexAIEmbeddingModelName
    | OllamaEmbeddingModelName
    | FakeEmbeddingModelName
)
