from typing import Literal

from langchain_community.embeddings import HuggingFaceEmbeddings, OllamaEmbeddings

from src.config import EmbeddingSettings


def get_embedding_function(cfg: EmbeddingSettings):
    provider: Literal["ollama", "huggingface"] = cfg.provider.lower()  # type: ignore
    if provider == "ollama":
        return OllamaEmbeddings(model=cfg.model)
    if provider == "huggingface":
        return HuggingFaceEmbeddings(model_name=cfg.model)
    raise ValueError(f"Unsupported embedding provider: {cfg.provider}")

