import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel


class ProjectSettings(BaseModel):
    name: str = "rerankers-rag"


class DataSettings(BaseModel):
    source_dir: str
    chunk_size: int = 800
    chunk_overlap: int = 150


class VectorStoreSettings(BaseModel):
    url: str
    api_key: Optional[str] = None
    collection_name: str
    distance: str = "cosine"


class EmbeddingSettings(BaseModel):
    provider: str = "ollama"  # ollama | huggingface
    model: str = "nomic-embed-text"


class RerankerSettings(BaseModel):
    strategy: str = "cross_encoder"  # cross_encoder | bi_encoder | llm
    bi_encoder_model: str = "sentence-transformers/all-mpnet-base-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "gemma:3b"
    top_k: int = 5


class GenerationSettings(BaseModel):
    llm_model: str = "gemma:3b"
    temperature: float = 0.1
    max_tokens: int = 512


class TrackingSettings(BaseModel):
    enable_mlflow: bool = True
    mlflow_experiment: str = "rag-rerankers"
    mlflow_tracking_uri: Optional[str] = None
    langsmith_project: Optional[str] = "rag-rerankers"
    enable_langsmith: bool = True


class Settings(BaseModel):
    project: ProjectSettings
    data: DataSettings
    vector_store: VectorStoreSettings
    embedding: EmbeddingSettings
    reranker: RerankerSettings
    generation: GenerationSettings
    tracking: TrackingSettings


def _load_yaml_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _replace_env_vars(data: dict) -> dict:
    # Simple environment variable interpolation for ${VAR} tokens.
    def replace(value):
        if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
            env_key = value[2:-1]
            return os.getenv(env_key, "")
        return value

    def walk(obj):
        if isinstance(obj, dict):
            return {k: walk(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [walk(v) for v in obj]
        return replace(obj)

    return walk(data)


@lru_cache(maxsize=1)
def get_settings(config_path: str = "config/config.yaml") -> Settings:
    load_dotenv()
    raw = _load_yaml_config(Path(config_path))
    raw = _replace_env_vars(raw)
    return Settings(**raw)


