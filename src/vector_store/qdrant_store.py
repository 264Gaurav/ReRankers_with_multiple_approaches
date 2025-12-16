from typing import Optional

from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from src.clients.embeddings import get_embedding_function
from src.config import Settings


def get_qdrant_client(url: str, api_key: Optional[str] = None) -> QdrantClient:
    return QdrantClient(url=url, api_key=api_key)


def get_vector_store(settings: Settings) -> Qdrant:
    cfg = settings.vector_store
    client = get_qdrant_client(cfg.url, cfg.api_key)
    embeddings = get_embedding_function(settings.embedding)

    distance_map = {
        "cosine": qdrant_models.Distance.COSINE,
        "dot": qdrant_models.Distance.DOT,
        "euclid": qdrant_models.Distance.EUCLID,
    }
    distance = distance_map.get(cfg.distance.lower(), qdrant_models.Distance.COSINE)

    return Qdrant(
        client=client,
        collection_name=cfg.collection_name,
        embeddings=embeddings,
        distance=distance,
    )

