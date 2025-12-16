from pathlib import Path
from typing import List

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.config import Settings, get_settings
from src.utils.tracking import mlflow_run
from src.vector_store.qdrant_store import get_vector_store


def load_documents(source_dir: str) -> List[Document]:
    loader = DirectoryLoader(
        source_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        show_progress=True,
    )
    return loader.load()


def chunk_documents(docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def ingest(config_path: str = "config/config.yaml"):
    settings: Settings = get_settings(config_path)
    data_dir = Path(settings.data.source_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    docs = load_documents(str(data_dir))
    chunks = chunk_documents(docs, settings.data.chunk_size, settings.data.chunk_overlap)

    vector_store = get_vector_store(settings)
    vector_store.add_documents(chunks)

    if settings.tracking.enable_mlflow:
        with mlflow_run(
            experiment=settings.tracking.mlflow_experiment,
            tracking_uri=settings.tracking.mlflow_tracking_uri,
            params={"mode": "ingestion", "collection": settings.vector_store.collection_name},
        ):
            from src.utils.tracking import log_mlflow_metrics

            log_mlflow_metrics({"documents": len(docs), "chunks": len(chunks)})

    return {"docs": len(docs), "chunks": len(chunks)}

