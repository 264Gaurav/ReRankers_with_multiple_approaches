# RAG with Modular Re-rankers

RAG pipeline built with LangGraph + Qdrant that lets you switch among bi-encoder, cross-encoder, and LLM-based re-rankers with minimal changes. Tracking is wired for MLflow (Dagshub) and LangSmith. Embeddings use `nomic-embed-text` (Ollama) by default; generation uses `gemma:3b`.

## What’s included
- Ingestion pipeline (`src/pipelines/ingestion.py`): load -> chunk -> embed -> upsert to Qdrant.
- Retrieval pipeline (`src/pipelines/retrieval.py`): retrieve -> re-rank -> generate via LangGraph.
- Rerankers: `bi_encoder`, `cross_encoder`, `llm` (Gemma via Ollama).
- Config-driven setup (`config/config.yaml`) + environment variables (`env.example`).
- MLflow / Dagshub + LangSmith tracing hooks.

## Setup
1) Create a virtual env and install deps:
```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2) Copy env template and fill values:
```bash
cp env.example .env
# set QDRANT_URL, OLLAMA_HOST, LANGCHAIN_API_KEY, MLFLOW_* for Dagshub, etc.
```

3) Configure `config/config.yaml` if needed (collection name, models, chunk sizes, reranker strategy).

## Running
- Ingest documents (expects text files under `data/source` by default):
```bash
python -m src.main ingest --config config/config.yaml
```

- Query with re-ranking (override strategy as needed):
```bash
python -m src.main query "What is LangGraph?" --strategy cross_encoder
python -m src.main query "How do we track runs?" --strategy bi_encoder
# defaults to strategy set in config.yaml
```

## Notes
- Qdrant must be running and reachable via `QDRANT_URL`.
- Ollama should have `nomic-embed-text:latest` and `gemma:3b` pulled.
- MLflow tracking: set `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` (Dagshub tokens).
- LangSmith tracing uses standard `LANGCHAIN_*` env vars; disable via `tracking.enable_langsmith=false` in config if desired.
