import contextlib
from typing import Dict, Iterable, Optional

import mlflow


def start_mlflow_run(experiment: str, tracking_uri: Optional[str] = None):
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    return mlflow.start_run()


def log_mlflow_params(params: Dict):
    mlflow.log_params(params)


def log_mlflow_metrics(metrics: Dict):
    mlflow.log_metrics(metrics)


@contextlib.contextmanager
def mlflow_run(experiment: str, tracking_uri: Optional[str], params: Optional[Dict] = None):
    run = start_mlflow_run(experiment, tracking_uri)
    try:
        if params:
            log_mlflow_params(params)
        yield run
    finally:
        mlflow.end_run()


def log_retrieval_metrics(doc_ids: Iterable[str], reranker: str):
    metrics = {"docs_considered": len(list(doc_ids))}
    log_mlflow_metrics(metrics)
    mlflow.log_param("reranker", reranker)

