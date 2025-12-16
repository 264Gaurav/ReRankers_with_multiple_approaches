from typing import Dict, List, Optional, TypedDict

from langchain_community.chat_models import ChatOllama
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

from src.config import Settings, get_settings
from src.rerankers.bi_encoder import BiEncoderReranker
from src.rerankers.cross_encoder import CrossEncoderReranker
from src.rerankers.llm_reranker import LLMReranker
from src.vector_store.qdrant_store import get_vector_store
from src.utils.tracking import log_retrieval_metrics, mlflow_run


class RetrievalState(TypedDict):
    query: str
    retrieved: List[Document]
    reranked: List[Document]
    answer: str


def _build_reranker(settings: Settings, strategy_override: Optional[str] = None):
    strategy = (strategy_override or settings.reranker.strategy).lower()
    if strategy == "bi_encoder":
        return BiEncoderReranker(settings.reranker.bi_encoder_model)
    if strategy == "cross_encoder":
        return CrossEncoderReranker(settings.reranker.cross_encoder_model)
    if strategy == "llm":
        return LLMReranker(settings.reranker.llm_model)
    raise ValueError(f"Unknown reranker strategy: {strategy}")


def _build_generator(settings: Settings) -> ChatOllama:
    return ChatOllama(model=settings.generation.llm_model, temperature=settings.generation.temperature)


def _get_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_template(
        "You are a helpful assistant. Use the context to answer.\n"
        "Context:\n{context}\n\nQuestion: {question}"
    )


def _context_from_docs(docs: List[Document]) -> str:
    return "\n\n".join([doc.page_content for doc in docs])


def build_retrieval_graph(settings: Settings, strategy_override: Optional[str] = None):
    vector_store = get_vector_store(settings)
    reranker = _build_reranker(settings, strategy_override)
    generator = _build_generator(settings)
    prompt = _get_prompt()

    def retrieve_node(state: RetrievalState):
        retrieved = vector_store.similarity_search(state["query"], k=settings.reranker.top_k * 3)
        return {**state, "retrieved": retrieved}

    def rerank_node(state: RetrievalState):
        reranked_docs = reranker.rerank(state["query"], state["retrieved"], settings.reranker.top_k)
        if settings.tracking.enable_mlflow:
            log_retrieval_metrics(
                [d.metadata.get("id", "") or d.metadata.get("source", "") for d in reranked_docs],
                reranker.__class__.__name__,
            )
        return {**state, "reranked": reranked_docs}

    def generate_node(state: RetrievalState):
        context = _context_from_docs(state["reranked"])
        chain = prompt | generator
        result = chain.invoke({"question": state["query"], "context": context})
        answer = result.content if hasattr(result, "content") else str(result)
        return {**state, "answer": answer}

    workflow = StateGraph(RetrievalState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rerank", rerank_node)
    workflow.add_node("generate", generate_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


def run_query(query: str, config_path: str = "config/config.yaml", strategy_override: Optional[str] = None) -> Dict:
    settings = get_settings(config_path)
    graph = build_retrieval_graph(settings, strategy_override)
    initial_state: RetrievalState = {"query": query, "retrieved": [], "reranked": [], "answer": ""}

    if settings.tracking.enable_mlflow:
        with mlflow_run(
            experiment=settings.tracking.mlflow_experiment,
            tracking_uri=settings.tracking.mlflow_tracking_uri,
            params={"mode": "retrieval", "strategy": strategy_override or settings.reranker.strategy},
        ):
            result_state = graph.invoke(initial_state)
    else:
        result_state = graph.invoke(initial_state)

    return {
        "query": query,
        "answer": result_state["answer"],
        "reranked": result_state["reranked"],
    }

