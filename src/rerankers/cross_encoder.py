from typing import List

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from src.rerankers.base import Reranker


class CrossEncoderReranker(Reranker):
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, docs: List[Document], top_k: int) -> List[Document]:
        if not docs:
            return []
        pairs = [(query, d.page_content) for d in docs]
        scores = self.model.predict(pairs)
        scored_docs = list(zip(scores, docs))
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        reranked = []
        for score, doc in scored_docs[:top_k]:
            doc.metadata["score"] = float(score)
            reranked.append(doc)
        return reranked

