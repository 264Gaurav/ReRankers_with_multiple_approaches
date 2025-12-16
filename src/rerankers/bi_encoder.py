from typing import List

import numpy as np
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

from src.rerankers.base import Reranker


class BiEncoderReranker(Reranker):
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def rerank(self, query: str, docs: List[Document], top_k: int) -> List[Document]:
        if not docs:
            return []
        doc_texts = [d.page_content for d in docs]
        doc_embeddings = self.model.encode(doc_texts, convert_to_tensor=False)
        query_embedding = self.model.encode([query], convert_to_tensor=False)[0]
        scores = np.dot(doc_embeddings, query_embedding) / (
            np.linalg.norm(doc_embeddings, axis=1) * np.linalg.norm(query_embedding) + 1e-8
        )
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        reranked = []
        for idx in ranked_indices:
            doc = docs[int(idx)]
            doc.metadata["score"] = float(scores[int(idx)])
            reranked.append(doc)
        return reranked

