from typing import List

from langchain_community.chat_models import ChatOllama
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from src.rerankers.base import Reranker


class LLMReranker(Reranker):
    def __init__(self, model_name: str, temperature: float = 0.0):
        self.model = ChatOllama(model=model_name, temperature=temperature)
        self.prompt = ChatPromptTemplate.from_template(
            "You are a helpful assistant that reranks passages for relevance.\n"
            "Query: {query}\n"
            "Passage:\n{passage}\n"
            "Score the passage from 0-1 for relevance and respond with only the number."
        )

    def rerank(self, query: str, docs: List[Document], top_k: int) -> List[Document]:
        if not docs:
            return []
        scored = []
        for doc in docs:
            chain = self.prompt | self.model
            result = chain.invoke({"query": query, "passage": doc.page_content})
            try:
                score = float(str(result.content).strip())
            except ValueError:
                score = 0.0
            doc.metadata["score"] = score
            scored.append(doc)
        scored.sort(key=lambda d: d.metadata.get("score", 0.0), reverse=True)
        return scored[:top_k]

