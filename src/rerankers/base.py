from abc import ABC, abstractmethod
from typing import List

from langchain_core.documents import Document


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, docs: List[Document], top_k: int) -> List[Document]:
        raise NotImplementedError

