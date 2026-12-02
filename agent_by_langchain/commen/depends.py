import numpy as np
from typing import List
from langchain_core.embeddings import Embeddings
from fastembed import TextEmbedding


class BGEEmbeddings(Embeddings):
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.model = TextEmbedding(model_name=model_name)

    def _normalize(self, v: np.ndarray) -> List[float]:
        n = np.linalg.norm(v)
        return (v / n if n > 0 else v).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # fastembed 的 embed 返回生成器，每项是一个 np.ndarray
        return [self._normalize(np.array(vec)) for vec in self.model.embed(texts)]

    def embed_query(self, text: str) -> List[float]:
        # 取第一条
        vec = np.array(next(iter(self.model.embed([text]))))
        return self._normalize(vec)