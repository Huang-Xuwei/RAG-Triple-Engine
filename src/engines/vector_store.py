"""
向量存储引擎 - 基于嵌入向量的语义检索

设计模式：抽象基类 + 内存实现
    原工程支持 Chroma/Elasticsearch/LanceDB/Milvus/Qdrant 五种后端。
    教学版使用纯 numpy 内存实现，零额外依赖，方便理解核心原理。

核心原理：
    1. 存入(set): 文本 → Embedding 引擎编码 → 存储 (content + vector)
    2. 检索(search): 查询文本 → 编码 → 余弦相似度排序 → 返回 Top-K
"""

from typing import List, Union, Optional, Dict
from abc import ABC, abstractmethod

import numpy as np

from src.protocols import Content, Embedding, VectorStorageDocument, ContentModality
from .embedder import EmbeddingInferenceEngine


# ============================================================
# 第一部分：抽象基类
# ============================================================

class VectorStorageEngine(ABC):
    """向量存储引擎抽象基类。

    关键设计：存储引擎持有一个 Embedding 引擎（embedder）的引用，
    这样调用者只需提供文本，存储引擎内部自动完成向量化。

    Attributes:
        embedder: 嵌入引擎，用于将文本转为向量
    """

    def __init__(self, embedder: EmbeddingInferenceEngine):
        self.embedder = embedder

    @abstractmethod
    def _upsert(self, documents: List[VectorStorageDocument]) -> None:
        """插入或更新文档（子类实现）。"""
        pass

    @abstractmethod
    def _search(
        self,
        embeddings: List[Embedding],
        limit: int
    ) -> List[List[VectorStorageDocument]]:
        """根据向量检索文档（子类实现）。"""
        pass

    @abstractmethod
    def count(self) -> int:
        """返回当前存储的文档总数。"""
        pass

    @abstractmethod
    def clear(self) -> None:
        """清空所有存储的文档。"""
        pass

    def set(self, documents: Union[VectorStorageDocument, List[VectorStorageDocument]]) -> None:
        """存入文档 — 自动计算嵌入向量。

        这是公共接口，主要工作：
        1. 提取文档内容
        2. 调用 embedder 编码为向量
        3. 设置文档的 embedding 字段
        4. 调用子类的 _upsert 存入

        Args:
            documents: 单个或多个文档
        """
        if isinstance(documents, VectorStorageDocument):
            documents = [documents]

        # 批量编码
        contents = [doc.content for doc in documents]
        embeddings = self.embedder.encode(contents)
        if isinstance(embeddings, Embedding):
            embeddings = [embeddings]

        # 设置每个文档的 embedding
        for doc, emb in zip(documents, embeddings):
            doc.embedding = emb

        self._upsert(documents)

    def search(
        self,
        queries: Union[Content, List[Content]],
        limit: int = 5
    ) -> Union[List[VectorStorageDocument], List[List[VectorStorageDocument]]]:
        """语义检索 — 查找与查询最相似的文档。

        Args:
            queries: 查询内容（文本）
            limit: 返回的最大文档数

        Returns:
            与查询语义最相似的文档列表（按相似度降序）
        """
        is_single = isinstance(queries, Content)
        if is_single:
            queries = [queries]

        # 编码查询
        query_embeddings = self.embedder.encode(queries)
        if isinstance(query_embeddings, Embedding):
            query_embeddings = [query_embeddings]

        # 检索
        results = self._search(query_embeddings, limit=limit)
        return results[0] if is_single else results


# ============================================================
# 第二部分：内存实现 — 教学版核心
# ============================================================

class InMemoryVectorStore(VectorStorageEngine):
    """基于内存的向量存储 — 使用 numpy 实现。

    核心原理：
        - 所有文档的向量存在一个 numpy 矩阵中
        - 检索时计算查询向量与所有文档向量的余弦相似度
        - 返回相似度最高的 Top-K 文档

    适合教学和小规模数据（< 10万条），大规模请用 Milvus/Chroma 等。

    使用示例:
        >>> from src.engines.embedder import MockEmbedder
        >>> embedder = MockEmbedder()
        >>> store = InMemoryVectorStore(embedder=embedder)
        >>> store.set(VectorStorageDocument(
        ...     content=Content.from_text("变压器是一种电力设备")
        ... ))
        >>> results = store.search(Content.from_text("什么是变压器"))
    """

    def __init__(self, embedder: EmbeddingInferenceEngine):
        super().__init__(embedder)
        self._documents: Dict[str, VectorStorageDocument] = {}  # id → doc
        self._vectors: Dict[str, np.ndarray] = {}               # id → vector

    def _upsert(self, documents: List[VectorStorageDocument]) -> None:
        for doc in documents:
            self._documents[doc.id] = doc
            self._vectors[doc.id] = np.array(doc.embedding.dense)

    def _search(
        self,
        embeddings: List[Embedding],
        limit: int
    ) -> List[List[VectorStorageDocument]]:
        if not self._documents:
            return [[] for _ in embeddings]

        # 构建向量矩阵 (num_docs, dim)
        doc_ids = list(self._vectors.keys())
        matrix = np.array([self._vectors[did] for did in doc_ids])

        # 归一化（余弦相似度 = 归一化后的点积）
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1  # 避免除零
        matrix_normed = matrix / norms

        all_results = []
        for emb in embeddings:
            query_vec = np.array(emb.dense)
            query_norm = np.linalg.norm(query_vec)
            if query_norm == 0:
                all_results.append([])
                continue
            query_normed = query_vec / query_norm

            # 计算余弦相似度
            similarities = matrix_normed @ query_normed  # (num_docs,)

            # 取 Top-K
            top_k = min(limit, len(doc_ids))
            top_indices = np.argsort(similarities)[::-1][:top_k]

            results = []
            for idx in top_indices:
                doc = self._documents[doc_ids[idx]]
                results.append(VectorStorageDocument(
                    id=doc.id,
                    content=doc.content,
                    embedding=doc.embedding,
                    score=float(similarities[idx]),
                ))
            all_results.append(results)

        return all_results

    def count(self) -> int:
        return len(self._documents)

    def clear(self) -> None:
        self._documents.clear()
        self._vectors.clear()
