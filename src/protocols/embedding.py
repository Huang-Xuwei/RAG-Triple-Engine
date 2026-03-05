"""
Embedding - 向量嵌入表示

设计要点：
    Embedding 是语义检索的核心。将文本内容映射为高维稠密向量，
    通过余弦相似度等度量进行语义匹配。
"""

from typing import List
from pydantic import Field

import numpy as np

from .base import Protocol
from .content import ContentModality


class Embedding(Protocol):
    """向量嵌入表示。

    Attributes:
        dense: 稠密向量表示（浮点数列表）
        modality: 原始内容的模态类型

    示例:
        >>> emb = Embedding(dense=[0.1, 0.2, 0.3], modality=ContentModality.TEXT)
        >>> len(emb.dense)
        3
    """

    dense: List[float] = Field(
        default=...,
        description="稠密向量表示"
    )
    modality: ContentModality = Field(
        default=...,
        description="原始内容的模态类型"
    )

    def cosine_similarity(self, other: "Embedding") -> float:
        """计算与另一个 Embedding 的余弦相似度。

        余弦相似度 = A·B / (||A|| * ||B||)
        取值范围 [−1, 1]，越接近 1 表示越相似。

        Args:
            other: 另一个 Embedding 实例

        Returns:
            余弦相似度值

        示例:
            >>> e1 = Embedding(dense=[1.0, 0.0], modality=ContentModality.TEXT)
            >>> e2 = Embedding(dense=[1.0, 0.0], modality=ContentModality.TEXT)
            >>> e1.cosine_similarity(e2)
            1.0
        """
        a = np.array(self.dense)
        b = np.array(other.dense)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
