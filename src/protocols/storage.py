"""
Storage Documents - 存储引擎的文档数据结构

设计要点：
    不同类型的存储引擎使用不同的 Document 类型：
    - VectorStorageDocument: 向量检索用，包含 content + embedding + score
    - KVStorageDocument: 键值缓存用，包含 key + value
"""

import uuid
from typing import Optional
from pydantic import Field

from .base import Protocol
from .content import Content
from .embedding import Embedding


class VectorStorageDocument(Protocol):
    """向量存储文档。

    用于向量数据库中的文档存储和检索。
    - 存入时：需要 id + content + embedding
    - 检索时：返回结果会带上 score（相似度分数）

    Attributes:
        id: 文档唯一标识
        content: 文档内容
        embedding: 文档的向量嵌入（存入时由系统自动计算）
        score: 与查询的相似度分数（仅检索结果中有值）
    """

    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="文档唯一标识"
    )
    content: Content = Field(
        default=...,
        description="文档原始内容"
    )
    embedding: Optional[Embedding] = Field(
        default=None,
        description="内容的向量嵌入（检索时可选返回）"
    )
    score: Optional[float] = Field(
        default=None,
        description="与查询的相似度分数（仅检索结果中有值）"
    )


class KVStorageDocument(Protocol):
    """键值存储文档。

    用于简单的键值缓存，例如缓存 "实体名 → 实体摘要" 的映射。

    Attributes:
        key: 键
        value: 值
    """

    key: Content = Field(default=..., description="键")
    value: Content = Field(default=..., description="值")
