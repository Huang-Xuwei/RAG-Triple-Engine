"""
Embedding 推理引擎 - 文本向量化的抽象与实现

设计模式：与 LLM 引擎相同，抽象基类 + 具体实现
    - EmbeddingInferenceEngine (抽象基类)
    - OpenAICompatibleEmbedder (具体实现)
    - MockEmbedder (Mock 实现)
"""

from typing import List, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import requests

from src.protocols import Content, Embedding, ContentModality


# ============================================================
# 第一部分：配置类
# ============================================================

@dataclass
class EmbeddingConfig:
    """Embedding 引擎配置。

    Attributes:
        api_base: API 服务地址
        api_key: API 密钥
        model_name: 嵌入模型名称
        batch_size: 批处理大小（一次最多编码多少条）
    """
    api_base: str = "http://localhost:11434/v1"  # Ollama 默认
    api_key: str = "no-key-needed"
    model_name: str = "nomic-embed-text"
    batch_size: int = 32


# ============================================================
# 第二部分：抽象基类
# ============================================================

class EmbeddingInferenceEngine(ABC):
    """Embedding 推理引擎抽象基类。

    子类需要实现：
        1. _encode(contents) → 向量化
        2. dimension → 向量维度
    """

    def __init__(self, config: EmbeddingConfig):
        self.config = config

    @property
    @abstractmethod
    def dimension(self) -> int:
        """返回嵌入向量的维度。"""
        pass

    @abstractmethod
    def _encode(self, contents: List[Content]) -> List[Embedding]:
        """核心编码方法。

        Args:
            contents: 待编码的内容列表

        Returns:
            嵌入向量列表
        """
        pass

    def encode(
        self,
        contents: Union[Content, List[Content]],
        **kwargs
    ) -> Union[Embedding, List[Embedding]]:
        """公共编码接口 — 带批处理和维度校验。

        Args:
            contents: 单个或多个待编码内容

        Returns:
            对应的嵌入向量
        """
        is_single = isinstance(contents, Content)
        if is_single:
            contents = [contents]

        # 分批处理
        all_embeddings = []
        for i in range(0, len(contents), self.config.batch_size):
            batch = contents[i:i + self.config.batch_size]
            embeddings = self._encode(batch, **kwargs)

            # 维度校验
            for emb in embeddings:
                assert len(emb.dense) == self.dimension, (
                    f"嵌入维度不匹配: 期望 {self.dimension}, 实际 {len(emb.dense)}"
                )
            all_embeddings.extend(embeddings)

        return all_embeddings[0] if is_single else all_embeddings


# ============================================================
# 第三部分：OpenAI 兼容实现
# ============================================================

class OpenAICompatibleEmbedder(EmbeddingInferenceEngine):
    """OpenAI 兼容 API 的 Embedding 实现。

    可对接: Ollama / vLLM / OpenAI / Infinity 等
    """

    def __init__(self, config: EmbeddingConfig):
        super().__init__(config)
        self._dimension: int = 0  # 延迟获取

    @property
    def dimension(self) -> int:
        if self._dimension == 0:
            # 首次调用时通过编码一个空字符串来获取维度
            test_emb = self._encode([Content.from_text("test")])
            self._dimension = len(test_emb[0].dense)
        return self._dimension

    def _encode(self, contents: List[Content], **kwargs) -> List[Embedding]:
        """通过 OpenAI Embeddings API 编码。"""
        texts = [c.to_text() for c in contents]

        resp = requests.post(
            url=f"{self.config.api_base}/embeddings",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}"
            },
            json={
                "model": self.config.model_name,
                "input": texts,
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()

        embeddings = []
        for item in sorted(data["data"], key=lambda x: x["index"]):
            embeddings.append(Embedding(
                dense=item["embedding"],
                modality=ContentModality.TEXT,
            ))
        return embeddings


# ============================================================
# 第四部分：Mock 实现
# ============================================================

class MockEmbedder(EmbeddingInferenceEngine):
    """Mock Embedding 引擎 — 返回随机向量，用于演示。

    使用示例:
        >>> embedder = MockEmbedder(config=EmbeddingConfig(), dim=128)
        >>> emb = embedder.encode(Content.from_text("hello"))
        >>> len(emb.dense)
        128
    """

    def __init__(self, config: EmbeddingConfig = None, dim: int = 128):
        super().__init__(config or EmbeddingConfig())
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode(self, contents: List[Content], **kwargs) -> List[Embedding]:
        embeddings = []
        for content in contents:
            # 基于文本哈希生成伪随机向量，确保相同文本得到相同向量
            seed = hash(content.to_text()) % (2**31)
            rng = np.random.RandomState(seed)
            vec = rng.randn(self._dim).astype(float)
            vec = vec / np.linalg.norm(vec)  # 归一化
            embeddings.append(Embedding(
                dense=vec.tolist(),
                modality=ContentModality.TEXT,
            ))
        return embeddings
