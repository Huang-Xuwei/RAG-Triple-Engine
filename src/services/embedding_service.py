"""
Embedding 微服务 - Server 端与 Client 端

与 LLM 微服务相同的架构模式。
"""

from typing import List, Dict, Any
from pydantic import BaseModel, Field
import requests

from .base import EngineServer, EngineClient
from src.engines.embedder import EmbeddingInferenceEngine, EmbeddingConfig
from src.protocols import Content, Embedding


# ============================================================
# 请求/响应协议
# ============================================================

class EmbeddingServiceRequest(BaseModel):
    """Embedding 服务请求。"""
    contents: List[Content] = Field(default=..., description="待编码内容列表")
    gen_kwargs: Dict[str, Any] = Field(default_factory=dict, description="生成参数")


class EmbeddingServiceResponse(BaseModel):
    """Embedding 服务响应。"""
    embeddings: List[Embedding] = Field(default=..., description="嵌入向量列表")


class EmbeddingServiceDimension(BaseModel):
    """Embedding 维度信息。"""
    dimension: int = Field(default=..., description="向量维度")


# ============================================================
# Server 端
# ============================================================

class EmbeddingServer(EngineServer):
    """Embedding 服务端。"""

    def __init__(self, engine: EmbeddingInferenceEngine):
        self.engine = engine
        super().__init__()

    def register(self) -> None:
        @self.app.post("/embed", response_model=EmbeddingServiceResponse)
        async def embed(request: EmbeddingServiceRequest) -> EmbeddingServiceResponse:
            embeddings = self.engine.encode(
                contents=request.contents, **request.gen_kwargs
            )
            if isinstance(embeddings, Embedding):
                embeddings = [embeddings]
            return EmbeddingServiceResponse(embeddings=embeddings)

        @self.app.get("/embed/dimension", response_model=EmbeddingServiceDimension)
        async def get_dimension() -> EmbeddingServiceDimension:
            return EmbeddingServiceDimension(dimension=self.engine.dimension)


# ============================================================
# Client 端
# ============================================================

class EmbeddingClient(EngineClient):
    """Embedding 客户端。"""

    def get_response(self, request: EmbeddingServiceRequest) -> EmbeddingServiceResponse:
        resp = requests.post(
            url=f"{self.host}/embed",
            headers={"Content-Type": "application/json"},
            data=request.model_dump_json(),
            timeout=60,
        )
        resp.raise_for_status()
        return EmbeddingServiceResponse(**resp.json())

    def encode(self, contents, **kwargs):
        """便捷方法：直接编码。"""
        if isinstance(contents, Content):
            contents = [contents]
        request = EmbeddingServiceRequest(contents=contents, gen_kwargs=kwargs)
        response = self.get_response(request)
        return response.embeddings[0] if len(response.embeddings) == 1 else response.embeddings

    @property
    def dimension(self) -> int:
        resp = requests.get(
            url=f"{self.host}/embed/dimension",
            headers={"Content-Type": "application/json"},
        )
        resp.raise_for_status()
        return EmbeddingServiceDimension(**resp.json()).dimension
