"""
服务层 (Services) - 微服务架构

将引擎部署为独立的 HTTP 服务，实现计算与应用的解耦。
"""

from .base import EngineServer, EngineClient
from .llm_service import LLMServer, LLMClient
from .embedding_service import EmbeddingServer, EmbeddingClient
