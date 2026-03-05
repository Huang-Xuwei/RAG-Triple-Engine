"""
LLM 微服务 - Server 端与 Client 端

Server 端: 部署在 GPU 机器上，加载模型，提供 HTTP API
Client 端: 应用层通过 Client 调用，无需关心模型在哪里

时序图:
    应用层 → LLMClient.chat() → HTTP POST → LLMServer → LLMEngine._chat() → 返回
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import requests

from .base import EngineServer, EngineClient
from src.engines.llm import LLMInferenceEngine, LLMConfig
from src.protocols import ChatPrompt, ChatResponse, Message, Content, Usage, MessageRole


# ============================================================
# 请求/响应协议 — 定义 Client 和 Server 之间的数据格式
# ============================================================

class LLMServiceRequest(BaseModel):
    """LLM 服务请求。"""
    prompts: List[ChatPrompt] = Field(default=..., description="对话提示列表")
    gen_kwargs: Dict[str, Any] = Field(default_factory=dict, description="生成参数")


class LLMServiceResponse(BaseModel):
    """LLM 服务响应。"""
    responses: List[ChatResponse] = Field(default=..., description="回复列表")


class LLMServiceModel(BaseModel):
    """LLM 服务模型信息。"""
    name: str = Field(default=..., description="模型名称")


# ============================================================
# Server 端
# ============================================================

class LLMServer(EngineServer):
    """LLM 推理服务端。

    启动示例:
        >>> from src.engines.llm import OpenAICompatibleLLM, LLMConfig
        >>> engine = OpenAICompatibleLLM(config=LLMConfig(...))
        >>> server = LLMServer(engine=engine)
        >>> server.run(host="0.0.0.0", port=30001)
    """

    def __init__(self, engine: LLMInferenceEngine):
        self.engine = engine
        super().__init__()

    def register(self) -> None:
        @self.app.post("/chat", response_model=LLMServiceResponse)
        async def chat_completion(request: LLMServiceRequest) -> LLMServiceResponse:
            """处理对话请求。"""
            responses = self.engine.chat(
                prompts=request.prompts,
                **request.gen_kwargs
            )
            if isinstance(responses, ChatResponse):
                responses = [responses]
            return LLMServiceResponse(responses=responses)

        @self.app.get("/chat/model", response_model=LLMServiceModel)
        async def get_model() -> LLMServiceModel:
            """获取当前模型信息。"""
            return LLMServiceModel(name=self.engine.model)


# ============================================================
# Client 端
# ============================================================

class LLMClient(EngineClient):
    """LLM 推理客户端。

    使用示例:
        >>> client = LLMClient(host="http://127.0.0.1:30001")
        >>> prompt = ChatPrompt(messages=[
        ...     Message(role=MessageRole.USER, content=Content.from_text("你好"))
        ... ])
        >>> response = client.chat(prompt)
        >>> print(response.message.content.to_text())
    """

    def get_response(self, request: LLMServiceRequest) -> LLMServiceResponse:
        """发送请求到 LLM 服务。"""
        resp = requests.post(
            url=f"{self.host}/chat",
            headers={"Content-Type": "application/json"},
            data=request.model_dump_json(),
            timeout=120,
        )
        resp.raise_for_status()
        return LLMServiceResponse(**resp.json())

    def chat(self, prompts, **gen_kwargs) -> ChatResponse:
        """便捷方法：直接对话（封装请求/响应细节）。

        Args:
            prompts: ChatPrompt 或 List[ChatPrompt]
            **gen_kwargs: 生成参数

        Returns:
            ChatResponse
        """
        if isinstance(prompts, ChatPrompt):
            prompts = [prompts]
        request = LLMServiceRequest(prompts=prompts, gen_kwargs=gen_kwargs)
        response = self.get_response(request)
        return response.responses[0] if len(response.responses) == 1 else response.responses

    @property
    def model(self) -> str:
        """获取服务端模型名称。"""
        resp = requests.get(
            url=f"{self.host}/chat/model",
            headers={"Content-Type": "application/json"},
        )
        resp.raise_for_status()
        return LLMServiceModel(**resp.json()).name
