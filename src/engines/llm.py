"""
LLM 推理引擎 - 大语言模型推理的抽象与实现

设计模式：抽象工厂 + 策略模式
    1. LLMInferenceEngine (抽象基类) → 定义统一接口
    2. OpenAICompatibleLLM (具体实现) → OpenAI API 兼容实现

    原工程中有 6 种后端 (vLLM/Ollama/OpenAI/LMDeploy/SiliconFlow/Together)，
    教学版只保留 1 种 OpenAI 兼容格式，因为：
    - vLLM、Ollama 等都提供了 OpenAI 兼容的 API
    - 一个实现就能对接所有兼容服务
"""

from typing import List, Union, Optional
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import requests

from src.protocols import Content, Message, ChatPrompt, ChatResponse, Usage, MessageRole


# ============================================================
# 第一部分：配置类
# ============================================================

@dataclass
class LLMConfig:
    """LLM 引擎配置。

    Attributes:
        api_base: API 服务地址（如 http://localhost:11434/v1）
        api_key: API 密钥（本地部署通常不需要）
        model_name: 模型名称
        temperature: 生成温度（越大越随机）
        max_tokens: 最大生成 token 数
        top_p: nucleus sampling 参数
    """
    api_base: str = "http://localhost:11434/v1"  # Ollama 默认地址
    api_key: str = "no-key-needed"
    model_name: str = "qwen2.5:7b"
    temperature: float = 0.7
    max_tokens: int = 2048
    top_p: float = 0.9


# ============================================================
# 第二部分：抽象基类 — 定义"LLM 引擎应该长什么样"
# ============================================================

class LLMInferenceEngine(ABC):
    """LLM 推理引擎的抽象基类。

    设计要点：
        - _chat() 是子类必须实现的核心方法
        - chat() 是公共方法，做输入校验和批处理后再调用 _chat()
        - 这种 "模板方法" 模式在原工程中广泛使用

    子类只需要实现：
        1. _chat(prompts) → 实际的推理逻辑
        2. model → 返回模型名称
    """

    def __init__(self, config: LLMConfig):
        self.config = config

    @property
    @abstractmethod
    def model(self) -> str:
        """返回当前使用的模型名称。"""
        pass

    @abstractmethod
    def _chat(self, prompts: List[ChatPrompt], **kwargs) -> List[ChatResponse]:
        """核心推理方法（子类实现）。

        Args:
            prompts: 一批对话提示
            **kwargs: 额外的生成参数

        Returns:
            对应每个 prompt 的响应列表
        """
        pass

    def chat(
        self,
        prompts: Union[ChatPrompt, List[ChatPrompt]],
        **kwargs
    ) -> Union[ChatResponse, List[ChatResponse]]:
        """公共推理接口。

        对输入做标准化处理后调用 _chat()，这是"模板方法"设计模式。

        Args:
            prompts: 单个或多个对话提示
            **kwargs: 额外的生成参数（会覆盖默认配置）

        Returns:
            单个输入返回单个响应；列表输入返回响应列表
        """
        # 统一转为列表
        is_single = isinstance(prompts, ChatPrompt)
        if is_single:
            prompts = [prompts]

        # 调用子类实现
        responses = self._chat(prompts, **kwargs)

        # 保持输入输出形态一致
        return responses[0] if is_single else responses


# ============================================================
# 第三部分：具体实现 — OpenAI 兼容 API
# ============================================================

class OpenAICompatibleLLM(LLMInferenceEngine):
    """OpenAI 兼容 API 的 LLM 实现。

    可以对接所有提供 OpenAI 格式 API 的服务：
    - Ollama (http://localhost:11434/v1)
    - vLLM  (http://localhost:8000/v1)
    - OpenAI 官方 (https://api.openai.com/v1)
    - 其他兼容服务

    使用示例:
        >>> config = LLMConfig(
        ...     api_base="http://localhost:11434/v1",
        ...     model_name="qwen2.5:7b"
        ... )
        >>> llm = OpenAICompatibleLLM(config=config)
        >>> prompt = ChatPrompt(messages=[
        ...     Message(role=MessageRole.USER, content=Content.from_text("你好"))
        ... ])
        >>> response = llm.chat(prompt)
        >>> print(response.message.content.to_text())
    """

    @property
    def model(self) -> str:
        return self.config.model_name

    def _chat(self, prompts: List[ChatPrompt], **kwargs) -> List[ChatResponse]:
        """通过 HTTP 请求调用 OpenAI 兼容 API。"""
        responses = []
        for prompt in prompts:
            # 1. 构建 OpenAI 格式的消息列表
            messages = []
            for msg in prompt.messages:
                if isinstance(msg.content, list):
                    # 多模态消息 — 教学版简化为取第一个文本
                    text = msg.content[0].to_text()
                else:
                    text = msg.content.to_text()
                messages.append({
                    "role": msg.role.value,
                    "content": text
                })

            # 2. 发送 HTTP POST 请求
            payload = {
                "model": self.config.model_name,
                "messages": messages,
                "temperature": kwargs.get("temperature", self.config.temperature),
                "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
                "top_p": kwargs.get("top_p", self.config.top_p),
            }

            resp = requests.post(
                url=f"{self.config.api_base}/chat/completions",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.config.api_key}"
                },
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()

            # 3. 解析响应为 ChatResponse
            choice = data["choices"][0]
            usage_data = data.get("usage", {})

            chat_response = ChatResponse(
                message=Message(
                    role=MessageRole.ASSISTANT,
                    content=Content.from_text(choice["message"]["content"])
                ),
                usage=Usage(
                    input_tokens=usage_data.get("prompt_tokens"),
                    output_tokens=usage_data.get("completion_tokens")
                ),
            )
            responses.append(chat_response)

        return responses


# ============================================================
# 第四部分：Mock 实现 — 无需真实模型即可演示
# ============================================================

class MockLLM(LLMInferenceEngine):
    """Mock LLM 引擎 — 用于教学演示和测试。

    不调用任何真实模型，直接返回固定回复。
    适合在没有 GPU / 没有部署模型的环境下演示流程。

    使用示例:
        >>> llm = MockLLM(config=LLMConfig())
        >>> response = llm.chat(ChatPrompt(messages=[
        ...     Message(role=MessageRole.USER, content=Content.from_text("hi"))
        ... ]))
        >>> print(response.message.content.to_text())
        '[MockLLM] 收到消息: hi'
    """

    @property
    def model(self) -> str:
        return "mock-model"

    def _chat(self, prompts: List[ChatPrompt], **kwargs) -> List[ChatResponse]:
        responses = []
        for prompt in prompts:
            # 取最后一条用户消息
            last_msg = prompt.messages[-1]
            if isinstance(last_msg.content, list):
                user_text = last_msg.content[0].to_text()
            else:
                user_text = last_msg.content.to_text()

            responses.append(ChatResponse(
                message=Message(
                    role=MessageRole.ASSISTANT,
                    content=Content.from_text(f"[MockLLM] 收到消息: {user_text}")
                ),
                usage=Usage(input_tokens=len(user_text), output_tokens=20),
            ))
        return responses
