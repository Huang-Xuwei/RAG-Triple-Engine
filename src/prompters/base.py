"""
Prompter 基类 - 所有提示词模板的抽象接口

核心设计模式：to_prompt / from_response
    1. to_prompt(**kwargs)    → 构建 ChatPrompt（发给 LLM 的输入）
    2. LLM 处理并返回 ChatResponse
    3. from_response(content) → 解析为结构化结果

这种模式实现了 "提示词工程" 与 "LLM 调用" 的解耦：
    - 换一个 Prompter 就换一种任务（RAG / 实体抽取 / 摘要...）
    - 换一个 LLM 引擎就换一种模型（GPT / Qwen / Llama...）
    - 互不影响
"""

from typing import Any, Dict
from abc import ABC, abstractmethod

from src.protocols import ChatPrompt, Content


class Prompter(ABC):
    """提示词模板抽象基类。

    所有 Prompter 都必须实现两个方法：
    - to_prompt: 把任务参数变成 LLM 能理解的提示
    - from_response: 把 LLM 的回复解析成结构化的结果

    典型使用流程:
        >>> prompter = SomePrompter()
        >>> prompt = prompter.to_prompt(text="...")      # 构建提示
        >>> response = llm.chat(prompt)                  # 调用 LLM
        >>> result = prompter.from_response(             # 解析结果
        ...     response.message.content
        ... )
    """

    @abstractmethod
    def to_prompt(self, **kwargs) -> ChatPrompt:
        """构建 LLM 提示。

        Args:
            **kwargs: 任务特定的参数

        Returns:
            ChatPrompt 实例，可直接传给 LLM 引擎
        """
        pass

    @abstractmethod
    def from_response(self, content: Content) -> Dict[str, Any]:
        """解析 LLM 响应。

        Args:
            content: LLM 返回的 Content

        Returns:
            结构化的解析结果（字典）
        """
        pass
