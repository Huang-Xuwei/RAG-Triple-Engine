"""
Message 系列 - 对话消息的标准化表示

设计要点：
    LLM 交互的核心数据结构。遵循 OpenAI API 的消息格式设计，
    但通过 Protocol/Pydantic 提供了更强的类型安全和校验。

    数据流向：
    构建 ChatPrompt (List[Message]) → 发给 LLM → 返回 ChatResponse
"""

from typing import List, Optional, Union
from enum import Enum
from pydantic import Field

from .base import Protocol
from .content import Content


class MessageRole(str, Enum):
    """消息角色枚举。

    对应 LLM 对话中的三种角色：
    - SYSTEM: 系统提示，设定 LLM 的行为模式
    - USER: 用户输入
    - ASSISTANT: LLM 的回复
    """
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class Message(Protocol):
    """对话消息。

    一条消息由"谁说的"(role) 和"说了什么"(content) 组成。

    Attributes:
        role: 消息发送者角色
        content: 消息内容，可以是单个 Content 或多个 Content（多模态场景）

    示例:
        >>> msg = Message(
        ...     role=MessageRole.USER,
        ...     content=Content.from_text("你好")
        ... )
    """

    role: MessageRole = Field(
        default=...,
        description="消息发送者的角色"
    )
    content: Union[Content, List[Content]] = Field(
        default=...,
        description="消息内容，单个或多个（多模态场景）"
    )


class Usage(Protocol):
    """Token 用量统计。

    Attributes:
        input_tokens: 输入/提示词的 token 数
        output_tokens: 输出/回复的 token 数
    """

    input_tokens: Optional[int] = Field(default=None, description="输入 token 数")
    output_tokens: Optional[int] = Field(default=None, description="输出 token 数")


class ChatPrompt(Protocol):
    """对话提示 — 发给 LLM 的输入。

    由一组有序的 Message 组成，通常格式为：
    [system_message, user_message_1, assistant_message_1, user_message_2, ...]

    Attributes:
        messages: 对话消息列表
    """

    messages: List[Message] = Field(
        default=...,
        description="对话消息列表"
    )


class ChatResponse(Protocol):
    """对话响应 — LLM 返回的输出。

    Attributes:
        message: LLM 的回复消息
        usage: Token 用量统计
    """

    message: Message = Field(
        default=...,
        description="LLM 的回复消息"
    )
    usage: Usage = Field(
        default=...,
        description="本次请求的 Token 用量"
    )
