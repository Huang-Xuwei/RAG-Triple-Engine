"""
RAG Prompter - 检索增强生成的提示词模板

这是 RAG 系统的核心 Prompter，负责将检索到的文档和用户问题
组合成一个提示，让 LLM 基于文档内容回答问题。

使用示例:
    >>> prompter = RAGPrompter()
    >>> prompt = prompter.to_prompt(
    ...     documents="文档1: 变压器是一种电力设备...\n文档2: ...",
    ...     question="什么是变压器？"
    ... )
    >>> response = llm.chat(prompt)
    >>> result = prompter.from_response(response.message.content)
    >>> print(result["answer"])
"""

from typing import Any, Dict

from .base import Prompter
from src.protocols import Content, ChatPrompt, Message, MessageRole


class RAGPrompter(Prompter):
    """RAG 问答提示词模板。

    系统提示词要求 LLM：
    1. 只根据提供的文档回答
    2. 如果文档中没有答案，明确说"无法回答"
    3. 引用来源文档
    """

    SYSTEM_PROMPT = """你是一个专业的问答助手。请严格根据下面提供的参考文档来回答用户的问题。

## 回答要求
1. **只使用文档中的信息**：不要添加文档中没有的信息
2. **引用来源**：在回答中说明信息来自哪个文档
3. **诚实回答**：如果文档中没有相关信息，直接说"根据提供的文档，无法回答该问题"
4. **结构清晰**：使用条理清楚的格式组织回答
"""

    def to_prompt(self, documents: str, question: str) -> ChatPrompt:
        """构建 RAG 提示。

        Args:
            documents: 检索到的参考文档内容（多个文档拼接的字符串）
            question: 用户提出的问题

        Returns:
            ChatPrompt — 包含 system + user 两条消息
        """
        user_content = f"## 参考文档\n{documents}\n\n## 用户问题\n{question}"

        messages = [
            Message(role=MessageRole.SYSTEM, content=Content.from_text(self.SYSTEM_PROMPT)),
            Message(role=MessageRole.USER, content=Content.from_text(user_content)),
        ]
        return ChatPrompt(messages=messages)

    def from_response(self, content: Content) -> Dict[str, Any]:
        """解析 RAG 回答。

        Args:
            content: LLM 的回复内容

        Returns:
            {"answer": str}
        """
        return {"answer": content.to_text()}
