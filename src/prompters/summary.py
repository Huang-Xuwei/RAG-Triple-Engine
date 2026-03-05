"""
摘要抽取 Prompter - 为文档块生成结构化摘要

用于知识库构建阶段：对每个文档分块生成摘要，
摘要与原文一起存入向量库，提升检索召回率。
"""

from typing import Any, Dict

from .base import Prompter
from src.protocols import Content, ChatPrompt, Message, MessageRole


class SummaryExtractionPrompter(Prompter):
    """文档摘要提示词模板。"""

    SYSTEM_PROMPT = """你是一个专业的文档分析助手。请为用户提供的文本生成一段准确、简洁的摘要。

## 要求
1. 摘要应涵盖文本的核心要点和关键信息
2. 保持客观，不添加原文没有的内容
3. 摘要长度控制在 100-200 字以内
4. 使用流畅的书面语

## 输出格式
```xml
<summary>文档摘要内容</summary>
```
"""

    def to_prompt(self, text: str) -> ChatPrompt:
        """构建摘要提示。

        Args:
            text: 待生成摘要的文本

        Returns:
            ChatPrompt
        """
        messages = [
            Message(role=MessageRole.SYSTEM, content=Content.from_text(self.SYSTEM_PROMPT)),
            Message(role=MessageRole.USER, content=Content.from_text(text)),
        ]
        return ChatPrompt(messages=messages)

    def from_response(self, content: Content) -> Dict[str, Any]:
        """解析摘要结果。

        Returns:
            {"summary": str}
        """
        import re
        text = content.to_text()

        match = re.search(r"<summary>(.*?)</summary>", text, re.DOTALL)
        if match:
            return {"summary": match.group(1).strip()}

        # 如果没有 XML 标签，直接返回整个文本作为摘要
        return {"summary": text.strip()}
