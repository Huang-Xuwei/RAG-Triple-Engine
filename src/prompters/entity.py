"""
实体抽取 Prompter - 从文本中识别关键实体

输出格式使用 XML 标签，便于正则解析。这是原工程的核心设计——
用 XML 格式作为 LLM 的结构化输出格式，比要求 JSON 更稳定。

使用示例:
    >>> prompter = EntityExtractionPrompter()
    >>> prompt = prompter.to_prompt(text="变压器是一种用于改变交流电压的设备...")
    >>> response = llm.chat(prompt)
    >>> result = prompter.from_response(response.message.content)
    >>> print(result["entities"])
    [{"mention": "变压器", "description": "用于改变交流电压的电力设备"}]
"""

from typing import Any, Dict
import re

from .base import Prompter
from src.protocols import Content, ChatPrompt, Message, MessageRole


class EntityExtractionPrompter(Prompter):
    """实体抽取提示词模板。

    从文本中提取核心实体及其描述。
    输出格式为 XML，通过正则表达式解析。
    """

    SYSTEM_PROMPT = """你是一个具备卓越语言理解和深度语义分析能力的智能助手。

## 任务描述
从用户给定的文本中精准地识别并提取出最重要的核心实体，同时为每个实体生成简洁而准确的摘要描述。这些实体必须是文本语义的关注重点。

## 分析要求
1. 提取文本中最核心、最重要的实体
2. 为每个实体生成准确全面的摘要描述
3. 避免提取次要信息，专注于文本精髓

## 输出格式
每个抽取项以 XML 格式输出：
```xml
<entity><mention>实体名称</mention><description>实体摘要</description></entity>
```
每个抽取项之间请换行输出。
"""

    def to_prompt(self, text: str) -> ChatPrompt:
        """构建实体抽取提示。

        Args:
            text: 待分析的文本

        Returns:
            ChatPrompt
        """
        messages = [
            Message(role=MessageRole.SYSTEM, content=Content.from_text(self.SYSTEM_PROMPT)),
            Message(role=MessageRole.USER, content=Content.from_text(text)),
        ]
        return ChatPrompt(messages=messages)

    def from_response(self, content: Content) -> Dict[str, Any]:
        """解析实体抽取结果。

        使用正则表达式从 XML 格式文本中提取实体信息。

        解析策略:
            1. 查找 ```xml ... ``` 代码块
            2. 用正则提取每个 <entity> 标签
            3. 分别提取 <mention> 和 <description>

        Args:
            content: LLM 返回内容

        Returns:
            {"entities": [{"mention": str, "description": str}, ...]}
        """
        text = content.to_text()

        # 尝试提取 ```xml ... ``` 代码块
        start = text.find("```xml")
        if start != -1:
            text = text[start + 6:]
            end = text.rfind("```")
            if end != -1:
                text = text[:end]

        # 正则提取实体
        items = re.findall(r"<entity>(.*?)</entity>", text, re.DOTALL)
        entities = []
        for item in items:
            mention_match = re.search(r"<mention>(.*?)</mention>", item, re.DOTALL)
            desc_match = re.search(r"<description>(.*?)</description>", item, re.DOTALL)
            if mention_match and desc_match:
                entities.append({
                    "mention": mention_match.group(1).strip(),
                    "description": desc_match.group(1).strip(),
                })

        return {"entities": entities}
