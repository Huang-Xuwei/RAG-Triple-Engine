"""
关系抽取 Prompter - 从文本中提取实体间关系三元组

输出: (主体, 关系, 客体) 三元组
格式: XML 标签

使用示例:
    >>> prompter = RelationshipExtractionPrompter()
    >>> prompt = prompter.to_prompt(text="变压器通过电磁感应原理改变电压...")
    >>> response = llm.chat(prompt)
    >>> result = prompter.from_response(response.message.content)
    >>> print(result["relationships"])
    [{"subject": "变压器", "predicate": "基于", "object": "电磁感应原理"}]
"""

from typing import Any, Dict
import re

from .base import Prompter
from src.protocols import Content, ChatPrompt, Message, MessageRole


class RelationshipExtractionPrompter(Prompter):
    """关系抽取提示词模板。

    提取 (主体实体, 关系描述, 客体实体) 三元组，
    用于构建知识图谱。
    """

    SYSTEM_PROMPT = """你是一个专业的信息抽取专家，任务是从给定文本中精确提取实体-关系-实体三元组。

## 要求
- 关系必须明确体现主体对客体的作用方向或关联方向
- 关系是两个实体之间的实际关联，如"组成"、"连接"、"使用"、"包含"等
- 实体名称需使用文本中出现的完整词汇

## 输出格式
每个抽取项以 XML 格式输出：
```xml
<relationship><subject>主体实体</subject><description>关系描述</description><object>客体实体</object></relationship>
```
每个抽取项之间请换行输出。
"""

    def to_prompt(self, text: str) -> ChatPrompt:
        messages = [
            Message(role=MessageRole.SYSTEM, content=Content.from_text(self.SYSTEM_PROMPT)),
            Message(role=MessageRole.USER, content=Content.from_text(text)),
        ]
        return ChatPrompt(messages=messages)

    def from_response(self, content: Content) -> Dict[str, Any]:
        """解析关系三元组。

        Returns:
            {"relationships": [{"subject": str, "predicate": str, "object": str}, ...]}
        """
        text = content.to_text()

        start = text.find("```xml")
        if start != -1:
            text = text[start + 6:]
            end = text.rfind("```")
            if end != -1:
                text = text[:end]

        items = re.findall(r"<relationship>(.*?)</relationship>", text, re.DOTALL)
        relationships = []
        for item in items:
            subj = re.search(r"<subject>(.*?)</subject>", item, re.DOTALL)
            desc = re.search(r"<description>(.*?)</description>", item, re.DOTALL)
            obj = re.search(r"<object>(.*?)</object>", item, re.DOTALL)
            if subj and desc and obj:
                relationships.append({
                    "subject": subj.group(1).strip(),
                    "predicate": desc.group(1).strip(),
                    "object": obj.group(1).strip(),
                })

        return {"relationships": relationships}
