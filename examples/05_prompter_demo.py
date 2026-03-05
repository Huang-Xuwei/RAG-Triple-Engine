"""
示例 05：Prompter 提示词模板演示

展示 to_prompt / from_response 设计模式：
  1. Prompter 构建提示 → 发给 LLM → 解析响应
  2. 不同 Prompter 实现不同任务（RAG / 实体抽取 / 关系抽取 / 摘要）

使用 MockLLM 演示流程，然后模拟一个真实 LLM 的典型输出进行解析演示。

运行方式:
    cd rag-tutorial
    python -m examples.05_prompter_demo
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.protocols import Content, Message, MessageRole
from src.prompters import (
    RAGPrompter,
    EntityExtractionPrompter,
    RelationshipExtractionPrompter,
    SummaryExtractionPrompter,
)


def main():
    print("=" * 60)
    print("示例 05: Prompter 提示词模板演示")
    print("=" * 60)

    sample_text = (
        "变压器是一种利用电磁感应原理改变交流电压的电力设备。"
        "变压器主要由铁芯和绕组组成。铁芯由硅钢片叠压而成，用于构成磁路。"
    )

    # ---- 1. RAG Prompter ----
    print("\n--- 1. RAG Prompter ---")
    rag = RAGPrompter()
    rag_prompt = rag.to_prompt(
        documents=f"文档1: {sample_text}",
        question="变压器的主要组成部分是什么？"
    )
    print(f"构建的提示（{len(rag_prompt.messages)} 条消息）:")
    for msg in rag_prompt.messages:
        role = msg.role.value
        text = msg.content.to_text()
        print(f"  [{role}] {text[:80]}...")

    # 模拟 LLM 的回复
    mock_rag_response = Content.from_text("根据文档1，变压器主要由铁芯和绕组组成。铁芯由硅钢片叠压而成。")
    result = rag.from_response(mock_rag_response)
    print(f"\n解析结果: {result}")

    # ---- 2. 实体抽取 Prompter ----
    print("\n--- 2. Entity Extraction Prompter ---")
    entity = EntityExtractionPrompter()
    entity_prompt = entity.to_prompt(text=sample_text)
    print(f"系统提示词（前100字）: {entity_prompt.messages[0].content.to_text()[:100]}...")

    # 模拟 LLM 返回 XML 格式
    mock_entity_response = Content.from_text("""```xml
<entity><mention>变压器</mention><description>一种利用电磁感应原理改变交流电压的电力设备</description></entity>
<entity><mention>铁芯</mention><description>变压器的核心部件，由硅钢片叠压而成，用于构成磁路</description></entity>
<entity><mention>绕组</mention><description>变压器中的线圈结构，用于电磁感应实现电压变换</description></entity>
```""")
    result = entity.from_response(mock_entity_response)
    print(f"抽取到 {len(result['entities'])} 个实体:")
    for e in result["entities"]:
        print(f"  🏷️ {e['mention']}: {e['description']}")

    # ---- 3. 关系抽取 Prompter ----
    print("\n--- 3. Relationship Extraction Prompter ---")
    rel = RelationshipExtractionPrompter()

    mock_rel_response = Content.from_text("""```xml
<relationship><subject>变压器</subject><description>由...组成</description><object>铁芯</object></relationship>
<relationship><subject>变压器</subject><description>由...组成</description><object>绕组</object></relationship>
<relationship><subject>铁芯</subject><description>由...叠压而成</description><object>硅钢片</object></relationship>
```""")
    result = rel.from_response(mock_rel_response)
    print(f"抽取到 {len(result['relationships'])} 个关系:")
    for r in result["relationships"]:
        print(f"  🔗 {r['subject']} --[{r['predicate']}]--> {r['object']}")

    # ---- 4. 摘要 Prompter ----
    print("\n--- 4. Summary Extraction Prompter ---")
    summary = SummaryExtractionPrompter()

    mock_summary_response = Content.from_text(
        "<summary>本文介绍了变压器的基本原理和构造。变压器利用电磁感应原理改变交流电压，"
        "主要由铁芯（硅钢片叠压）和绕组两部分组成。</summary>"
    )
    result = summary.from_response(mock_summary_response)
    print(f"摘要: {result['summary']}")

    print("\n💡 核心设计模式:")
    print("   1. to_prompt()   → 构建 ChatPrompt (发给 LLM)")
    print("   2. LLM.chat()    → 得到 ChatResponse")
    print("   3. from_response() → 解析为结构化字典")
    print("   不同 Prompter = 不同任务, 相同的调用模式！")

    print("\n✅ Prompter 演示完成！")


if __name__ == "__main__":
    main()
