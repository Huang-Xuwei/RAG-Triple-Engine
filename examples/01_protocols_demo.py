"""
示例 01：协议层 (Protocols) 演示

本示例展示核心数据结构的使用方法，无需任何模型或外部服务。

运行方式:
    cd rag-tutorial
    python -m examples.01_protocols_demo
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.protocols import (
    Content, ContentModality,
    Message, MessageRole, ChatPrompt, ChatResponse, Usage,
    Embedding,
    VectorStorageDocument, KVStorageDocument,
)


def main():
    print("=" * 60)
    print("示例 01: 协议层 (Protocols) 演示")
    print("=" * 60)

    # ---- 1. Content: 统一的内容表示 ----
    print("\n--- 1. Content 内容表示 ---")
    content = Content.from_text("变压器是一种电力设备")
    print(f"创建文本内容: {content.to_text()}")
    print(f"内容模态:     {content.modality}")
    print(f"序列化为字典: {content.model_dump()}")

    # ---- 2. Message: 对话消息 ----
    print("\n--- 2. Message 消息 ---")
    user_msg = Message(
        role=MessageRole.USER,
        content=Content.from_text("什么是变压器？")
    )
    print(f"角色: {user_msg.role.value}")
    print(f"内容: {user_msg.content.to_text()}")

    # ---- 3. ChatPrompt: 对话提示 ----
    print("\n--- 3. ChatPrompt 对话提示 ---")
    prompt = ChatPrompt(messages=[
        Message(role=MessageRole.SYSTEM, content=Content.from_text("你是一个电力领域专家。")),
        Message(role=MessageRole.USER, content=Content.from_text("什么是变压器？")),
    ])
    print(f"消息数量: {len(prompt.messages)}")
    for msg in prompt.messages:
        print(f"  [{msg.role.value}] {msg.content.to_text()}")

    # ---- 4. ChatResponse: LLM 响应 ----
    print("\n--- 4. ChatResponse 响应 ---")
    response = ChatResponse(
        message=Message(
            role=MessageRole.ASSISTANT,
            content=Content.from_text("变压器是一种利用电磁感应原理改变交流电压的设备。"),
        ),
        usage=Usage(input_tokens=15, output_tokens=20),
    )
    print(f"回复: {response.message.content.to_text()}")
    print(f"Token 用量: 输入={response.usage.input_tokens}, 输出={response.usage.output_tokens}")

    # ---- 5. Embedding: 向量嵌入 ----
    print("\n--- 5. Embedding 向量嵌入 ---")
    emb1 = Embedding(dense=[1.0, 0.0, 0.0], modality=ContentModality.TEXT)
    emb2 = Embedding(dense=[0.8, 0.6, 0.0], modality=ContentModality.TEXT)
    emb3 = Embedding(dense=[0.0, 0.0, 1.0], modality=ContentModality.TEXT)
    print(f"emb1 与 emb2 的余弦相似度: {emb1.cosine_similarity(emb2):.4f}")
    print(f"emb1 与 emb3 的余弦相似度: {emb1.cosine_similarity(emb3):.4f}")
    print("(相似度越接近 1 表示越相似)")

    # ---- 6. Storage Documents ----
    print("\n--- 6. VectorStorageDocument 向量文档 ---")
    doc = VectorStorageDocument(
        content=Content.from_text("变压器是电力设备"),
        score=0.95,
    )
    print(f"文档 ID: {doc.id}")
    print(f"内容: {doc.content.to_text()}")
    print(f"相似度: {doc.score}")

    # ---- 7. 序列化演示 ----
    print("\n--- 7. 序列化 → JSON ---")
    json_str = prompt.model_dump_json(indent=2)
    print(f"ChatPrompt 的 JSON:\n{json_str[:300]}...")

    print("\n✅ 协议层演示完成！所有数据结构都可以自由序列化/反序列化。")


if __name__ == "__main__":
    main()
