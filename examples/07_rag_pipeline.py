"""
示例 07：完整 RAG 流水线

将所有模块串联，演示完整的 RAG (检索增强生成) 流程：
  1. 读取文档 → 分块
  2. 向量化 → 存入向量库
  3. 用户提问 → 向量检索召回
  4. RAG Prompter 构建提示 → LLM 生成回答

本示例使用 MockLLM + MockEmbedder，无需任何真实模型即可完整运行。
替换为真实模型即可用于生产。

运行方式:
    cd rag-tutorial
    python -m examples.07_rag_pipeline
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.protocols import Content, Message, ChatPrompt, MessageRole, VectorStorageDocument
from src.engines.llm import MockLLM, LLMConfig
from src.engines.embedder import MockEmbedder
from src.engines.vector_store import InMemoryVectorStore
from src.engines.kv_store import InMemoryKVStore
from src.prompters import RAGPrompter, EntityExtractionPrompter


# ============================================================
# 第一阶段：知识库构建
# ============================================================

def build_knowledge_base(vector_store, kv_store, llm, sample_file):
    """构建知识库：读取 → 分块 → 向量化 → 存储。"""
    print("\n📚 第一阶段: 知识库构建")
    print("-" * 40)

    # 1. 读取文档
    print("1️⃣ 读取文档...")
    with open(sample_file, "r", encoding="utf-8") as f:
        full_text = f.read()
    print(f"   文档长度: {len(full_text)} 字符")

    # 2. 简单分块（按段落）
    print("2️⃣ 文档分块...")
    chunks = [p.strip() for p in full_text.split("\n\n") if p.strip()]
    print(f"   分块数量: {len(chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"   分块{i+1}: {chunk[:40]}...")

    # 3. 向量化存入
    print("3️⃣ 向量化并存入向量库...")
    documents = []
    for i, chunk in enumerate(chunks):
        doc = VectorStorageDocument(
            id=f"chunk_{i}",
            content=Content.from_text(chunk),
        )
        documents.append(doc)
    vector_store.set(documents)
    print(f"   已存入 {vector_store.count()} 个文档块")

    # 4. 实体抽取 + KV 缓存
    print("4️⃣ 实体抽取 (使用 MockLLM 模拟)...")
    # 在真实场景中这里会调用 LLM 提取实体
    # 教学演示直接手动写入几个实体摘要
    entity_summaries = {
        "变压器": "一种利用电磁感应原理改变交流电压的电力设备，主要由铁芯和绕组组成",
        "断路器": "一种电力保护设备，用于在短路或过载时自动切断电路",
        "绝缘子": "电力系统中的关键绝缘设备，用于支撑和固定导线",
    }
    for entity, summary in entity_summaries.items():
        kv_store.set((entity, summary))
    print(f"   已缓存 {kv_store.count()} 个实体摘要")

    print("✅ 知识库构建完成！")


# ============================================================
# 第二阶段：RAG 问答
# ============================================================

def rag_query(question, vector_store, kv_store, llm, rag_prompter):
    """RAG 问答：检索 → 构建提示 → 生成回答。"""
    print(f"\n🔍 查询: '{question}'")

    # 1. 向量检索
    results = vector_store.search(Content.from_text(question), limit=3)
    print(f"   检索到 {len(results)} 个相关文档块:")
    for i, doc in enumerate(results, 1):
        print(f"   [{i}] (score={doc.score:.3f}) {doc.content.to_text()[:50]}...")

    # 2. 构建文档上下文
    documents_text = "\n\n".join([
        f"[文档{i+1}] {doc.content.to_text()}"
        for i, doc in enumerate(results)
    ])

    # 3. RAG Prompter 构建提示
    rag_prompt = rag_prompter.to_prompt(
        documents=documents_text,
        question=question,
    )

    # 4. 调用 LLM
    response = llm.chat(rag_prompt)
    answer = rag_prompter.from_response(response.message.content)

    print(f"\n💬 回答: {answer['answer']}")
    return answer


def main():
    print("=" * 60)
    print("示例 07: 完整 RAG 流水线")
    print("=" * 60)

    # 初始化组件
    llm = MockLLM(config=LLMConfig())
    embedder = MockEmbedder(dim=128)
    vector_store = InMemoryVectorStore(embedder=embedder)
    kv_store = InMemoryKVStore()
    rag_prompter = RAGPrompter()

    # 定位示例数据
    sample_file = os.path.join(
        os.path.dirname(__file__), "sample_data", "sample.txt"
    )

    # 第一阶段：构建知识库
    build_knowledge_base(vector_store, kv_store, llm, sample_file)

    # 第二阶段：RAG 问答
    print("\n" + "=" * 60)
    print("📝 第二阶段: RAG 问答")
    print("=" * 60)

    questions = [
        "什么是变压器？",
        "断路器有哪些类型？",
        "绝缘子有什么作用？",
    ]

    for q in questions:
        rag_query(q, vector_store, kv_store, llm, rag_prompter)
        print("-" * 40)

    # 整体架构回顾
    print("\n" + "=" * 60)
    print("📖 RAG 系统架构回顾")
    print("=" * 60)
    print("""
    ┌──────────────┐
    │   用户问题    │
    └──────┬───────┘
           │
           ▼
    ┌──────────────┐     ┌───────────────┐
    │  Embedding   │────▶│  向量检索      │
    │   (编码)     │     │  (Top-K 召回)  │
    └──────────────┘     └──────┬────────┘
                                │
                                ▼
                        ┌───────────────┐
                        │  RAG Prompter │
                        │  (构建提示)    │
                        └──────┬────────┘
                               │
                               ▼
                        ┌───────────────┐
                        │     LLM       │
                        │  (生成回答)    │
                        └──────┬────────┘
                               │
                               ▼
                        ┌───────────────┐
                        │   用户回答     │
                        └───────────────┘
    """)

    print("💡 教学要点:")
    print("   1. 向量存储 = 语义搜索引擎（按含义检索，不是按关键词）")
    print("   2. Prompter = 提示词工程（把检索结果和问题组合成 LLM 能理解的格式）")
    print("   3. LLM = 基于文档的问答（只用检索到的文档回答，不编造）")
    print("   4. 替换 Mock 为真实引擎就是生产级系统！")

    print("\n✅ 完整 RAG 流水线演示完成！")


if __name__ == "__main__":
    main()
