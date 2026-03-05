"""
示例 04：向量存储引擎演示

展示"存入文档 → 语义检索"的完整流程。
使用 MockEmbedder + InMemoryVectorStore，无需外部依赖。

运行方式:
    cd rag-tutorial
    python -m examples.04_vector_store_demo
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.protocols import Content, VectorStorageDocument
from src.engines.embedder import MockEmbedder
from src.engines.vector_store import InMemoryVectorStore


def main():
    print("=" * 60)
    print("示例 04: 向量存储引擎演示")
    print("=" * 60)

    # 1. 初始化存储
    embedder = MockEmbedder(dim=128)
    store = InMemoryVectorStore(embedder=embedder)
    print(f"初始文档数: {store.count()}")

    # 2. 准备文档
    docs_text = [
        "变压器是一种利用电磁感应原理改变交流电压的电力设备",
        "断路器是一种重要的电力保护设备，用于在短路时自动切断电路",
        "绝缘子用于支撑和固定导线，保证电气绝缘",
        "配电变压器将高压电降低为用户使用的低压电",
        "真空断路器在中压配电系统中得到广泛应用",
        "复合绝缘子具有重量轻、强度高的优点",
    ]

    # 3. 存入文档 — 自动编码为向量
    print("\n--- 存入文档 ---")
    documents = []
    for text in docs_text:
        doc = VectorStorageDocument(content=Content.from_text(text))
        documents.append(doc)
        print(f"  📄 {text[:30]}...")

    store.set(documents)
    print(f"\n存入后文档数: {store.count()}")

    # 4. 语义检索
    queries = ["什么是变压器", "电路保护设备", "绝缘材料"]

    print("\n--- 语义检索 ---")
    for query in queries:
        print(f"\n🔍 查询: '{query}'")
        results = store.search(Content.from_text(query), limit=3)
        for i, doc in enumerate(results, 1):
            print(f"  Top {i}: (相似度={doc.score:.4f}) {doc.content.to_text()[:50]}...")

    print("\n💡 注意: MockEmbedder 的相似度不反映真实语义关系。")
    print("   使用真实 Embedding 模型 (如 nomic-embed-text) 会得到有意义的检索结果。")
    print("\n✅ 向量存储演示完成！")


if __name__ == "__main__":
    main()
