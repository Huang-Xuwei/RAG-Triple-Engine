"""
示例 03：Embedding 推理引擎演示

展示如何将文本转为向量，并计算文本间的语义相似度。
使用 MockEmbedder，无需真实模型即可运行。

运行方式:
    cd rag-tutorial
    python -m examples.03_embedding_demo
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.protocols import Content
from src.engines.embedder import EmbeddingConfig, MockEmbedder


def main():
    print("=" * 60)
    print("示例 03: Embedding 推理引擎演示")
    print("=" * 60)

    # 创建 Mock Embedder
    embedder = MockEmbedder(dim=128)
    print(f"向量维度: {embedder.dimension}")

    # 准备文本
    texts = [
        "变压器是一种电力设备",
        "变压器利用电磁感应改变电压",
        "断路器用于保护电路",
        "今天天气真好",
    ]

    print("\n--- 文本向量化 ---")
    embeddings = []
    for text in texts:
        content = Content.from_text(text)
        emb = embedder.encode(content)
        embeddings.append(emb)
        print(f"'{text}' → 向量维度: {len(emb.dense)}, 前5维: {emb.dense[:5]}")

    print("\n--- 语义相似度矩阵 ---")
    print(f"{'':>35s}", end="")
    for i in range(len(texts)):
        print(f"  文本{i+1}", end="")
    print()

    for i in range(len(texts)):
        label = texts[i][:15] + "..." if len(texts[i]) > 15 else texts[i]
        print(f"{label:>35s}", end="")
        for j in range(len(texts)):
            sim = embeddings[i].cosine_similarity(embeddings[j])
            print(f"  {sim:.3f}", end="")
        print()

    print("\n💡 说明: MockEmbedder 基于文本哈希生成向量，")
    print("   相同文本得到相同向量，不同文本得到不同的随机向量。")
    print("   真实的 Embedding 模型会让语义相近的文本有更高的相似度。")

    print("\n✅ Embedding 引擎演示完成！")


if __name__ == "__main__":
    main()
