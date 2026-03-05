"""
示例 02：LLM 推理引擎演示

本示例展示 LLM 引擎的使用方法：
  - MockLLM：无需任何模型，直接运行
  - OpenAICompatibleLLM：需要一个 OpenAI 兼容的 API 服务

运行方式:
    cd rag-tutorial
    python -m examples.02_llm_demo
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.protocols import Content, Message, ChatPrompt, MessageRole
from src.engines.llm import LLMConfig, MockLLM, OpenAICompatibleLLM


def demo_mock_llm():
    """演示 Mock LLM — 不需要真实模型。"""
    print("\n--- Mock LLM 演示 ---")
    llm = MockLLM(config=LLMConfig())

    prompt = ChatPrompt(messages=[
        Message(role=MessageRole.SYSTEM, content=Content.from_text("你是一个助手。")),
        Message(role=MessageRole.USER, content=Content.from_text("什么是变压器？")),
    ])

    response = llm.chat(prompt)
    print(f"模型名称: {llm.model}")
    print(f"LLM 回复: {response.message.content.to_text()}")
    print(f"Token: 输入={response.usage.input_tokens}, 输出={response.usage.output_tokens}")


def demo_real_llm():
    """演示真实 LLM — 需要启动 Ollama 或其他兼容服务。

    启动 Ollama 的方法:
        1. 安装 Ollama: https://ollama.ai
        2. 拉取模型: ollama pull qwen2.5:7b
        3. 启动服务: ollama serve (默认端口 11434)
    """
    print("\n--- 真实 LLM 演示 (需要 Ollama) ---")
    config = LLMConfig(
        api_base="http://localhost:11434/v1",  # ← Ollama 默认地址
        model_name="qwen2.5:7b",               # ← 替换为你拉取的模型
        temperature=0.7,
        max_tokens=512,
    )
    llm = OpenAICompatibleLLM(config=config)

    prompt = ChatPrompt(messages=[
        Message(role=MessageRole.SYSTEM, content=Content.from_text("你是一个电力领域专家。请简洁回答。")),
        Message(role=MessageRole.USER, content=Content.from_text("什么是变压器？请用一句话回答。")),
    ])

    try:
        response = llm.chat(prompt)
        print(f"模型: {llm.model}")
        print(f"回复: {response.message.content.to_text()}")
        print(f"Token: 输入={response.usage.input_tokens}, 输出={response.usage.output_tokens}")
    except Exception as e:
        print(f"⚠️ 连接失败: {e}")
        print("请确保 Ollama 已启动，或修改 api_base 指向你的 LLM 服务。")


def main():
    print("=" * 60)
    print("示例 02: LLM 推理引擎演示")
    print("=" * 60)

    demo_mock_llm()

    print("\n" + "-" * 40)
    choice = input("是否尝试调用真实 LLM？(y/n): ").strip().lower()
    if choice == "y":
        demo_real_llm()
    else:
        print("跳过真实 LLM 演示。")

    print("\n✅ LLM 引擎演示完成！")


if __name__ == "__main__":
    main()
