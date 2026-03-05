"""
示例 06：微服务架构演示

展示 Server/Client 模式：
  1. 启动 LLM Server (独立进程)
  2. 通过 Client 远程调用

本示例使用 MockLLM 作为后端，无需真实模型。

运行方式 (两个终端):
    终端1 - 启动服务:
        cd rag-tutorial
        python -m examples.06_service_demo server

    终端2 - 调用服务:
        cd rag-tutorial
        python -m examples.06_service_demo client
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.protocols import Content, Message, ChatPrompt, MessageRole
from src.engines.llm import MockLLM, LLMConfig
from src.services.llm_service import LLMServer, LLMClient


def run_server():
    """启动 LLM 微服务。"""
    print("🚀 启动 LLM 微服务 (MockLLM)...")
    engine = MockLLM(config=LLMConfig())
    server = LLMServer(engine=engine)
    server.run(host="127.0.0.1", port=30001)


def run_client():
    """通过 Client 调用远程 LLM 服务。"""
    print("📡 连接 LLM 微服务...")
    client = LLMClient(host="http://127.0.0.1:30001")

    # 获取模型信息
    try:
        model_name = client.model
        print(f"服务端模型: {model_name}")
    except Exception as e:
        print(f"⚠️ 无法连接服务，请先在另一个终端启动 server: {e}")
        return

    # 发送对话请求
    prompt = ChatPrompt(messages=[
        Message(role=MessageRole.USER, content=Content.from_text("什么是变压器？")),
    ])

    response = client.chat(prompt)
    print(f"回复: {response.message.content.to_text()}")
    print(f"Token: 输入={response.usage.input_tokens}, 输出={response.usage.output_tokens}")

    print("\n💡 在真实场景中:")
    print("   - Server 部署在 GPU 服务器上，加载真实模型")
    print("   - Client 部署在应用服务器上，通过 HTTP 远程调用")
    print("   - 多个应用可以共享同一个 LLM 服务")


def main():
    print("=" * 60)
    print("示例 06: 微服务架构演示")
    print("=" * 60)

    if len(sys.argv) > 1 and sys.argv[1] == "server":
        run_server()
    elif len(sys.argv) > 1 and sys.argv[1] == "client":
        run_client()
    else:
        print("\n用法:")
        print("  python -m examples.06_service_demo server  ← 终端1: 启动服务")
        print("  python -m examples.06_service_demo client  ← 终端2: 调用服务")
        print("\n或者直接运行快速演示 (启动服务 → 自动调用 → 关闭)...")

        import threading
        import time

        # 在后台线程启动服务
        server_thread = threading.Thread(target=run_server, daemon=True)
        server_thread.start()
        time.sleep(2)  # 等待服务启动

        # 调用服务
        run_client()

        print("\n✅ 微服务演示完成！")


if __name__ == "__main__":
    main()
