"""
Server/Client 基类 - 微服务架构的基础

设计模式：模板方法
    EngineServer 定义了 "创建FastAPI应用 → 注册路由 → 启动" 的固定流程，
    子类只需要实现 register() 来注册自己的 API 路由。

    EngineClient 定义了 "发送HTTP请求 → 解析响应" 的基本框架，
    子类实现具体的 get_response()。

为什么需要 C/S 架构？
    1. GPU 资源共享 — 模型服务部署在 GPU 机器上，多个应用共享使用
    2. 独立扩缩容 — LLM 服务和应用服务可以独立扩展
    3. 语言无关 — 只要发 HTTP 请求就行，不限编程语言
"""

from abc import ABC, abstractmethod

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn


class EngineServer(ABC):
    """引擎服务端基类。

    使用 FastAPI 框架，自动生成 API 文档。

    典型用法:
        1. 继承此类
        2. 实现 register() 方法注册路由
        3. 调用 run() 启动服务

    使用示例:
        >>> class MyServer(EngineServer):
        ...     def __init__(self, engine):
        ...         super().__init__()
        ...         self.engine = engine
        ...     def register(self):
        ...         @self.app.post("/api")
        ...         async def handle(request):
        ...             return self.engine.process(request)
        >>> server = MyServer(engine=my_engine)
        >>> server.run(host="0.0.0.0", port=8000)
    """

    def __init__(self):
        # 创建 FastAPI 应用
        self.app = FastAPI(title="Engine Service")

        # 添加 CORS 中间件 — 允许跨域请求
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # 调用子类的路由注册
        self.register()

    @abstractmethod
    def register(self) -> None:
        """注册 API 路由（子类实现）。

        在这个方法中使用 self.app 来注册 FastAPI 路由。
        """
        pass

    def run(self, host: str = "0.0.0.0", port: int = 8000) -> None:
        """启动 HTTP 服务。"""
        print(f"🚀 启动服务: http://{host}:{port}")
        print(f"📖 API 文档: http://{host}:{port}/docs")
        uvicorn.run(self.app, host=host, port=port)


class EngineClient(ABC):
    """引擎客户端基类。

    封装 HTTP 请求细节，提供类型安全的调用接口。

    Attributes:
        host: 服务端地址，如 "http://127.0.0.1:8000"
    """

    def __init__(self, host: str):
        self.host = host.rstrip("/")

    @abstractmethod
    def get_response(self, request):
        """发送请求并获取响应（子类实现）。"""
        pass
