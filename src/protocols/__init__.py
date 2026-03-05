"""
协议层 (Protocols) - 定义系统中所有数据结构

核心设计思想：
    所有数据都通过 Pydantic BaseModel 定义，确保：
    1. 类型安全 - 运行时自动校验
    2. 可序列化 - JSON 序列化/反序列化，适合网络传输
    3. 自文档化 - 每个字段都有清晰的描述
"""

from .base import Protocol
from .content import Content, ContentModality
from .message import Message, ChatPrompt, ChatResponse, Usage, MessageRole
from .embedding import Embedding
from .storage import VectorStorageDocument, KVStorageDocument
