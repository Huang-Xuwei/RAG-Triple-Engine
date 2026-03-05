"""
Protocol 基类 - 所有数据协议的根类

设计要点：
    继承自 pydantic.BaseModel，所有数据结构都自动获得：
    - model_dump()   → 转为字典
    - model_dump_json() → 转为 JSON 字符串
    - 从字典/JSON 自动构造实例
"""

from pydantic import BaseModel


class Protocol(BaseModel):
    """所有数据协议的基类。

    使用 Pydantic BaseModel 作为基础，确保所有数据结构都支持
    自动校验、序列化和反序列化。

    示例:
        >>> class MyData(Protocol):
        ...     name: str
        ...     value: int
        >>> data = MyData(name="test", value=42)
        >>> data.model_dump()
        {'name': 'test', 'value': 42}
    """
    pass
