"""
KV 存储引擎 - 键值缓存

设计要点：
    用于缓存 "实体名 → 实体摘要" 等映射关系。
    原工程支持 DuckDB/Momento/Redis/SQLite3，教学版使用 Python dict。
"""

from typing import List, Union, Optional
from abc import ABC, abstractmethod

from src.protocols import Content


# ============================================================
# 第一部分：抽象基类
# ============================================================

class KVStorageEngine(ABC):
    """KV 存储引擎抽象基类。

    子类需要实现：
        1. _get(keys) → 查询
        2. _set(pairs) → 存储
        3. count() / clear() / exist(keys)
    """

    @abstractmethod
    def _get(self, keys: List[str]) -> List[Optional[str]]:
        """根据键查询值（子类实现）。"""
        pass

    @abstractmethod
    def _set(self, pairs: List[tuple]) -> None:
        """存储键值对（子类实现）。pairs: List[(key, value)]"""
        pass

    @abstractmethod
    def exist(self, keys: List[str]) -> List[bool]:
        """检查键是否存在。"""
        pass

    @abstractmethod
    def count(self) -> int:
        """返回存储的键值对总数。"""
        pass

    @abstractmethod
    def clear(self) -> None:
        """清空所有数据。"""
        pass

    def get(self, keys: Union[str, List[str]]) -> Union[Optional[str], List[Optional[str]]]:
        """查询键对应的值。

        Args:
            keys: 单个键或键列表

        Returns:
            对应的值，不存在返回 None
        """
        is_single = isinstance(keys, str)
        if is_single:
            keys = [keys]
        results = self._get(keys)
        return results[0] if is_single else results

    def set(self, pairs: Union[tuple, List[tuple]]) -> None:
        """存储键值对。

        Args:
            pairs: (key, value) 或 [(key1, val1), (key2, val2), ...]
        """
        if isinstance(pairs, tuple) and len(pairs) == 2 and isinstance(pairs[0], str):
            pairs = [pairs]
        self._set(pairs)


# ============================================================
# 第二部分：内存实现
# ============================================================

class InMemoryKVStore(KVStorageEngine):
    """基于内存的 KV 存储 — 使用 Python dict。

    使用示例:
        >>> store = InMemoryKVStore()
        >>> store.set(("变压器", "一种用于改变交流电压的电力设备"))
        >>> store.get("变压器")
        '一种用于改变交流电压的电力设备'
        >>> store.get("不存在的键")
        None
    """

    def __init__(self):
        self._data: dict = {}

    def _get(self, keys: List[str]) -> List[Optional[str]]:
        return [self._data.get(k) for k in keys]

    def _set(self, pairs: List[tuple]) -> None:
        for key, value in pairs:
            self._data[key] = value

    def exist(self, keys: List[str]) -> List[bool]:
        return [k in self._data for k in keys]

    def count(self) -> int:
        return len(self._data)

    def clear(self) -> None:
        self._data.clear()
