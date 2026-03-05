"""
Content - 统一的内容表示

设计要点：
    原工程支持 TEXT/IMAGE/AUDIO/VIDEO 四种模态。
    教学版仅保留 TEXT 模态进行演示，但保留模态枚举的设计，
    展示如何设计一个可扩展的多模态内容系统。
"""

from enum import Enum
from pydantic import Field

from .base import Protocol


class ContentModality(str, Enum):
    """内容模态枚举。

    教学版仅使用 TEXT，但保留枚举设计展示扩展思路。
    实际工程中还可以有 IMAGE, AUDIO, VIDEO 等。
    """
    TEXT = "text"
    # IMAGE = "image"   # 原工程支持，教学版省略
    # AUDIO = "audio"
    # VIDEO = "video"


class Content(Protocol):
    """统一的内容表示类。

    核心设计：用一个类统一表示所有模态的内容。
    - TEXT 模态：data 字段直接存储文本字符串
    - 其他模态：data 字段存储 base64 编码的字符串（原工程实现）

    Attributes:
        data: 文本内容或 base64 编码的多模态内容
        modality: 内容的模态类型
    """

    data: str = Field(
        default=...,
        description="文本内容，或 base64 编码的多模态内容"
    )
    modality: ContentModality = Field(
        default=...,
        description="内容的模态类型"
    )

    def to_text(self) -> str:
        """将内容转为文本字符串。仅 TEXT 模态可用。"""
        if self.modality != ContentModality.TEXT:
            raise ValueError(f"当前模态为 '{self.modality}'，无法转为文本")
        return self.data

    @classmethod
    def from_text(cls, text: str) -> "Content":
        """从文本字符串创建 Content 实例。

        这是最常用的工厂方法。

        Args:
            text: 文本内容

        Returns:
            一个 TEXT 模态的 Content 实例

        示例:
            >>> content = Content.from_text("你好世界")
            >>> content.to_text()
            '你好世界'
        """
        return cls(data=text, modality=ContentModality.TEXT)
