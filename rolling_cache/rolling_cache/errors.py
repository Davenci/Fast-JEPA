"""滚动缓存后端的异常类型。

独立成模块以便 ``rolling_cache`` 与 ``process_info`` 共同引用，避免循环 import。
"""

from __future__ import annotations

from rolling_cache.geometry import DecodedCacheError


class RollingDecodedCacheError(DecodedCacheError):
    """滚动 /dev/shm 缓存后端的基类错误。"""


class RollingMultiNodeError(RollingDecodedCacheError):
    """滚动池限于单机，无法跨节点运行。"""


class RollingPoolCapacityError(RollingDecodedCacheError):
    """``/dev/shm`` 上没有足够空间容纳两个 pool slot。"""


class RollingStateError(RollingDecodedCacheError):
    """共享的 pool slot 缺失、过期或超时。"""


__all__ = [
    "RollingDecodedCacheError",
    "RollingMultiNodeError",
    "RollingPoolCapacityError",
    "RollingStateError",
]
