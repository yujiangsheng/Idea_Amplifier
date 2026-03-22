"""
Eureka 记忆系统 (Memory Subsystem)
===================================

四层记忆架构，为智能体提供持续的上下文感知能力：

- **WorkingMemory**   : 工作记忆 — 管理当前对话上下文，自动压缩长对话
- **LongTermMemory**  : 长期记忆 — 跨会话的 idea 分析历史存档与检索
- **PersistentMemory**: 持久记忆 — 积累的通用经验/知识/洞察
- **ExternalMemory**  : 外部记忆 — RAG 文档向量检索 + DuckDuckGo 网络搜索

Usage::

    from eureka.memory.working import WorkingMemory
    from eureka.memory.longterm import LongTermMemory
    from eureka.memory.persistent import PersistentMemory
    from eureka.memory.external import ExternalMemory
"""

from .working import WorkingMemory  # noqa: F401
from .longterm import LongTermMemory  # noqa: F401
from .persistent import PersistentMemory  # noqa: F401
from .external import ExternalMemory  # noqa: F401
