"""
Eureka - 创意放大智能体 (Idea Amplifier Agent)
================================================

将用户的小 idea 系统性地放大为有商业价值或科学价值的大 idea。

核心能力:
    - 📈 市场价值分析: 六大引擎将 idea 扩展为可执行的商业方案
    - 🔬 科学价值分析: 六大引擎将 idea 扩展为有深度的研究方向
    - 🧠 四层记忆系统: 工作记忆 / 长期记忆 / 持久记忆 / 外部记忆(RAG+Web)
    - 🤖 自动模型选择: 自动检测本地 Ollama (qwen/deepseek)

Usage::

    from eureka import EurekaAgent

    agent = EurekaAgent(mode="market")  # 或 mode="science"
    result = agent.amplify("做一个帮程序员自动写周报的工具")
"""

__version__ = "2.0.0"
__author__ = "Jiangsheng Yu"

from .agent import EurekaAgent  # noqa: F401
from .prompt import MODE_NAMES, SYSTEM_PROMPTS  # noqa: F401
