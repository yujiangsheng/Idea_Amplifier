"""
工作记忆 (Working Memory)
========================

管理当前对话会话的上下文窗口，实现类似"人类短期记忆"的机制。

工作原理::

    对话轮次 ≤ max_turns  →  完整保留所有对话
    对话轮次 > max_turns  →  压缩早期对话为摘要，保留近期对话

这样既能保持对话连贯性，又不会因为对话过长而超出 LLM 上下文窗口。
"""

from typing import List, Dict


class WorkingMemory:
    """
    当前会话的工作记忆管理器（滑动窗口 + LLM 摘要压缩）。

    Parameters
    ----------
    max_turns : int
        触发压缩的最大对话轮次阈值，默认 20。

    Attributes
    ----------
    summary : str
        早期对话的压缩摘要文本。
    turns : list
        最近保留的对话轮次列表，每项为 {"role": ..., "content": ...}。
    """

    def __init__(self, max_turns: int = 20):
        self.max_turns = max_turns
        self.summary = ""  # 早期对话的压缩摘要
        self.turns: List[Dict[str, str]] = []  # 最近的对话轮次

    def add_turn(self, role: str, content: str):
        """添加一轮对话"""
        self.turns.append({"role": role, "content": content})

    def needs_compression(self) -> bool:
        """是否需要压缩早期对话"""
        return len(self.turns) > self.max_turns

    def compress(self, summary_text: str):
        """将早期对话压缩为摘要，保留最近的对话"""
        keep = self.max_turns // 2
        self.summary = summary_text
        self.turns = self.turns[-keep:]

    def get_context_messages(self, system_prompt: str) -> List[Dict[str, str]]:
        """构建发送给LLM的消息列表（含摘要注入）"""
        messages = [{"role": "system", "content": system_prompt}]
        if self.summary:
            messages.append({
                "role": "system",
                "content": f"[对话历史摘要]\n{self.summary}"
            })
        messages.extend(self.turns)
        return messages

    def get_compression_prompt(self) -> str:
        """生成让LLM压缩对话的提示词"""
        early_turns = self.turns[:len(self.turns) - self.max_turns // 2]
        text = "\n".join(
            f"{t['role']}: {t['content'][:500]}" for t in early_turns
        )
        return (
            "请将以下对话内容压缩为简洁的摘要，保留关键信息"
            "（用户的idea、核心分析结论、重要决策）：\n\n" + text
        )

    def reset(self):
        """重置工作记忆"""
        self.summary = ""
        self.turns = []
