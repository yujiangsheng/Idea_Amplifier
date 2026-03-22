"""
持久记忆 (Persistent Memory)
============================

跨所有会话积累的通用经验、知识和洞察。

与长期记忆（存储完整会话）不同，持久记忆存储的是高度提炼的知识条目：

- 某类 idea 的常见陷阱和成功模式
- 行业洞察和趋势判断
- 从历次分析中自动提取的可复用经验
- 用户手动添加的领域知识

所有条目以 JSON 数组形式存储在 data/knowledge/knowledge_base.json 中。

Example::

    pm = PersistentMemory()
    pm.add_knowledge("industry_trend", "2025年AI Agent赛道竞争激烈")
    relevant = pm.get_relevant_knowledge("AI 智能体创业")
"""

import json
import os
import time
from typing import List, Dict, Optional

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "knowledge")


class PersistentMemory:
    """
    跨会话经验与知识管理器。

    Parameters
    ----------
    data_dir : str, optional
        知识库存储目录，默认 data/knowledge/。
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir or DATA_DIR
        os.makedirs(self.data_dir, exist_ok=True)
        self.knowledge_file = os.path.join(self.data_dir, "knowledge_base.json")
        self._load()

    def _load(self):
        """加载知识库"""
        if os.path.exists(self.knowledge_file):
            try:
                with open(self.knowledge_file, "r", encoding="utf-8") as f:
                    self.entries = json.load(f)
            except (json.JSONDecodeError, OSError):
                self.entries = []
        else:
            self.entries = []

    def _save(self):
        """保存知识库"""
        with open(self.knowledge_file, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, ensure_ascii=False, indent=2)

    def add_knowledge(self, category: str, content: str, source: str = "user"):
        """添加一条知识/经验。

        Parameters
        ----------
        category : str
            类别标签，建议值: ``industry_trend`` / ``analysis_insight`` / ``user_note``。
        content : str
            知识内容文本。
        source : str
            来源标记（"user" / "auto_extract"）。

        Returns
        -------
        str
            生成的知识条目 ID。
        """
        entry = {
            "id": f"k_{int(time.time())}",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "category": category,
            "content": content,
            "source": source,
        }
        self.entries.append(entry)
        self._save()
        return entry["id"]

    def add_insight_from_analysis(self, idea: str, insight: str):
        """从一次分析中提取经验/洞察并保存"""
        self.add_knowledge(
            category="analysis_insight",
            content=f"idea: {idea[:200]}\n洞察: {insight}",
            source="auto_extract",
        )

    def search(self, keyword: str) -> List[Dict]:
        """按关键词搜索知识库"""
        results = []
        for entry in self.entries:
            if (keyword.lower() in entry.get("content", "").lower() or
                    keyword.lower() in entry.get("category", "").lower()):
                results.append(entry)
        return results

    def get_relevant_knowledge(self, idea: str) -> str:
        """获取与当前idea相关的经验和知识"""
        words = [w for w in idea.split() if len(w) > 1]
        related = []
        seen = set()
        for word in words[:5]:
            for entry in self.search(word):
                if entry["id"] not in seen:
                    seen.add(entry["id"])
                    related.append(entry)
        if not related:
            return ""
        lines = ["[相关经验与知识]"]
        for entry in related[:5]:
            lines.append(f"- [{entry['category']}] {entry['content'][:300]}")
        return "\n".join(lines)

    def list_all(self, limit: int = 20) -> List[Dict]:
        """列出最近的知识条目"""
        return self.entries[-limit:]
