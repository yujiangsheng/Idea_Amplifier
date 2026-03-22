"""
长期记忆 (Long-Term Memory)
===========================

跨会话的 idea 分析历史存档与检索。

每次完成一个 idea 分析后，将核心信息（idea 文本、分析摘要、模式、时间戳）
以 JSON 文件形式持久化到 data/sessions/ 目录。

下次分析相关 idea 时，自动按关键词匹配检索历史分析，注入到 LLM 上下文中，
帮助智能体做出更连贯、更有深度的分析。

存储格式::

    data/sessions/
    ├── session_1711234567.json
    ├── session_1711234999.json
    └── ...
"""

import json
import os
import time
from typing import List, Dict, Optional

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "sessions")


class LongTermMemory:
    """
    跨会话 idea 分析历史管理器。

    Parameters
    ----------
    data_dir : str, optional
        历史记录存储目录，默认 data/sessions/。
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir or DATA_DIR
        os.makedirs(self.data_dir, exist_ok=True)

    def save_session(self, idea: str, analysis: str, mode: str, tags: Optional[List[str]] = None):
        """保存一次 idea 分析会话。

        Parameters
        ----------
        idea : str
            用户的原始 idea 文本。
        analysis : str
            LLM 生成的完整分析结果（只保存前 2000 字符作为摘要）。
        mode : str
            分析模式（"market" 或 "science"）。
        tags : list[str], optional
            可选的标签列表。

        Returns
        -------
        str
            生成的会话 ID（格式: ``session_<时间戳>``）。
        """
        session_id = f"session_{int(time.time())}"
        record = {
            "id": session_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "idea": idea,
            "mode": mode,
            "analysis_summary": analysis[:2000],  # 保存摘要
            "tags": tags or [],
        }
        filepath = os.path.join(self.data_dir, f"{session_id}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        return session_id

    def list_sessions(self, limit: int = 10) -> List[Dict]:
        """列出最近的分析历史"""
        sessions = []
        if not os.path.exists(self.data_dir):
            return sessions
        files = sorted(
            [f for f in os.listdir(self.data_dir) if f.endswith(".json")],
            reverse=True,
        )
        for fname in files[:limit]:
            filepath = os.path.join(self.data_dir, fname)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    sessions.append(json.load(f))
            except (json.JSONDecodeError, OSError):
                continue
        return sessions

    def search_sessions(self, keyword: str) -> List[Dict]:
        """按关键词搜索历史分析。

        在 idea 文本和分析摘要中进行大小写不敏感的子串匹配。
        """
        results = []
        for session in self.list_sessions(limit=100):
            if (keyword.lower() in session.get("idea", "").lower() or
                    keyword.lower() in session.get("analysis_summary", "").lower()):
                results.append(session)
        return results

    def get_context_for_idea(self, idea: str) -> str:
        """为当前 idea 查找相关的历史分析，返回格式化的上下文文本。

        策略: 取 idea 中前 5 个关键词，逐个搜索并去重，
        将匹配的历史摘要拼接为 LLM 可读的上下文段落。
        """
        # 简单关键词匹配
        words = [w for w in idea.split() if len(w) > 1]
        related = []
        for word in words[:5]:
            related.extend(self.search_sessions(word))
        # 去重
        seen_ids = set()
        unique = []
        for r in related:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                unique.append(r)
        if not unique:
            return ""
        lines = ["[历史相关分析]"]
        for r in unique[:3]:
            lines.append(f"- [{r['timestamp']}] {r['idea'][:100]}")
            lines.append(f"  摘要: {r['analysis_summary'][:300]}")
        return "\n".join(lines)
