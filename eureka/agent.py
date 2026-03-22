"""
Eureka 智能体核心引擎
====================

集成四层记忆系统、双分析模式（市场/科学）、自动本地模型选择。

核心类:
    EurekaAgent -- 智能体主类，提供 amplify / follow_up / reset 等接口。

架构概览::

    ┌─────────────┐
    │  用户 idea   │
    └──────┬──────┘
           ▼
    ┌──────────────────────────────┐
    │    EurekaAgent               │
    │  ┌────────┐  ┌────────────┐ │
    │  │ Working │  │  External   │ │  ← 四层记忆系统
    │  │ Memory  │  │  Memory    │ │
    │  ├────────┤  │ (RAG+Web)  │ │
    │  │ Long-  │  └────────────┘ │
    │  │ term   │  ┌────────────┐ │
    │  │ Memory │  │ Persistent │ │
    │  └────────┘  │ Memory     │ │
    │              └────────────┘ │
    │  ┌──────────────────────┐   │
    │  │  LLM (Ollama/OpenAI) │   │  ← 自动检测
    │  └──────────────────────┘   │
    └──────────────────────────────┘
           ▼
    ┌─────────────┐
    │  放大后 idea │  (市场方案 / 研究方案)
    └─────────────┘

典型用法::

    agent = EurekaAgent(mode="market")
    result = agent.amplify("做一个帮程序员自动写周报的工具")

    # 追问
    result2 = agent.follow_up("冷启动策略能再详细一些吗？")

    # 流式输出（用于 Web SSE）
    for chunk in agent.amplify_stream("用图神经网络预测蛋白质相互作用"):
        print(chunk, end="")
"""

import os
from typing import Optional, Iterator, List, Dict

from openai import OpenAI

from .model_selector import auto_detect_model
from .prompt import (
    SYSTEM_PROMPTS,
    MODE_NAMES,
    USER_PROMPT_TEMPLATE,
    FOLLOW_UP_PROMPT_TEMPLATE,
    SUMMARY_PROMPT,
    INSIGHT_EXTRACT_PROMPT,
)
from .memory.working import WorkingMemory
from .memory.longterm import LongTermMemory
from .memory.persistent import PersistentMemory
from .memory.external import ExternalMemory


class EurekaAgent:
    """
    Eureka 创意放大智能体。

    支持市场/科学双模式分析，集成四层记忆系统，
    自动检测本地 Ollama 模型（qwen/deepseek）。

    Parameters
    ----------
    model : str, optional
        指定模型名称。为 None 时自动检测本地 Ollama 最优模型。
    mode : str
        分析模式，"market"（市场价值）或 "science"（科学价值）。

    Attributes
    ----------
    working_memory : WorkingMemory
        当前会话的工作记忆（滑动窗口 + 摘要压缩）。
    longterm_memory : LongTermMemory
        跨会话的 idea 分析历史。
    persistent_memory : PersistentMemory
        积累的通用经验和知识。
    external_memory : ExternalMemory
        RAG 向量检索 + 网络搜索。
    """

    def __init__(self, model: Optional[str] = None, mode: str = "market"):
        # ── 自动检测模型 ──
        config = auto_detect_model()
        if config:
            base_url = config["base_url"]
            api_key = config["api_key"]
            default_model = config["model"]
        else:
            base_url = os.environ.get("OPENAI_BASE_URL")
            api_key = os.environ.get("OPENAI_API_KEY", "")
            default_model = "gpt-4o"

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model or os.environ.get("EUREKA_MODEL") or default_model

        # ── 分析模式 ──
        self.mode = mode
        self.system_prompt = SYSTEM_PROMPTS.get(mode, SYSTEM_PROMPTS["market"])

        # ── 四层记忆系统 ──
        self.working_memory = WorkingMemory()
        self.longterm_memory = LongTermMemory()
        self.persistent_memory = PersistentMemory()
        self.external_memory = ExternalMemory()

        # ── 当前会话状态 ──
        self.current_idea: str = ""
        self.last_analysis: str = ""

    # ━━━━━━━━━━━━━━ 公开接口 ━━━━━━━━━━━━━━

    def set_mode(self, mode: str) -> bool:
        """
        切换分析模式。

        Parameters
        ----------
        mode : str
            "market" 或 "science"。

        Returns
        -------
        bool
            是否切换成功。
        """
        if mode in SYSTEM_PROMPTS:
            self.mode = mode
            self.system_prompt = SYSTEM_PROMPTS[mode]
            return True
        return False

    def amplify(self, idea: str, use_web: bool = True) -> str:
        """
        将用户的 idea 通过六大引擎放大为完整方案（阻塞版，带终端打印）。

        Parameters
        ----------
        idea : str
            用户输入的原始 idea。
        use_web : bool
            是否使用网络搜索增强上下文。

        Returns
        -------
        str
            完整的分析结果文本。
        """
        self.current_idea = idea

        # 1. 从四层记忆中收集相关上下文
        memory_context = self._gather_memory_context(idea, use_web)

        # 2. 构建提示
        user_message = USER_PROMPT_TEMPLATE.format(
            idea=idea,
            memory_context=memory_context,
        )
        self.working_memory.add_turn("user", user_message)

        # 3. 调用 LLM（流式，带终端打印）
        messages = self.working_memory.get_context_messages(self.system_prompt)
        result = self._stream_chat_print(messages)

        # 4. 更新记忆
        self.working_memory.add_turn("assistant", result)
        self.last_analysis = result
        return result

    def amplify_stream(self, idea: str, use_web: bool = True) -> Iterator[str]:
        """
        将用户的 idea 放大（流式生成器版，用于 Web SSE 推送）。

        Yields
        ------
        str
            每个 token 片段。

        Example
        -------
        ::

            for chunk in agent.amplify_stream("我的idea"):
                send_sse(chunk)
        """
        self.current_idea = idea
        memory_context = self._gather_memory_context(idea, use_web)
        user_message = USER_PROMPT_TEMPLATE.format(
            idea=idea,
            memory_context=memory_context,
        )
        self.working_memory.add_turn("user", user_message)
        messages = self.working_memory.get_context_messages(self.system_prompt)

        full_reply = []
        for chunk in self._stream_chat_iter(messages):
            full_reply.append(chunk)
            yield chunk

        result = "".join(full_reply)
        self.working_memory.add_turn("assistant", result)
        self.last_analysis = result

    def follow_up(self, question: str) -> str:
        """对分析结果进行追问（阻塞版，带终端打印）。"""
        user_message = FOLLOW_UP_PROMPT_TEMPLATE.format(follow_up=question)
        self.working_memory.add_turn("user", user_message)

        if self.working_memory.needs_compression():
            self._compress_working_memory()

        messages = self.working_memory.get_context_messages(self.system_prompt)
        result = self._stream_chat_print(messages)

        self.working_memory.add_turn("assistant", result)
        self.last_analysis = result
        return result

    def follow_up_stream(self, question: str) -> Iterator[str]:
        """对分析结果进行追问（流式生成器版，用于 Web SSE）。"""
        user_message = FOLLOW_UP_PROMPT_TEMPLATE.format(follow_up=question)
        self.working_memory.add_turn("user", user_message)

        if self.working_memory.needs_compression():
            self._compress_working_memory()

        messages = self.working_memory.get_context_messages(self.system_prompt)

        full_reply = []
        for chunk in self._stream_chat_iter(messages):
            full_reply.append(chunk)
            yield chunk

        result = "".join(full_reply)
        self.working_memory.add_turn("assistant", result)
        self.last_analysis = result

    def save_session(self) -> Optional[str]:
        """
        保存当前会话到长期记忆，并自动提取经验到持久记忆。

        Returns
        -------
        str or None
            保存的 session_id，如果无内容则返回 None。
        """
        if not self.current_idea or not self.last_analysis:
            return None

        session_id = self.longterm_memory.save_session(
            idea=self.current_idea,
            analysis=self.last_analysis,
            mode=self.mode,
        )

        # 后台提取经验（失败不影响主流程）
        self._extract_insights()
        return session_id

    def add_document(self, filepath: str) -> int:
        """
        添加文档到 RAG 知识库。

        Parameters
        ----------
        filepath : str
            文档文件路径（支持 txt/md 等纯文本格式）。

        Returns
        -------
        int
            生成的知识片段数量。
        """
        return self.external_memory.add_file(filepath)

    def add_knowledge(self, content: str, category: str = "user_note") -> str:
        """
        手动添加一条知识/经验到持久记忆。

        Returns
        -------
        str
            知识条目 ID。
        """
        return self.persistent_memory.add_knowledge(category, content, source="user")

    def get_history(self, limit: int = 10) -> List[Dict]:
        """获取历史分析记录列表。"""
        return self.longterm_memory.list_sessions(limit)

    def get_knowledge(self, limit: int = 20) -> List[Dict]:
        """获取持久知识库列表。"""
        return self.persistent_memory.list_all(limit)

    def show_history(self, limit: int = 5):
        """在终端显示历史分析记录。"""
        sessions = self.get_history(limit)
        if not sessions:
            print("📭 暂无历史记录")
            return
        print(f"\n📚 最近 {len(sessions)} 条分析历史：")
        for s in sessions:
            mode_icon = "📈" if s.get("mode") == "market" else "🔬"
            print(f"  {mode_icon} [{s['timestamp']}] {s['idea'][:60]}")

    def show_knowledge(self, limit: int = 10):
        """在终端显示持久知识库。"""
        entries = self.get_knowledge(limit)
        if not entries:
            print("📭 暂无知识记录")
            return
        print(f"\n🧠 知识库（最近 {len(entries)} 条）：")
        for e in entries:
            print(f"  - [{e['category']}] {e['content'][:80]}")

    def reset(self):
        """重置当前会话（自动保存到长期记忆，保留持久记忆）。"""
        if self.current_idea:
            self.save_session()
        self.working_memory.reset()
        self.current_idea = ""
        self.last_analysis = ""

    def get_status(self) -> Dict:
        """
        获取智能体当前状态摘要（用于前端展示）。

        Returns
        -------
        dict
            包含 mode, model, has_idea, history_count, knowledge_count 等。
        """
        return {
            "mode": self.mode,
            "mode_name": MODE_NAMES.get(self.mode, self.mode),
            "model": self.model,
            "has_idea": bool(self.current_idea),
            "current_idea": self.current_idea[:100] if self.current_idea else "",
            "history_count": len(self.get_history(100)),
            "knowledge_count": len(self.get_knowledge(100)),
        }

    # ━━━━━━━━━━━━━━ 内部方法 ━━━━━━━━━━━━━━

    def _gather_memory_context(self, idea: str, use_web: bool = True) -> str:
        """从四层记忆中收集与 idea 相关的上下文。"""
        parts = []

        # 长期记忆：历史相关分析
        lt_ctx = self.longterm_memory.get_context_for_idea(idea)
        if lt_ctx:
            parts.append(lt_ctx)

        # 持久记忆：相关经验知识
        pk_ctx = self.persistent_memory.get_relevant_knowledge(idea)
        if pk_ctx:
            parts.append(pk_ctx)

        # 外部记忆：RAG + 网络搜索
        ext_ctx = self.external_memory.retrieve(idea, use_web=use_web)
        if ext_ctx:
            parts.append(ext_ctx)

        return "\n\n".join(parts)

    def _stream_chat_iter(self, messages: List[Dict]) -> Iterator[str]:
        """流式调用 LLM，返回 token 生成器（不打印）。"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.8,
            stream=True,
        )
        for chunk in response:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    def _stream_chat_print(self, messages: List[Dict]) -> str:
        """流式调用 LLM，打印到终端并返回完整文本。"""
        full_reply = []
        for token in self._stream_chat_iter(messages):
            print(token, end="", flush=True)
            full_reply.append(token)
        print()  # 结尾换行
        return "".join(full_reply)

    def _compress_working_memory(self):
        """压缩工作记忆：让 LLM 生成早期对话摘要。"""
        prompt = self.working_memory.get_compression_prompt()
        messages = [
            {"role": "system", "content": "你是一个摘要助手，请简洁地总结对话内容。"},
            {"role": "user", "content": prompt},
        ]
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.3,
        )
        summary = response.choices[0].message.content or ""
        self.working_memory.compress(summary)

    def _extract_insights(self):
        """从最近的分析中自动提取可复用的经验/洞察，保存到持久记忆。"""
        if not self.current_idea or not self.last_analysis:
            return
        prompt = INSIGHT_EXTRACT_PROMPT.format(
            idea=self.current_idea[:300],
            analysis=self.last_analysis[:1500],
        )
        messages = [
            {"role": "system", "content": "你是一个经验提取助手。"},
            {"role": "user", "content": prompt},
        ]
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
            )
            insight = response.choices[0].message.content or ""
            if insight.strip():
                self.persistent_memory.add_insight_from_analysis(
                    self.current_idea, insight.strip()
                )
        except Exception:
            pass  # 提取失败不影响主流程
