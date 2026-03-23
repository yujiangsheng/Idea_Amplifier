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
import re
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
    KNOWLEDGE_GRAPH_PROMPT,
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
        self.last_external_evidence: Dict = {"rag": [], "web": []}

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
        evidence_appendix = self._build_evidence_appendix()
        kg_view = self._build_knowledge_graph_view(idea, result)
        if evidence_appendix:
            print(evidence_appendix)
        print(kg_view)
        scorecard = self._build_originality_scorecard(result)
        print(scorecard)
        result = self._compose_final_output(result, kg_view, scorecard, evidence_appendix)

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
        evidence_appendix = self._build_evidence_appendix()
        if evidence_appendix:
            yield f"\n\n{evidence_appendix}"
        kg_view = self._build_knowledge_graph_view(idea, result)
        yield f"\n\n{kg_view}"
        scorecard = self._build_originality_scorecard(result)
        yield f"\n\n{scorecard}"
        result = self._compose_final_output(result, kg_view, scorecard, evidence_appendix)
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
        evidence_appendix = self._build_evidence_appendix()
        kg_view = self._build_knowledge_graph_view(self.current_idea or "追问", result)
        if evidence_appendix:
            print(evidence_appendix)
        print(kg_view)
        scorecard = self._build_originality_scorecard(result)
        print(scorecard)
        result = self._compose_final_output(result, kg_view, scorecard, evidence_appendix)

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
        evidence_appendix = self._build_evidence_appendix()
        if evidence_appendix:
            yield f"\n\n{evidence_appendix}"
        kg_view = self._build_knowledge_graph_view(self.current_idea or "追问", result)
        yield f"\n\n{kg_view}"
        scorecard = self._build_originality_scorecard(result)
        yield f"\n\n{scorecard}"
        result = self._compose_final_output(result, kg_view, scorecard, evidence_appendix)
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
        ext_bundle = self.external_memory.retrieve_bundle(idea, use_web=use_web, mode=self.mode)
        self.last_external_evidence = {
            "rag": ext_bundle.get("rag", []),
            "web": ext_bundle.get("web", []),
        }
        ext_ctx = ext_bundle.get("context", "")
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

    def _build_originality_scorecard(self, analysis: str) -> str:
        """基于输出内容生成原创性评分卡（启发式规则，0-10 分）。"""
        text = analysis or ""

        novelty_signals = [
            "跨域", "迁移", "反常识", "范式", "原创", "独创", "联想", "想象", "高风险高回报"
        ]
        feasibility_signals = [
            "MVP", "MVE", "最小实验", "验证", "路线图", "里程碑", "技术栈", "数据", "成本"
        ]
        value_signals = [
            "价值主张", "市场规模", "护城河", "盈利", "增长", "新颖性", "重要性", "影响力", "基金"
        ]

        def score_by_signals(signals: List[str], base: int = 4, max_bonus: int = 6) -> int:
            hits = sum(1 for s in signals if s in text)
            return max(1, min(10, base + min(max_bonus, hits)))

        novelty = score_by_signals(novelty_signals)
        feasibility = score_by_signals(feasibility_signals)
        value_density = score_by_signals(value_signals)

        evidence_hits = len(re.findall(r"RAG|Web|长期记忆|持久知识|推断", text))
        evidence_fusion = max(1, min(10, 3 + evidence_hits))

        overall = round((novelty + feasibility + value_density + evidence_fusion) / 4, 1)

        if overall >= 8.5:
            verdict = "A 级：高原创、高价值，可优先推进"
        elif overall >= 7.0:
            verdict = "B 级：有亮点，建议补强验证设计"
        else:
            verdict = "C 级：方向可行，但原创性或证据融合不足"

        if overall < 7.0:
            # 低分时自动给出二次改写建议，帮助把方案拉到可执行且有亮点的水平
            remediation = (
                "\n\n[阈值告警]\n"
                "- 当前综合评分低于 7.0，建议执行二次改写。\n"
                "- 改写建议 1: 增加 2 个跨域迁移方向，并说明为何在该场景成立。\n"
                "- 改写建议 2: 为核心主张补充至少 2 条外部证据（RAG 或 Web），并标注来源。\n"
                "- 改写建议 3: 把一个高风险方向拆成 1 周可验证的最小实验（目标、指标、阈值）。\n"
                "- 改写建议 4: 明确最小商业/科研价值闭环，避免功能堆砌。"
            )
            return (
                "[原创性评分卡]\n"
                f"- 新颖度: {novelty}/10\n"
                f"- 可验证性: {feasibility}/10\n"
                f"- 价值密度: {value_density}/10\n"
                f"- 证据融合度: {evidence_fusion}/10\n"
                f"- 综合评分: {overall}/10\n"
                f"- 评级结论: {verdict}"
                f"{remediation}"
            )

        return (
            "[原创性评分卡]\n"
            f"- 新颖度: {novelty}/10\n"
            f"- 可验证性: {feasibility}/10\n"
            f"- 价值密度: {value_density}/10\n"
            f"- 证据融合度: {evidence_fusion}/10\n"
            f"- 综合评分: {overall}/10\n"
            f"- 评级结论: {verdict}"
        )

    def _build_knowledge_graph_view(self, idea: str, analysis: str) -> str:
        """基于分析结果生成知识图谱关系视图。"""
        prompt = KNOWLEDGE_GRAPH_PROMPT.format(
            idea=(idea or "")[:300],
            analysis=(analysis or "")[:6000],
        )
        messages = [
            {"role": "system", "content": "你是一个结构化知识图谱构建助手。"},
            {"role": "user", "content": prompt},
        ]
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.2,
            )
            graph = self._dedupe_knowledge_graph_text(
                (response.choices[0].message.content or "").strip()
            )
            if graph:
                return self._rebuild_mermaid_from_text(graph)
        except Exception:
            pass

        # 降级兜底，保证输出中始终包含关系视图框架
        seed = idea or "该idea"
        return (
            "[知识图谱关系视图]\n"
            "节点:\n"
            f"- [目标] {seed}\n"
            "- [技术] 核心算法/系统\n"
            "- [瓶颈] 数据与评估\n"
            "- [价值] 用户/科研收益\n\n"
            "关系:\n"
            f"- {seed} --依赖--> 核心算法/系统 (证据: 推断)\n"
            "- 核心算法/系统 --受限于--> 数据与评估 (证据: 推断)\n"
            "- 数据与评估 --影响--> 用户/科研收益 (证据: 推断)\n\n"
            "关键瓶颈路径:\n"
            "- 数据可得性 -> 训练效果波动 -> 价值不稳定 -> 先做最小验证闭环\n\n"
            "Mermaid:\n"
            "```mermaid\n"
            "graph TD\n"
            "    A[Idea目标] -->|依赖| B[核心算法/系统]\n"
            "    B -->|受限于| C[数据与评估]\n"
            "    C -->|影响| D[用户/科研收益]\n"
            "```"
        )

    def _compose_final_output(
        self,
        analysis: str,
        kg_view: str,
        scorecard: str,
        evidence_appendix: str,
    ) -> str:
        parts = [analysis.strip()]
        if evidence_appendix:
            parts.append(evidence_appendix.strip())
        parts.append(kg_view.strip())
        parts.append(scorecard.strip())
        return "\n\n".join(parts)

    def _build_evidence_appendix(self) -> str:
        """构造可追溯证据清单，保证 Web URL 与 RAG 来源清晰可见。"""
        rag_items = self.last_external_evidence.get("rag", []) if self.last_external_evidence else []
        web_items = self.last_external_evidence.get("web", []) if self.last_external_evidence else []
        if not rag_items and not web_items:
            return ""

        lines = ["[证据来源清单]"]

        if web_items:
            lines.append("Web:")
            for i, item in enumerate(web_items, 1):
                title = item.get("title", "Untitled")
                url = item.get("url", "")
                if url:
                    lines.append(f"[{i}] {title} -> {url}")
                else:
                    lines.append(f"[{i}] {title}")

        if rag_items:
            lines.append("RAG:")
            for i, item in enumerate(rag_items, 1):
                source = item.get("source", "unknown")
                chunk_id = item.get("chunk_id", "?")
                lines.append(f"[R-{i}] {source}#chunk-{chunk_id}")

        return "\n".join(lines)

    def _dedupe_knowledge_graph_text(self, graph: str) -> str:
        """去除知识图谱中的重复节点、重复关系和重复标题。"""
        if not graph:
            return graph

        deduped = []
        seen_nodes = set()
        seen_edges = set()
        seen_headers = set()

        for raw_line in graph.splitlines():
            line = raw_line.rstrip()
            normalized = re.sub(r"\s+", " ", line.strip())
            if not normalized:
                deduped.append(line)
                continue

            if normalized in {"[知识图谱关系视图]", "节点:", "关系:", "关键瓶颈路径:", "Mermaid:"}:
                if normalized in seen_headers:
                    continue
                seen_headers.add(normalized)
                deduped.append(line)
                continue

            if normalized.startswith("- ["):
                if normalized in seen_nodes:
                    continue
                seen_nodes.add(normalized)
                deduped.append(line)
                continue

            if normalized.startswith("-") and "-->" in normalized:
                if normalized in seen_edges:
                    continue
                seen_edges.add(normalized)
                deduped.append(line)
                continue

            deduped.append(line)

        return "\n".join(deduped).strip()

    def _rebuild_mermaid_from_text(self, graph: str) -> str:
        """从知识图谱文字描述中提取关系，重新生成 Mermaid 代码块，保证可视化与文字一致。"""
        # 去掉原本 LLM 生成的 Mermaid 块
        cleaned = re.sub(r"Mermaid:\s*```mermaid[\s\S]*?```", "", graph).rstrip()

        # 从文字关系中提取 "A --关系--> B" 模式
        relations: List[tuple] = []
        for m in re.finditer(
            r"[-•]\s*(.+?)\s+--\s*(.+?)\s*-->\s*([^(\n]+)", graph
        ):
            left = re.sub(r"[\[\]\"]+", "", m.group(1)).strip()
            edge = re.sub(r"[\[\]\"]+", "", m.group(2)).strip()
            right = re.sub(r"[\[\]\"(（].*", "", m.group(3)).strip()
            if left and edge and right:
                relations.append((left, edge, right))

        if not relations:
            return graph  # 无法解析则保留原始输出

        # 分配稳定节点 ID
        node_ids: dict = {}
        counter = 0
        def get_id(label: str) -> str:
            nonlocal counter
            if label not in node_ids:
                counter += 1
                node_ids[label] = f"N{counter}"
            return node_ids[label]

        mermaid_lines = ["graph TD"]
        for left, edge, right in relations:
            lid = get_id(left)
            rid = get_id(right)
            mermaid_lines.append(f'    {lid}["{left}"] -->|"{edge}"| {rid}["{right}"]')

        mermaid_block = (
            "\n\nMermaid:\n```mermaid\n"
            + "\n".join(mermaid_lines)
            + "\n```"
        )
        return cleaned + mermaid_block
