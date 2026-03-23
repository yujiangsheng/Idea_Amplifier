"""外部记忆 (External Memory) — RAG 检索 + 网络搜索
========================================

提供两种外部知识获取能力:

1. **RAG** (检索增强生成): 将用户上传的文档分块、嵌入为向量，
   用余弦相似度检索与当前 idea 相关的文档片段。
2. **网络搜索**: 通过 DuckDuckGo HTML 搜索获取实时信息，
   为分析提供外部背景知识。

技术栈::

    嵌入模型: sentence-transformers (all-MiniLM-L6-v2)
    向量存储: numpy ndarray + JSON 索引
    搜索引擎: DuckDuckGo HTML API + BeautifulSoup 解析
"""

import json
import os
import re
import numpy as np
import requests
from typing import List, Dict, Optional
from urllib.parse import urlparse, parse_qs, unquote
from bs4 import BeautifulSoup

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "rag")

# ──────────────────── 嵌入模型 ────────────────────

_embedder = None


def _get_embedder():
    """懒加载 sentence-transformers 嵌入模型。

    首次调用时加载 ``all-MiniLM-L6-v2`` 模型（约 80MB），
    后续调用复用已加载的实例（单例模式）。
    """
    global _embedder
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        except ImportError:
            print("⚠️  sentence-transformers 未安装，RAG 功能不可用")
            print("   安装: pip install sentence-transformers")
            return None
    return _embedder


def embed_texts(texts: List[str]) -> Optional[np.ndarray]:
    """将文本列表转为向量"""
    model = _get_embedder()
    if model is None:
        return None
    return model.encode(texts, normalize_embeddings=True)


# ──────────────────── RAG 文档库 ────────────────────

class RAGStore:
    """简易 RAG 向量检索库。

    基于 numpy 实现的轻量级向量数据库，无需 Chroma/FAISS 等外部依赖。

    工作流程::

        文档 → 按句分块 → sentence-transformers 嵌入 → numpy 存储
        查询 → 嵌入 → 余弦相似度 → Top-K 结果

    Parameters
    ----------
    data_dir : str, optional
        向量索引存储目录，默认 ``data/rag/``。
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir or DATA_DIR
        os.makedirs(self.data_dir, exist_ok=True)
        self.index_file = os.path.join(self.data_dir, "index.json")
        self.vectors_file = os.path.join(self.data_dir, "vectors.npy")
        self._load()

    def _load(self):
        """加载索引和向量"""
        if os.path.exists(self.index_file) and os.path.exists(self.vectors_file):
            try:
                with open(self.index_file, "r", encoding="utf-8") as f:
                    self.documents = json.load(f)
                self.vectors = np.load(self.vectors_file)
            except Exception:
                self.documents = []
                self.vectors = np.array([])
        else:
            self.documents = []
            self.vectors = np.array([])

    def _save(self):
        """保存索引和向量"""
        with open(self.index_file, "w", encoding="utf-8") as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)
        if len(self.vectors) > 0:
            np.save(self.vectors_file, self.vectors)

    def add_document(self, text: str, source: str = "manual", chunk_size: int = 500):
        """添加文档到 RAG 库。

        自动将长文本按句分块，生成嵌入向量并存储。

        Parameters
        ----------
        text : str
            原始文档文本。
        source : str
            来源标记（文件路径或 "manual"）。
        chunk_size : int
            每个文本块的最大字符数。

        Returns
        -------
        int
            生成的知识片段数量。
        """
        chunks = self._chunk_text(text, chunk_size)
        embeddings = embed_texts(chunks)
        if embeddings is None:
            return 0

        for i, chunk in enumerate(chunks):
            self.documents.append({
                "text": chunk,
                "source": source,
                "chunk_id": i + 1,
            })

        if len(self.vectors) == 0:
            self.vectors = embeddings
        else:
            self.vectors = np.vstack([self.vectors, embeddings])

        self._save()
        return len(chunks)

    def add_file(self, filepath: str) -> int:
        """从文件添加文档"""
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        return self.add_document(text, source=filepath)

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """向量相似度检索。

        使用归一化向量的点积（等价于余弦相似度）检索最相关的文档片段。
        忽略相似度低于 0.2 的结果（避免引入不相关噪音）。
        """
        if len(self.documents) == 0 or len(self.vectors) == 0:
            return []
        query_vec = embed_texts([query])
        if query_vec is None:
            return []
        similarities = np.dot(self.vectors, query_vec.T).flatten()
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        results = []
        for idx in top_indices:
            if similarities[idx] > 0.2:  # 最低相似度阈值
                doc = self.documents[idx].copy()
                doc["score"] = float(similarities[idx])
                results.append(doc)
        return results

    def _chunk_text(self, text: str, chunk_size: int) -> List[str]:
        """将文本按句分割为块。

        以中文句号、感叹号、问号、换行符为边界，
        累积到 chunk_size 时产出一个块。
        """
        sentences = re.split(r'[。！？\n]+', text)
        chunks = []
        current = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(current) + len(sent) > chunk_size:
                if current:
                    chunks.append(current)
                current = sent
            else:
                current = current + sent if not current else current + "。" + sent
        if current:
            chunks.append(current)
        return chunks if chunks else [text[:chunk_size]]


# ──────────────────── 网络搜索 ────────────────────

def _normalize_search_url(raw_url: str) -> str:
    """提取 DuckDuckGo 结果中的真实目标 URL。"""
    if not raw_url:
        return ""
    try:
        parsed = urlparse(raw_url)
        if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
            uddg = parse_qs(parsed.query).get("uddg", [""])[0]
            return unquote(uddg) if uddg else raw_url
    except Exception:
        return raw_url
    return raw_url

def web_search(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """通过 DuckDuckGo HTML 搜索获取网络信息。

    请求 DuckDuckGo 的 HTML 版本（无需 API Key），
    解析搜索结果的标题和摘要。

    Parameters
    ----------
    query : str
        搜索关键词。
    max_results : int
        最多返回的搜索结果条数。

    Returns
    -------
    list[dict]
        每项包含 ``title``、``snippet``、``url`` 字段。
    """
    results = []
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/120.0.0.0 Safari/537.36",
        }
        resp = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers=headers,
            timeout=10,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for result in soup.select(".result")[:max_results]:
            title_el = result.select_one(".result__title")
            link_el = result.select_one(".result__a")
            snippet_el = result.select_one(".result__snippet")
            if title_el and snippet_el:
                raw_url = link_el.get("href", "") if link_el else ""
                real_url = _normalize_search_url(raw_url)
                results.append({
                    "title": title_el.get_text(strip=True),
                    "snippet": snippet_el.get_text(strip=True),
                    "url": real_url,
                })
    except Exception as e:
        print(f"⚠️  网络搜索失败: {e}")
    return results


def web_search_multi_queries(
    queries: List[str],
    max_results_per_query: int = 2,
    max_total_results: int = 8,
) -> List[Dict[str, str]]:
    """多查询检索并去重，提升外部信息覆盖率。

    每个查询最多返回 ``max_results_per_query`` 条结果，
    最终总量不超过 ``max_total_results``。
    """
    merged: List[Dict[str, str]] = []
    seen = set()

    for q in queries:
        if len(merged) >= max_total_results:
            break
        for item in web_search(q, max_results=max_results_per_query):
            key = (item.get("title", ""), item.get("snippet", ""))
            if key in seen:
                continue
            seen.add(key)
            merged.append({
                "query": q,
                "title": item.get("title", ""),
                "snippet": item.get("snippet", ""),
                "url": item.get("url", ""),
            })
            if len(merged) >= max_total_results:
                break

    return merged


def build_association_queries(query: str, mode: str = "market") -> List[str]:
    """围绕原始 idea 构造联想式检索查询。"""
    mode_suffixes = {
        "market": [
            "趋势 机会",
            "竞品 失败案例",
            "商业模式 增长策略",
            "跨行业 类比",
        ],
        "science": [
            "latest review survey",
            "benchmark dataset",
            "open problems",
            "cross-disciplinary analogy",
        ],
    }
    suffixes = mode_suffixes.get(mode, mode_suffixes["market"])

    # 保证原始查询一定被检索，随后补充联想查询
    queries = [query]
    queries.extend([f"{query} {s}" for s in suffixes])
    # 去重并保序
    uniq = []
    seen = set()
    for q in queries:
        if q not in seen:
            uniq.append(q)
            seen.add(q)
    return uniq


def format_search_results(results: List[Dict[str, str]]) -> str:
    """将搜索结果格式化为上下文文本，使用 [N] 编号。"""
    if not results:
        return ""
    lines = ["[网络搜索结果]（正文引用时请使用 [N] 标注对应编号）"]
    for i, r in enumerate(results, 1):
        q = r.get("query", "")
        if q:
            lines.append(f"[{i}] {r['title']}  (查询: {q})")
        else:
            lines.append(f"[{i}] {r['title']}")
        lines.append(f"   {r['snippet']}")
        if r.get("url"):
            lines.append(f"   URL: {r['url']}")
    return "\n".join(lines)


def build_association_hints(query: str, web_results: List[Dict[str, str]]) -> str:
    """把外部信息整理为联想/想象提示，帮助模型产生新颖洞察。"""
    if not web_results:
        return ""

    snippets = [r.get("snippet", "") for r in web_results if r.get("snippet")]
    snippets_text = "；".join(snippets[:4])

    return (
        "[联想与想象提示]\n"
        f"- 结合外部线索，围绕“{query}”尝试跨域迁移（如把A行业机制迁移到B行业）。\n"
        "- 优先寻找反常识机会：被主流忽视的人群、被低估的场景、被误解的约束。\n"
        "- 至少提出一个高风险高回报方向，并给出可验证的最小实验。\n"
        f"- 外部线索摘录：{snippets_text[:500]}"
    )


# ──────────────────── 统一外部记忆接口 ────────────────────

class ExternalMemory:
    """统一管理 RAG + 网络搜索的外部记忆。

    提供单一 ``retrieve()`` 接口，自动合并向量检索和网络搜索结果。

    Example::

        em = ExternalMemory()
        em.rag.add_file("paper.txt")
        context = em.retrieve("蛋白质相互作用", use_web=True)
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.rag = RAGStore(data_dir)

    def retrieve(
        self,
        query: str,
        use_web: bool = True,
        use_rag: bool = True,
        mode: str = "market",
    ) -> str:
        """检索外部知识，合并 RAG 和网络搜索结果"""
        bundle = self.retrieve_bundle(query, use_web=use_web, use_rag=use_rag, mode=mode)
        return bundle["context"]

    def retrieve_bundle(
        self,
        query: str,
        use_web: bool = True,
        use_rag: bool = True,
        mode: str = "market",
    ) -> Dict:
        """检索外部知识，返回上下文文本与结构化证据。"""
        parts = []
        bundle = {
            "context": "",
            "rag": [],
            "web": [],
        }

        if use_rag:
            rag_results = self.rag.search(query)
            bundle["rag"] = rag_results
            if rag_results:
                lines = ["[RAG 知识检索]（正文引用时请使用 [R-N] 标注对应编号）"]
                for idx, r in enumerate(rag_results, 1):
                    source = r.get("source", "unknown")
                    chunk_id = r.get("chunk_id", "?")
                    lines.append(
                        f"[R-{idx}] (相关度 {r['score']:.2f}, 来源: {source}#chunk-{chunk_id}) {r['text'][:300]}"
                    )
                parts.append("\n".join(lines))

        if use_web:
            assoc_queries = build_association_queries(query, mode=mode)
            web_results = web_search_multi_queries(assoc_queries)
            bundle["web"] = web_results
            formatted = format_search_results(web_results)
            if formatted:
                parts.append(formatted)
            assoc_hints = build_association_hints(query, web_results)
            if assoc_hints:
                parts.append(assoc_hints)

        bundle["context"] = "\n\n".join(parts)
        return bundle

    def add_document(self, text: str, source: str = "manual") -> int:
        """添加文档到 RAG 库"""
        return self.rag.add_document(text, source)

    def add_file(self, filepath: str) -> int:
        """从文件添加文档到 RAG 库"""
        return self.rag.add_file(filepath)
