"""
自动检测本地 Ollama 模型并选择最优模型
=========================================

启动时自动探测本地 Ollama 服务 (http://localhost:11434)，
按预设偏好优先级选择最适合创意放大任务的模型。

偏好策略:
    大参数量文本模型 > 编程模型 > 视觉模型 > 小参数量模型

如果 Ollama 未运行或无可用模型，则回退到环境变量配置的远程 API。

Example::

    config = auto_detect_model()
    # config = {"base_url": "http://localhost:11434/v1",
    #           "model": "qwen3:235b", "api_key": "ollama"}
"""

import requests
from typing import Optional, List, Dict

# ━━━━━━━━━━━━━━ 偏好配置 ━━━━━━━━━━━━━━
#
# 模型按推理质量/速度性价比排序。修改此列表即可调整优先级。
# 命名规则遵循 Ollama 格式：<模型名>:<参数规模或标签>
#
MODEL_PREFERENCES = [
    "deepseek-r1:8b",
    "qwen2.5:7b-instruct",
    "qwen3-coder:30b",
    "qwen3:235b",
    "qwen3-vl:30b",
    "qwen3-vl:8b",
    "qwen3-vl:4b",
]

OLLAMA_BASE_URL = "http://localhost:11434"


def list_ollama_models(base_url: str = OLLAMA_BASE_URL) -> List[str]:
    """查询 Ollama 已下载的模型列表。

    通过 GET /api/tags 获取 Ollama 本地已拉取的模型。
    网络不通或 Ollama 未运行时静默返回空列表，交由上层逻辑兜底。
    """
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        return [m["name"] for m in data.get("models", [])]
    except (requests.ConnectionError, requests.Timeout):
        return []  # Ollama 未运行
    except Exception:
        return []  # 解析异常等其他情况


def select_best_model(
    available: List[str],
    preferences: Optional[List[str]] = None,
) -> Optional[str]:
    """根据偏好优先级从可用模型中选择最佳模型。

    匹配策略（逐条偏好依次尝试）::

        1. 精确匹配  — "deepseek-r1:8b" == "deepseek-r1:8b"
        2. 前缀匹配  — "qwen3:" 匹配 "qwen3:235b-q4_0" 等量化变体
        3. 兜底      — 返回 available 中的第一个模型

    Parameters
    ----------
    available : list[str]
        Ollama 本地已下载的模型名列表。
    preferences : list[str], optional
        自定义偏好列表，默认使用 MODEL_PREFERENCES。
    """
    if not available:
        return None
    prefs = preferences or MODEL_PREFERENCES
    for preferred in prefs:
        # 第一优先：精确匹配
        if preferred in available:
            return preferred
        # 第二优先：同系列模型的量化变体
        base = preferred.split(":")[0] + ":"
        for model in available:
            if model.startswith(base):
                return model
    # 兜底：偏好列表没有命中，返回第一个可用模型
    return available[0] if available else None


def auto_detect_model() -> Dict[str, str]:
    """自动检测本地 Ollama 并返回最佳配置。

    Returns
    -------
    dict
        成功时返回 ``{"base_url", "model", "api_key"}``；
        Ollama 不可用时返回空字典 ``{}``，由调用方回退到环境变量。
    """
    available = list_ollama_models()
    if available:
        best = select_best_model(available)
        if best:
            print(f"🔍 检测到本地 Ollama，可用模型: {', '.join(available)}")
            print(f"✅ 自动选择模型: {best}")
            return {
                "base_url": f"{OLLAMA_BASE_URL}/v1",
                "model": best,
                "api_key": "ollama",  # Ollama 不需要真实 key
            }
    return {}


def get_embedding_model_name() -> str:
    """检测本地嵌入模型（用于 RAG 向量化）。

    优先查找名称含 "embed" 或 "nomic" 的模型。
    未找到时返回默认值 ``nomic-embed-text``（需用户自行 pull）。
    """
    available = list_ollama_models()
    for m in available:
        if "embed" in m or "nomic" in m:
            return m
    return "nomic-embed-text"
