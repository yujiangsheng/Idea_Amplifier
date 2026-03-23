# Eureka — 创意放大智能体 💡

> 把你的小 idea 变为大 idea — 市场价值 & 科学价值双模式分析

Eureka 是一个基于 LLM 的创意放大智能体，自动连接本地 Ollama（qwen / deepseek），通过 **六大分析引擎 + 四层记忆系统**，将用户的模糊想法系统性地放大为完整方案。提供 **CLI** 和 **Web** 两种交互方式。

## 架构概览

```
                    用户 (CLI / Web)
                         │
              ┌──────────┴──────────┐
              │     EurekaAgent      │
              │                      │
              │  ┌────────────────┐  │
              │  │  六大分析引擎   │  │   Idea Parser → Expansion → Constraint
              │  │                │  │   → Value → Synthesis → Execution Planner
              │  └────────────────┘  │
              │                      │
              │  ┌────── 四层记忆 ──┐ │
              │  │ 工作 │ 长期     │ │   滑动窗口  │ JSON 会话存档
              │  │ 持久 │ 外部     │ │   知识库    │ RAG + DuckDuckGo
              │  └────────────────┘  │
              │                      │
              │  ┌────────────────┐  │
              │  │ LLM (Ollama)   │  │   自动检测本地最优模型
              │  └────────────────┘  │
              └─────────────────────┘
```

## 核心特性

### 双分析模式

| 模式 | 适用场景 |
|------|---------|
| 📈 市场价值分析 | 创业 idea → 商业计划（市场规模、竞争分析、盈利模式、MVP 规划） |
| 🔬 科学价值分析 | 科研 idea → 研究方案（学科交叉、新颖性评估、论文规划、基金申请） |

### 创新增强（RAG + 搜索联想）

- **多路检索联想**：围绕同一 idea 自动扩展趋势、竞品/失败案例、跨域类比等查询
- **原创性评分卡**：自动输出新颖度、可验证性、价值密度、证据融合度及综合评级
- **阈值告警改写**：当综合评分低于 7.0 时，自动给出二次改写建议
- **知识图谱关系视图**：自动梳理概念、技术要点、关键瓶颈、价值目标之间的关系
- **证据来源标注**：结论可标注 RAG / Web / 长期记忆 / 持久知识 / 推断，并给出 Web URL 与 RAG 来源文件#chunk

### 六大引擎

| 引擎 | 市场模式 | 科学模式 |
|------|---------|---------|
| 🔍 Idea Parser | 目标用户 / 核心问题 / 层级 | 学科定位 / 科学问题 / 研究层级 |
| 🚀 Expansion Engine | 用户 / 场景 / 能力 / 时间 / 空间 | 学科交叉 / 尺度 / 方法 / 应用 / 理论 |
| ⚙️ Constraint Engine | 技术 / 数据 / 需求可行性 | 实验 / 数据 / 理论 / 伦理可行性 |
| 📊 Value Engine | 市场规模 / 竞争 / 护城河 / 盈利 | 新颖性 / 重要性 / 文献 / 影响力 |
| 🧩 Synthesis Engine | 产品定义 / 价值主张 / 商业模式 | 研究课题 / 假说 / 创新点 |
| 📋 Execution Planner | MVP / 3 月路线图 / 冷启动 | MVE / 12 月路线图 / 论文规划 |

### 四层记忆系统

| 记忆类型 | 存储位置 | 说明 |
|---------|---------|------|
| 🧠 工作记忆 | 内存 | 当前对话上下文，超过 20 轮自动压缩 |
| 📚 长期记忆 | `data/sessions/` | 跨会话的 idea 分析历史，关键词自动关联 |
| 💡 持久记忆 | `data/knowledge/` | 积累的经验和知识，自动从分析中提取洞察 |
| 🌐 外部记忆 | `data/rag/` + 网络 | RAG 文档向量检索 + DuckDuckGo 网络搜索 |

### 自动模型选择

启动时自动探测本地 Ollama 服务，按偏好优先级选择模型。可在 `eureka/model_selector.py` 中修改 `MODEL_PREFERENCES` 列表调整优先级。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 确保 Ollama 运行

```bash
ollama serve                    # 如果尚未启动
ollama pull deepseek-r1:8b      # 拉取推荐模型（按需）
```

Eureka 会自动检测本地 Ollama 模型，无需手动配置。也可手动指定：

```bash
# 可选：手动指定模型
export EUREKA_MODEL="deepseek-r1:8b"

# 可选：使用远程 API（如 OpenAI）
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

### 3. 运行

**命令行模式:**

```bash
python3 main.py
```

**Web 模式:**

```bash
python3 web_server.py           # 打开 http://127.0.0.1:8000
```

---

## CLI 使用示例

```
  ███████╗██╗   ██╗██████╗ ███████╗██╗  ██╗ █████╗
  ██╔════╝██║   ██║██╔══██╗██╔════╝██║ ██╔╝██╔══██╗
  █████╗  ██║   ██║██████╔╝█████╗  █████╔╝ ███████║
  ██╔══╝  ██║   ██║██╔══██╗██╔══╝  ██╔═██╗ ██╔══██║
  ███████╗╚██████╔╝██║  ██║███████╗██║  ██╗██║  ██║
  ╚══════╝ ╚═════╝ ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝

请选择分析模式：
  [1] 📈 市场价值分析
  [2] 🔬 科学价值分析

请输入 1 或 2（默认 1）: 1

🔍 检测到本地 Ollama，可用模型: deepseek-r1:8b, qwen2.5:7b-instruct, ...
✅ 自动选择模型: deepseek-r1:8b

💡 你的idea> 做一个帮程序员自动写周报的工具

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🔍 一、Idea Parser（想法解析）
  目标用户：互联网公司的研发工程师 ...
🚀 二、Expansion Engine（发散引擎）
  用户扩展：产品经理、设计师、项目经理 ...
  ...（完整的六引擎分析）
📋 六、Execution Planner（执行规划）
  MVP: 4 周内完成基础版 ...
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

💬 追问> 冷启动策略能再详细一些吗？
💬 追问> /mode science
💬 追问> /new
💡 你的idea> 用图神经网络预测蛋白质相互作用
```

### CLI 命令速查

| 命令 | 说明 |
|------|------|
| 直接输入 | 输入 idea 或追问 |
| `/mode market` | 切换到 📈 市场价值分析模式 |
| `/mode science` | 切换到 🔬 科学价值分析模式 |
| `/new` | 重置对话（自动保存），开始新分析 |
| `/save` | 手动保存当前会话 |
| `/history` | 查看历史分析记录 |
| `/knowledge` | 查看积累的经验 / 知识 |
| `/note <内容>` | 手动添加知识 / 经验 |
| `/doc <文件>` | 添加文档到 RAG 知识库 |
| `/noweb` | 本次分析不使用网络搜索 |
| `/help` | 显示帮助 |
| `/quit` | 退出 |

---

## Web 界面

现代化的单页 Web 前端，支持 SSE 流式输出、模式切换、消息编辑重发、文档上传等。

### 启动

```bash
python3 web_server.py                    # 默认 http://127.0.0.1:8000
python3 web_server.py --port 9000        # 自定义端口
python3 web_server.py --host 0.0.0.0     # 局域网访问
```

### Web 功能

- **模式切换** — 顶部按钮一键切换市场 / 科学模式
- **流式输出** — SSE 逐 token 推送，实时看到分析过程
- **消息编辑** — 点击 ✏️ 按钮修改之前的 idea，重新分析
- **文档上传** — 上传 txt/md/csv/json 文件到 RAG 知识库
- **知识管理** — 手动添加经验知识到持久记忆
- **证据标签高亮** — 自动高亮输出中的 RAG / Web / 推断 等来源标签
- **关系图谱输出** — 在分析后自动追加知识图谱关系视图（含 Mermaid）
- **退出服务** — 侧边栏按钮优雅关闭服务器

### API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/amplify` | 发起 idea 分析（SSE 流式返回） |
| POST | `/api/follow_up` | 追问（SSE 流式返回） |
| POST | `/api/mode` | 切换分析模式 |
| POST | `/api/reset` | 重置会话 |
| POST | `/api/save` | 保存当前会话 |
| POST | `/api/shutdown` | 关闭服务器 |
| POST | `/api/knowledge` | 添加知识 |
| POST | `/api/document` | 上传文档到 RAG |
| GET  | `/api/status` | 获取智能体状态 |
| GET  | `/api/history` | 获取历史记录 |
| GET  | `/api/knowledge` | 获取知识库 |

### 示例: 调用 API (curl)

```bash
# 分析一个 idea（SSE 流式）
curl -N -X POST http://localhost:8000/api/amplify \
  -H "Content-Type: application/json" \
  -d '{"idea": "做一个帮程序员自动写周报的工具", "use_web": true}'

# 追问
curl -N -X POST http://localhost:8000/api/follow_up \
  -H "Content-Type: application/json" \
  -d '{"question": "冷启动策略能再详细一些吗？"}'

# 切换到科学模式
curl -X POST http://localhost:8000/api/mode \
  -H "Content-Type: application/json" \
  -d '{"mode": "science"}'

# 获取当前状态
curl http://localhost:8000/api/status
```

---

## Python API 使用

直接在代码中调用 Eureka：

```python
from eureka import EurekaAgent

# 创建智能体（自动检测本地 Ollama 模型）
agent = EurekaAgent(mode="market")

# 分析一个 idea（阻塞模式，结果直接打印到终端）
result = agent.amplify("做一个帮程序员自动写周报的工具")

# 追问
result2 = agent.follow_up("冷启动策略能再详细一些吗？")

# 切换到科学模式
agent.set_mode("science")
result3 = agent.amplify("用图神经网络预测蛋白质相互作用")

# 流式输出（用于 Web SSE 推送）
for token in agent.amplify_stream("利用大语言模型辅助数学定理证明"):
    print(token, end="")

# 手动添加知识到持久记忆
agent.add_knowledge("AI Agent 赛道 2025 年竞争激烈", category="industry_trend")

# 添加文档到 RAG 知识库
agent.add_document("paper.txt")

# 查看状态
print(agent.get_status())
# {'mode': 'science', 'model': 'deepseek-r1:8b', 'has_idea': True, ...}
```

---

## 项目结构

```
Idea_Amplifier/
├── main.py                 # CLI 入口
├── web_server.py           # Web 服务（FastAPI + SSE 流式推送）
├── requirements.txt        # Python 依赖
├── web/
│   └── index.html          # Web 前端（单页应用，无需构建工具）
├── eureka/
│   ├── __init__.py         # 包入口，导出 EurekaAgent
│   ├── agent.py            # 核心智能体引擎（六引擎 + 四层记忆 + 双模式）
│   ├── prompt.py           # 提示词模板（市场 + 科学双模式完整 Prompt）
│   ├── model_selector.py   # 自动检测 Ollama 模型并选择最优
│   └── memory/
│       ├── __init__.py     # 记忆子系统入口
│       ├── working.py      # 工作记忆（滑动窗口 + LLM 摘要压缩）
│       ├── longterm.py     # 长期记忆（JSON 会话存档 + 关键词检索）
│       ├── persistent.py   # 持久记忆（知识库 + 自动洞察提取）
│       └── external.py     # 外部记忆（RAG 向量检索 + 网络搜索）
└── data/                   # 运行时自动生成（已 gitignore）
    ├── sessions/           # 会话历史 JSON
    ├── knowledge/          # 知识库 JSON
    ├── rag/                # RAG 向量索引 (numpy + JSON)
    └── uploads/            # Web 上传的文档
```

## 兼容性

自动检测本地 Ollama，也支持任何 OpenAI API 兼容服务：

| 类型 | 示例 |
|------|------|
| 本地 | Ollama (deepseek-r1, qwen3, qwen2.5 等) |
| 远程 | OpenAI API, DeepSeek API, 通义千问 API |

## 依赖说明

| 包 | 用途 |
|----|------|
| `openai` | LLM 调用（兼容 Ollama 的 OpenAI API） |
| `fastapi` + `uvicorn` | Web 服务器 |
| `sentence-transformers` | RAG 文档嵌入 (all-MiniLM-L6-v2) |
| `numpy` | 向量相似度计算 |
| `requests` + `beautifulsoup4` | DuckDuckGo 网络搜索 |
| `python-multipart` | Web 文件上传支持 |

## Author

**Jiangsheng Yu** — 作者 & 维护者

## License

MIT License © Jiangsheng Yu
