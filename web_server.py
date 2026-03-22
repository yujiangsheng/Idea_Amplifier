#!/usr/bin/env python3
"""
Eureka Web Server - 创意放大智能体 Web 界面
============================================

基于 FastAPI 的 Web 服务器，提供：
- RESTful API 接口
- Server-Sent Events (SSE) 流式输出
- 静态文件服务（前端页面）

用法::

    python3 web_server.py                    # 默认端口 8000
    python3 web_server.py --port 9000        # 指定端口
    python3 web_server.py --host 0.0.0.0     # 允许外部访问

启动后访问 http://localhost:8000 即可使用 Web 界面。

API 端点:
    POST /api/amplify       发起 idea 分析（SSE 流式返回）
    POST /api/follow_up     追问（SSE 流式返回）
    POST /api/mode          切换分析模式
    POST /api/reset         重置会话
    POST /api/save          保存当前会话
    POST /api/knowledge     添加知识
    POST /api/document      上传文档到 RAG
    GET  /api/status        获取智能体状态
    GET  /api/history       获取历史记录
    GET  /api/knowledge     获取知识库
"""

import argparse
import json
import os

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from eureka.agent import EurekaAgent
from eureka.prompt import MODE_NAMES

# ━━━━━━━━━━━━━━ FastAPI App ━━━━━━━━━━━━━━
#
# 单实例模式：全局一个 EurekaAgent，适用于单人本地使用。
# 多用户场景需引入 session 管理。
#

app = FastAPI(
    title="Eureka - 创意放大智能体",
    description="把你的小 idea 变为大 idea",
    version="2.0.0",
)

# CORS：允许本地前端开发
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局智能体实例
agent = EurekaAgent(mode="market")


# ━━━━━━━━━━━━━━ 请求模型 ━━━━━━━━━━━━━━

class IdeaRequest(BaseModel):
    idea: str
    use_web: bool = True

class FollowUpRequest(BaseModel):
    question: str

class ModeRequest(BaseModel):
    mode: str  # "market" or "science"

class KnowledgeRequest(BaseModel):
    content: str
    category: str = "user_note"


# ━━━━━━━━━━━━━━ SSE 流式生成器 ━━━━━━━━━━━━━━

def sse_generator(token_iter):
    """将 token 迭代器包装为 SSE 格式的生成器。

    SSE 协议格式: 每条消息以 ``data: `` 开头，以两个换行结束。
    流结束时发送 ``data: [DONE]`` 通知前端停止读取。
    """
    for token in token_iter:
        # SSE data 格式：每条消息以 "data: " 开头，以两个换行结束
        data = json.dumps({"token": token}, ensure_ascii=False)
        yield f"data: {data}\n\n"
    yield "data: [DONE]\n\n"


# ━━━━━━━━━━━━━━ API 端点 ━━━━━━━━━━━━━━

@app.post("/api/amplify")
async def amplify(req: IdeaRequest):
    """发起 idea 分析，SSE 流式返回。"""
    return StreamingResponse(
        sse_generator(agent.amplify_stream(req.idea, use_web=req.use_web)),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/follow_up")
async def follow_up(req: FollowUpRequest):
    """追问分析，SSE 流式返回。"""
    return StreamingResponse(
        sse_generator(agent.follow_up_stream(req.question)),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/mode")
async def set_mode(req: ModeRequest):
    """切换分析模式。"""
    success = agent.set_mode(req.mode)
    if success:
        return {"ok": True, "mode": req.mode, "mode_name": MODE_NAMES.get(req.mode)}
    return JSONResponse(
        status_code=400,
        content={"ok": False, "error": f"未知模式: {req.mode}，可选: market / science"},
    )


@app.post("/api/reset")
async def reset():
    """重置当前会话（自动保存）。"""
    agent.reset()
    return {"ok": True, "message": "会话已重置并保存"}


@app.post("/api/save")
async def save():
    """手动保存当前会话。"""
    session_id = agent.save_session()
    return {"ok": True, "session_id": session_id}


@app.get("/api/status")
async def status():
    """获取智能体当前状态。"""
    return agent.get_status()


@app.get("/api/history")
async def history(limit: int = 10):
    """获取历史分析记录。"""
    return agent.get_history(limit)


@app.get("/api/knowledge")
async def get_knowledge(limit: int = 20):
    """获取知识库列表。"""
    return agent.get_knowledge(limit)


@app.post("/api/knowledge")
async def add_knowledge(req: KnowledgeRequest):
    """添加知识到持久记忆。"""
    kid = agent.add_knowledge(req.content, req.category)
    return {"ok": True, "id": kid}


@app.post("/api/shutdown")
async def shutdown():
    """优雅关闭服务器。"""
    import signal
    os.kill(os.getpid(), signal.SIGINT)
    return {"ok": True, "message": "服务器正在关闭..."}


@app.post("/api/document")
async def upload_document(file: UploadFile = File(...)):
    """上传文档到 RAG 知识库。"""
    # 保存上传文件到临时位置
    upload_dir = os.path.join(os.path.dirname(__file__), "data", "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    # 清理文件名，防止路径遍历
    safe_name = os.path.basename(file.filename or "upload.txt")
    filepath = os.path.join(upload_dir, safe_name)
    content = await file.read()
    with open(filepath, "wb") as f:
        f.write(content)
    count = agent.add_document(filepath)
    return {"ok": True, "chunks": count, "filename": safe_name}


# ━━━━━━━━━━━━━━ 静态文件 ━━━━━━━━━━━━━━

# 挂载前端静态文件（放在最后，避免覆盖 API 路由）
static_dir = os.path.join(os.path.dirname(__file__), "web")
if os.path.isdir(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")


# ━━━━━━━━━━━━━━ 启动入口 ━━━━━━━━━━━━━━

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eureka Web Server")
    parser.add_argument("--host", default="127.0.0.1", help="绑定地址 (默认 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="端口号 (默认 8000)")
    args = parser.parse_args()

    import uvicorn
    print(f"\n🚀 Eureka Web 启动中... 访问 http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port)
