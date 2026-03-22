#!/usr/bin/env python3
"""
Eureka CLI - 创意放大智能体命令行交互界面
==========================================

用法::

    python3 main.py           # 交互式启动

启动后选择分析模式（市场/科学），输入 idea 即可获得完整的六引擎分析。
支持多轮追问、模式切换、会话保存、知识库管理等功能。

另见::

    python3 web_server.py     # 启动 Web 前端
"""

import os
import sys

from eureka.agent import EurekaAgent
from eureka.prompt import MODE_NAMES

BANNER = r"""
  ███████╗██╗   ██╗██████╗ ███████╗██╗  ██╗ █████╗
  ██╔════╝██║   ██║██╔══██╗██╔════╝██║ ██╔╝██╔══██╗
  █████╗  ██║   ██║██████╔╝█████╗  █████╔╝ ███████║
  ██╔══╝  ██║   ██║██╔══██╗██╔══╝  ██╔═██╗ ██╔══██║
  ███████╗╚██████╔╝██║  ██║███████╗██║  ██╗██║  ██║
  ╚══════╝ ╚═════╝ ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝
  ───── 创意放大智能体 · 把小idea变为大idea ─────
"""

HELP_TEXT = """
━━━ 命令说明 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  直接输入         → 输入你的idea或追问
  /mode market     → 切换到 📈 市场价值分析模式
  /mode science    → 切换到 🔬 科学价值分析模式
  /new             → 开始新的idea分析（自动保存当前会话）
  /save            → 手动保存当前会话
  /history         → 查看历史分析记录
  /knowledge       → 查看积累的经验/知识
  /note <内容>     → 手动添加一条知识/经验
  /doc <文件路径>  → 添加文档到 RAG 知识库
  /noweb           → 本次分析不使用网络搜索
  /help            → 显示帮助信息
  /quit            → 退出程序
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""


def select_mode() -> str:
    """启动时让用户选择分析模式"""
    print("\n请选择分析模式：")
    print("  [1] 📈 市场价值分析 — 将idea扩展为有商业价值的产品方案")
    print("  [2] 🔬 科学价值分析 — 将idea扩展为有科学价值的研究方向")
    print()
    while True:
        try:
            choice = input("请输入 1 或 2（默认 1）: ").strip()
        except (EOFError, KeyboardInterrupt):
            sys.exit(0)
        if choice in ("", "1"):
            return "market"
        elif choice == "2":
            return "science"
        else:
            print("请输入 1 或 2")


def main():
    print(BANNER)
    print("欢迎使用 Eureka！我能把你的小idea变为大idea 🚀")

    mode = select_mode()
    agent = EurekaAgent(mode=mode)
    use_web = True
    has_idea = False

    print(f"\n当前模式: {MODE_NAMES[mode]}")
    print("输入你的idea开始分析，/help 查看所有命令\n")

    while True:
        try:
            prompt_symbol = "💡 你的idea> " if not has_idea else "💬 追问> "
            user_input = input(prompt_symbol).strip()
        except (EOFError, KeyboardInterrupt):
            if has_idea:
                agent.save_session()
            print("\n再见！祝你的idea大获成功 ✨")
            sys.exit(0)

        if not user_input:
            continue

        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd == "/quit":
                if has_idea:
                    agent.save_session()
                print("再见！祝你的idea大获成功 ✨")
                break
            elif cmd == "/new":
                agent.reset()
                has_idea = False
                use_web = True
                print("\n🔄 已重置并保存，请输入新的idea：\n")
                continue
            elif cmd == "/mode":
                if arg in ("market", "science"):
                    agent.set_mode(arg)
                else:
                    print("用法: /mode market 或 /mode science")
                continue
            elif cmd == "/save":
                agent.save_session()
                continue
            elif cmd == "/history":
                agent.show_history()
                continue
            elif cmd == "/knowledge":
                agent.show_knowledge()
                continue
            elif cmd == "/note":
                if arg:
                    agent.add_knowledge(arg)
                else:
                    print("用法: /note <你的知识或经验>")
                continue
            elif cmd == "/doc":
                if arg and os.path.isfile(arg):
                    agent.add_document(arg)
                else:
                    print("用法: /doc <文件路径>（文件必须存在）")
                continue
            elif cmd == "/noweb":
                use_web = False
                print("🌐 本次分析将不使用网络搜索")
                continue
            elif cmd == "/help":
                print(HELP_TEXT)
                continue
            else:
                print(f"未知命令: {user_input}，输入 /help 查看帮助")
                continue

        print("\n" + "━" * 60)
        if not has_idea:
            agent.amplify(user_input, use_web=use_web)
            has_idea = True
            use_web = True  # 恢复默认
        else:
            agent.follow_up(user_input)
        print("━" * 60 + "\n")


if __name__ == "__main__":
    main()
