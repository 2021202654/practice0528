#!/usr/bin/env python
"""AI Scientist 启动入口

Usage:
    python run.py                                    # 流水线模式，默认问题
    python run.py "研究问题..."                       # 流水线模式，自定义问题
    python run.py --tool "研究问题..."                # 工具增强模式（Agent 自主决策）
    python run.py --tool                              # 工具增强模式，默认问题
"""
import asyncio
import logging
import sys
from pathlib import Path

import yaml

from ai_scientist.llm import LLMClient
from ai_scientist.agents.thermal import ThermalPhysicsScientist, ToolUseScientist

# Windows 终端 UTF-8 支持
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def setup_logging():
    cfg_path = Path(__file__).parent / "config.yaml"
    level = logging.INFO
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        level_name = cfg.get("logging", {}).get("level", "INFO")
        level = getattr(logging, level_name, logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        encoding="utf-8",
    )


async def run_pipeline(llm: LLMClient, question: str):
    """BY_ORDER 流水线模式：4步顺序执行"""
    logger = logging.getLogger("ai_scientist")
    scientist = ThermalPhysicsScientist(llm)
    logger.info(f"[流水线模式] 研究问题: {question}")
    logger.info("=" * 60)

    result = await scientist.run(question)

    logger.info("=" * 60)
    print("\n" + "=" * 60)
    print("最终输出:")
    print("=" * 60)
    print(result.content if result else "无输出")

    return scientist


async def run_tool_agent(llm: LLMClient, question: str):
    """工具增强模式：LLM 自主决定工具调用"""
    logger = logging.getLogger("ai_scientist")
    scientist = ToolUseScientist(llm, workspace=str(Path(__file__).parent))
    logger.info(f"[工具增强模式] 研究问题: {question}")
    logger.info("=" * 60)

    result = await scientist.run(question)

    logger.info("=" * 60)
    print("\n" + "=" * 60)
    print("最终输出:")
    print("=" * 60)
    print(result.content if result else "无输出")

    return scientist


def print_memory_summary(agent, max_chars: int = 2000):
    """打印记忆摘要"""
    print("\n" + "=" * 60)
    print("执行摘要:")
    print("=" * 60)
    for i, msg in enumerate(agent.memory.get()):
        print(f"\n--- 步骤 {i + 1}: {msg.cause_by} ---")
        content = msg.content
        if len(content) > max_chars:
            print(content[:max_chars])
            remaining = len(content) - max_chars
            print(f"...(展示截断: 已显示 {max_chars} 字符, 剩余 {remaining} 字符在内存中)")
        else:
            print(content)


async def main():
    setup_logging()
    logger = logging.getLogger("ai_scientist")

    # 解析参数
    args = sys.argv[1:]
    use_tool = False
    question = None

    for arg in args:
        if arg in ("--tool", "-t"):
            use_tool = True
        else:
            question = arg

    if question is None:
        question = "探究石墨烯质量分数(0-5wt%)对石蜡基复合相变材料导热系数的影响规律"

    # 初始化 LLM
    llm = LLMClient()
    logger.info(f"LLM: {llm.model} @ {llm.client.base_url}")

    # 执行
    if use_tool:
        agent = await run_tool_agent(llm, question)
    else:
        agent = await run_pipeline(llm, question)

    # 打印记忆摘要
    print_memory_summary(agent)


def main_cli():
    """pip install 后的命令行入口: ai-scientist"""
    asyncio.run(main())


if __name__ == "__main__":
    asyncio.run(main())
