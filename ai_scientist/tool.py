"""Tool / ToolUseAgent — 可执行工具与工具增强型 Agent"""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod

from .core import Memory, Message
from .llm import LLMClient

logger = logging.getLogger("ai_scientist")


# ============================================================
# Tool — 可执行工具
# ============================================================
class Tool(ABC):
    """Agent 可调用的工具基类。

    与 Action 的区别：Action 是纯 LLM 认知任务，Tool 是真实环境操作
    （执行代码、读写文件、搜索等）。

    Usage:
        class PythonREPL(Tool):
            name = "python_repl"
            description = "执行 Python 代码并返回输出"
            parameters = {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "要执行的 Python 代码"}},
                "required": ["code"],
            }

            async def execute(self, code: str, **kwargs) -> str:
                return await run_in_subprocess(code)
    """

    name: str = ""
    description: str = ""
    parameters: dict = {}  # JSON Schema

    @abstractmethod
    async def execute(self, **kwargs) -> str:
        ...

    def to_openai_schema(self) -> dict:
        """转为 OpenAI function-calling 格式"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def __str__(self):
        return f"Tool({self.name})"


# ============================================================
# ToolUseAgent — 工具增强型 Agent
# ============================================================
TOOL_USE_SYSTEM = """你是{profile}，名叫{name}，目标是{goal}。
{constraints}

你可以使用工具来完成任务。对于复杂问题，先规划再逐步执行。
- 能直接用知识回答的先直接回答
- 需要计算、搜索、执行代码时，调用对应工具
- 观察工具返回结果后，判断是否需要继续调用工具
- 任务完成后给出完整回答"""


class ToolUseAgent:
    """工具增强型 Agent — think -> tool-call -> observe -> respond 循环。

    与 Role 的区别：Role 按预定义 Action 执行流水线；
    ToolUseAgent 由 LLM 自主决定何时调用工具、何时结束。
    """

    name: str = ""
    profile: str = ""
    goal: str = ""
    constraints: str = ""

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm
        self.tools: dict[str, Tool] = {}
        self.memory = Memory()
        self.max_tool_rounds: int = 10

    # ---- 属性 ----
    @property
    def system_prompt(self) -> str:
        prompt = TOOL_USE_SYSTEM.format(
            profile=self.profile, name=self.name, goal=self.goal,
            constraints=f"约束条件：{self.constraints}" if self.constraints else "",
        )
        return prompt

    def __str__(self):
        return f"{self.name}({self.profile})"

    # ---- 工具管理 ----
    def register_tool(self, tool: Tool):
        self.tools[tool.name] = tool
        logger.debug(f"{self}: 注册工具 {tool.name}")

    def register_tools(self, tools: list[Tool]):
        for t in tools:
            self.register_tool(t)

    # ---- 执行工具 ----
    async def _execute_tool(self, tool_name: str, arguments: dict) -> str:
        tool = self.tools.get(tool_name)
        if not tool:
            return f"错误：未找到工具 '{tool_name}'，可用工具：{list(self.tools.keys())}"
        try:
            logger.info(f"{self}: 调用 {tool_name}({arguments})")
            result = await tool.execute(**arguments)
            logger.debug(f"{self}: {tool_name} 返回 {len(result)} 字符")
            return result
        except Exception as e:
            logger.error(f"{self}: {tool_name} 执行失败: {e}")
            return f"工具执行错误: {e}"

    # ---- 反应循环 ----
    async def react(self, user_msg: str) -> Message:
        """工具增强型反应循环：思考 -> 调工具 -> 观察 -> 再思考 -> 返回结论"""
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_msg},
        ]
        tool_schemas = [t.to_openai_schema() for t in self.tools.values()] if self.tools else None

        for round_num in range(self.max_tool_rounds):
            response = await self.llm.aask_tools(messages, tools=tool_schemas)

            tool_calls = response.get("tool_calls", [])
            if tool_calls:
                assistant_msg = {
                    "role": "assistant",
                    "content": response.get("content") or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": tc["function"]["arguments"],
                            },
                        }
                        for tc in tool_calls
                    ],
                }
                messages.append(assistant_msg)

                for tc in tool_calls:
                    tool_name = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"]["arguments"])
                    except json.JSONDecodeError:
                        args = {}
                    result = await self._execute_tool(tool_name, args)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": str(result),
                    })
                continue

            content = response.get("content", "")
            if not content:
                content = "任务已完成。"

            msg = Message(content=content, role="assistant", cause_by="ToolUseAgent", sent_from=str(self))
            self.memory.add(msg)
            return msg

        msg = Message(
            content=f"达到最大工具调用轮次({self.max_tool_rounds})，当前对话：{messages[-1].get('content', '')[:500]}",
            role="assistant", cause_by="ToolUseAgent", sent_from=str(self),
        )
        self.memory.add(msg)
        return msg

    # ---- 对外 API ----
    async def run(self, question: str) -> Message:
        """接收问题，运行工具增强循环"""
        logger.info(f"{self}: 收到问题: {question[:100]}...")
        msg = Message(content=question, role="user", cause_by="UserInput")
        self.memory.add(msg)
        return await self.react(question)
