"""Role — Agent 基类，observe -> think -> act -> react 循环"""
from __future__ import annotations

import logging
from enum import Enum

from .action import Action
from .core import Memory, Message
from .llm import LLMClient

logger = logging.getLogger("ai_scientist")


# ============================================================
# ReactMode
# ============================================================
class ReactMode(str, Enum):
    REACT = "react"          # LLM 动态选择下一步
    BY_ORDER = "by_order"    # 按定义顺序依次执行


PREFIX_TEMPLATE = "你是{profile}，名叫{name}，你的目标是{goal}。"
CONSTRAINT_TEMPLATE = "约束条件：{constraints}"


# ============================================================
# Role — 角色/Agent 基类
# ============================================================
class Role:
    """Agent 基类 — observe -> think -> act -> react 循环

    Usage:
        class MyScientist(Role):
            name = "Ada"
            profile = "AI Researcher"
            goal = "Discover new knowledge"

            def __init__(self, llm):
                super().__init__(llm)
                self.set_actions([Action1(), Action2()])
                self.react_mode = ReactMode.BY_ORDER
    """

    name: str = ""
    profile: str = ""
    goal: str = ""
    constraints: str = ""

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm
        self.actions: list[Action] = []
        self.states: list[str] = []

        # 运行时状态
        self.memory = Memory()
        self._state: int = -1               # -1 = 结束
        self._todo: Action | None = None

        # 反应模式
        self.react_mode: ReactMode = ReactMode.BY_ORDER
        self.max_react_loop: int = 5

        # 当前处理的消息
        self._current_msg: str = ""

    # ---- 属性 ----
    def __str__(self):
        return f"{self.name}({self.profile})"

    @property
    def system_prompt(self) -> str:
        """自动生成 system prompt"""
        prompt = PREFIX_TEMPLATE.format(profile=self.profile, name=self.name, goal=self.goal)
        if self.constraints:
            prompt += " " + CONSTRAINT_TEMPLATE.format(constraints=self.constraints)
        return prompt

    # ---- Action 管理 ----
    def set_actions(self, actions: list[Action]):
        """设置动作列表，自动注入 LLM"""
        self.actions = []
        self.states = []
        for i, action in enumerate(actions):
            if self.llm is not None:
                action.set_llm(self.llm)
            self.actions.append(action)
            self.states.append(f"{i}. {action}")

    def _set_state(self, state: int):
        """切换状态并更新待执行动作"""
        self._state = state
        self._todo = self.actions[state] if 0 <= state < len(self.actions) else None

    # ---- 观察 ----
    async def _observe(self) -> int:
        """观察当前上下文（取最近记忆作为输入）"""
        msgs = self.memory.get()
        self._current_msg = msgs[-1].content if msgs else self._current_msg
        return len(msgs)

    # ---- 思考 ----
    async def _think(self) -> bool:
        """决定下一步执行哪个 Action"""
        if not self.actions:
            return False

        if len(self.actions) == 1:
            self._set_state(0)
            return True

        if self.react_mode == ReactMode.BY_ORDER:
            next_state = self._state + 1
            if next_state >= len(self.actions):
                return False
            self._set_state(next_state)
            return True

        # REACT 模式：让 LLM 选择下一步
        if self.llm is None:
            logger.warning("REACT 模式需要 LLM，回退到 BY_ORDER")
            next_state = self._state + 1
            if next_state >= len(self.actions):
                return False
            self._set_state(next_state)
            return True

        prompt = f"""{self.system_prompt}

以下是对话记录：
{self._current_msg[:2000]}

你当前在阶段 {self._state}，可选的下一步阶段：
{chr(10).join(self.states)}

请回答一个数字(0-{len(self.states)-1})，选择最合适的下一阶段。如果任务已完成，回答 -1。
只回答数字，不要其他内容。"""

        rsp = await self.llm.aask(prompt)
        try:
            choice = int(rsp.strip())
            if choice == -1:
                self._set_state(-1)
                return False
            if 0 <= choice < len(self.actions):
                self._set_state(choice)
                return True
        except ValueError:
            pass
        # 回退：按顺序
        next_state = self._state + 1
        if next_state >= len(self.actions):
            return False
        self._set_state(next_state)
        return True

    # ---- 执行 ----
    async def _act(self) -> Message:
        """执行当前 Action"""
        if self._todo is None:
            logger.warning(f"{self}: _todo 为 None，跳过执行")
            return Message(content="无待执行动作", role="assistant", cause_by="Role", sent_from=str(self))

        logger.info(f"{self}: 执行 {self._todo}")
        result = await self._todo.run(self._current_msg)

        msg = Message(
            content=str(result),
            role="assistant",
            cause_by=str(self._todo),
            sent_from=str(self),
        )
        self.memory.add(msg)
        return msg

    # ---- 反应循环 ----
    async def react(self) -> Message:
        """think -> act 循环"""
        actions_taken = 0
        last_msg = Message(content="尚未执行")

        while actions_taken < self.max_react_loop:
            has_todo = await self._think()
            if not has_todo:
                break
            last_msg = await self._act()
            actions_taken += 1

        self._set_state(-1)
        return last_msg

    # ---- 对外 API ----
    async def run(self, with_message: str = None) -> Message:
        """运行角色：接收消息 -> 观察 -> 思考 -> 行动 -> 返回结果"""
        if with_message:
            msg = Message(content=with_message, role="user", cause_by="UserInput")
            self.memory.add(msg)
            self._current_msg = with_message

        # 重置状态为 -1，_think() 首次执行时变为 0
        self._set_state(-1)

        await self._observe()
        result = await self.react()
        return result
