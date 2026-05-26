"""Action / ActionNode — 原子动作与结构化 LLM 输出"""
from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Type

from pydantic import BaseModel, Field, create_model

from .llm import LLMClient

logger = logging.getLogger("ai_scientist")

# ============================================================
# Action — 原子动作
# ============================================================
class Action(ABC):
    """原子动作基类 — 封装一个 LLM 调用任务"""

    name: str = ""
    desc: str = ""

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm

    def set_llm(self, llm: LLMClient):
        self.llm = llm

    async def _aask(self, prompt: str, system_msgs: list[str] | None = None) -> str:
        """调用 LLM，自动拼接历史"""
        return await self.llm.aask(prompt, system_msgs=system_msgs)

    @abstractmethod
    async def run(self, context: str = "", **kwargs) -> str:
        """执行动作，子类必须实现"""
        ...

    def __str__(self):
        return self.name or self.__class__.__name__

    def __repr__(self):
        return self.__str__()


# ============================================================
# ActionNode — 结构化 LLM 输出
# ============================================================
TAG = "CONTENT"


class ActionNode:
    """让 LLM 输出结构化 JSON 并自动校验的核心工具。

    工作流：
        compile() → fill() → [review() → revise()]

    Usage:
        node = ActionNode(
            key="Experiment",
            fields={"material": str, "temperature": float},
            instructions={"material": "材料名称", "temperature": "温度(K)"},
            examples={"material": "Cu", "temperature": 300.0},
        )
        await node.fill(req="设计一个导热实验", llm=llm)
        print(node.output.material)  # -> "Cu"
    """

    def __init__(
        self,
        key: str,
        fields: dict[str, Type] = None,
        instructions: dict[str, str] = None,
        examples: dict[str, Any] = None,
    ):
        self.key = key
        self.fields = fields or {}
        self.instructions = instructions or {}
        self.examples = examples or {}

        # 运行时填充
        self.llm: LLMClient | None = None
        self.context: str = ""
        self.content: str = ""             # LLM 原始输出
        self.output: BaseModel | None = None  # 解析后的 Pydantic 对象

    def _build_model(self) -> Type[BaseModel]:
        """动态创建 Pydantic 模型用于校验"""
        return create_model(
            f"{self.key}_Output",
            **{name: (typ, Field(description=self.instructions.get(name, "")))
               for name, typ in self.fields.items()}
        )

    def _compile_prompt(self) -> str:
        """生成 LLM prompt：上下文 + 字段说明 + 格式示例 + 约束"""
        field_specs = []
        json_example = {}
        for name, typ in self.fields.items():
            desc = self.instructions.get(name, "")
            field_specs.append(f"- {name}: {_type_name(typ)}  # {desc}")
            json_example[name] = self.examples.get(name, _type_default(typ))

        example_str = json.dumps(json_example, ensure_ascii=False, indent=2)

        return f"""## 上下文
{self.context}

## 需要输出的字段
{chr(10).join(field_specs)}

## 格式示例
[{TAG}]
{example_str}
[/{TAG}]

## 约束
- 使用与用户输入相同的语言
- 输出必须包裹在 [{TAG}]...[/{TAG}] 中
- 必须是合法的 JSON

## 请按照格式示例输出"""

    @staticmethod
    def _extract_json(text: str) -> str:
        """从 LLM 输出中提取 JSON"""
        # 尝试从 [CONTENT]...[/CONTENT] 中提取
        m = re.search(rf"\[{TAG}\]\s*(.*?)\s*\[/{TAG}\]", text, re.DOTALL)
        if m:
            return m.group(1).strip()
        # 回退：尝试直接匹配 JSON 对象
        m = re.search(r'\{.*\}', text, re.DOTALL)
        return m.group(0).strip() if m else text

    async def fill(
        self,
        req: str = "",
        llm: LLMClient | None = None,
        max_retries: int = 3,
    ) -> "ActionNode":
        """调用 LLM 生成结构化输出，自动重试"""
        self.llm = llm or self.llm
        self.context = req or self.context

        if not self.fields:
            # 无字段定义，退化为自由文本
            self.content = await self.llm.aask(req)
            return self

        prompt = self._compile_prompt()
        model_cls = self._build_model()

        for attempt in range(max_retries):
            self.content = await self.llm.aask(prompt)
            json_str = self._extract_json(self.content)
            try:
                data = json.loads(json_str)
                # 类型转换
                for key, typ in self.fields.items():
                    if key in data and typ == float:
                        data[key] = float(data[key])
                    elif key in data and typ == int:
                        data[key] = int(float(data[key]))
                self.output = model_cls(**data)
                logger.debug(f"ActionNode[{self.key}] 填充成功 (attempt {attempt + 1})")
                return self
            except (json.JSONDecodeError, ValueError, TypeError) as e:
                logger.warning(f"ActionNode[{self.key}] 解析失败 (attempt {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    prompt = f"上次输出格式有误({e})，请严格按照格式示例重新输出：\n\n{self._compile_prompt()}"

        # 所有重试用尽，创建最小有效输出
        logger.error(f"ActionNode[{self.key}] 全部重试失败，使用默认值")
        fallback = {k: self.examples.get(k, _type_default(t)) for k, t in self.fields.items()}
        self.output = model_cls(**fallback)
        return self

    def to_dict(self) -> dict:
        """返回结构化输出的字典"""
        return self.output.model_dump() if self.output else {}

    def __str__(self):
        return f"ActionNode({self.key})"


def _type_name(typ: Type) -> str:
    """类型 -> 可读名称"""
    mapping = {str: "字符串", int: "整数", float: "浮点数", bool: "布尔值", list: "列表", dict: "字典"}
    return mapping.get(typ, typ.__name__)


def _type_default(typ: Type) -> Any:
    """类型的默认值"""
    mapping = {str: "", int: 0, float: 0.0, bool: False, list: [], dict: {}}
    return mapping.get(typ, "")
