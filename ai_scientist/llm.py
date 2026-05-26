"""LLM 客户端 — OpenAI 兼容接口（对接阿里云百炼 / DashScope）"""
import json
import logging
import os
from pathlib import Path

import yaml
from openai import AsyncOpenAI

logger = logging.getLogger("ai_scientist.llm")


def _load_config() -> dict:
    """从 config.yaml 加载配置（项目根目录）"""
    # ai_scientist/llm.py -> config.yaml (project root)
    config_path = Path(__file__).parent.parent / "config.yaml"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def _resolve_env(value: str) -> str:
    """解析 ${ENV_VAR} 格式的环境变量引用"""
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        env_var = value[2:-1]
        return os.environ.get(env_var, "")
    return value


class LLMClient:
    """异步 LLM 客户端，兼容 OpenAI API 格式，支持 function calling"""

    def __init__(self, model: str | None = None, api_key: str | None = None, base_url: str | None = None):
        cfg = _load_config().get("llm", {})
        self.model = model or cfg.get("model", "qwen-plus")
        api_key = api_key or _resolve_env(cfg.get("api_key", ""))
        base_url = base_url or cfg.get("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    async def aask(
        self,
        msg: str,
        system_msgs: list[str] | None = None,
        history: list[dict] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> str:
        """异步询问 LLM，返回文本响应"""
        messages = []
        if system_msgs:
            for s in system_msgs:
                messages.append({"role": "system", "content": s})
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": msg})

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""

    async def aask_tools(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> dict:
        """带工具定义的 LLM 调用，返回完整 message 字典（含 content 和/或 tool_calls）"""
        kwargs = dict(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = await self.client.chat.completions.create(**kwargs)
        msg = response.choices[0].message

        result = {}
        if msg.content:
            result["content"] = msg.content
        if msg.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
            logger.debug(f"LLM tool_calls: {[tc['function']['name'] for tc in result['tool_calls']]}")
        return result
