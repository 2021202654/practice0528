"""内置工具 — PythonREPL / FileReader / FileWriter"""
import asyncio
import logging
import os
import tempfile
from pathlib import Path

from ..tool import Tool

logger = logging.getLogger("ai_scientist.tools")

# 代码执行超时（秒）
CODE_TIMEOUT = 30

# 危险代码模式：禁止的操作
_BLOCKED_IMPORTS = {"os", "subprocess", "shutil", "sys", "ctypes", "socket", "requests"}
_BLOCKED_FUNCS = {"__import__", "eval", "exec", "compile", "open", "globals", "locals"}


def _validate_code(code: str) -> str | None:
    """基础安全检查，返回 None 表示通过，否则返回错误信息"""
    for blocked in _BLOCKED_IMPORTS:
        if f"import {blocked}" in code or f"from {blocked}" in code:
            return f"禁止导入 {blocked} 模块"
    for blocked in _BLOCKED_FUNCS:
        if blocked in code:
            return f"禁止使用 {blocked}()"
    return None


async def _run_python(code: str) -> str:
    """在子进程中执行 Python 代码，捕获 stdout/stderr，超时保护"""
    err = _validate_code(code)
    if err:
        return f"[安全拦截] {err}"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        tmp_path = f.name

    try:
        proc = await asyncio.create_subprocess_exec(
            "python", tmp_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=CODE_TIMEOUT)
        out = stdout.decode("utf-8", errors="replace")[:4000]
        err_out = stderr.decode("utf-8", errors="replace")[:2000]
        result = out
        if err_out:
            result += f"\n[stderr]\n{err_out}"
        return result.strip() or "(无输出)"
    except asyncio.TimeoutError:
        return f"[超时] 代码执行超过 {CODE_TIMEOUT} 秒，已终止"
    except Exception as e:
        return f"[执行错误] {e}"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ============================================================
# PythonREPL
# ============================================================
class PythonREPL(Tool):
    """在隔离子进程中执行 Python 代码"""

    name = "python_repl"
    description = (
        "在沙箱子进程中执行 Python 代码，返回 stdout 和 stderr 输出。"
        "用于数值计算、数据分析、绘图（matplotlib）、快速原型验证。"
        "禁止执行系统操作（os/subprocess/socket 等）。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "要执行的 Python 代码。可以包含 import、函数定义、计算、print 输出。"
                               "如需多个步骤，将所有语句写在同一个字符串中。",
            },
        },
        "required": ["code"],
    }

    async def execute(self, code: str, **kwargs) -> str:
        return await _run_python(code)


# ============================================================
# FileWriter
# ============================================================
class FileWriter(Tool):
    """将内容写入文件"""

    name = "write_file"
    description = "将文本内容写入指定文件。用于保存中间结果、数据、报告等。"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "文件路径（相对或绝对）"},
            "content": {"type": "string", "description": "要写入的内容"},
        },
        "required": ["path", "content"],
    }

    def __init__(self, workspace: str | None = None):
        self.workspace = Path(workspace) if workspace else Path.cwd()

    async def execute(self, path: str, content: str, **kwargs) -> str:
        full_path = (self.workspace / path).resolve()
        if not str(full_path).startswith(str(self.workspace.resolve())):
            return f"[安全拦截] 禁止写入工作目录以外的路径: {full_path}"
        try:
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_text(content, encoding="utf-8")
            return f"已写入 {len(content)} 字符到 {full_path}"
        except Exception as e:
            return f"[写入失败] {e}"


# ============================================================
# FileReader
# ============================================================
class FileReader(Tool):
    """读取文件内容"""

    name = "read_file"
    description = "读取指定文件的文本内容。用于查看中间结果、数据文件等。"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "文件路径"},
            "max_lines": {"type": "integer", "description": "最大读取行数，默认100"},
        },
        "required": ["path"],
    }

    def __init__(self, workspace: str | None = None):
        self.workspace = Path(workspace) if workspace else Path.cwd()

    async def execute(self, path: str, max_lines: int = 100, **kwargs) -> str:
        full_path = (self.workspace / path).resolve()
        if not str(full_path).startswith(str(self.workspace.resolve())):
            return f"[安全拦截] 禁止读取工作目录以外的路径: {full_path}"
        try:
            content = full_path.read_text(encoding="utf-8")
            lines = content.split("\n")
            if len(lines) > max_lines:
                return "\n".join(lines[:max_lines]) + f"\n...(共 {len(lines)} 行，仅显示前 {max_lines} 行)"
            return content
        except FileNotFoundError:
            return f"[错误] 文件不存在: {full_path}"
        except Exception as e:
            return f"[读取失败] {e}"
