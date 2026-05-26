"""无 API Key 的快速冒烟测试 — 验证框架和工具层"""
import asyncio
import tempfile
import os

from ai_scientist import Message, Memory, Action, ActionNode, Role, ReactMode
from ai_scientist.tools.builtin import PythonREPL, FileWriter, FileReader


def test_message_and_memory():
    """Message 和 Memory 基本功能"""
    mem = Memory()
    m1 = Message(content="hello", role="user", cause_by="UserInput")
    m2 = Message(content="world", role="assistant", cause_by="TestAction")
    mem.add(m1)
    mem.add(m2)

    assert len(mem.get()) == 2
    assert len(mem.get(k=1)) == 1
    assert len(mem.get_by_action("TestAction")) == 1
    assert mem.get_by_action("TestAction")[0].content == "world"
    print("[OK] Message + Memory")


def test_action_node():
    """ActionNode 结构化输出 + Pydantic 校验"""
    node = ActionNode(
        key="Test",
        fields={"a": str, "b": float},
        instructions={"a": "字符串字段", "b": "浮点数字段"},
        examples={"a": "hello", "b": 1.0},
    )

    # 验证 Pydantic 模型创建
    model = node._build_model()
    obj = model(a="test", b=3.14)
    assert obj.a == "test"
    assert obj.b == 3.14
    print("[OK] ActionNode Pydantic 模型")

    # 验证 JSON 提取
    text = "一些废话 [CONTENT]\n{\"a\": \"x\", \"b\": 2.5}\n[/CONTENT] 更多废话"
    extracted = node._extract_json(text)
    assert "x" in extracted
    print("[OK] ActionNode JSON 提取")

    # 验证类型转换和默认值
    assert node.to_dict() == {}
    node.output = obj
    assert node.to_dict() == {"a": "test", "b": 3.14}
    print("[OK] ActionNode to_dict")


def test_python_repl():
    """PythonREPL 执行、输出、安全检查"""
    # 基本计算
    r = asyncio.run(PythonREPL().execute(code="print(1 + 2)"))
    assert "3" in r, r
    print("[OK] PythonREPL 基本计算")

    # 多行 + 变量
    r = asyncio.run(PythonREPL().execute(code="x=42\ny=x*2\nprint(f'x={x}, y={y}')"))
    assert "x=42" in r and "y=84" in r, r
    print("[OK] PythonREPL 多行代码")

    # 安全检查 — 禁止 os
    r = asyncio.run(PythonREPL().execute(code="import os\nprint(os.getcwd())"))
    assert "安全拦截" in r, r
    print("[OK] PythonREPL 安全拦截 (os)")

    # 安全检查 — 禁止 eval
    r = asyncio.run(PythonREPL().execute(code="eval('1+1')"))
    assert "安全拦截" in r, r
    print("[OK] PythonREPL 安全拦截 (eval)")

    # 超时保护
    r = asyncio.run(PythonREPL().execute(code="import time\ntime.sleep(60)\nprint('never')"))
    assert "超时" in r, r
    print("[OK] PythonREPL 超时保护")


def test_file_tools():
    """FileWriter + FileReader"""
    with tempfile.TemporaryDirectory() as tmp:
        w = FileWriter(workspace=tmp)
        r = FileReader(workspace=tmp)

        # 写入
        result = asyncio.run(w.execute(path="data/test.txt", content="line1\nline2\nline3"))
        assert "已写入" in result, result
        print("[OK] FileWriter 基本写入")

        # 读取
        content = asyncio.run(r.execute(path="data/test.txt"))
        assert "line1" in content, content
        print("[OK] FileReader 基本读取")

        # 读取限制行数
        content = asyncio.run(r.execute(path="data/test.txt", max_lines=1))
        assert "line1" in content and "line2" not in content, content
        print("[OK] FileReader 行数限制")

        # 读取不存在的文件
        content = asyncio.run(r.execute(path="noexist.txt"))
        assert "不存在" in content, content
        print("[OK] FileReader 文件不存在")

        # 路径穿越拦截
        result = asyncio.run(w.execute(path="../outside.txt", content="bad"))
        assert "安全拦截" in result, result
        print("[OK] FileWriter 路径穿越拦截")


def test_tool_schema():
    """OpenAI function-calling schema 生成"""
    t = PythonREPL()
    schema = t.to_openai_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "python_repl"
    assert "code" in str(schema["function"]["parameters"])
    print("[OK] Tool schema 生成")


def test_role_structure():
    """Role 基本结构（不依赖 LLM）"""

    class DummyAction(Action):
        name = "Dummy"
        async def run(self, context: str = "", **kwargs):
            return f"processed: {context}"

    role = Role()
    role.name = "TestRole"
    role.profile = "Tester"
    role.goal = "Test"
    role.set_actions([DummyAction()])
    role.react_mode = ReactMode.BY_ORDER

    assert len(role.actions) == 1
    assert role._state == -1
    assert role._todo is None
    assert "TestRole" in role.system_prompt
    print("[OK] Role 初始状态")

    # 状态切换
    role._set_state(0)
    assert role._state == 0
    assert role._todo is not None
    print("[OK] Role 状态切换")

    # 结束状态
    role._set_state(-1)
    assert role._state == -1
    assert role._todo is None
    print("[OK] Role 结束状态")


if __name__ == "__main__":
    print("=" * 50)
    print("AI Scientist 冒烟测试")
    print("=" * 50)
    print()

    tests = [
        test_message_and_memory,
        test_action_node,
        test_python_repl,
        test_file_tools,
        test_tool_schema,
        test_role_structure,
    ]

    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"[FAIL] {test.__name__}: {e}")

    print()
    print(f"{passed}/{len(tests)} 通过")
    if passed == len(tests):
        print("框架层 + 工具层：全部就绪")
        print("LLM 端到端测试需要配置 API Key 后运行: python run.py")
