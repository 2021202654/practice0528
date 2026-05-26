# AI Scientist — 热物理 AI 科学家

基于大语言模型的自主科研代理，支持**流水线**和**工具增强**两种模式，覆盖文献调研 → 假设生成 → 实验设计 → 结果分析的完整科研闭环。

## 项目结构

```
ai_scientist/                       ← 项目根
├── pyproject.toml                  ← 包元数据 + 依赖
├── config.yaml                     ← LLM 配置 (百炼 API Key)
├── run.py                          ← 启动入口
├── ai_scientist/                   ← Python 包 (pip install -e .)
│   ├── __init__.py                 ← 公共 API: Role, ToolUseAgent, LLMClient …
│   ├── core.py                     ← Message / Memory
│   ├── action.py                   ← Action / ActionNode (JSON 结构化输出)
│   ├── role.py                     ← Role / ReactMode (流水线 Agent)
│   ├── tool.py                     ← Tool / ToolUseAgent (工具增强 Agent)
│   ├── llm.py                      ← LLMClient (OpenAI 兼容 + function calling)
│   ├── tools/
│   │   ├── __init__.py
│   │   └── builtin.py             ← PythonREPL / FileWriter / FileReader
│   └── agents/
│       ├── __init__.py
│       └── thermal.py             ← 热物理 4 Actions + 两种 Scientist
└── tests/
    └── test_smoke.py              ← 框架冒烟测试 (无需 API Key)
```

**6 个模块，零外部 Agent 框架依赖**。框架层 ~500 行，核心抽象按职责分文件。

## 两种运行模式

```
┌─────────────────────────────────────────────────┐
│  流水线模式 (BY_ORDER)                            │
│  LiteratureReview → HypothesisGen               │
│  → ExperimentDesign → AnalyzeResults            │
│  适用：结构化的标准研究流程                        │
│  python run.py "问题"                            │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│  工具增强模式 (Agent 自主决策)                     │
│  LLM 思考 → 调用 PythonREPL 计算                  │
│  → 观察结果 → 调用 FileWriter 保存 → 输出结论      │
│  适用：需要动态探索、定量计算的开放问题              │
│  python run.py --tool "问题"                     │
└─────────────────────────────────────────────────┘
```

## 核心抽象

| 抽象 | 位置 | 职责 |
|------|------|------|
| `Message` | `core.py` | 角色间通信协议 |
| `Memory` | `core.py` | 短期记忆 + 按 cause_by 索引 |
| `Action` | `action.py` | 原子 LLM 认知任务 |
| `ActionNode` | `action.py` | 结构化 JSON + Pydantic 校验 + 重试 |
| `Role` | `role.py` | 流水线 Agent (observe→think→act 循环) |
| `Tool` | `tool.py` | 可执行环境操作基类 |
| `ToolUseAgent` | `tool.py` | 工具增强 Agent (function calling 循环) |
| `LLMClient` | `llm.py` | OpenAI 兼容客户端 + function calling |

## 快速开始

### 1. 安装

```bash
# 克隆后，可编辑安装
pip install -e .
# 或手动安装依赖
pip install openai pydantic pyyaml
```

### 2. 配置百炼 API Key

```bash
export DASHSCOPE_API_KEY="sk-xxxxxxxxxxxxxxxx"
```

或编辑 `config.yaml`：

```yaml
llm:
  api_key: "sk-xxxxxxxxxxxxxxxx"
  model: "qwen-plus"
  base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
```

### 3. 运行

```bash
# 流水线模式
python run.py "探究三种金属(铜、铝、钢)在300-800K的导热性能差异"

# 工具增强模式 — Agent 自主决策
python run.py --tool "用Python计算傅里叶导热定律下一维稳态温度分布"

# 框架冒烟测试（不消耗 API）
python tests/test_smoke.py
```

## 使用示例

```python
from ai_scientist.llm import LLMClient
from ai_scientist.agents.thermal import ThermalPhysicsScientist, ToolUseScientist

llm = LLMClient()

# 流水线模式
scientist = ThermalPhysicsScientist(llm)
result = await scientist.run("铜和铝在300K的导热系数差异")
print(result.content)

# 工具增强模式
agent = ToolUseScientist(llm, workspace=".")
result = await agent.run("用Python计算并对比铜和铝的导热系数")
print(result.content)
```

## 扩展新领域

在 `ai_scientist/agents/` 下新建文件即可，不碰框架代码：

```python
# ai_scientist/agents/fluid.py
from ..action import Action
from ..role import Role, ReactMode

class FluidDynamicsScientist(Role):
    def __init__(self, llm):
        super().__init__(llm)
        self.set_actions([...])
        self.react_mode = ReactMode.BY_ORDER
```

## 后续方向

- [x] 工具层 — PythonREPL / 文件读写 / 安全检查
- [x] 包化 — pip install 标准 Python 包
- [ ] 多科学家协作 (Theorist + Experimentalist + Reviewer)
- [ ] Plan-and-Act 模式 (动态调整研究计划)
- [ ] FEM 仿真集成 (COMSOL/ANSYS 参数化调用)
- [ ] 文献向量库 (arXiv + Semantic Scholar)
- [ ] 实验经验缓存 (成功/失败模板复用)
- [ ] 流式输出 (实时看到 Agent 思考过程)
