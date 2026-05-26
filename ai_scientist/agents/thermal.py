"""热物理 AI Scientist — 领域 Action、Role 和 ToolUseAgent 定义"""
from ..action import Action, ActionNode
from ..llm import LLMClient
from ..role import ReactMode, Role
from ..tool import ToolUseAgent
from ..tools.builtin import PythonREPL, FileWriter, FileReader


# ============================================================
# Action 1: 文献调研
# ============================================================
class LiteratureReview(Action):
    name = "LiteratureReview"
    desc = "搜索并总结热物理领域相关文献"

    PROMPT = """你是一位热物理文献分析专家。请针对以下研究问题进行快速文献调研。

## 研究问题
{context}

请输出：
1. **核心物理机制** — 点明主导传热方式和关键控制方程（1-2句）
2. **相关研究的代表性工作** — 3-5篇（含方法、年份、核心结论，每篇80字）
3. **目前的研究空白或争议点**
4. **可用的理论模型或经验关联式**（给出公式和适用范围）
"""

    async def run(self, context: str = "", **kwargs):
        prompt = self.PROMPT.format(context=context)
        return await self._aask(prompt, system_msgs=["你是一位严谨的热物理学家。用中文回答。"])


# ============================================================
# Action 2: 假设生成（结构化 JSON 输出）
# ============================================================
class HypothesisGen(Action):
    name = "HypothesisGen"
    desc = "基于文献调研生成可检验的研究假设"

    def __init__(self, llm: LLMClient | None = None):
        super().__init__(llm)
        self.node = ActionNode(
            key="Hypotheses",
            fields={
                "hypothesis_1": str,
                "physical_basis_1": str,
                "testable_prediction_1": str,
                "hypothesis_2": str,
                "physical_basis_2": str,
                "testable_prediction_2": str,
                "hypothesis_3": str,
                "physical_basis_3": str,
                "testable_prediction_3": str,
            },
            instructions={
                "hypothesis_1": "第1个研究假设",
                "physical_basis_1": "物理依据（什么物理原理支持这个假设）",
                "testable_prediction_1": "可检验的定量预测",
                "hypothesis_2": "第2个研究假设",
                "physical_basis_2": "物理依据",
                "testable_prediction_2": "可检验的定量预测",
                "hypothesis_3": "第3个研究假设",
                "physical_basis_3": "物理依据",
                "testable_prediction_3": "可检验的定量预测",
            },
            examples={
                "hypothesis_1": "石墨烯含量在1-5wt%范围内与复合材料导热系数呈线性正相关",
                "physical_basis_1": "基于有效介质理论，石墨烯高导热性(>3000 W/m·K)增加导热通路",
                "testable_prediction_1": "每增加1wt%石墨烯，导热系数增加15±3%",
                "hypothesis_2": "纳米颗粒的几何形状对导热增强效率的影响大于其本征导热系数",
                "physical_basis_2": "Nielsen模型中形状因子A对等效导热系数的贡献在低填充量下更显著",
                "testable_prediction_2": "片状填料(高A因子)在1-3wt%时的增强效率是球形填料的2-3倍",
                "hypothesis_3": "界面热阻是限制纳米复合材料导热增强的主要瓶颈",
                "physical_basis_3": "声子散射理论：填料-基体界面处的声子失配导致Kapitza热阻",
                "testable_prediction_3": "经表面功能化处理后，相同填料含量下导热系数提升20-40%",
            },
        )

    async def run(self, context: str = "", **kwargs):
        await self.node.fill(req=context, llm=self.llm)
        return str(self.node.to_dict())


# ============================================================
# Action 3: 实验设计（结构化 JSON 输出）
# ============================================================
class ExperimentDesign(Action):
    name = "ExperimentDesign"
    desc = "设计对照实验来检验研究假设"

    def __init__(self, llm: LLMClient | None = None):
        super().__init__(llm)
        self.node = ActionNode(
            key="ExperimentDesign",
            fields={
                "objective": str,
                "materials": str,
                "sample_groups": str,
                "independent_variables": str,
                "dependent_variables": str,
                "measurement_method": str,
                "temperature_range": str,
                "repetitions": int,
                "statistical_test": str,
                "significance_level": float,
                "expected_duration": str,
            },
            instructions={
                "objective": "实验目标（一句话）",
                "materials": "所用材料及规格",
                "sample_groups": "样品组设置（含对照组，每组n数）",
                "independent_variables": "自变量（含取值范围和梯度）",
                "dependent_variables": "因变量（含测量单位）",
                "measurement_method": "测量方法及仪器（含ASTM/ISO标准号）",
                "temperature_range": "温度范围及单位",
                "repetitions": "每组重复次数",
                "statistical_test": "统计检验方法",
                "significance_level": "显著性水平(如0.05)",
                "expected_duration": "预计实验耗时",
            },
            examples={
                "objective": "验证石墨烯含量(0-5wt%)对石蜡基复合相变材料导热系数的影响",
                "materials": "石蜡(PW, >99%), 石墨烯纳米片(GNP, 层数<10, 片径5-10μm)",
                "sample_groups": "PW-0(纯石蜡, n=5), PW-1(1wt%, n=5), PW-3(3wt%, n=5), PW-5(5wt%, n=5)",
                "independent_variables": "石墨烯质量分数(0, 1, 3, 5 wt%)",
                "dependent_variables": "导热系数(W/m·K), 热扩散系数(mm²/s), 相变潜热(J/g)",
                "measurement_method": "LFA 467激光闪射法(ASTM E1461), DSC 214(ASTM E1269)",
                "temperature_range": "25-60°C",
                "repetitions": 5,
                "statistical_test": "one-way ANOVA + Tukey HSD post-hoc",
                "significance_level": 0.05,
                "expected_duration": "3天（含样品制备）",
            },
        )

    async def run(self, context: str = "", **kwargs):
        await self.node.fill(req=context, llm=self.llm)
        return str(self.node.to_dict())


# ============================================================
# Action 4: 结果分析
# ============================================================
class AnalyzeResults(Action):
    name = "AnalyzeResults"
    desc = "对实验数据进行统计分析并得出结论"

    PROMPT = """你是一位热物理数据分析专家。请对以下实验结果进行分析。

## 实验数据
{context}

请输出：
1. **数据统计描述** — 均值、标准差、95%置信区间
2. **假设检验结论** — 是否支持原假设，效应量和显著性
3. **误差来源分析** — 随机误差 vs 系统误差，各自占比估算
4. **与文献值对比** — 偏差及可能原因
5. **最终结论与下一步建议** — 是否可以推广，还需什么补充实验
"""

    async def run(self, context: str = "", **kwargs):
        prompt = self.PROMPT.format(context=context)
        return await self._aask(prompt, system_msgs=["你是一位严谨的热物理数据分析师。用中文回答。"])


# ============================================================
# 热物理科学家 Role（流水线模式）
# ============================================================
class ThermalPhysicsScientist(Role):
    """热物理 AI 科学家 — 单 Agent 完成 文献调研→假设→实验设计→分析"""

    name = "Alex"
    profile = "热物理 AI 研究员"
    goal = "开展严谨、可复现的热物理计算研究"
    constraints = """所有结论必须有物理原理支撑；
不确定的数值必须给出置信区间；
实验设计必须包含对照组和重复；
优先使用标准测试方法(ASTM/ISO)"""

    def __init__(self, llm: LLMClient | None = None):
        super().__init__(llm)
        self.set_actions([
            LiteratureReview(llm),
            HypothesisGen(llm),
            ExperimentDesign(llm),
            AnalyzeResults(llm),
        ])
        self.react_mode = ReactMode.BY_ORDER


# ============================================================
# 工具增强型科学家（自主决策模式）
# ============================================================
class ToolUseScientist(ToolUseAgent):
    """配备工具的 AI 科学家 — LLM 自主决定工作流程"""

    name = "Alex"
    profile = "热物理 AI 研究员（工具增强型）"
    goal = "利用计算工具开展严谨、可复现的热物理研究"
    constraints = """所有结论必须有物理原理支撑；
不确定的数值必须给出置信区间；
需要定量计算时使用 python_repl 工具；
关键中间结果使用文件工具保存；
优先使用标准方法(ASTM/ISO)"""

    def __init__(self, llm: LLMClient | None = None, workspace: str | None = None):
        super().__init__(llm)
        self.register_tool(PythonREPL())
        self.register_tool(FileWriter(workspace=workspace))
        self.register_tool(FileReader(workspace=workspace))
