# CL-FM 翼型生长式设计

CL-FM 在固定的多目标工程任务下，从投影到几何可行域的高斯翼型出发，用物理监督流匹配给出名义速度，并用当前翼型的真实性能反馈逐步修正改形方向。二维翼型采用 16 维 CST 参数化。主线默认生成 100 步，沿途检查全弦厚度与翼梁布置空间，最终翼型由独立的三工况性能核算验收。

![CL-FM 当前主线架构](docs/presentation/figures/CLFM_mainline_architecture.png)

## 方法与工程口径

- [当前生成入口](current/multigoal_growth_10k/mainline_growth.py) 调用冻结的物理监督流匹配和气动代理。每步核算当前翼型，保留已测气动分量，用代理估计缺失分量，并用近期完整观测修正局部气动灵敏度。
- [闭环速度求解](current/multigoal_growth_10k/unified_clfm.py) 将升力、阻力、力矩和压力偏差转成对名义速度的修正，同时约束下一步几何。达标后的精修候选按 60% 三工况平均阻力加 40% 最差工况阻力进行实算验收。
- [方法与演进](docs/technical/method.md) · [工况和硬约束](docs/technical/standards.md) · [评价与基线](docs/technical/evaluation.md) · [符号与参数](docs/technical/symbols_and_params.md)
- [冻结任务](current/multigoal_growth_10k/repartition_v2/tasks.json) · [冻结起点](current/multigoal_growth_10k/gaussian_mainline_100/starts_32_gaussian.json) · [可编辑架构图](docs/presentation/figures/CLFM_mainline_architecture.drawio)

## 运行一个翼型

使用 Python 3.10.11。在项目根目录安装依赖，并将本地 XFOIL 6.99 的 Windows 可执行文件放在 `airfoil_baseline/tools/xfoil.exe`。程序按 79 面板对迎角 2.5°、3.0°、3.5° 分别冷启动核算，马赫数 0.2，雷诺数 $10^6$，Ncrit=9。生成和验收所需的冻结权重、坐标变换、任务和起点随仓库提供。

```powershell
python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
@'
import json
from pathlib import Path

from current.multigoal_growth_10k.mainline_growth import generate

root = Path("current/multigoal_growth_10k")
starts = json.loads((root / "gaussian_mainline_100/starts_32_gaussian.json").read_text(encoding="utf-8"))
tasks = json.loads((root / "repartition_v2/tasks.json").read_text(encoding="utf-8"))["tasks"]
case = starts["cases"][0]
task = next(item for item in tasks if item["id"] == case["task"])
result = generate(case, task)
print({key: result[key] for key in ("case", "joint_pass", "point_calls", "weighted_cd")})
'@ | python -B -
```

`generate` 默认运行 100 步，返回完整 CST 轨迹、逐步反馈记录、点工况核算次数及独立终点结果。

## 实验记录

| 实验 | 主要对照 | 公开记录 |
|---|---|---|
| E35 | 百步精修的候选接受判据 | [报告](current/multigoal_growth_10k/e35_drag_acceptance/results.md) · [冻结协议](current/multigoal_growth_10k/e35_drag_acceptance/protocol.json) · [逐例](current/multigoal_growth_10k/e35_drag_acceptance/cases.csv) · [配对差](current/multigoal_growth_10k/e35_drag_acceptance/paired_cases.csv) |
| E34 | 逐步反馈、开环后优化和直接优化 | [79 面板报告](current/multigoal_growth_10k/e34_79_report/E34_79_results.md) · [逐例](current/multigoal_growth_10k/e34_79_report/cases.csv) · [配对差](current/multigoal_growth_10k/e34_79_report/paired_cases.csv) |
| E33 | 流匹配先验、在线灵敏度和步数消融 | [报告](current/multigoal_growth_10k/e33_unified_ablation_32/results.md) · [冻结协议](current/multigoal_growth_10k/e33_unified_ablation_32/protocol.json) · [逐例](current/multigoal_growth_10k/e33_unified_ablation_32/cases.csv) · [配对差](current/multigoal_growth_10k/e33_unified_ablation_32/paired_cases.csv) |
| E20–E24 | 百步主对照、难目标外推与步数权衡 | [E20](current/multigoal_growth_10k/gaussian_mainline_100/results.md) · [E21](current/multigoal_growth_10k/e21_mainline_controls/results.md) · [E22](current/multigoal_growth_10k/e22_extrapolation_low_drag/results.md) · [E23](current/multigoal_growth_10k/e23_steps_sweep/results.md) · [E24](current/multigoal_growth_10k/e24_velocity_projection/results.md) |

E35 的两组规则在同一批 28/32 个起点联合达标。新版混合阻力在共同达标起点上平均降低 0.128 个计数，中位差为零。冻结起点曾用于方法开发，新种子的结果仍需单独验证。 [主线证据](docs/technical/findings.md) · [实验台账](docs/technical/experiment_log.md)

GitHub 提供生成代码、推理资产和代表性实验汇总。全量训练数据、第三方求解器、逐步实算流水和旧分支保存在完整研究工作区。实验台账与[复现手册](docs/technical/reproducibility.md)中的历史归档路径以完整工作区为准。本机完整索引见 `readme.local.md`。
