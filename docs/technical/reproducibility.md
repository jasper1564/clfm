# 资产索引、复现命令与维护手册

本页是**纯工程复现手册**：列出冻结资产位置、运行命令、输出文件字段字典和文档同步规则。各项资产的详细验证数据见 [实验记录](experiment_log.md)（CLFM-E04 至 E06），主线结论与过渡归档见 [主线证据与归档](findings.md)。

## 性能求解器调用

从仓库根目录运行以下 PowerShell 命令。两个示例都取冻结起点 19 号的 16 维 CST 系数，各自重新核算三工况。其他翼型直接以相同格式传入自己的 `a`。

### E20–E33 本地 XFOIL 6.99

**三工况接口是 `current.multigoal_growth_10k.dataset.label_job((case_id, a))`。** `case_id` 用于标记输入，函数返回 `(case_id, y, status)`，其中 `status` 按三个迎角各给一个状态。它从源码位置定位仓库随附的 `airfoil_baseline/tools/xfoil.exe`，系统 `PATH` 中无需安装 XFOIL。接口会补齐闭合尾缘系数并固定工况，使用 79 面板、Ma=0.2、Re=10⁶、Ncrit=9、每点至多 200 次迭代。每个工况独立冷启动，单点超时 12 秒。 [项目三工况接口](../../current/multigoal_growth_10k/dataset.py) · [原生适配器](../../airfoil_baseline/xfoil_solver.py)

```powershell
@'
from json import loads
from pathlib import Path
import numpy as np
from current.multigoal_growth_10k.dataset import label_job, xfoil_solver

starts = Path("current/multigoal_growth_10k/gaussian_mainline_100/starts_32_gaussian.json")
case = next(row for row in loads(starts.read_text(encoding="utf-8"))["cases"] if row["id"] == 19)
a = np.asarray(case["a"], dtype=float)
print(xfoil_solver.DEFAULT_EXE)
_, y, status = label_job((case["id"], a))
print(status, y.shape, y[:7])
'@ | python -X utf8 -B -
```

三工况全部收敛时，`status` 为 `['ok', 'ok', 'ok']`，`y` 有 55 项。`y[:3]` 是 2.5°／3.0°／3.5° 的升力，`y[3:6]` 是同顺序的阻力，`y[6]` 是 3.0° 的俯仰力矩，`y[7:31]` 和 `y[31:55]` 是 3.0° 上下表面各 24 个压力值。任一工况失败时，`y` 为 NaN 向量，由 `status` 区分失败工况和原因。

只算一个工况时，用同模块的 `solve_point(closed_cst(a), alpha=3.0, cp=True)` 获取 `(polar, cp, status)`。`closed_cst` 从 `airfoil_baseline.certified_geometry` 导入，`cp=True` 返回上下表面各 24 个压力值。底层 `xfoil_solver.solve` 自带的默认面板和重试设置与冻结实验口径有差别，按上面的项目接口核算即可自动使用冻结参数。

**启动错误和工况未收敛分别处理。** 如果 `DEFAULT_EXE` 已打印仓库内的正确位置，而随后报 `Could not launch XFOIL: [WinError 623]`，表示 Windows 在启动原生程序时报了 DLL 重定位错误，该次进程未开始气动核算。已在 Codex 默认隔离执行环境复现该错误，并在获准的本机进程环境中用同一条命令获得三个 `ok`。`Expected one polar row` 等读数则来自程序已启动后的工况核算。复现冻结为 6.99 的实验时，使用能正常启动该二进制的已授权本机执行环境。

### E34 冻结 WebXFOIL

E34 针对本实验冻结了另一套构建，源码版本 6.996，运行标识 7.00。单翼型入口为 `current.multigoal_growth_10k.e34_webxfoil.label_airfoil(a)`，返回 `(y, status)`。该入口需要 `node` 可执行，从仓库加载冻结的 WASM，并核对每个工况的面板数为 79。原生与 Web 构建按各自实验协议复现。两者都设为 79 面板时，同一翼型的实算结果仍有差异。 [E34 后端](../../current/multigoal_growth_10k/e34_webxfoil.py) · [E34 冻结协议](../../current/multigoal_growth_10k/e34_feedback_timing/protocol.json)

```powershell
@'
from json import loads
from pathlib import Path
import numpy as np
from current.multigoal_growth_10k.e34_webxfoil import NODE, label_airfoil

starts = Path("current/multigoal_growth_10k/gaussian_mainline_100/starts_32_gaussian.json")
case = next(row for row in loads(starts.read_text(encoding="utf-8"))["cases"] if row["id"] == 19)
a = np.asarray(case["a"], dtype=float)
print(NODE)
y, status = label_airfoil(a)
print(status, y.shape, y[:7])
'@ | python -X utf8 -B -
```

## 1. 冻结基础资产清单

当前代码与冻结基础资产位于 [current/multigoal_growth_10k/](../../current/multigoal_growth_10k/)：

| 环节 | 核心资产路径 | 使用备注与校验入口 |
|---|---|---|
| 数据集与分区 | [dataset_10k_repartitioned.npz](../../current/multigoal_growth_10k/repartition_v2/dataset_10k_repartitioned.npz) · [manifest.json](../../current/multigoal_growth_10k/repartition_v2/manifest.json) | 10,000 个三工况翼型，8,000 / 1,000 / 1,000 分区。详见 [CLFM-E04](experiment_log.md#clfm-e04-10k-数据分区修订与多解任务门禁)。 |
| 冻结基准任务 | [tasks.json](../../current/multigoal_growth_10k/repartition_v2/tasks.json) | 4 组库内任务（2 全曲线 + 2 局部特征）。 |
| 可微气动代理 | [surrogate10k.npz](../../current/multigoal_growth_10k/stage_2/surrogate10k.npz) | 冻结权重；精度与方向核查见 [CLFM-E05](experiment_log.md#clfm-e05-气动代理精度与方向验证) 与 [surrogate_audit.json](../../current/multigoal_growth_10k/stage_2/surrogate_audit.json)。 |
| 条件流匹配 | [cfm_phys.npz](../../current/multigoal_growth_10k/stage_3_unseen_tasks/cfm_phys.npz) · [cfm_base.npz](../../current/multigoal_growth_10k/stage_3_unseen_tasks/cfm_base.npz) · [coordinates.npz](../../current/multigoal_growth_10k/stage_3_unseen_tasks/coordinates.npz) | 校验值与速度门禁见 [gate_3.json](../../current/multigoal_growth_10k/stage_3_unseen_tasks/gate_3.json) 与 [CLFM-E06](experiment_log.md#clfm-e06-条件流匹配速度场验证)。 |
| 纯高斯主线起点（CLFM-E20） | [starts_32_gaussian.json](../../current/multigoal_growth_10k/gaussian_mainline_100/starts_32_gaussian.json) · [起点实算账本](../../current/multigoal_growth_10k/gaussian_mainline_100/start_screening_queries.json) | `random_pool` 同源，固定种子 20261201。每任务 8 个，保留初始未收敛起点。 |
| 过渡期 24 例分层起点（E17–E19） | [starts_24_n100.json](../../current/multigoal_growth_10k/growth_100step_suite/starts_24_n100.json) | 含 A/B 留出分层与 C 高斯层，仅作过渡归档复现，不再作为主线起点。 |

## 2. 实验运行入口

已验证环境：Windows、Python 3.10.11、NumPy 2.2.6、SciPy 1.15.3；XFOIL 6.99 参数见 [问题定义与硬约束](standards.md)。运行前在 PowerShell 设置单线程数值库：

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
```

### CLFM-E34 逐步反馈与终点优化的 79 面板汇总

原 E34 三组共用 79 面板 WebXFOIL 构建，XFOIL 源码版本 6.996，运行标识 7.00。来源、气动配置与四项冻结目标见 [原冻结协议](../../current/multigoal_growth_10k/e34_feedback_timing/protocol.json)。

```powershell
python -B -m current.multigoal_growth_10k.e34_feedback_report
```

汇总入口读取原 E34 的 96 条 79 面板轨迹和终点账本，直接生成 [79 面板报告](../../current/multigoal_growth_10k/e34_79_report/E34_79_results.md)、逐例表和成本曲线。已用 Python 3.13、SciPy 1.16.0 和 Matplotlib 3.10.3 验证。

### 现行纯高斯主线 CLFM-E20

在项目根目录先跑两例四条自检，再跑六臂。完整案例按原流水重新审计并复用。

```powershell
python -B -m current.multigoal_growth_10k.gaussian_mainline_100 --workers 8 --smoke
python -B -m current.multigoal_growth_10k.gaussian_mainline_100 --workers 8
```

起点包和预检账本由冻结协议校验。预检单独计费，四个实测臂在起点直接复用该记录。终点一律独立核算三工况。支持先用 `--trajectories-only` 保存轨迹，再运行默认命令汇总。训练几何用于冻结起点时计算防复刻距离，以及全部轨迹完成后的终点距离。 [运行脚本](../../current/multigoal_growth_10k/gaussian_mainline_100.py) · [E20 结果目录](../../current/multigoal_growth_10k/gaussian_mainline_100/)

### 投稿补齐实验 CLFM-E21 至 E23

```powershell
python -B -m current.multigoal_growth_10k.e21_mainline_controls --workers 8
python -B -m current.multigoal_growth_10k.e22_extrapolation_low_drag --workers 8
python -B -m current.multigoal_growth_10k.e23_steps_sweep --workers 8
```

各入口只读加载 E20 起点与预检，校验 SHA-256。E21 合并六臂原始归档，E23 直接引用 E20 的 100 步组。E22 启动前只汇总全库气动标签做零解门禁和计算经验阻力参照；生成进程只读取冻结模型和对应任务。各阶段完成新轨迹后才读取训练几何计算终点翼面距离。逐例续跑、独立终点核算和点工况记账与 E20 一致。 [E21](../../current/multigoal_growth_10k/e21_mainline_controls/) · [E22](../../current/multigoal_growth_10k/e22_extrapolation_low_drag/) · [E23](../../current/multigoal_growth_10k/e23_steps_sweep/)

### CLFM-E24 速度投影 128 起点复验

```powershell
python -B -m current.multigoal_growth_10k.e24_velocity_projection --workers 8
```

在项目根目录使用上文单线程变量运行。可用 `--prepare-only` 仅冻结起点，或 `--smoke` 核查 09、19 号在 20、100 步两档的执行。完整运行按 640 条核对，并在原 32 例上直接读取 E23 归档做同档配对。 [E24 结果与协议](../../current/multigoal_growth_10k/e24_velocity_projection/)

### CLFM-E25 09 号剩余时间反馈

```powershell
python -B -m current.multigoal_growth_10k.e25_remaining_time_09 --workers 2
```

只运行 09 号的 20 步和 100 步轨迹，对照只读使用 E24 同档归档。启动时校验冻结模型、任务、起点和对照归档，逐例续跑时复核几何轨迹和终点求解账本。 [E25 报告](../../current/multigoal_growth_10k/e25_remaining_time_09/results.md) · [冻结协议](../../current/multigoal_growth_10k/e25_remaining_time_09/protocol.json)

#### 从 E25 核算记录复核 P1 的下一步预测误差

1. 分别读取 E25 的 `case_09_n20.json`、`case_09_n100.json` 及各自的 `queries_09_*.json`。`path[k]` 是第 $k$ 步 CST 系数。用 `trace[k].query_index` 查当前性能读数，索引为 `-1` 时读取 E20 冻结起点核算账本中的 09 号读数。终点取账本中 `kind="final"` 的独立核算值。
2. 按步号从头回放。对当前翼型用冻结代理计算 `surrogate.jacobian(a, physical=True)`，读数收敛时加入 `Observation(a, y, J_0)`。将截至本步的记录交给 `submission_trials.path_jacobian`。两档分别使用观测跨度 `(1, 2)` 和 `(3, 5)`。这两条轨迹在终点前未进入精修，试探记录为空。回放中配对数与 `trace[k].jacobian_pair_count` 核对。
3. 当前和下一翼型都收敛且当前步有合格配对时，分别用原灵敏度和校正后的灵敏度乘 `path[k+1] - path[k]`，与两端核算值之差比较。按 55 维气动量顺序取升力 `0:3`、阻力 `3:6`、俯仰力矩 `6`、上表面压力 `7:31`、下表面压力 `31:55`，分别统计平均绝对误差。20 步和 100 步档各有 19 次和 84 次可比改形。该复核直接使用已归档的求解器读数。 [诊断公式](evaluation.md#41-p1-下一步气动变化的预测误差) · [灵敏度实现](../../current/multigoal_growth_10k/submission_trials.py) · [09 号归档](../../current/multigoal_growth_10k/e25_remaining_time_09/)

### CLFM-E26 19 号最近方向学习与候选实算

```powershell
python -B -m current.multigoal_growth_10k.e26_recent_feedback_19 --workers 6
```

只运行任务 2 的 19 号，20、100 步各有三个对照。候选实算记录保存在 `trace[k].prepass_checks`，每次实算可沿 `query_index` 对应到同例核算账本。已完成轨迹在重复运行时经过同样的几何、账本和终点判定审计。 [E26 报告](../../current/multigoal_growth_10k/e26_recent_feedback_19/results.md) · [冻结协议](../../current/multigoal_growth_10k/e26_recent_feedback_19/protocol.json)

### CLFM-E27 19 号保留失败候选的实算结果

```powershell
python -B -m current.multigoal_growth_10k.e27_persistent_feedback_19 --workers 2
```

只跑任务 2 的 19 号，复用 E26 的 20 和 100 步归档作为参照。每步的 `carried_probe_indices` 指向此前实算收敛但未采用的候选。按 `queries_19_*.json` 可回查读数，程序审计候选只在其测量并被拒绝后的步骤使用。 [E27 报告](../../current/multigoal_growth_10k/e27_persistent_feedback_19/results.md) · [冻结协议](../../current/multigoal_growth_10k/e27_persistent_feedback_19/protocol.json)

### CLFM-E28 19 号统一闭环速度场

```powershell
python -B -m current.multigoal_growth_10k.e28_unified_clf_cbf_19 --workers 2
```

只运行任务 2 的 19 号，使用同一个速度 QP 和观测池跑 20、100 步两条轨迹。工况为冻结的 79 面板。E23、E24、E27 归档只读，缓存结果会重新审计。逐步 CSV 包含全部步骤以及独立终点行。报告中的 100 步表选取固定间隔、临界和末段状态。 [对照与逐步表](../../current/multigoal_growth_10k/e28_unified_clf_cbf_19/results.md) · [冻结协议](../../current/multigoal_growth_10k/e28_unified_clf_cbf_19/protocol.json)

### CLFM-E29 几何纠偏半径微验证

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONIOENCODING = 'utf-8'
python -B -u -m current.multigoal_growth_10k.e29_geom_trust_micro --workers 6
```

从仓库根目录运行。E29 只运行 00、09、19 号各 20、100 步，沿用 79 面板和独立终点验收。命令会重审已有六条轨迹并汇总逐例对照，只有缺少完整记录时才调用性能求解器。19 号百步 CSV 含第 0 至 99 步和独立终点行。 [冻结协议](../../current/multigoal_growth_10k/e29_geom_trust_micro/protocol.json) · [逐例对照](../../current/multigoal_growth_10k/e29_geom_trust_micro/results.md) · [19 号逐步记录](../../current/multigoal_growth_10k/e29_geom_trust_micro/steps_19_n100.csv)

### CLFM-E30 统一气动安全余量微验证

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONIOENCODING = 'utf-8'
python -B -u -m current.multigoal_growth_10k.e30_unified_margin_micro --workers 6
```

从仓库根目录运行。E30 只运行 00、09、19 号各 20、100 步，沿用 79 面板。独立输出目录保存冻结配置、逐步记录和求解账本，复运行时先校验 E23、E24、E29 对照及已有 E30 记录。逐步记录的 `delta` 是本次求解使用的几何纠偏半径，`delta_next` 是试探结束后交给下一步的半径。 [冻结协议](../../current/multigoal_growth_10k/e30_unified_margin_micro/protocol.json) · [逐例对照](../../current/multigoal_growth_10k/e30_unified_margin_micro/results.md) · [19 号百步记录](../../current/multigoal_growth_10k/e30_unified_margin_micro/steps_19_n100.csv)

### CLFM-E31 全量气动屏障与精修降阻微验证

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONIOENCODING = 'utf-8'
python -B -u -m current.multigoal_growth_10k.e31_full_cbf_micro --workers 6
```

从仓库根目录运行。E31 使用冻结起点 00、09、19，各跑 20 和 100 步，固定 79 面板。归档只读对照 E23、E24、E30。`active_rows` 记录每步进入 QP 的全部气动不等式行数。`drag_worsened` 表示候选气动硬门槛均通过，实算平均阻力仍高于当前值加 $10^{-5}$。 [冻结协议](../../current/multigoal_growth_10k/e31_full_cbf_micro/protocol.json) · [逐例对照](../../current/multigoal_growth_10k/e31_full_cbf_micro/results.md) · [19 号百步记录](../../current/multigoal_growth_10k/e31_full_cbf_micro/steps_19_n100.csv)

### CLFM-E32 达标后实际步幅约束与 32 起点验证

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONIOENCODING = 'utf-8'
python -B -u -m current.multigoal_growth_10k.e32_unified_32starts --workers 8
```

从仓库根目录运行。入口先审计 19 号百步轨迹，再以八个进程完成其余轨迹。加 `--smoke-only` 时只做快验。完整记录会从独立输出目录读取和重审。E23 的 100 步使用 E20 完整组原始账本，E24 只取与冻结 32 起点完全相同的记录。 [冻结协议](../../current/multigoal_growth_10k/e32_unified_32starts/protocol.json) · [实验报告](../../current/multigoal_growth_10k/e32_unified_32starts/results.md) · [逐例成对差](../../current/multigoal_growth_10k/e32_unified_32starts/paired_cases.csv)

### CLFM-E33 独立统一闭环与四臂消融

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONIOENCODING = 'utf-8'
python -B -u -m current.multigoal_growth_10k.e33_unified_ablation_32 --workers 8
```

从仓库根目录运行。每条已完成轨迹按起点、臂、几何、速度盒、求解账本和独立终点核算重审。中断后可复用同一条轨迹的已实算账本。报告是在 128 条轨迹全部完成后生成，历史结果仅以只读方式用于对照，训练几何仅用于终点最近距离。 `--trajectories-only` 可运行并保存轨迹，供之后重复使用。七条续跑轨迹的单条耗时从补跑启动计，报告另列一次完整启动的耗时中位数。 [独立核心](../../current/multigoal_growth_10k/unified_clfm.py) · [冻结协议](../../current/multigoal_growth_10k/e33_unified_ablation_32/protocol.json) · [对照报告](../../current/multigoal_growth_10k/e33_unified_ablation_32/results.md)

### 过渡与历史试验

- **过渡期无保底归档（旧 24 例分层起点 + 旧 $0.00048c$ 单步上限）**：
  - E18（每步实测核心对照）：`python -B -m current.multigoal_growth_10k.stepwise_closed_loop_100 --workers 8` → [stepwise_closed_loop_100/](../../current/multigoal_growth_10k/stepwise_closed_loop_100/)
  - E19（四零件逐项消融）：`python -B -m current.multigoal_growth_10k.path_learning_closed_loop_100 --workers 8` → [path_learning_closed_loop_100/](../../current/multigoal_growth_10k/path_learning_closed_loop_100/)
- **历史已淘汰带库保底归档（仅作复现核对）**：
  - E17（$N=100$，24 例，带库保底）：`growth_100step_suite` → [growth_100step_suite/](../../current/multigoal_growth_10k/growth_100step_suite/)
  - E15 / E16（$N=32$，8 例，带库保底）：`reachable_endpoints_offline`、`endpoint_route_ablation` → [reachable_endpoints_offline/](../../current/multigoal_growth_10k/reachable_endpoints_offline/) · [endpoint_route_ablation/](../../current/multigoal_growth_10k/endpoint_route_ablation/)

## 3. 结果文件与字段字典

新主线实验结果目录统一保存以下文件（保留断点续跑，不覆盖既有案例）：

| 文件 / 字段 | 含义 |
|---|---|
| `protocol.json` | 冻结数据、任务、权重、起点的 SHA-256 校验值，以及步数 $N$、反馈频率、工况与对照臂说明（不设单步移动硬上限）。 |
| `queries_*.json` | 逐次求解器调用流水：CST 系数、`step`、类型（沿途实测 / 终点验收 `final`）、三工况状态与 55 维性能值。 |
| `case_*.json` | 单例完整记录：`path`（$a_0,\dots,a_N$）、`trace`（每步真实气动违约、是否收敛、是否达标、精修与回退状态）、`checks`（终点逐项判定）与实测 `point_calls`、`runtime_seconds`。 |
| `cases.csv` | 逐例汇总表，含达标结果、气动指标、弯折幅度、最近训练距离、沿途收敛率、首次达标步号与总点工况数。 |
| `diversity_pairs.csv` | 同方法、同任务的所有达标终点两两表面 RMS 距离。 |
| `summary.json` | 可机器读取的总计与成对统计汇总。 |
| `results.md` | 组内汇总、成对差值与失败拆解。 |

## 4. 文档同步维护规则

| 发生变化 | 必须同步更新的文件 |
|---|---|
| 符号定义、超参取值或演化步数变化 | [symbols_and_params.md](symbols_and_params.md) 与 [method.md](method.md) |
| 起点分布、工况、求解器、硬约束门槛或冻结任务变化 | [standards.md](standards.md) 与 [symbols_and_params.md](symbols_and_params.md) |
| 评价指标公式、统计口径、诊断量或基线定义变化 | [evaluation.md](evaluation.md) |
| 新实验立项、完成、失败或发现新现象 | [experiment_log.md](experiment_log.md) 与 [gaps_and_ideas.md](gaps_and_ideas.md) |
| 主线结论、成对证据或适用边界变化 | [findings.md](findings.md)、[gaps_and_ideas.md](gaps_and_ideas.md) 与 [goal.md](../../goal.md) |
| 目录结构、运行命令、冻结资产或新入口变化 | 本页与 [readme.md](../../readme.md) |

项目顶层规则与协作分工见 [AGENTS.md](../../AGENTS.md) 与 [agent.md](../../agent.md)。
