"""Freeze four engineering tasks on training data and apply gate 1 once on holdout."""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from current.multigoal_growth_10k.dataset import COUNT, digest
from current.multigoal_growth_10k.geometry_pool import METRIC, OUT
from current.multigoal_growth_10k.shared import CP_GRID, load_json, write_json


REQUIRED_FAMILIES = 15
DISTINCT_RMS = .001
LIFT_TOL = .040
MOMENT_TOL = .014
PRESSURE_LIMITS = {"curve": .105, "features": .078}
TASK_DESIGNS = (("curve", .66), ("curve", .80), ("features", .66), ("features", .80))


def pressure_features(y):
    values = np.asarray(y)
    sides = values[..., 7:].reshape(*values.shape[:-1], 2, len(CP_GRID))
    front = CP_GRID <= .25
    rear = (CP_GRID >= .55) & (CP_GRID <= .85)
    middle = (CP_GRID >= .32) & (CP_GRID <= .52)
    recovery = sides[..., rear].mean(axis=-1) - sides[..., middle].mean(axis=-1)
    return np.stack((sides[..., 0, front].min(axis=-1), sides[..., 1, front].mean(axis=-1),
                     recovery[..., 0], recovery[..., 1]), axis=-1)


def spec_for(reference, mode):
    drag_cap = min(.0074, max(.00655, float(reference[3:6].max()) + .00027))
    return {"mode": mode, "cl_target": reference[:3].tolist(), "cl_half_width": LIFT_TOL,
            "cd_cap": np.maximum(drag_cap, reference[3:6] + .00025).tolist(),
            "cm_target": float(reference[6]), "cm_half_width": MOMENT_TOL,
            "cp_target": (reference[7:] if mode == "curve" else pressure_features(reference)).tolist(),
            "cp_half_width": PRESSURE_LIMITS[mode]}


def pass_checks(spec, y, features=None):
    if spec["mode"] == "curve":
        pressure = y[:, 7:]
    else:
        pressure = pressure_features(y) if features is None else features
    eps = 1e-12
    return {"lift": np.all(np.abs(y[:, :3] - spec["cl_target"]) <= spec["cl_half_width"] + eps, axis=1),
            "drag": np.all(y[:, 3:6] <= np.asarray(spec["cd_cap"]) + eps, axis=1),
            "moment": np.abs(y[:, 6] - spec["cm_target"]) <= spec["cm_half_width"] + eps,
            "pressure": np.all(np.abs(pressure - spec["cp_target"]) <= spec["cp_half_width"] + eps, axis=1)}


def distinct(eligible, family, shape, reference):
    ordered = eligible[np.argsort(-np.linalg.norm(shape[eligible] - reference, axis=1), kind="stable")]
    representatives, used = [], set()
    for i in ordered:
        if family[i] in used:
            continue
        if representatives and np.min(np.linalg.norm(shape[representatives] - shape[i], axis=1)) < DISTINCT_RMS:
            continue
        representatives.append(int(i))
        used.add(family[i])
    return representatives


def prove_threshold(eligible, family, shape, reference):
    chosen = distinct(eligible, family, shape, reference)
    if len(chosen) >= REQUIRED_FAMILIES or len(np.unique(family[eligible])) < REQUIRED_FAMILIES:
        return chosen
    # A greedy packing can miss a valid set of 15. Verify existence by exact
    # binary constraints before treating its ordering as a gate failure.
    conflicts = cKDTree(shape[eligible]).query_pairs(DISTINCT_RMS, output_type="ndarray")
    conflict_rows, cols = np.repeat(np.arange(len(conflicts)), 2), conflicts.ravel()
    _, inverse = np.unique(family[eligible], return_inverse=True)
    cardinality_row = len(conflicts) + int(inverse.max()) + 1
    n = len(eligible)
    rows = np.r_[conflict_rows, inverse + len(conflicts), np.full(n, cardinality_row)]
    cols = np.r_[cols, np.arange(n), np.arange(n)]
    constraints = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(cardinality_row + 1, n)).tocsc()
    fit = milp(np.zeros(n), integrality=np.ones(n), bounds=Bounds(0., 1.),
               constraints=LinearConstraint(constraints, np.r_[np.full(cardinality_row, -np.inf), REQUIRED_FAMILIES],
                                            np.r_[np.ones(cardinality_row), np.inf]), options={"time_limit": 25.})
    if fit.x is not None:
        subset = eligible[fit.x > .5]
        if len(subset) >= REQUIRED_FAMILIES and len(subset) == len(np.unique(family[subset])) and not len(
            cKDTree(shape[subset]).query_pairs(DISTINCT_RMS)
        ):
            return subset.tolist()
    return chosen


def select(y, positions, shape, family, paths):
    result, anchors = [], set()
    raw = y[positions]
    features = pressure_features(raw)
    for mode, lift in TASK_DESIGNS:
        choices = []
        for i in positions[np.abs(y[positions, 1] - lift) <= .10]:
            if family[i] in anchors or y[i, 3:6].max() > .0076:
                continue
            spec = spec_for(y[i], mode)
            subset = np.flatnonzero(np.abs(raw[:, 1] - y[i, 1]) <= LIFT_TOL + 1e-12)
            checks = pass_checks(spec, raw[subset], features[subset])
            eligible = positions[subset[np.logical_and.reduce(list(checks.values()))]]
            families = len(np.unique(family[eligible]))
            choices.append((families, abs(y[i, 1] - lift), int(i), spec, eligible))
        choices.sort(key=lambda k: (-k[0], k[1], paths[k[2]]))
        ranked = []
        for count, cl_error, anchor, spec, options in choices[:60]:
            representatives = distinct(options, family, shape, shape[anchor])
            ranked.append((len(representatives), count, cl_error, anchor, spec))
        if not ranked:
            raise RuntimeError(f"No training reference eligible for {mode} around Cl={lift}")
        qualified, train_count, _, anchor, spec = min(ranked, key=lambda k: (-k[0], -k[1], k[2], paths[k[3]]))
        result.append({**spec, "id": len(result), "reference_path": str(paths[anchor]), "reference_index": anchor,
                       "ref_cl_template": lift, "train_feasible_families": train_count,
                       "train_distinct_feasible_families": qualified})
        anchors.add(family[anchor])
        print("Frozen on train", result[-1]["id"], mode, paths[anchor], qualified, flush=True)
    return result


def execute():
    dataset = OUT / "dataset_10k.npz"
    manifest = load_json(OUT / "manifest.json")
    if digest(dataset) != manifest["dataset_sha256"] or manifest["retained"] != COUNT:
        raise ValueError("The dataset is incomplete or differs from its frozen manifest")
    with np.load(dataset) as d:
        a, y, split, family, paths, sources = [d[key] for key in ("a", "y", "split", "family", "path", "source")]
    shape = a @ METRIC.T
    frozen = OUT / "tasks.json"
    if not frozen.is_file():
        tasks = select(y, np.flatnonzero(split == "train"), shape, family, paths)
        write_json(frozen, {"dataset_sha256": manifest["dataset_sha256"], "required_families": REQUIRED_FAMILIES,
                            "minimum_pairwise_rms_chord": DISTINCT_RMS, "selection_partition": "train",
                            "verification_partitions": ["val", "test"], "tasks": tasks})
    definition = load_json(frozen)
    if definition["dataset_sha256"] != manifest["dataset_sha256"]:
        raise ValueError("Frozen tasks refer to a different dataset")
    tasks = definition["tasks"]
    heldout = np.flatnonzero(split != "train")
    details = []
    for task in tasks:
        ref = task["reference_index"]
        checks = pass_checks(task, y[heldout])
        eligible = heldout[np.logical_and.reduce(list(checks.values()))]
        reps = prove_threshold(eligible, family, shape, shape[ref])
        families = len(np.unique(family[eligible]))
        details.append({"id": task["id"], "mode": task["mode"], "reference": task["reference_path"],
                        "heldout_count": len(heldout), "per_constraint_pass": {k: int(v.sum()) for k, v in checks.items()},
                        "leave_one_out_feasible_families": {key: int(len(np.unique(family[heldout[
                            np.logical_and.reduce([metric for k, metric in checks.items() if k != key])
                        ]]))) for key in checks},
                        "joint_feasible_profiles": len(eligible), "joint_feasible_families": families,
                        "distinct_feasible_families": len(reps), "eligible_profiles_by_split": dict(Counter(split[eligible])),
                        "representatives": [{"path": str(paths[i]), "family": int(family[i]), "partition": str(split[i]),
                                             "source": str(sources[i])} for i in reps],
                        "passed": len(reps) >= REQUIRED_FAMILIES})
        print(f"Gate 1 task {task['id']} ({task['mode']}): {len(reps)}/{REQUIRED_FAMILIES} distinct families", flush=True)
    passed = all(t["passed"] for t in details)
    write_json(OUT / "gate_1.json", {"passed": passed, "minimum_families": REQUIRED_FAMILIES,
                                    "minimum_pairwise_rms_chord": DISTINCT_RMS, "tasks": details})
    lines = ["# CL-FM 10k 数据集和多解任务门禁", "", f"三工况完整样本 {COUNT:,} 个。"
             f"训练、验证、测试各 {manifest['partitions']['train']['profiles']:,}、"
             f"{manifest['partitions']['val']['profiles']:,}、{manifest['partitions']['test']['profiles']:,} 个。"
             f"标注阶段完成 {manifest['offline_point_calls']:,} 次点工况核算。", "",
             "参考任务只根据训练分区锁定。留出库为验证和测试分区的并集。统计时同一隔离家族最多计一个代表，"
             "代表之间的翼面 RMS 距离至少为弦长的 0.10%。每组通过门槛为至少 15 个代表。", "",
             "| 任务 | 压力目标 | 留出联合达标翼型 | 留出达标家族 | 达到形状间距的家族 | 门禁 |",
             "|---|---|---:|---:|---:|---|"]
    for task in details:
        lines.append(f"| {task['id'] + 1} | {'全曲线' if task['mode'] == 'curve' else '特征'} | {task['joint_feasible_profiles']} | "
                     f"{task['joint_feasible_families']} | {task['distinct_feasible_families']} | {'通过' if task['passed'] else '未通过'} |")
    lines.extend(["", "阶段 1 门禁通过。" if passed else "阶段 1 门禁未通过，工程停止在任务验证阶段。", "",
                  "## 门禁诊断", "",
                  "下表每列暂时抑制一项判据来统计仍符合其余要求的留出家族数。这里按家族计数，"
                  "正式门禁结果始终采用全部要求及几何间距。", "",
                  "| 任务 | 训练达标且形状不同的家族 | 压力项省略 | 升力项省略 | 阻力项省略 | 力矩项省略 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for task, detail in zip(tasks, details):
        check = detail["leave_one_out_feasible_families"]
        lines.append(f"| {task['id'] + 1} | {task['train_distinct_feasible_families']} | {check['pressure']} | "
                     f"{check['lift']} | {check['drag']} | {check['moment']} |")
    lines.extend(["", "混合来源和真实 UIUC 家族在验证和测试分区中均有留出。超临界生成来源的关联组全部落在训练分区。"
                  "本轮留出核验覆盖 UIUC、CST 派生和 NACA 生成三个来源。", "",
                  "`gate_1.json` 保存逐项达标数及代表翼型，`manifest.json` 保存分区、工况与核算记录。", ""])
    (OUT / "stage_1.md").write_text("\n".join(lines), encoding="utf-8")
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    execute()
