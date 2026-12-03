"""Repartition the immutable 10k labels and freeze revised engineering tasks."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from airfoil_baseline.certified_geometry import certificate
from current.multigoal_growth_10k.dataset import COUNT, digest, group_split
from current.multigoal_growth_10k.geometry_pool import (
    FAMILY_RMS, METRIC, OUT as ROOT, SEED, SOURCES, SPAR, SPAR_AREA, SPAR_THICKNESS, SPAR_X, save_npz,
)
from current.multigoal_growth_10k.shared import load_json, write_json
from current.multigoal_growth_10k.task_gate import DISTINCT_RMS, LIFT_TOL, TASK_DESIGNS, distinct, pressure_features, spec_for
from uiuc_cst.prepare_uiuc import DSU


OUT = ROOT / "repartition_v2"
ANCHOR_RADIUS = .001
MIN_POOL = 25
MIN_HELDOUT = 8
CURVE_RMS = .085
CURVE_POINT = .20
FEATURE_NOMINAL = .078
FEATURE_ALTERNATE = .10


def bounded_clusters(shape, sources, legacy):
    cluster = np.full(len(shape), -1)
    real = np.flatnonzero(sources == SOURCES[0])
    old = np.unique(legacy[real])
    cluster[real] = np.searchsorted(old, legacy[real])
    synthetic = np.flatnonzero(sources != SOURCES[0])
    tree = cKDTree(shape[synthetic])
    rng = np.random.default_rng(SEED + 21)
    radii, sizes = [], []
    for index in rng.permutation(len(synthetic)):
        if cluster[synthetic[index]] >= 0:
            continue
        anchor = shape[synthetic[index]]
        neighbors = synthetic[tree.query_ball_point(anchor, ANCHOR_RADIUS)]
        members = neighbors[cluster[neighbors] < 0]
        cluster[members] = len(old) + len(radii)
        radii.append(float(np.max(np.linalg.norm(shape[members] - anchor, axis=1))))
        sizes.append(len(members))
    if cluster.min() < 0 or max(radii) > ANCHOR_RADIUS + 1e-12:
        raise RuntimeError("A synthetic cluster exceeded its fixed anchor radius")
    return cluster, {"synthetic_clusters": len(radii), "largest_synthetic_cluster": max(sizes),
                     "synthetic_max_radius": max(radii), "synthetic_diameter_bound": 2. * ANCHOR_RADIUS,
                     "preserved_uiuc_families": len(old)}


def keys_for_counting(cluster, sources, lineage):
    return np.asarray([f"origin:{parent}" if src in ("interpolated_uiuc", "cst_gen") else f"bounded:{block}"
                       for block, src, parent in zip(cluster, sources, lineage)])


def split_locks(shapes, clusters, sources, lineage):
    """Assign intact clusters and known lineages, retaining the old near-match threshold."""
    link = DSU(len(shapes))
    for keys in (clusters, keys_for_counting(clusters, sources, lineage)):
        first = {}
        for i, k in enumerate(keys):
            if k in first:
                link.union(i, first[k])
            else:
                first[k] = i
    close = cKDTree(shapes).query_pairs(FAMILY_RMS, output_type="ndarray")
    for i, j in close:
        link.union(int(i), int(j))
    return np.asarray([link.find(k) for k in range(len(shapes))]), close


def split_checks(split, sources, clusters, locks, close, lineage, legacy):
    for left, right in close:
        if split[left] != split[right]:
            raise RuntimeError("A near-identical cross-source geometry crossed a partition")
    parent = keys_for_counting(clusters, sources, lineage)
    for key in (clusters, locks, parent):
        for s in ("train", "val", "test"):
            if np.intersect1d(key[split == s], key[split != s]).size:
                raise RuntimeError("A family, lineage or bounded cluster crossed a partition")
    original = sources == SOURCES[0]
    for s in ("train", "val", "test"):
        if np.intersect1d(legacy[original & (split == s)], legacy[original & (split != s)]).size:
            raise RuntimeError("An original UIUC family crossed a partition")
    counts = {s: {"profiles": int(np.count_nonzero(split == s)),
                  "source_counts": {name: int(np.count_nonzero((sources == name) & (split == s))) for name in SOURCES},
                  "bounded_clusters_and_uiuc_families": len(np.unique(clusters[split == s])),
                  "counting_families": len(np.unique(parent[split == s])),
                  "allocation_blocks": len(np.unique(locks[split == s]))} for s in ("train", "val", "test")}
    if any(not all(counts[s]["source_counts"].values()) for s in ("val", "test")):
        raise RuntimeError("All four sources must appear in val and test")
    return counts


def repartition():
    original = ROOT / "dataset_10k.npz"
    source_manifest = load_json(ROOT / "manifest.json")
    source_hash = digest(original)
    if source_hash != source_manifest["dataset_sha256"]:
        raise RuntimeError("The archived source dataset failed its checksum")
    final, manifest_file = OUT / "dataset_10k_repartitioned.npz", OUT / "manifest.json"
    if manifest_file.is_file():
        manifest = load_json(manifest_file)
        if manifest["source_sha256"] != source_hash or manifest["dataset_sha256"] != digest(final):
            raise RuntimeError("The archived repartition failed its checksum")
        return manifest
    with np.load(original) as file:
        data = {key: file[key] for key in file.files}
    if len(data["a"]) != COUNT or not np.isfinite(data["y"]).all():
        raise RuntimeError("The original 10k sample set was incomplete")
    shape = data["a"] @ METRIC.T
    sources, legacy, lineage = data["source"], data["family"], data["family_name"]
    cluster, cluster_stats = bounded_clusters(shape, sources, legacy)
    locks, close = split_locks(shape, cluster, sources, lineage)
    split = group_split(locks, sources)
    counts = split_checks(split, sources, cluster, locks, close, lineage, legacy)
    supercritical = sources == "supercritical_airfoil"
    old_sc = {int(k): int(np.count_nonzero(legacy[supercritical] == k)) for k in np.unique(legacy[supercritical])}
    raw_neighbors = DSU(len(shape))
    for i, j in close:
        raw_neighbors.union(int(i), int(j))
    close_sc = Counter(raw_neighbors.find(int(k)) for k in np.flatnonzero(supercritical))
    provenance = {"old_supercritical_group_sizes": sorted(old_sc.values(), reverse=True),
                  "largest_supercritical_geometry_only_component": max(close_sc.values()), "complete_geometry_links": len(close),
                  "maximum_allocation_block": max(Counter(locks).values())}
    data.update(legacy_family=legacy, family=keys_for_counting(cluster, sources, lineage), bounded_cluster=cluster,
                allocation_block=locks, legacy_split=data["split"], split=split)
    OUT.mkdir(exist_ok=True)
    save_npz(final, **data)
    manifest = {"source_sha256": source_hash, "dataset_sha256": digest(final), "samples": COUNT,
                "condition_spec": source_manifest["condition_spec"], "partition_counts": counts,
                "family_rules": {**cluster_stats, "near_duplicate_rms": FAMILY_RMS, **provenance},
                "new_solver_calls": 0}
    write_json(manifest_file, manifest)
    print("Split", counts, "cluster diagnostics", {**cluster_stats, **provenance}, flush=True)
    return manifest


def requirements(y, target, features=None):
    eps = 1e-12
    if target["mode"] == "curve":
        error = np.abs(y[:, 7:] - target["cp_target"])
        pressure = (np.sqrt(np.mean(error**2, axis=1)) <= target["cp_rms"] + eps) & (
            np.max(error, axis=1) <= target["cp_point_cap"] + eps)
    else:
        observed = pressure_features(y) if features is None else features
        pressure = np.all(np.abs(observed - target["cp_target"]) <= target["cp_half_width"] + eps, axis=1)
    return {"lift": np.all(np.abs(y[:, :3] - target["cl_target"]) <= target["cl_half_width"] + eps, axis=1),
            "drag": np.all(y[:, 3:6] <= np.asarray(target["cd_cap"]) + eps, axis=1),
            "moment": np.abs(y[:, 6] - target["cm_target"]) <= target["cm_half_width"] + eps, "pressure": pressure}


def jointly_feasible(y, target, features=None):
    return np.logical_and.reduce(list(requirements(y, target, features).values()))


def threshold_representatives(eligible, families, shapes, reference, minimum):
    chosen = distinct(eligible, families, shapes, reference)
    if len(chosen) >= minimum or len(np.unique(families[eligible])) < minimum:
        return chosen
    pairs = cKDTree(shapes[eligible]).query_pairs(DISTINCT_RMS, output_type="ndarray")
    _, family_index = np.unique(families[eligible], return_inverse=True)
    n, edges = len(eligible), len(pairs)
    r = edges + int(family_index.max()) + 1
    row = np.r_[np.repeat(np.arange(edges), 2), edges + family_index, np.full(n, r)]
    col = np.r_[pairs.ravel(), np.arange(n), np.arange(n)]
    matrix = coo_matrix((np.ones(len(row)), (row, col)), shape=(r + 1, n)).tocsc()
    result = milp(np.zeros(n), integrality=np.ones(n, dtype=int), bounds=Bounds(0., 1.),
                  constraints=LinearConstraint(matrix, np.r_[np.full(r, -np.inf), minimum], np.r_[np.ones(r), np.inf]),
                  options={"time_limit": 25.})
    if result.x is not None:
        indices = eligible[result.x > .5]
        if len(indices) >= minimum and len(indices) == len(np.unique(families[indices])) and not len(
            cKDTree(shapes[indices]).query_pairs(DISTINCT_RMS)
        ):
            return indices.tolist()
    return chosen


def select_tasks(y, a, split, family, paths):
    shape = a @ METRIC.T
    train = np.flatnonzero(split == "train")
    ys = y[train]
    fs = pressure_features(ys)
    used, frozen = set(), []
    for mode, design_cl in TASK_DESIGNS:
        if mode == "curve":
            tolerance = (None,)
        else:
            tolerance = (FEATURE_NOMINAL, FEATURE_ALTERNATE)
        for pressure_half_width in tolerance:
            choices = []
            for index in train[(np.abs(ys[:, 1] - design_cl) <= .10) & (np.max(ys[:, 3:6], axis=1) <= .0076)]:
                if family[index] in used:
                    continue
                target = spec_for(y[index], mode)
                if mode == "curve":
                    del target["cp_half_width"]
                    target.update(cp_rms=CURVE_RMS, cp_point_cap=CURVE_POINT)
                else:
                    target["cp_half_width"] = pressure_half_width
                nearby = np.flatnonzero(np.abs(ys[:, 1] - y[index, 1]) <= LIFT_TOL + 1e-12)
                passing = train[nearby[jointly_feasible(ys[nearby], target, fs[nearby])]]
                choices.append((len(np.unique(family[passing])), abs(y[index, 1] - design_cl), int(index), target, passing))
            choices.sort(key=lambda record: (-record[0], record[1], paths[record[2]]))
            qualified = [(len(distinct(rows, family, shape, shape[index])), n, error, index, target)
                         for n, error, index, target, rows in choices[:70]]
            if not qualified:
                raise RuntimeError(f"No train-only anchor for {mode}, Cl={design_cl}")
            chosen = max(qualified, key=lambda record: (record[0], record[1], -record[2], -record[3]))
            # Expecting eight families from a 20% holdout motivates 32 training
            # families as a design heuristic, never as a heldout gate.
            if mode == "curve" or chosen[0] >= 32 or pressure_half_width == FEATURE_ALTERNATE:
                break
        support, _, _, index, target = chosen
        used.add(family[index])
        frozen.append({**target, "id": len(frozen), "reference_index": index, "reference_path": str(paths[index]),
                       "design_cl_template": design_cl, "train_separated_families": support})
        print("Frozen train anchor", frozen[-1]["id"], mode, paths[index], support, pressure_half_width, flush=True)
    return frozen


def execute():
    manifest = repartition()
    path = OUT / "dataset_10k_repartitioned.npz"
    with np.load(path) as files:
        a, y, split, family, paths, sources = [files[key] for key in ("a", "y", "split", "family", "path", "source")]
    with np.load(ROOT / "dataset_10k.npz") as archived:
        if a.tobytes() != archived["a"].tobytes() or y.tobytes() != archived["y"].tobytes():
            raise RuntimeError("The repartition changed the archived geometries or performance labels")
    spar = (a[:, :8] - a[:, 8:]) @ SPAR.T
    geometric = {"bernstein": sum(int(certificate(section)[0]) for section in a),
                 "spar_thickness": int(np.count_nonzero(spar.min(axis=1) >= SPAR_THICKNESS)),
                 "spar_area": int(np.count_nonzero(np.trapezoid(spar, SPAR_X, axis=1) >= SPAR_AREA))}
    if any(count != len(a) for count in geometric.values()):
        raise RuntimeError("The archived pool contained a geometry that failed the hard constraints")
    definition = OUT / "tasks.json"
    if not definition.exists():
        tasks = select_tasks(y, a, split, family, paths)
        write_json(definition, {"dataset_sha256": manifest["dataset_sha256"], "tasks": tasks, "selected_only_from": "train",
                                "full_library_required": MIN_POOL, "holdout_required": MIN_HELDOUT,
                                "pairwise_surface_rms_minimum": DISTINCT_RMS})
    locked = load_json(definition)
    if locked["dataset_sha256"] != manifest["dataset_sha256"]:
        raise RuntimeError("The already frozen tasks refer to a different partition")
    shape = a @ METRIC.T
    tests = []
    holdout_mask = split != "train"
    for task in locked["tasks"]:
        checks = requirements(y, task)
        qualified = np.flatnonzero(np.logical_and.reduce(list(checks.values())))
        held = qualified[holdout_mask[qualified]]
        ref = shape[task["reference_index"]]
        whole = threshold_representatives(qualified, family, shape, ref, MIN_POOL)
        holdout = threshold_representatives(held, family, shape, ref, MIN_HELDOUT)
        tests.append({"id": task["id"], "mode": task["mode"], "reference": task["reference_path"],
                      "library_families": len(whole), "holdout_families": len(holdout),
                      "library_profiles": len(qualified), "holdout_profiles": len(held),
                      "qualified_profiles_by_split": {s: int(np.count_nonzero(split[qualified] == s)) for s in ("train", "val", "test")},
                      "holdout_families_before_spacing": len(np.unique(family[held])),
                      "holdout_per_constraint_pass": {name: int(np.count_nonzero(value & holdout_mask)) for name, value in checks.items()},
                      "holdout_fail_only_one": {name: int(np.count_nonzero(~value & holdout_mask & np.logical_and.reduce(
                          [other for key, other in checks.items() if key != name]))) for name, value in checks.items()},
                      "holdout_representatives": [{"path": str(paths[i]), "family": str(family[i]),
                                                  "split": str(split[i]), "source": str(sources[i])} for i in holdout],
                      "passed": len(whole) >= MIN_POOL and len(holdout) >= MIN_HELDOUT})
        print("Gate 1", tests[-1]["id"], len(whole), len(holdout), tests[-1]["passed"], flush=True)
    passed = all(x["passed"] for x in tests)
    write_json(OUT / "gate_1.json", {"passed": passed, "tasks": tests, "full_library_required": MIN_POOL,
                                    "holdout_required": MIN_HELDOUT, "geometry_pass_counts": geometric, "new_solver_calls": 0})
    lines = ["# 10k 分区修订与工程任务门禁", "", "复用原 10,000 个翼型及气动标签。几何和性能数组逐项保留。",
             "合成来源使用固定锚点半径，原 UIUC 家族、已知 CST 派生谱系和近重复翼型共同参与分区隔离。", "",
             "| 分区 | 总数 | UIUC | 超临界 | CST 派生 | NACA |", "|---|---:|---:|---:|---:|---:|"]
    for split_name, counts in manifest["partition_counts"].items():
        sizes = [str(counts["source_counts"][s]) for s in SOURCES]
        lines.append(f"| {split_name} | {counts['profiles']} | {' | '.join(sizes)} |")
    rules = manifest["family_rules"]
    feature_widths = "、".join(f"{t['cp_half_width']:.3f}" for t in locked["tasks"] if t["mode"] == "features")
    lines.extend(["", f"{len(a):,} 个翼型均通过 29 项全弦厚度证书、翼梁厚度和翼梁截面积核验。", "",
                  f"旧超临界分配块大小为 {rules['old_supercritical_group_sizes']}。旧几何阈值单独建图时，"
                  f"包含超临界样本最多的近邻连通分量只有 {rules['largest_supercritical_geometry_only_component']} 个超临界样本。"
                  f"修订后的合成几何簇最大 {rules['largest_synthetic_cluster']} 个样本，直径上界为 {100*rules['synthetic_diameter_bound']:.2f}% 弦长。"
                  f"同谱系隔离形成的分区分配块最多包含 {rules['maximum_allocation_block']} 个样本。", "",
                  "只在训练分区选择参考翼型。全曲线使用整体 RMS 0.085 和逐点上限 0.20。"
                  f"两组特征目标按训练区覆盖选用容差 {feature_widths}。"
                  "正式门禁全库至少 25 个达标家族，留出库至少 8 个，代表之间最小间距为 0.10% 弦长。", "",
                  "| 任务 | 压力类型 | 全库 | 留出库 | 门禁 |", "|---|---|---:|---:|---|"])
    for t in tests:
        lines.append(f"| {t['id'] + 1} | {'全曲线' if t['mode']=='curve' else '局部特征'} | {t['library_families']} | "
                     f"{t['holdout_families']} | {'通过' if t['passed'] else '未通过'} |")
    if not passed:
        lines.extend(["", "留出库中未过门禁任务的联合达标数及单项缺口如下。单项缺口统计通过所有其他条件、仅未通过该项的翼型。", "",
                      "| 任务 | 联合达标翼型 | 间距筛选前的家族数 | 仅升力未过 | 仅阻力未过 | 仅力矩未过 | 仅压力未过 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for t in tests:
            if not t["passed"]:
                counts = t["holdout_fail_only_one"]
                lines.append(f"| {t['id'] + 1} | {t['holdout_profiles']} | {t['holdout_families_before_spacing']} | "
                             f"{counts['lift']} | {counts['drag']} | {counts['moment']} | {counts['pressure']} |")
        lines.extend(["", "本轮停在门禁 1，阶段 2 未启动。"])
    (OUT / "stage_1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    execute()
