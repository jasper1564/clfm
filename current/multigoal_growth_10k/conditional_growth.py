"""Paired conditional flow matching and its independent velocity validation."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from current.multigoal_growth_10k.dataset import digest
from current.multigoal_growth_10k.growth_geometry import Coordinates, Geometry, START_DISTANCE, STEPS, random_pool
from current.multigoal_growth_10k.geometry_pool import METRIC, save_npz
from current.multigoal_growth_10k.repartition import jointly_feasible
from current.multigoal_growth_10k.shared import load_json, write_json
from current.multigoal_growth_10k.surrogate10k import (
    DATA_HASH, TASK_HASH, OUT as STAGE2, BLOCKS, Surrogate10k, encode, frozen_tasks, training_data,
)
from current.multigoal_growth_10k.task_gate import pressure_features


OUT = STAGE2.parent / "stage_3_unseen_tasks"
SEED = 202611284
SURROGATE_HASH = "14213b970895aa83bc8d472a08fd078058f603d5d9cc8a7243412b6da4b40a60"
NAMES = ("cfm_base", "cfm_phys")
EPOCHS = 27
WIDTH = 192
PHYS_WEIGHT = .22
GATE_GAIN = .02


def frozen_surrogate():
    path = STAGE2 / "surrogate10k.npz"
    if digest(path) != SURROGATE_HASH:
        raise RuntimeError("The authorized stage 2 checkpoint has changed")
    return Surrogate10k.load(path)


class Conditioning:
    def __init__(self, y):
        outputs = encode(y)
        self.mean, self.scale = outputs.mean(axis=0), outputs.std(axis=0)
        features = pressure_features(y)
        self.feature_mean, self.feature_scale = features.mean(axis=0), features.std(axis=0)

    def pack(self, y, kinds, features=None):
        result = (encode(y) - self.mean) / self.scale
        feature_rows = kinds == 2
        result[feature_rows, 7:] = 0.
        f = np.zeros((len(y), 4))
        if np.any(feature_rows):
            observed = pressure_features(y[feature_rows]) if features is None else features[feature_rows]
            f[feature_rows] = (observed - self.feature_mean) / self.feature_scale
        return np.column_stack((result, f, kinds == 1, feature_rows))

    def task(self, spec):
        y = np.r_[spec["cl_target"], spec["cd_cap"], spec["cm_target"], np.zeros(48)]
        if spec["mode"] == "curve":
            y[7:] = spec["cp_target"]
            return self.pack(y[None], np.array([1]))[0]
        return self.pack(y[None], np.array([2]), np.array([spec["cp_target"]]))[0]


def features(z, time, goal):
    return np.column_stack((z, 2. * time - 1., goal)).astype(np.float32)


def ridge_inputs(x):
    t = x[:, 16:17]
    return np.column_stack((np.ones(len(x), dtype=x.dtype), x, x[:, :16] * t, x[:, 17:] * t))


class FlowNetwork:
    def __init__(self, columns, seed, linear):
        self.linear = linear.astype(np.float32)
        rng = np.random.default_rng(seed)
        dims = [columns, WIDTH, WIDTH, WIDTH, 16]
        self.w = [(rng.normal(size=(m, n)) * np.sqrt(1.3 / m)).astype(np.float32) for m, n in zip(dims, dims[1:])]
        self.w[-1] *= .045
        self.b = [np.zeros(n, dtype=np.float32) for n in dims[1:]]
        self.m = [np.zeros_like(p) for p in self.w + self.b]
        self.v = [np.zeros_like(p) for p in self.w + self.b]
        self.steps = 0

    def forward(self, x, cache=False):
        h = [x]
        for w, b in zip(self.w[:-1], self.b[:-1]):
            h.append(np.tanh(h[-1] @ w + b))
        value = ridge_inputs(x) @ self.linear + h[-1] @ self.w[-1] + self.b[-1]
        return (value, h) if cache else value

    def backward(self, h, delta, lr):
        gw, gb = [], []
        for i in range(len(self.w) - 1, -1, -1):
            gw.insert(0, h[i].T @ delta)
            gb.insert(0, delta.sum(axis=0))
            if i:
                delta = (delta @ self.w[i].T) * (1. - h[i]**2)
        self.steps += 1
        for p, m, v, g in zip(self.w + self.b, self.m, self.v, gw + gb):
            np.clip(g, -4., 4., out=g)
            m[:] = .9 * m + .1 * g
            v[:] = .999 * v + .001 * g**2
            p -= lr * (m / (1 - .9**self.steps)) / (np.sqrt(v / (1 - .999**self.steps)) + 1e-8)

    def save(self, filename):
        save_npz(filename, linear=self.linear, **{f"{key}{i}": value for key in ("w", "b")
                 for i, value in enumerate(getattr(self, key))})

    @classmethod
    def load(cls, filename):
        with np.load(filename) as f:
            net = cls(f["w0"].shape[0], SEED, f["linear"])
            for key in ("w", "b"):
                setattr(net, key, [f[f"{key}{i}"] for i in range(4)])
            return net

    def velocity(self, z, time, goal):
        return self.forward(features(z[None], np.array([time]), goal[None]))[0].astype(float)


@dataclass
class Pairs:
    x: np.ndarray
    v: np.ndarray
    a: np.ndarray
    y: np.ndarray
    endpoint_families: np.ndarray


def heldout_masks(data):
    rng = np.random.default_rng(SEED + 2)
    valid = data["split"] == "val"
    families = rng.permutation(np.unique(data["allocation_block"][valid]))
    tune = valid & np.isin(data["allocation_block"], families[::2])
    return tune, valid & ~tune


def pairing(data, mask, pool, coords, condition, repeat, seed):
    rng = np.random.default_rng(seed)
    a, y = data["a"][mask], data["y"][mask]
    index = np.tile(np.arange(len(a)), repeat)
    kinds = rng.choice(3, size=len(index), p=(.45, .30, .25))
    raw = y[index].copy()
    engineering = kinds != 0
    raw[engineering, 3:6] += rng.uniform(.00018, .00042, (engineering.sum(), 1))
    raw[engineering, :3] += rng.uniform(-.012, .012, (engineering.sum(), 1))
    goal = condition.pack(raw, kinds)
    candidates_z = (pool @ METRIC.T)
    endpoint_z = a[index] @ METRIC.T
    selected = rng.integers(len(pool), size=len(index))
    for _ in range(20):
        d = np.linalg.norm(candidates_z[selected] - endpoint_z, axis=1)
        wrong = (d < START_DISTANCE[0]) | (d > START_DISTANCE[1])
        if not np.any(wrong):
            break
        selected[wrong] = rng.integers(len(pool), size=np.count_nonzero(wrong))
    final_d = np.linalg.norm(candidates_z[selected] - endpoint_z, axis=1)
    for case in np.flatnonzero((final_d < START_DISTANCE[0]) | (final_d > START_DISTANCE[1])):
        all_d = np.linalg.norm(candidates_z - endpoint_z[case], axis=1)
        admissible = np.flatnonzero((all_d >= START_DISTANCE[0]) & (all_d <= START_DISTANCE[1]))
        if not len(admissible):
            raise RuntimeError(f"No admissible Gaussian start for real endpoint {index[case]}, nearest {all_d.min():.4%}c")
        selected[case] = rng.choice(admissible)
    initial = pool[selected]
    time = rng.uniform(0., 1., size=len(index))
    at = initial + time[:, None] * (a[index] - initial)
    return Pairs(features(coords.to_z(at), time, goal), ((a[index] - initial) @ coords.transform).astype(np.float32),
                 at, y[index], data["allocation_block"][mask][index])


def response_arrays(surrogate, coords, pair):
    """Apply the frozen network's analytic Jacobian to flow-coordinate velocities."""
    from current.multigoal_growth_10k.surrogate10k import quadratic

    output_weights = np.concatenate([np.full(p.stop - p.start, np.sqrt(55 / (5 * (p.stop - p.start)))) for p in BLOCKS])
    encoding = coords.inverse @ surrogate.transform
    i, j = surrogate.pairs
    wq = surrogate.linear[17:]
    response = np.empty((len(pair.x), 55, 16), dtype=np.float32)
    target = np.empty((len(pair.x), 55), dtype=np.float32)
    for lo in range(0, len(pair.x), 384):
        b = slice(lo, lo + 384)
        x = surrogate.standardized_input(pair.a[b])
        q = quadratic(x, (i, j)) @ surrogate.linear
        d = np.tile(surrogate.linear[None, 1:17], (len(x), 1, 1))
        for column, (p, qcol) in enumerate(zip(i, j)):
            d[:, p] += x[:, qcol, None] * wq[column]
            d[:, qcol] += x[:, p, None] * wq[column]
        derivative = encoding @ d
        for net in surrogate.nets:
            fitted, (_, h1, h2) = net.forward(x, cache=True)
            q += fitted / len(surrogate.nets)
            s1 = (encoding @ net.w[0])[None] * (1. - h1[:, None, :]**2)
            s2 = (s1 @ net.w[1]) * (1. - h2[:, None, :]**2)
            derivative += (s2 @ net.w[2]) / len(surrogate.nets)
        jv = np.einsum("bio,bi->bo", derivative, pair.v[b])
        remaining = np.maximum(.22, .5 * (1. - pair.x[b, 16]))
        y_end = (encode(pair.y[b]) - surrogate.y_mean) / surrogate.y_scale
        desired = np.clip((y_end - q) / remaining[:, None], -7., 7.)
        r = .70 * jv + .30 * desired
        # Equalize the five engineering blocks and bound the local operator norm
        # so response supervision cannot overwhelm geometry velocity regression.
        derivative *= output_weights
        normalization = np.maximum(1., np.linalg.norm(derivative, axis=(1, 2)) / 5.)
        response[b] = (derivative / normalization[:, None, None]).transpose(0, 2, 1)
        target[b] = r * output_weights / normalization[:, None]
    return response, target


def squared_error(prediction, reference, scales):
    return np.sum(((prediction - reference) * scales)**2, axis=1)


def rmse(prediction, reference, scales):
    return float(np.sqrt(squared_error(prediction, reference, scales).mean()))


def clustered_gain(candidate, baseline, families):
    _, group = np.unique(families, return_inverse=True)
    a = np.bincount(group, weights=candidate)
    b = np.bincount(group, weights=baseline)
    rng = np.random.default_rng(SEED + 8)
    sample = rng.integers(0, len(a), (7000, len(a)))
    draw = 1. - np.sqrt(a[sample].sum(axis=1) / b[sample].sum(axis=1))
    return {"relative_rmse_reduction": float(1. - np.sqrt(a.sum() / b.sum())),
            "ci95_family_bootstrap": np.quantile(draw, [.025, .975]).tolist()}


def station_check(model, coords, geometry, cond, surrogate, data, mask, pool, tasks):
    rng = np.random.default_rng(SEED + 33)
    val_rows = np.flatnonzero(mask)
    selected = rng.choice(val_rows, size=24, replace=False)
    zpool = pool @ METRIC.T
    results = []
    for index, item in enumerate(selected):
        a_ref, y_ref = data["a"][item], data["y"][item]
        delta = np.linalg.norm(zpool - a_ref @ METRIC.T, axis=1)
        viable = np.flatnonzero((delta >= START_DISTANCE[0]) & (delta <= START_DISTANCE[1]))
        start_index = int(rng.choice(viable))
        at = pool[start_index]
        goal = cond.pack(y_ref[None], np.array([0]))[0]
        for k in range(STEPS):
            at = geometry.project_step(at, model.velocity(coords.to_z(at), k / STEPS, goal) / STEPS)
        prediction = surrogate.predict(at)
        results.append({"case": index, "validation_reference": str(data["path"][item]),
                        "start": start_index, "surface_rms_initial": float(delta[start_index]),
                        "surface_rms_final": float(np.linalg.norm((at - a_ref) @ METRIC.T)),
                        "abs_performance_error": np.abs(prediction - y_ref).tolist()})
    frozen_outcomes = []
    for task in tasks:
        goal = cond.task(task)
        lookup = np.flatnonzero(data["archive_index"] == task["reference_index"])
        reference = data["a"][lookup[0]]
        d = np.linalg.norm(zpool - reference @ METRIC.T, axis=1)
        candidate = np.flatnonzero((d >= START_DISTANCE[0]) & (d <= START_DISTANCE[1]))
        for start_index in rng.choice(candidate, size=3, replace=False):
            at = pool[start_index]
            for k in range(STEPS):
                at = geometry.project_step(at, model.velocity(coords.to_z(at), k / STEPS, goal) / STEPS)
            pred = surrogate.predict(at)
            frozen_outcomes.append({"task": task["id"], "start": int(start_index),
                                    "joint_pass_by_surrogate": bool(jointly_feasible(pred[None], task)[0])})
    errors = np.mean([r["abs_performance_error"] for r in results], axis=0)
    return {"online_solver_point_calls": 0, "validation_targets": len(results), "frozen_tasks_runs": len(frozen_outcomes),
            "frozen_tasks_pass_by_surrogate": sum(r["joint_pass_by_surrogate"] for r in frozen_outcomes),
            "station_mae_against_archived_validation_targets": errors.tolist(),
            "average_initial_surface_rms_to_validation_reference": float(np.mean([r["surface_rms_initial"] for r in results])),
            "average_final_surface_rms_to_validation_reference": float(np.mean([r["surface_rms_final"] for r in results])),
            "validation_cases": results, "frozen_cases": frozen_outcomes}


def save_context(path, coords, cond, geometry):
    save_npz(path, center=coords.center, std=coords.std, scales=coords.scales, transform=coords.transform,
             inverse=coords.inverse, y_mean=cond.mean, y_scale=cond.scale, feature_mean=cond.feature_mean,
             feature_scale=cond.feature_scale, geometry_feasible=geometry.feasible)


def load_context(path):
    coords = Coordinates.__new__(Coordinates)
    cond = Conditioning.__new__(Conditioning)
    with np.load(path) as f:
        for key in ("center", "std", "scales", "transform", "inverse"):
            setattr(coords, key, f[key])
        for key in ("mean", "scale", "feature_mean", "feature_scale"):
            setattr(cond, key, f[key if key.startswith("feature") else "y_" + key])
        return coords, cond, Geometry(coords.transform, f["geometry_feasible"])


def run():
    start = perf_counter()
    surrogate = frozen_surrogate()
    data = training_data()
    train_mask = data["split"] == "train"
    tune_mask, gate_mask = heldout_masks(data)
    atr, ytr = data["a"][train_mask], data["y"][train_mask]
    coords, cond = Coordinates(atr), Conditioning(ytr)
    geometry = Geometry(coords.transform, atr[np.argmax((atr[:, :8] - atr[:, 8:]).min(axis=1))])
    OUT.mkdir(exist_ok=True)
    save_context(OUT / "coordinates.npz", coords, cond, geometry)
    pool = random_pool(atr, coords, geometry, 2200, SEED + 10)
    tune_pool = random_pool(atr, coords, geometry, 850, SEED + 11)
    gate_pool = random_pool(atr, coords, geometry, 850, SEED + 12)
    train = pairing(data, train_mask, pool, coords, cond, 4, SEED + 13)
    tune = pairing(data, tune_mask, tune_pool, coords, cond, 5, SEED + 14)
    gate = pairing(data, gate_mask, gate_pool, coords, cond, 8, SEED + 15)
    print(f"Pairings frozen: {len(train.x)} train, {len(tune.x)} selection, {len(gate.x)} independent gate", flush=True)
    x = ridge_inputs(train.x).astype(float)
    xtx = x.T @ x
    xty = x.T @ train.v
    tune_x = ridge_inputs(tune.x)
    choices = [np.linalg.solve(xtx + reg * np.eye(len(xtx)), xty) for reg in (.1, 1., 8., 40.)]
    ridge = min(choices, key=lambda w: rmse(tune_x @ w, tune.v, coords.scales))
    response, targets = response_arrays(surrogate, coords, train)
    print(f"Frozen analytic response prepared after {perf_counter() - start:.1f}s", flush=True)
    models = [FlowNetwork(train.x.shape[1], SEED + 16, ridge) for _ in NAMES]
    best = [(np.inf, 0) for _ in models]
    epochs = []
    weight_v = (coords.scales / coords.scales.max())**.65
    rng = np.random.default_rng(SEED + 17)
    for epoch in range(EPOCHS):
        lr = .00125 * (.22 + .78 * .5 * (1. + np.cos(np.pi * epoch / EPOCHS)))
        permutation = rng.permutation(len(train.x))
        for batch in np.array_split(permutation, int(np.ceil(len(permutation) / 288))):
            x, y = train.x[batch], train.v[batch]
            jacobian = response[batch]
            for j, net in enumerate(models):
                predicted, h = net.forward(x, cache=True)
                delta = (predicted - y) * weight_v
                if j:
                    diff = np.einsum("boi,bi->bo", jacobian, predicted) - targets[batch]
                    delta += PHYS_WEIGHT * np.einsum("boi,bo->bi", jacobian, diff)
                net.backward(h, delta / len(batch), lr)
        metrics = [rmse(net.forward(tune.x), tune.v, coords.scales) for net in models]
        epochs.append(dict(zip(NAMES, metrics)))
        for j, (metric, net) in enumerate(zip(metrics, models)):
            if metric < best[j][0]:
                best[j] = (metric, epoch + 1)
                net.save(OUT / f"{NAMES[j]}.npz")
        if (epoch + 1) % 3 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1}/{EPOCHS}, validation selection {epochs[-1]}", flush=True)
    del response, targets
    prediction = {"zero": np.zeros_like(gate.v), "ridge": ridge_inputs(gate.x) @ ridge}
    selected_models = {name: FlowNetwork.load(OUT / f"{name}.npz") for name in NAMES}
    prediction.update({name: net.forward(gate.x) for name, net in selected_models.items()})
    errors = {name: squared_error(value, gate.v, coords.scales) for name, value in prediction.items()}
    scores = {name: float(np.sqrt(value.mean())) for name, value in errors.items()}
    gains = {name: {arm: clustered_gain(errors[name], errors[arm], gate.endpoint_families) for arm in ("zero", "ridge")}
             for name in NAMES}
    passed = all(gain["relative_rmse_reduction"] >= GATE_GAIN and gain["ci95_family_bootstrap"][0] > 0.
                 for arm in gains.values() for gain in arm.values())
    print(f"Velocity gate {passed}: {scores}", flush=True)
    # The four evaluation specifications are first read after checkpoint selection
    # and completion of the independent velocity comparison.
    checkpoints = {name: digest(OUT / f"{name}.npz") for name in NAMES}
    tasks = frozen_tasks()
    open_loop = {name: station_check(model, coords, geometry, cond, surrogate, data, gate_mask, gate_pool, tasks)
                 for name, model in selected_models.items()}
    audit = load_json(STAGE2 / "surrogate_audit.json")
    result = {"passed": passed, "gate_min_relative_gain": GATE_GAIN, "solver_point_calls": 0, "data_sha256": DATA_HASH,
              "tasks_sha256": TASK_HASH, "surrogate_sha256": SURROGATE_HASH,
              "stage_2_authorized_for_stage_3": True, "stage_2_direction_rates": audit["metrics"],
              "counts": {"train_endpoints": int(train_mask.sum()), "selection_endpoints": int(tune_mask.sum()),
                         "gate_endpoints": int(gate_mask.sum()), "gate_family_blocks": len(np.unique(gate.endpoint_families)),
                         "train_pairs": len(train.x), "selection_pairs": len(tune.x), "gate_pairs": len(gate.x)},
              "start_banks": {"train": len(pool), "selection": len(tune_pool), "gate": len(gate_pool)},
              "selection": dict(zip(NAMES, [{"rmse": v, "epoch": e} for v, e in best])), "epochs": epochs,
              "velocity_rmse_by_model": scores, "paired_relative_reductions": gains, "open_loop": open_loop,
              "task_specific_train_pairs": 0, "task_specific_selection_pairs": 0,
              "frozen_tasks_read_after_weight_selection_and_velocity_gate": True,
              "checkpoints_sha256": checkpoints, "seconds": perf_counter() - start}
    write_json(OUT / "gate_3.json", result)
    lines = ["# 阶段 3 多目标条件流匹配", "",
             "从高斯 CST 粗胚硬投影得到合法起点。两版流匹配共享真实终点、目标条件、随机起点、时间采样、网络结构和训练步数。"
             "校验家族与选权重家族分开，测试集未参与。训练、选权重和速度门禁仅使用从数据标注构造的通用目标。"
             "四组冻结工程任务在选定权重并核验速度后首次读入，只用于生成评测。", "",
             f"以 {len(train.x):,} 个配对时刻训练，按 {int(tune_mask.sum())} 个验证翼型选择权重，"
             f"独立门禁使用 {int(gate_mask.sum())} 个验证翼型和 {len(gate.x):,} 个配对时刻。", "",
             "物理监督版用冻结代理的解析雅可比，将 CST 速度映射为气动响应变化率。训练目标结合成对直线路径的局部响应"
             "与实测终点目标相对当前代理预测的偏差。两版网络均有 3 层 192 维 tanh 隐层及同一岭回归跳连。", "",
             "## 门禁 3", "", "各神经网络相对两个基线的速度 RMSE 都须下降至少 2%，"
             "且按终点家族重抽样所得的 95% 改善区间下界须大于零。RMSE 单位为弦长除以归一化生成时间。", "",
             "| 方法 | 速度 RMSE | 相对零速度 | 相对岭回归 |", "|---|---:|---:|---:|"]
    for name, score in scores.items():
        if name in gains:
            changes = [f"{gains[name][arm]['relative_rmse_reduction']:.1%}" for arm in ("zero", "ridge")]
        else:
            changes = ["—", "—"]
        lines.append(f"| {name} | {score:.6f} | {' | '.join(changes)} |")
    lines.extend(["", f"门禁 3 {'通过' if passed else '未通过，未启动冒烟对照'}。", "", "## 开环生成", "",
                  "各方法共用 24 个验证参考与相同随机起点，并以四组冻结任务另作 12 次生成。零在线性能求解。"
                  "冻结代理评估新生成翼型，验证参考性能来自既有标注。", "",
                  "| 方法 | 到验证参考的平均起点 RMS | 到验证参考的平均终点 RMS | 代理预测冻结任务联合达标 |",
                  "|---|---:|---:|---:|"])
    for name, row in open_loop.items():
        lines.append(f"| {name} | {row['average_initial_surface_rms_to_validation_reference']:.2%}c | "
                     f"{row['average_final_surface_rms_to_validation_reference']:.2%}c | "
                     f"{row['frozen_tasks_pass_by_surrogate']}／{row['frozen_tasks_runs']} |")
    (OUT / "stage_3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not passed:
        raise SystemExit(3)


if __name__ == "__main__":
    run()
