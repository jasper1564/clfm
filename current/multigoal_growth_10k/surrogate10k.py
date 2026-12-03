"""Fit a differentiable, multi-condition airfoil response and freeze its weights."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from airfoil_baseline.primitives import Network
from current.multigoal_growth_10k.dataset import ALPHA, digest
from current.multigoal_growth_10k.geometry_pool import METRIC, SOURCES, save_npz
from current.multigoal_growth_10k.repartition import OUT as FROZEN
from current.multigoal_growth_10k.shared import load_json, write_json


OUT = FROZEN.parent / "stage_2"
SEED = 202611283
DATA_HASH = "ce7d25593da75d8ed5d38d8d48d8cbf73f6ff868bdd658a80285b1883af7f4c9"
TASK_HASH = "01dbd1a4f24b4e1bf8626ffeb2ce93ba35df9a223f2f429fb27c584f585e0a18"
BLOCKS = (slice(0, 3), slice(3, 6), slice(6, 7), slice(7, 31), slice(31, 55))


def training_data():
    data = FROZEN / "dataset_10k_repartitioned.npz"
    if digest(data) != DATA_HASH:
        raise RuntimeError("The locked repartition changed")
    with np.load(data) as frozen:
        split = frozen["split"]
        included = np.isin(split, ("train", "val"))
        selected = {name: frozen[name][included] for name in ("a", "y", "path", "source", "family", "allocation_block")}
    return {**selected, "split": split[included], "archive_index": np.flatnonzero(included)}


def frozen_tasks():
    tasks = FROZEN / "tasks.json"
    if digest(tasks) != TASK_HASH:
        raise RuntimeError("The locked engineering task definitions changed")
    return load_json(tasks)["tasks"]


def inputs():
    return training_data(), frozen_tasks()


def audit_indices(data):
    rng = np.random.default_rng(SEED)
    used, chosen = set(), []
    for source, quota in zip(SOURCES, (6, 6, 12, 6)):
        candidates = np.flatnonzero((data["split"] == "val") & (data["source"] == source))
        count = 0
        for i in rng.permutation(candidates):
            family = data["allocation_block"][i]
            if family in used:
                continue
            used.add(family)
            chosen.append(int(i))
            count += 1
            if count == quota:
                break
        if count != quota:
            raise RuntimeError(f"Too few independent validation families for {source}")
    return np.asarray(chosen)


class DifferentiableNetwork(Network):
    """Reuse the baseline network and allow a caller to supply the output gradient."""

    def backward(self, cache, dy, lr):
        x, h1, h2 = cache
        dh2 = (dy @ self.w[2].T) * (1 - h2**2)
        dh1 = (dh2 @ self.w[1].T) * (1 - h1**2)
        self.step += 1
        for i, (features, derivative) in enumerate(zip((x, h1, h2), (dh1, dh2, dy))):
            for p, g, m, v in ((self.w[i], features.T @ derivative, self.mw[i], self.vw[i]),
                               (self.b[i], derivative.sum(axis=0), self.mb[i], self.vb[i])):
                np.clip(g, -5., 5., out=g)
                m[:] = .9 * m + .1 * g
                v[:] = .999 * v + .001 * g**2
                p -= lr * (m / (1 - .9**self.step)) / (np.sqrt(v / (1 - .999**self.step)) + 1e-8)

    def jacobian(self, x):
        _, (_, h1, h2) = self.forward(x, cache=True)
        first = self.w[0] * (1 - h1**2)
        second = self.w[1] * (1 - h2**2)
        return (first @ second @ self.w[2]).T


def encode(values):
    result = values.copy()
    result[..., 3:6] = np.log(result[..., 3:6])
    return result


def decode(values):
    result = values.copy()
    result[..., 3:6] = np.exp(result[..., 3:6])
    return result


def quadratic(x, pairs):
    i, j = pairs
    return np.concatenate((np.ones((*x.shape[:-1], 1)), x, x[..., i] * x[..., j]), axis=-1)


@dataclass
class Surrogate10k:
    center: np.ndarray
    transform: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray
    linear: np.ndarray
    compact: int
    nets: list[DifferentiableNetwork]

    def standardized_input(self, a):
        return (a - self.center) @ self.transform

    @property
    def pairs(self):
        return np.triu_indices(self.compact)

    def encoded(self, a):
        x = self.standardized_input(a)
        mean = sum(net.forward(x) for net in self.nets) / len(self.nets)
        return (quadratic(x, self.pairs) @ self.linear + mean) * self.y_scale + self.y_mean

    def predict(self, a):
        return decode(self.encoded(a))

    def jacobian(self, a, physical=False):
        """Return exact (55, 16) derivative of the encoded or physical output."""
        x = self.standardized_input(a)
        i, j = self.pairs
        skip = self.linear[1:17].copy()
        weights = self.linear[17:]
        np.add.at(skip, i, weights * x[j, None])
        np.add.at(skip, j, weights * x[i, None])
        neural = sum(net.jacobian(x) for net in self.nets) / len(self.nets)
        derivative = self.y_scale[:, None] * ((skip.T + neural) @ self.transform.T)
        if physical:
            derivative[3:6] *= self.predict(a)[3:6, None]
        return derivative

    def save(self, path):
        params = {f"{name}{i}_{j}": w for j, net in enumerate(self.nets) for name in ("w", "b")
                  for i, w in enumerate(getattr(net, name))}
        save_npz(path, center=self.center, transform=self.transform, y_mean=self.y_mean, y_scale=self.y_scale,
                 linear=self.linear, compact=self.compact, count=len(self.nets), **params)

    @classmethod
    def load(cls, path):
        with np.load(path) as source:
            nets = []
            for j in range(int(source["count"])):
                net = DifferentiableNetwork(16, 55, np.random.default_rng(0), hidden=source[f"b0_{j}"].size)
                for name in ("w", "b"):
                    setattr(net, name, [source[f"{name}{i}_{j}"] for i in range(3)])
                nets.append(net)
            args = [source[name] for name in ("center", "transform", "y_mean", "y_scale", "linear")]
            return cls(*args, int(source["compact"]), nets)


def neighbors(a):
    coordinates = a @ METRIC.T
    distances, indices = cKDTree(coordinates).query(coordinates, k=9)
    return indices[:, 1:], np.clip(.0025 / distances[:, 1:], .25, 3.) ** 2


def fit_member(x, residual, xv, rv, train_neighbors, val_neighbors, group_weight, rng, secant, epochs):
    net = DifferentiableNetwork(16, 55, rng, hidden=128)
    closest, weights = train_neighbors
    v_indices, v_weights = val_neighbors
    validation_delta = rv[v_indices] - rv[:, None]
    best = (np.inf, 0, [], [])
    for epoch in range(epochs):
        lr = .0017 * (.20 + .80 * (1 + np.cos(np.pi * epoch / epochs)) / 2)
        for left in np.array_split(rng.permutation(len(x)), 40):
            draw = rng.integers(0, closest.shape[-1], len(left))
            right = closest[left, draw]
            batch = np.r_[left, right]
            pred, cache = net.forward(x[batch], cache=True)
            a, b = np.split(pred - residual[batch], 2)
            pair_error = secant * weights[left, draw, None] * (b - a)
            gradient = np.concatenate((a - pair_error, b + pair_error)) * (group_weight / len(left))
            net.backward(cache, gradient, lr)
        if (epoch + 1) % 4 == 0 or epoch + 1 == epochs:
            estimate = net.forward(xv)
            pair_error = estimate[v_indices] - estimate[:, None] - validation_delta
            score = np.mean((estimate - rv)**2 * group_weight) + .35 * np.mean(
                pair_error**2 * v_weights[..., None] * group_weight)
            if score < best[0]:
                best = (float(score), epoch + 1, [w.copy() for w in net.w], [b.copy() for b in net.b])
    net.w, net.b = best[2:]
    return net, {"secant_weight": secant, "epoch": best[1], "validation_score": best[0]}


def validation_errors(y, prediction):
    m = np.mean(np.abs(y - prediction), axis=0)
    return {"cl": m[:3].tolist(), "cd": m[3:6].tolist(), "log_cd": np.mean(np.abs(
            np.log(y[:, 3:6]) - np.log(prediction[:, 3:6])), axis=0).tolist(), "cm": float(m[6]),
            "cp_upper": float(m[7:31].mean()), "cp_lower": float(m[31:55].mean()), "cp_station_mae": m[7:].tolist()}


def train():
    data, _ = inputs()
    audit = audit_indices(data)
    train_mask = data["split"] == "train"
    val_mask = data["split"] == "val"
    weight_selection = val_mask.copy()
    weight_selection[audit] = False
    a, y = data["a"], data["y"]
    atr, aval = a[train_mask], a[weight_selection]
    center = atr.mean(axis=0)
    _, s, directions = np.linalg.svd((atr - center) @ METRIC.T, full_matrices=False)
    scales = np.maximum(s / np.sqrt(len(atr)), .00018)
    transform = METRIC.T @ (directions.T / scales)
    tr = encode(y[train_mask])
    mean, scale = tr.mean(axis=0), tr.std(axis=0)
    tr, val = (tr - mean) / scale, (encode(y[weight_selection]) - mean) / scale
    compact = 12
    x, xv = (atr - center) @ transform, (aval - center) @ transform
    pairs = np.triu_indices(compact)
    q, qv = quadratic(x, pairs), quadratic(xv, pairs)
    smooth = np.r_[0., np.full(16, 4.), np.full(len(pairs[0]), 36.)]
    linear = np.linalg.solve(q.T @ q + np.diag(smooth), q.T @ tr)
    group_weight = np.concatenate([np.full(p.stop - p.start, 55 / (5 * (p.stop - p.start))) for p in BLOCKS])
    model = Surrogate10k(center, transform, mean, scale, linear, compact, [])
    train_neighbors, val_neighbors = neighbors(atr), neighbors(aval)
    details = []
    for j, secant in enumerate((.30, .85, 1.6)):
        net, result = fit_member(x, tr - q @ linear, xv, val - qv @ linear, train_neighbors, val_neighbors,
                                 group_weight, np.random.default_rng(SEED + j + 1), secant, epochs=112)
        model.nets.append(net)
        details.append(result)
        print(f"Surrogate member {j + 1}: {result}", flush=True)
    output = OUT / "surrogate10k.npz"
    OUT.mkdir(exist_ok=True)
    model.save(output)
    model = Surrogate10k.load(output)
    probe = np.linalg.solve(METRIC, directions[0])
    dx = 1e-7
    check = max(float(np.max(np.abs(model.jacobian(z) @ probe -
                (model.encoded(z + dx * probe) - model.encoded(z - dx * probe)) / (2 * dx)))) for z in aval[:8])
    if check > 2e-4:
        raise RuntimeError(f"Analytic surrogate Jacobian failed its central difference check: {check}")
    result = {"dataset_sha256": DATA_HASH, "tasks_sha256": TASK_HASH, "checkpoint_sha256": digest(output),
              "train_n": len(atr), "val_n": int(val_mask.sum()), "weight_selection_val_n": len(aval),
              "audit_archive_indices": data["archive_index"][audit].tolist(), "members": details,
              "alpha_deg": ALPHA, "validation_mae": validation_errors(y[val_mask], model.predict(a[val_mask])),
              "reserved_audit_center_mae": validation_errors(y[audit], model.predict(a[audit])),
              "jacobian_max_error_against_surrogate_difference": check}
    write_json(OUT / "surrogate_fit.json", result)
    print(f"Surrogate checkpoint frozen. Validation MAE: {result['validation_mae']}", flush=True)


if __name__ == "__main__":
    train()
