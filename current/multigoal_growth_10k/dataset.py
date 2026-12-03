"""Resume independent three-point viscous labels and freeze a family-disjoint data set."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from airfoil_baseline import xfoil_solver
from airfoil_baseline.certified_geometry import A, B, closed_cst
from current.multigoal_growth_10k.geometry_pool import FAMILY_RMS, METRIC, OUT, SEED, SOURCES, save_npz
from current.multigoal_growth_10k.shared import CP_GRID, load_json, write_json


ALPHA = (2.5, 3., 3.5)
CONDITIONS = {"alpha_deg": ALPHA, "mach": .2, "reynolds": 1e6, "ncrit": 9., "panels": 79, "iterations": 200}
DIMENSIONS = [*(f"cl_{angle:g}" for angle in ALPHA), *(f"cd_{angle:g}" for angle in ALPHA), "cm_3",
              *(f"cp_upper_{i}" for i in range(len(CP_GRID))), *(f"cp_lower_{i}" for i in range(len(CP_GRID)))]
BATCH = 192
COUNT = 10000
SPEC = {**CONDITIONS, "cold_start_each_operating_point": True, "trailing_edge_gap_chord": 0., "timeout": 12.}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def interpolate_cp(path):
    points = xfoil_solver._cp_rows(path)
    if len(points) < 5:
        return None
    x = np.asarray([p["x"] for p in points])
    cp = np.asarray([p["cp"] for p in points])
    leading = int(np.argmin(x))
    results = []
    for band in (slice(None, leading + 1), slice(leading, None)):
        xs, idx = np.unique(x[band], return_index=True)
        if len(xs) < 3 or xs[0] > CP_GRID[0] or xs[-1] < CP_GRID[-1]:
            return None
        results.append(np.interp(CP_GRID, xs, cp[band][idx]))
    return np.concatenate(results)


def solve_point(cst, alpha, cp=False):
    params = {k: v for k, v in CONDITIONS.items() if k != "alpha_deg"}
    params.update(alpha_deg=alpha, timeout=SPEC["timeout"], retry_from_adjacent=False)
    if cp:
        with TemporaryDirectory(prefix="clfm10k_cp_") as folder:
            path = Path(folder)
            polar = xfoil_solver.solve(cst, output_dir=path, **params)
            surface = interpolate_cp(path / "cp.txt") if polar["status"] == "ok" else None
    else:
        polar = xfoil_solver.solve(cst, **params)
        surface = None
    if str(polar.get("reason", "")).startswith("Could not launch XFOIL"):
        raise RuntimeError(polar["reason"])
    if polar["status"] != "ok":
        return None, None, str(polar.get("reason", "no_polar"))
    if cp and surface is None:
        return None, None, "missing_or_incomplete_pressure_curve"
    return polar, surface, "ok"


def label_job(job):
    index, a = job
    cst = closed_cst(a)
    points = [solve_point(cst, alpha, cp=i == 1) for i, alpha in enumerate(ALPHA)]
    if any(p[0] is None for p in points):
        return index, np.full(len(DIMENSIONS), np.nan), [p[2] for p in points]
    values = [p[0] for p in points]
    y = np.r_[[r["cl"] for r in values], [r["cd"] for r in values], values[1]["cm"], points[1][1]]
    return index, y, ["ok"] * 3


def order_positions(sources):
    rng = np.random.default_rng(SEED + 2)
    uiuc = np.flatnonzero(sources == SOURCES[0])
    key, positions = [], []
    for s in SOURCES[1:]:
        indices = rng.permutation(np.flatnonzero(sources == s))
        positions.extend(indices.tolist())
        key.extend(((np.arange(len(indices)) + .5) / max(len(indices), 1)).tolist())
    merged = np.asarray(positions)[np.argsort(key, kind="stable")]
    return np.r_[uiuc, merged]


def group_split(family, sources):
    rng = np.random.default_rng(SEED + 3)
    totals = np.array([sum(sources == s) for s in SOURCES], dtype=float)
    group_ids, inv = np.unique(family, return_inverse=True)
    grouping = np.zeros((len(group_ids), len(SOURCES)), dtype=float)
    for j, source in enumerate(SOURCES):
        np.add.at(grouping[:, j], inv[sources == source], 1.)
    labels = np.full(len(group_ids), -1)
    fractions = np.array([.8, .1, .1])
    desired = fractions[:, None] * totals
    target_totals = fractions * len(family)
    held = np.zeros_like(desired)
    shuffled = rng.permutation(len(group_ids))
    sequence = shuffled[np.argsort(-grouping[shuffled].sum(axis=1), kind="stable")]
    for k in sequence:
        item = grouping[k]
        total = float(item.sum())
        filled = held.sum(axis=1)
        delta_counts = ((filled + total - target_totals)**2 - (filled - target_totals)**2) / target_totals
        delta_sources = np.sum(((held + item - desired)**2 - (held - desired)**2) / np.maximum(desired, 1.), axis=1)
        choice = int(np.argmin(2. * delta_counts + delta_sources))
        labels[k] = choice
        held[choice] += item
    return np.array(["train", "val", "test"])[labels[inv]]


def split_audit(a, sources, names, families, split):
    pairs = cKDTree(a @ METRIC.T).query_pairs(FAMILY_RMS, output_type="ndarray")
    if len(pairs) and np.any(split[pairs[:, 0]] != split[pairs[:, 1]]):
        raise RuntimeError("A cross-split geometry link escaped its partition")
    groups = {}
    for i, k in enumerate(families):
        if k in groups and groups[k][0] != split[i]:
            raise RuntimeError("A family escaped its partition")
        groups.setdefault(int(k), (split[i], set(), set()))[1].add(sources[i])
        groups[int(k)][2].add(names[i])
    count = {}
    for s in ("train", "val", "test"):
        held = [item for item in groups.values() if item[0] == s]
        count[s] = {"profiles": int(np.sum(split == s)), "families": len(held),
                    "source_counts": {source: int(np.sum((split == s) & (sources == source))) for source in SOURCES},
                    "actual_uiuc_families": sum(SOURCES[0] in row[1] for row in held),
                    "cross_source_families": sum(len(row[1]) > 1 for row in held)}
        if s != "train" and (count[s]["actual_uiuc_families"] == 0 or count[s]["cross_source_families"] == 0):
            raise RuntimeError(f"No held-out UIUC or mixed-source families in {s}")
    if np.any(a @ A.T < B - 1e-11):
        raise RuntimeError("A saved profile violated the Bernstein certificate")
    return count


def label(workers):
    path = OUT / "geometry_pool.npz"
    with np.load(path) as content:
        pool = {key: content[key] for key in content.files}
    directory = OUT / "label_chunks"
    directory.mkdir(exist_ok=True)
    config = {"geometry_sha256": digest(path), "solver_sha256": digest(xfoil_solver.DEFAULT_EXE),
              "condition_spec": SPEC, "requested_count": COUNT, "batch_size": BATCH}
    frozen_data, frozen_manifest = OUT / "dataset_10k.npz", OUT / "manifest.json"
    serializable_config = {**config, "condition_spec": {**SPEC, "alpha_deg": list(ALPHA)}}
    if frozen_manifest.exists():
        saved = load_json(frozen_manifest)
        if (not frozen_data.exists() or digest(frozen_data) != saved["dataset_sha256"] or
            any(saved[key] != value for key, value in serializable_config.items())):
            raise RuntimeError("The frozen dataset failed its checksum or configuration check")
        print("Verified existing immutable dataset", flush=True)
        return
    config_path = directory / "configuration.json"
    if config_path.is_file():
        if load_json(config_path) != serializable_config:
            raise RuntimeError("Label configuration changed since the first saved chunk")
    else:
        write_json(config_path, config)
    source = pool["source"]
    sequence = order_positions(source)
    pending_uiuc = int(sum(source == SOURCES[0]))
    completed, y_batches, scores, failures = [], [], 0, Counter()
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for offset in range(0, len(sequence), BATCH):
            idx = sequence[offset:offset + BATCH]
            cache = directory / f"{offset:06d}.npz"
            if cache.exists():
                with np.load(cache) as d:
                    if not np.array_equal(d["index"], idx):
                        raise RuntimeError(f"Saved chunk {cache.name} has a different processing order")
                    y, status = d["y"], d["status"]
            else:
                rows = list(executor.map(label_job, ((int(i), pool["a"][i]) for i in idx), chunksize=2))
                y = np.stack([r[1] for r in rows])
                status = np.asarray([r[2] for r in rows])
                save_npz(cache, index=idx, y=y, status=status)
            good = np.isfinite(y).all(axis=1)
            scores += int(good.sum())
            for j, angle in enumerate(ALPHA):
                failures[str(angle)] += int(np.sum(status[:, j] != "ok"))
            completed.append(idx[good])
            y_batches.append(y[good])
            attempts = offset + len(idx)
            print(f"{attempts} shapes attempted, {scores} complete, {attempts * 3} point solves, "
                  f"{perf_counter() - started:.0f}s", flush=True)
            if attempts >= pending_uiuc and scores >= COUNT:
                break
    if scores < COUNT:
        raise RuntimeError(f"Only {scores} complete profiles in the entire geometry pool")
    selected = np.concatenate(completed)[:COUNT]
    data = np.vstack(y_batches)[:COUNT]
    records = {k: value[selected] for k, value in pool.items()}
    split = group_split(records["family"], records["source"])
    audit = split_audit(records["a"], records["source"], records["family_name"], records["family"], split)
    save_npz(frozen_data, **records, y=data, split=split, cp_grid=CP_GRID, dimensions=np.asarray(DIMENSIONS))
    write_json(frozen_manifest, {**config, "retained": len(data), "complete_available": scores,
                                     "attempted_shapes": attempts, "offline_point_calls": attempts * 3,
                                     "failed_by_alpha": dict(failures), "partitions": audit,
                                     "dataset_sha256": digest(frozen_data),
                                     "output_definition": DIMENSIONS, "cp_grid": CP_GRID.tolist()})
    print(audit, flush=True)


def smoke(workers):
    with np.load(OUT / "geometry_pool.npz") as data:
        source, a = data["source"], data["a"]
    selection = np.concatenate([np.flatnonzero(source == s)[:3] for s in SOURCES])
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(label_job, ((int(i), a[i]) for i in selection)))
    ok = [float(np.isfinite(y).all()) for _, y, _ in rows]
    write_json(OUT / "label_smoke.json", {"checked": len(rows), "passed": int(sum(ok)), "solver_calls": len(rows) * 3,
                                        "condition_spec": SPEC, "results": [{"index": i, "source": str(source[i]), "status": st}
                                                                             for i, _, st in rows]})
    print(f"Label smoke: {int(sum(ok))}/{len(rows)} complete, exact closed trailing edge", flush=True)
    if not any(ok):
        raise RuntimeError("No smoke geometry produced a usable three-point label")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "label"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    (label if args.phase == "label" else smoke)(args.workers)
