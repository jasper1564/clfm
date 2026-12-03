"""Construct an isolated closed-CST pool and partition physical families as units."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial import cKDTree

from airfoil_baseline.certified_geometry import A, B, certificate
from airfoil_baseline.primitives import cst_basis
from current.multigoal_growth_10k.shared import SPAR_AREA, SPAR_THICKNESS, write_json
from uiuc_cst.prepare_uiuc import DSU, dedup_adjacent, family_key, normalize, parse_dat


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SEED = 20261202
DEDUP_RMS = .00035
FAMILY_RMS = .00055
SOURCES = ("interpolated_uiuc", "supercritical_airfoil", "cst_gen", "naca_gen")
RESERVES = {"supercritical_airfoil": 3300, "cst_gen": 9200, "naca_gen": 3700}
GRID = (1. - np.cos(np.linspace(0., np.pi, 201))) / 2.
SHAPE = cst_basis(GRID)
FINGER = cst_basis((1. - np.cos(np.linspace(0., np.pi, 81))) / 2.)
METRIC = np.linalg.qr(np.block([[FINGER, np.zeros_like(FINGER)], [np.zeros_like(FINGER), FINGER]]) /
                     np.sqrt(2 * len(FINGER)), mode="reduced")[1]
SPAR_X = np.linspace(.2, .55, 91)
SPAR = cst_basis(SPAR_X)
CURVATURE = np.diff(np.eye(8), n=2, axis=0)
FIT = np.linalg.solve(SHAPE.T @ SHAPE + 4e-5 * np.eye(8) + 2e-4 * (CURVATURE.T @ CURVATURE), SHAPE.T)


def save_npz(destination, **values):
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(destination)


def samples(path):
    try:
        xy = np.loadtxt(path, dtype=float, ndmin=2)
    except ValueError:
        _, xy, _, _ = parse_dat(b"coordinates\n" + path.read_bytes())
    if xy.shape[1] != 2 or len(xy) < 25 or not np.isfinite(xy).all():
        raise ValueError("invalid_coordinate_file")
    # The corpus mostly contains monotone, interpolated TE-LE-TE contours. Use the
    # existing general normalizer for files with duplicated or nonmonotone stations.
    first = int(np.argmin(xy[:, 0]))
    lower_x, upper_x = xy[first:, 0], xy[:first + 1, 0][::-1]
    if (min(len(lower_x), len(upper_x)) >= 13 and np.all(np.diff(lower_x) > 0) and
        np.all(np.diff(upper_x) > 0) and abs(xy[first, 0]) < .005 and
        min(lower_x[-1], upper_x[-1]) > .99 and max(lower_x[-1], upper_x[-1]) < 1.01):
        p = xy.copy()
        chord = float(np.ptp(p[:, 0]))
        p[:, 0] = (p[:, 0] - p[first, 0]) / chord
        p[:, 1] = (p[:, 1] - p[first, 1] - p[:, 0] * ((p[0, 1] + p[-1, 1]) / 2. - p[first, 1])) / chord
        a, b = p[:first + 1][::-1], p[first:]
        u, l = (a, b) if a[:, 1].mean() >= b[:, 1].mean() else (b, a)
        return np.interp(GRID, u[:, 0], u[:, 1]), np.interp(GRID, l[:, 0], l[:, 1])
    xy, _ = dedup_adjacent(xy)
    u, l, _ = normalize(xy)
    return np.interp(GRID, *u), np.interp(GRID, *l)


def fitted(path):
    upper, lower = samples(path)
    if np.min((upper - lower)[2:-2]) < -.002:
        raise ValueError("crossed_raw_surfaces")
    uc, lc = FIT @ upper, FIT @ lower
    coefficient = np.r_[uc, lc]
    residual = np.r_[SHAPE @ uc - upper, SHAPE @ lc - lower]
    rms = float(np.sqrt(np.mean(residual**2)))
    if rms > .010 or np.max(np.abs(residual)) > .040 or np.max(np.abs(coefficient)) > 2.:
        raise ValueError("poor_closed_cst_fit")
    if not certificate(coefficient)[0]:
        raise ValueError("bernstein_thickness")
    spar = SPAR @ (uc - lc)
    if spar.min() < SPAR_THICKNESS:
        raise ValueError("spar_thickness")
    if np.trapezoid(spar, SPAR_X) < SPAR_AREA:
        raise ValueError("spar_area")
    return coefficient, rms


def source_family(source, file, a):
    if source in ("interpolated_uiuc", "cst_gen"):
        parent = re.sub(r"_cst_\d+$", "", file.stem, flags=re.IGNORECASE)
        return "uiuc:" + family_key(parent)
    if source == "supercritical_airfoil":
        return "supercritical_recipe:" + file.stem.split("_")[0].lower()
    # NACA filenames store a serial rather than the section's digit code. Group
    # generated thickness variants by a coarse fingerprint of the camber line.
    camber = cst_basis(np.array([.18, .35, .55, .75])) @ ((a[:8] + a[8:]) / 2)
    return "naca_camber:" + ",".join(str(x) for x in np.round(camber / .003).astype(int))


def fit_job(file):
    try:
        state, error = fitted(file)
        return state, error, None
    except (ValueError, OSError, np.linalg.LinAlgError) as exc:
        return None, None, str(exc) if isinstance(exc, ValueError) else type(exc).__name__


def collect(workers):
    rng = np.random.default_rng(SEED)
    metadata, coefficients, fit_errors, counts = [], [], [], {}
    cache_dir = OUT / "fit_chunks"
    cache_dir.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for source in SOURCES:
            files = sorted((ROOT / "airfoil" / source).glob("*.dat"))
            if not files:
                raise FileNotFoundError(ROOT / "airfoil" / source)
            if source != "interpolated_uiuc":
                rng.shuffle(files)
            cache = cache_dir / f"{source}.npz"
            if cache.exists():
                with np.load(cache) as data:
                    accepted, fitted_errors, names = data["a"], data["fit_rms"], data["metadata"]
                    statistics = json.loads(data["statistics"].item())
            else:
                statistics = Counter(total=len(files), inspected=0, geometry_pass=0)
                accepted, fitted_errors, names = [], [], []
                stop_at = RESERVES.get(source, len(files))
                for offset in range(0, len(files), 512):
                    batch = files[offset:offset + 512]
                    ordered = sorted(batch)
                    results = dict(zip(ordered, executor.map(fit_job, ordered, chunksize=10)))
                    for file in batch:
                        statistics["inspected"] += 1
                        state, error, fail = results[file]
                        if fail is not None:
                            statistics[fail] += 1
                            continue
                        accepted.append(state)
                        fitted_errors.append(error)
                        names.append((file.relative_to(ROOT).as_posix(), source, source_family(source, file, state)))
                        statistics["geometry_pass"] += 1
                        if statistics["geometry_pass"] >= stop_at:
                            break
                    if statistics["geometry_pass"] >= stop_at:
                        break
                save_npz(cache, a=np.asarray(accepted), fit_rms=np.asarray(fitted_errors), metadata=np.asarray(names),
                         statistics=json.dumps(dict(statistics), ensure_ascii=False))
            coefficients.extend(accepted)
            fit_errors.extend(fitted_errors)
            metadata.extend(names)
            counts[source] = dict(statistics)
            print(source, statistics["inspected"], statistics["geometry_pass"], flush=True)
    return np.asarray(coefficients), np.asarray(fit_errors), metadata, counts


def families(a, metadata):
    fp = a @ METRIC.T
    duplicate_pairs = cKDTree(fp).query_pairs(DEDUP_RMS, output_type="ndarray")
    groups = DSU(len(a))
    canonical = {}
    for i, (_, _, family) in enumerate(metadata):
        if family in canonical:
            groups.union(i, canonical[family])
        canonical[family] = i
    family_pairs = cKDTree(fp).query_pairs(FAMILY_RMS, output_type="ndarray")
    for first, second in family_pairs:
        groups.union(int(first), int(second))
    # Prefer actual measured-source UIUC geometry, then a seeded diverse order,
    # and only suppress neighbors of retained geometries.
    start = np.array([row[1] == "interpolated_uiuc" for row in metadata])
    rng = np.random.default_rng(SEED + 1)
    sequence = np.r_[np.flatnonzero(start), rng.permutation(np.flatnonzero(~start))]
    neighbors = defaultdict(list)
    for first, second in duplicate_pairs:
        neighbors[int(first)].append(int(second))
        neighbors[int(second)].append(int(first))
    blocked = np.zeros(len(a), dtype=bool)
    surviving = []
    for i in sequence:
        if blocked[i]:
            continue
        surviving.append(i)
        blocked[neighbors[int(i)]] = True
    surviving = np.asarray(surviving, dtype=int)
    family_ids = np.asarray([groups.find(int(i)) for i in surviving])
    return surviving, family_ids, {"duplicates_removed": len(a) - len(surviving), "duplicate_pairs": len(duplicate_pairs),
                                   "cross_family_distance_links": len(family_pairs)}


def prepare(workers):
    if len(B) != 29 or A.shape != (29, 16):
        raise RuntimeError("Unexpected Bernstein certificate dimension")
    a, error, metadata, counts = collect(workers)
    idx, family, audit = families(a, metadata)
    labels = np.asarray(metadata)[idx]
    ids, sizes = np.unique(family, return_counts=True)
    max_size = int(max(sizes, default=0))
    audit.update(candidate_count=len(idx), groups=len(ids), largest_group=max_size,
                 usable_by_source=dict(Counter(labels[:, 1])), scanned_sources=counts,
                 dedup_surface_rms=DEDUP_RMS, geometry_cluster_surface_rms=FAMILY_RMS, seed=SEED,
                 spar_thickness=SPAR_THICKNESS, spar_area=SPAR_AREA, bernstein_rows=len(B))
    save_npz(OUT / "geometry_pool.npz", a=a[idx], path=labels[:, 0], source=labels[:, 1], family_name=labels[:, 2],
             family=family, fit_rms=error[idx])
    write_json(OUT / "geometry_audit.json", audit)
    print(audit, flush=True)
    if len(idx) < 10000:
        raise RuntimeError("The geometric pool has fewer than 10,000 valid unique profiles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    prepare(args.workers)
