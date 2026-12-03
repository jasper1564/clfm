"""Prepare the official UIUC Selig-format archive for CST shape modelling.

Run: python prepare_uiuc.py [--archive raw/coord_seligFmt.zip]
No synthetic geometries are created. The original archive and extracted DATs remain
unchanged; every output can be regenerated from the archived bytes.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
URLS = [
    "https://m-selig.ae.illinois.edu/ads/archives/coord_seligFmt.zip",
    "https://m-selig.web.engr.illinois.edu/ads/archives/coord_seligFmt.zip",
]
N_COEFF = 8
GRID = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 201)))
FINGER_GRID = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 41)))


def download(archive: Path) -> str:
    if archive.exists() and zipfile.is_zipfile(archive):
        return "existing official archive"
    archive.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "UIUC-CST-research/1.0"})
            with urllib.request.urlopen(req, timeout=90) as response:
                archive.write_bytes(response.read())
            if not zipfile.is_zipfile(archive):
                raise ValueError("response is not a ZIP archive")
            return url
        except Exception as exc:
            archive.unlink(missing_ok=True)
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Official archive download failed: " + " | ".join(errors))


def parse_dat(raw: bytes):
    text = raw.decode("utf-8-sig", errors="replace").replace("\x1a", "")
    lines = text.splitlines()
    title = lines[0].strip() if lines else ""
    points, malformed, nonfinite = [], [], []
    for lineno, line in enumerate(lines[1:], 2):
        content = line.split("#", 1)[0].strip()
        if not content:
            continue
        fields = content.replace(",", " ").split()
        if len(fields) != 2:
            malformed.append(lineno)
            continue
        try:
            x, y = [float(v.replace("D", "E").replace("d", "e")) for v in fields]
        except ValueError:
            malformed.append(lineno)
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            nonfinite.append(lineno)
            continue
        points.append((x, y))
    return title, np.asarray(points, dtype=float).reshape(-1, 2), malformed, nonfinite


def dedup_adjacent(p: np.ndarray, tol=1e-8):
    if len(p) == 0:
        return p, 0
    keep = np.r_[True, np.max(np.abs(np.diff(p, axis=0)), axis=1) > tol]
    return p[keep], int(len(p) - np.count_nonzero(keep))


def monotone_surface(p: np.ndarray):
    """Average duplicate x stations, retaining their original chordwise order."""
    if np.any(np.diff(p[:, 0]) < -0.015):
        raise ValueError("surface_x_backtracking")
    order = np.argsort(p[:, 0], kind="stable")
    p = p[order]
    xx, yy = [], []
    for x, y in p:
        if xx and abs(x - xx[-1]) < 1e-7:
            yy[-1].append(float(y))
        else:
            xx.append(float(x))
            yy.append([float(y)])
    return np.asarray(xx), np.asarray([np.mean(v) for v in yy])


def normalize(p: np.ndarray):
    if len(p) < 26:
        raise ValueError("too_few_points")
    chord = float(np.ptp(p[:, 0]))
    if chord <= 1e-9:
        raise ValueError("zero_chord")
    le_i = int(np.argmin(p[:, 0]))
    if le_i < 12 or len(p) - le_i - 1 < 12:
        raise ValueError("incomplete_surface")
    le_y = float(p[le_i, 1])
    te_y = float(np.mean([p[0, 1], p[-1, 1]]))
    q = p.copy()
    q[:, 0] = (p[:, 0] - p[le_i, 0]) / chord
    q[:, 1] = (p[:, 1] - le_y - q[:, 0] * (te_y - le_y)) / chord
    a = q[:le_i + 1][::-1]
    b = q[le_i:]
    # Explicitly check both possible file orientations.
    if np.mean(a[:, 1]) < np.mean(b[:, 1]):
        a, b = b, a
    xu, yu = monotone_surface(a)
    xl, yl = monotone_surface(b)
    if min(len(xu), len(xl)) < 12 or max(xu[0], xl[0]) > 0.025:
        raise ValueError("insufficient_le_coverage")
    if min(xu[-1], xl[-1]) < 0.975:
        raise ValueError("insufficient_te_coverage")
    yui = np.interp(GRID, xu, yu)
    yli = np.interp(GRID, xl, yl)
    thickness = yui - yli
    if np.min(thickness[2:-2]) < -0.002:
        raise ValueError("crossed_surfaces")
    tmax = float(np.max(thickness))
    if not 0.02 <= tmax <= 0.40:
        raise ValueError("implausible_thickness")
    if abs(yu[-1] - yl[-1]) > 0.10:
        raise ValueError("excessive_te_gap")
    if max(np.max(np.abs(yui)), np.max(np.abs(yli))) > 0.35:
        raise ValueError("extreme_ordinate")
    return (xu, yu), (xl, yl), {"raw_chord": chord, "raw_le_y": le_y,
        "raw_te_mid_y": te_y, "max_thickness": tmax,
        "te_gap": float(yu[-1] - yl[-1]), "normalized_points": int(len(xu) + len(xl))}


def basis(x: np.ndarray):
    c = np.sqrt(np.clip(x, 0, 1)) * (1 - x)
    return np.column_stack([c * math.comb(7, k) * x**k * (1-x)**(7-k)
                            for k in range(N_COEFF)])


def fit_surface(x: np.ndarray, y: np.ndarray):
    # Separate trailing-edge ordinates allow finite and asymmetric TE gaps.
    te = float(y[-1])
    b = basis(x)
    # Ridge and curvature penalties keep sparse, clustered stations from
    # producing nearly singular coefficient vectors with tiny sample error.
    ridge = np.sqrt(len(x) * 1e-5) * np.eye(N_COEFF)
    smooth = np.sqrt(len(x) * 1e-4) * np.diff(np.eye(N_COEFF), n=2, axis=0)
    design = np.vstack((b, ridge, smooth))
    target = np.r_[y - te*x, np.zeros(N_COEFF + N_COEFF - 2)]
    coeff, *_ = np.linalg.lstsq(design, target, rcond=None)
    pred = b @ coeff + te*x
    return coeff, te, pred


def fit(u, l):
    xu, yu = u
    xl, yl = l
    cu, teu, pu = fit_surface(xu, yu)
    cl, tel, pl = fit_surface(xl, yl)
    residual = np.r_[pu-yu, pl-yl]
    rms = float(np.sqrt(np.mean(residual**2)))
    maxerr = float(np.max(np.abs(residual)))
    gu = basis(GRID) @ cu + teu*GRID
    gl = basis(GRID) @ cl + tel*GRID
    coverage = (GRID >= max(xu[0], xl[0])) & (GRID <= min(xu[-1], xl[-1]))
    gres = np.r_[gu[coverage] - np.interp(GRID[coverage], xu, yu),
                  gl[coverage] - np.interp(GRID[coverage], xl, yl)]
    grid_rmse = float(np.sqrt(np.mean(gres**2)))
    grid_max_abs = float(np.max(np.abs(gres)))
    if not np.all(np.isfinite(np.r_[cu, cl, rms, maxerr])):
        raise ValueError("nonfinite_fit")
    if np.max(np.abs(np.r_[cu, cl])) > 2:
        raise ValueError("unstable_cst_coefficients")
    if np.min((gu-gl)[2:-2]) < -0.002:
        raise ValueError("crossed_cst_surfaces")
    if rms > 0.010 or maxerr > 0.040:
        raise ValueError("poor_cst_fit")
    if grid_rmse > 0.010 or grid_max_abs > 0.040:
        raise ValueError("poor_grid_reconstruction")
    return {"cst_upper": cu.tolist(), "cst_lower": cl.tolist(),
        "te_upper": teu, "te_lower": tel,
        "fit_rmse": rms, "fit_max_abs": maxerr,
        "grid_rmse": grid_rmse, "grid_max_abs": grid_max_abs,
        "fit_rmse_upper": float(np.sqrt(np.mean((pu-yu)**2))),
        "fit_rmse_lower": float(np.sqrt(np.mean((pl-yl)**2)))}


def family_key(filename: str):
    stem = Path(filename).stem.lower()
    stem = re.sub(r"(?:[-_]?)(?:sm|smooth|mod|modified|rev\d*)$|[-_]v\d+$", "", stem)
    stem = re.sub(r"[-_](?:upper|lower|main|flap|slat)$", "", stem)
    # Same numbered design with suffix variants: e387 / e387sm, naca0012 / naca0012h.
    m = re.match(r"^([a-z]+[-_]?\d{2,6})[a-z]?$", stem)
    if m:
        stem = m.group(1)
    # A small set of clear series; do not merge all Eppler/Goettingen/NACA designs.
    for pattern in (r"^(ag)\d+", r"^(sd)\d+", r"^(mh)\d+", r"^(fx)[-_]?\d+",
                    r"^(naca\d{2})\d{2,3}[a-z]*$"):
        match = re.match(pattern, stem)
        if match:
            return "series:" + match.group(1)
    return "stem:" + stem


class DSU:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def group_and_split(rows, seed=20261108):
    n = len(rows)
    dsu = DSU(n)
    families = {}
    for i, row in enumerate(rows):
        key = family_key(row["filename"])
        if key in families:
            dsu.union(i, families[key])
        families[key] = i
    fingerprints = []
    for row in rows:
        u, l = row["surfaces"]
        fingerprints.append(np.r_[np.interp(FINGER_GRID, *u),
                                   np.interp(FINGER_GRID, *l)])
    fp = np.asarray(fingerprints)
    # Tight geometry match prevents long chains of merely similar airfoils.
    # Per-coordinate RMS <= 0.0005 chord, independent of names.
    pairs = cKDTree(fp).query_pairs(0.0005 * np.sqrt(fp.shape[1]), output_type="ndarray")
    for a, b in pairs:
        dsu.union(int(a), int(b))
    components = collections.defaultdict(list)
    for i in range(n):
        components[dsu.find(i)].append(i)
    groups = sorted(components.values(), key=lambda g: (-len(g), min(rows[i]["filename"] for i in g)))
    rng = np.random.default_rng(seed)
    # Seeded ties retain deterministic outputs while balancing profile counts.
    targets = {"train": 0.8*n, "val": 0.1*n, "test": 0.1*n}
    counts = {k: 0 for k in targets}
    split_groups = {k: 0 for k in targets}
    for g in groups:
        options = list(targets)
        rng.shuffle(options)
        choice = max(options, key=lambda k: (targets[k]-counts[k]) / targets[k])
        counts[choice] += len(g)
        split_groups[choice] += 1
        group_id = hashlib.sha256("|".join(sorted(rows[i]["filename"] for i in g)).encode()).hexdigest()[:12]
        for i in g:
            rows[i]["group_id"] = group_id
            rows[i]["split"] = choice
    return {"profile_counts": counts, "group_counts": split_groups,
            "near_duplicate_pairs": int(len(pairs)), "groups": len(groups)}


def quantiles(values):
    if not values:
        return {}
    return {str(q): float(np.quantile(values, q)) for q in (0, .5, .9, .95, .99, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT / "raw" / "coord_seligFmt.zip")
    args = parser.parse_args()
    archive = args.archive.resolve()
    source = download(archive)
    output = ROOT / "data"
    output.mkdir(parents=True, exist_ok=True)
    extracted = ROOT / "raw" / "dat"
    extracted.mkdir(parents=True, exist_ok=True)
    manifest, rows = [], []
    with zipfile.ZipFile(archive) as z:
        names = sorted(x for x in z.namelist() if x.lower().endswith(".dat"))
        for name in names:
            filename = Path(name).name
            raw = z.read(name)
            (extracted / filename).write_bytes(raw)
            title, p, malformed, nonfinite = parse_dat(raw)
            p, adjacent_duplicates = dedup_adjacent(p)
            item = {"filename": filename, "archive_member": name, "title": title,
                    "raw_sha256": hashlib.sha256(raw).hexdigest(),
                    "parsed_points": int(len(p)), "adjacent_duplicates_removed": adjacent_duplicates,
                    "malformed_lines": malformed, "nonfinite_lines": nonfinite,
                    "included": False, "reason": ""}
            try:
                if (re.search(r"(?:^|[-_])(flap|slat|main)(?:$|[-_])", Path(filename).stem.lower())
                        or re.search(r"\b(?:flap|slat|main) element\b", title.lower())):
                    raise ValueError("multi_element_component")
                if malformed or nonfinite:
                    raise ValueError("malformed_or_nonfinite_coordinate")
                u, l, geometry = normalize(p)
                item.update(geometry)
                item.update(fit(u, l))
                item["included"] = True
                item["reason"] = "included"
                rows.append({**item, "surfaces": (u, l)})
            except (ValueError, np.linalg.LinAlgError) as exc:
                item["reason"] = str(exc)
            manifest.append(item)
    split_stats = group_and_split(rows)
    included_by_name = {r["filename"]: r for r in rows}
    for item in manifest:
        if item["included"]:
            item["split"] = included_by_name[item["filename"]]["split"]
            item["group_id"] = included_by_name[item["filename"]]["group_id"]
    with (output / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for item in manifest:
            f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    fields = ["filename", "title", "split", "group_id", "max_thickness", "te_gap",
              "fit_rmse", "fit_max_abs", "grid_rmse", "grid_max_abs",
              "fit_rmse_upper", "fit_rmse_lower",
              "te_upper", "te_lower"] + [f"upper_{i}" for i in range(8)] + [f"lower_{i}" for i in range(8)]
    with (output / "cst_coefficients.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in sorted(rows, key=lambda v: v["filename"]):
            record = {k: r[k] for k in fields if k in r}
            record.update({f"upper_{i}": v for i, v in enumerate(r["cst_upper"])})
            record.update({f"lower_{i}": v for i, v in enumerate(r["cst_lower"])})
            writer.writerow(record)
    with (output / "cleaned_profiles.jsonl").open("w", encoding="utf-8") as f:
        for r in sorted(rows, key=lambda v: v["filename"]):
            u, l = r["surfaces"]
            record = {"filename": r["filename"], "title": r["title"],
                      "source_sha256": r["raw_sha256"], "split": r["split"],
                      "group_id": r["group_id"], "x": GRID.tolist(),
                      "upper_y": np.interp(GRID, *u).tolist(),
                      "lower_y": np.interp(GRID, *l).tolist()}
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    reasons = dict(collections.Counter(m["reason"] for m in manifest if not m["included"]))
    archive_ref = str(archive.relative_to(ROOT)) if archive.is_relative_to(ROOT) else str(archive)
    summary = {"source_archive": archive_ref, "source_url": URLS[0],
               "acquisition": source,
               "official_source_page": "https://m-selig.ae.illinois.edu/ads/coord_database.html",
               "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
               "archive_dat_files": len(names), "included": len(rows),
               "excluded": len(names)-len(rows), "exclusion_reasons": reasons,
               "split": split_stats,
               "rmse_quantiles": quantiles([r["fit_rmse"] for r in rows]),
               "max_abs_quantiles": quantiles([r["fit_max_abs"] for r in rows]),
               "grid_rmse_quantiles": quantiles([r["grid_rmse"] for r in rows]),
               "grid_max_abs_quantiles": quantiles([r["grid_max_abs"] for r in rows]),
               "worst_fit": sorted(({"filename": r["filename"], "rmse": r["fit_rmse"],
                                     "max_abs": r["fit_max_abs"]} for r in rows),
                                    key=lambda x: -x["rmse"])[:10]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
