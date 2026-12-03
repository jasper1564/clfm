"""Run XFOIL 6.99 on one CST airfoil at a fixed, quasi-steady condition.

Each call uses a fresh temporary directory/process. A polar row is accepted only
when XFOIL wrote it after the requested viscous operating point converged.
"""
from __future__ import annotations

import hashlib
import math
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .primitives import geometry

DEFAULT_EXE = Path(__file__).resolve().parent / "tools" / "xfoil.exe"
POLAR_COLUMNS = ("alpha_deg", "cl", "cd", "cdp", "cm", "top_xtr", "bot_xtr")


def coordinate_text(cst: list[float] | np.ndarray, n_side: int = 101) -> str:
    """XFOIL contour: upper TE -> LE -> lower TE, 201 nodes by default."""
    a = np.asarray(cst, dtype=float)
    if a.shape != (18,) or not np.isfinite(a).all():
        raise ValueError("Expected 18 finite CST coefficients (8 upper, 8 lower, 2 trailing-edge)")
    if n_side < 20 or 2 * n_side - 1 > 450:
        raise ValueError("n_side must be 20..225")
    x = (1 - np.cos(np.linspace(0, math.pi, n_side))) / 2
    yu, yl = geometry(a, x)
    if np.min(yu[1:-1] - yl[1:-1]) < -1e-6:
        raise ValueError("CST airfoil has crossing upper/lower surfaces")
    points = list(zip(x[::-1], yu[::-1])) + list(zip(x[1:], yl[1:]))
    return "CST trajectory state\n" + "".join(f"{xx:.10f} {yy:.10f}\n" for xx, yy in points)


def _polar_row(path: Path, alpha: float) -> dict[str, float]:
    if not path.exists():
        raise ValueError("XFOIL did not write a polar file (likely nonconvergence)")
    rows = []
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        parts = line.split()
        if len(parts) != 7:
            continue
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            continue
        if np.isfinite(nums).all():
            rows.append(nums)
    matched = [r for r in rows if abs(r[0] - alpha) <= 0.001]
    if len(matched) != 1:
        raise ValueError(f"Expected one polar row at alpha={alpha}, found {len(matched)}")
    result = dict(zip(POLAR_COLUMNS, matched[0]))
    if result["cd"] <= 0 or result["cdp"] < 0:
        raise ValueError("XFOIL returned nonphysical drag values")
    return result


def _cp_rows(path: Path) -> list[dict[str, float]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            x, y, cp = map(float, parts)
        except ValueError:
            continue
        if all(math.isfinite(z) for z in (x, y, cp)):
            rows.append({"x": x, "y": y, "cp": cp})
    return rows


def solve(cst: list[float] | np.ndarray, *, exe: Path = DEFAULT_EXE,
          mach: float = .2, reynolds: float = 1e6, alpha_deg: float = 3.,
          ncrit: float = 9., iterations: int = 200, timeout: float = 45.,
          output_dir: Path | None = None, panels: int | None = None,
          retry_from_adjacent: bool = True) -> dict:
    """Return status and coefficients; retain input, polar, Cp and log when requested."""
    exe = Path(exe).resolve()
    if not exe.is_file():
        raise FileNotFoundError(f"XFOIL executable not found: {exe}")
    if not (0 <= mach < 1 and reynolds > 0 and -20 < alpha_deg < 20
            and ncrit > 0 and iterations >= 1 and timeout > 0):
        raise ValueError("Invalid XFOIL operating condition")
    if panels is not None and not 60 <= panels <= 260:
        raise ValueError("Panel sensitivity checks support 60–260 panels")
    coordinates = coordinate_text(cst)
    geom_sha = hashlib.sha256(coordinates.encode("ascii")).hexdigest()
    result: dict = {"status": "failed", "reason": None, "geometry_sha256": geom_sha,
                    "process_attempts": 1,
                    "condition": {"mach": mach, "reynolds": reynolds,
                                  "alpha_deg": alpha_deg, "ncrit": ncrit,
                                  "iterations": iterations}}
    if panels is not None:
        result["condition"]["panels"] = panels
    # XFOIL's older Windows build expects simple ASCII names and working paths.
    with tempfile.TemporaryDirectory(prefix="xfoil_", dir=None) as tmp:
        work = Path(tmp)
        saved_work = work
        (work / "airfoil.dat").write_text(coordinates, encoding="ascii")
        paneling = "PANE\n" if panels is None else f"PPAR\nN {panels}\n\n\nPANE\n"
        commands = (f"PLOP\nG F\n\nLOAD airfoil.dat\n{paneling}OPER\n"
                    f"VISC {reynolds:.9g}\nMACH {mach:.9g}\n"
                    f"VPAR\nN {ncrit:.9g}\n\nITER {iterations}\n"
                    f"PACC\npolar.txt\n\nALFA {alpha_deg:.9g}\n"
                    "CPWR\ncp.txt\n\nQUIT\n")
        (work / "input.txt").write_text(commands, encoding="ascii")
        try:
            run = subprocess.run([str(exe)], input=commands, text=True, cwd=work,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 encoding="latin-1", errors="replace", timeout=timeout,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            log = run.stdout or ""
            result["returncode"] = run.returncode
            try:
                polar = _polar_row(work / "polar.txt", alpha_deg)
                if run.returncode != 0:
                    raise ValueError(f"XFOIL exit code {run.returncode}")
                result.update(polar)
                result["status"] = "ok"
                result["solver_strategy"] = "direct"
                result["cp_count"] = len(_cp_rows(work / "cp.txt"))
                if result["cp_count"] == 0:
                    result["cp_note"] = "Cp file was not written"
            except ValueError as exc:
                result["reason"] = str(exc)
            # A direct viscous solve can stall at one angle while convergence
            # from a nearby angle succeeds. Keep both logs and use only an
            # actual converged polar row at the requested alpha.
            if retry_from_adjacent and result["status"] != "ok" and run.returncode == 0:
                retry = work / "retry_from_above"
                retry.mkdir()
                (retry / "airfoil.dat").write_text(coordinates, encoding="ascii")
                warm_alpha = alpha_deg + 1 if alpha_deg <= 18 else alpha_deg - 1
                retry_commands = commands.replace(f"ALFA {alpha_deg:.9g}\n",
                                                   f"ALFA {warm_alpha:.9g}\nALFA {alpha_deg:.9g}\n")
                (retry / "input.txt").write_text(retry_commands, encoding="ascii")
                try:
                    result["process_attempts"] += 1
                    retry_run = subprocess.run([str(exe)], input=retry_commands, text=True,
                                               cwd=retry, stdout=subprocess.PIPE,
                                               stderr=subprocess.STDOUT, encoding="latin-1",
                                               errors="replace", timeout=timeout,
                                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    log += "\n\n===== RETRY FROM ADJACENT ALPHA =====\n" + (retry_run.stdout or "")
                    polar = _polar_row(retry / "polar.txt", alpha_deg)
                    if retry_run.returncode != 0:
                        raise ValueError(f"XFOIL retry exit code {retry_run.returncode}")
                    result.update(polar)
                    result["status"] = "ok"
                    result["reason"] = None
                    result["solver_strategy"] = "adjacent_alpha_then_target"
                    result["cp_count"] = len(_cp_rows(retry / "cp.txt"))
                    saved_work = retry
                except (ValueError, subprocess.TimeoutExpired) as exc:
                    result["retry_reason"] = str(exc)
            if re.search(r"Convergence failed", log, re.I):
                result["warning"] = "Intermediate boundary-layer iterations reported failures; final polar row was still written" if result["status"] == "ok" else "Boundary-layer convergence failed"
        except subprocess.TimeoutExpired as exc:
            log = (exc.stdout or b"").decode("latin-1", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            result["reason"] = f"XFOIL timed out after {timeout} seconds"
        except OSError as exc:
            log = ""
            result["reason"] = f"Could not launch XFOIL: {exc}"
        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            for name in ("airfoil.dat", "input.txt", "polar.txt", "cp.txt"):
                (output_dir / name).unlink(missing_ok=True)
                source = saved_work / name
                if source.is_file():
                    (output_dir / name).write_bytes(source.read_bytes())
            (output_dir / "xfoil.log").write_text(log, encoding="utf-8")
    return result
