"""Generate one airfoil with independently measured feedback at every integration step."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from airfoil_baseline import xfoil_solver
from airfoil_baseline.certified_geometry import closed_cst
from current.multigoal_growth_10k import unified_clfm as clfm
from current.multigoal_growth_10k.dataset import ALPHA, CONDITIONS, CP_GRID, DIMENSIONS, SPEC


INCOMPLETE_PRESSURE = "missing_or_incomplete_pressure_curve"


def _pressure_values(path):
    """Interpolate each surface only within the chord interval covered by its data."""
    rows = xfoil_solver._cp_rows(path)
    sides = np.full((2, len(CP_GRID)), np.nan)
    if rows:
        x = np.array([row["x"] for row in rows])
        cp = np.array([row["cp"] for row in rows])
        nose = int(x.argmin())
        for side, band in zip(sides, (slice(None, nose+1), slice(nose, None))):
            stations, indices = np.unique(x[band], return_index=True)
            if len(stations) >= 3:
                side[:] = np.interp(CP_GRID, stations, cp[band][indices], left=np.nan, right=np.nan)
    return sides.ravel()


def measure_operating_points(job):
    index, shape = job
    cst = closed_cst(shape)
    values = np.full(len(DIMENSIONS), np.nan)
    status = []
    settings = {key: value for key, value in CONDITIONS.items() if key != "alpha_deg"}
    with TemporaryDirectory(prefix="clfm_feedback_") as directory:
        for i, alpha in enumerate(ALPHA):
            design_point = alpha == 3.
            polar = xfoil_solver.solve(cst, alpha_deg=alpha, **settings, timeout=SPEC["timeout"],
                                       retry_from_adjacent=False, output_dir=directory if design_point else None)
            if polar["status"] != "ok":
                reason = str(polar.get("reason") or "no_polar")
                if reason.startswith("Could not launch XFOIL"):
                    raise RuntimeError(reason)
                status.append(reason)
                continue
            values[i], values[len(ALPHA)+i] = polar["cl"], polar["cd"]
            if design_point:
                values[6] = polar["cm"]
                values[7:] = _pressure_values(Path(directory) / "cp.txt")
                if not np.isfinite(values[7:]).all():
                    status.append(INCOMPLETE_PRESSURE)
                    continue
            status.append("ok")
    return index, values, status


class _Measurements:
    def __init__(self, solver):
        self.solver = solver
        self.events = []

    def query(self, shape, step, kind="step_eval"):
        # Only refinement trials may use an earlier measurement of the same shape.
        if kind == "trial":
            for index in reversed(range(len(self.events))):
                event = self.events[index]
                if clfm.surface_rms(shape - event["cst"]) <= clfm.REUSE_TOL:
                    return event, False, index

        _, values, status = self.solver((step, shape))
        values = np.array(values, dtype=float, copy=True)
        if values.shape != (len(DIMENSIONS),) or len(status) != len(ALPHA):
            raise ValueError("Expected one 55-component measurement and three operating-point statuses")
        for i, (alpha, reason) in enumerate(zip(ALPHA, status)):
            if reason == "ok" or (alpha == 3. and reason == INCOMPLETE_PRESSURE):
                continue
            values[i] = values[len(ALPHA)+i] = np.nan
            if alpha == 3.:
                values[6:] = np.nan
        complete = np.isfinite(values).all() and all(item == "ok" for item in status)
        event = {"kind": kind, "step": step, "cst": shape.tolist(), "point_status": status,
                 "values": values.tolist() if complete else None}
        if not complete and np.isfinite(values).any():
            event["partial_values"] = [float(v) if np.isfinite(v) else None for v in values]
        index = len(self.events)
        self.events.append(event)
        return event, True, index


class _ResponseEstimate:
    """Use current measurements as the intercept and fill only missing outputs."""

    def __init__(self):
        self.last_complete = None

    def update(self, shape, event, truth, prediction):
        if truth is not None:
            self.last_complete = shape, truth - prediction
            return truth
        if self.last_complete is not None:
            origin, bias = self.last_complete
            distance = clfm.surface_rms(shape - origin) / clfm.SURROGATE_BIAS_RADIUS
            prediction = prediction + np.exp(-distance**2) * bias
        if "partial_values" in event:
            observed = np.asarray(event["partial_values"], dtype=float)
            return np.where(np.isfinite(observed), observed, prediction)
        return prediction


def weighted_drag(values):
    """Engineering drag objective in physical CD units, across the three angles."""
    drag = values[3:6]
    return float(clfm.MEAN_MIX * np.mean(drag) + clfm.WORST_MIX * np.max(drag))


def _refinement_rejection(observed, current_drag, task):
    if observed is None:
        return "nonconvergence"
    if not clfm.is_feasible(observed, task):
        return "outside_hard_constraints"
    if weighted_drag(observed) > current_drag + clfm.DRAG_ALLOWANCE:
        return "drag_worsened"
    return None


def _refine(a, candidate, current, task, step, time, measurements, pool, models):
    current_drag = weighted_drag(current)
    trials = []
    for scale in clfm.VERIFY_SCALES:
        point = candidate if scale == 1. else a + scale * (candidate - a)
        point = clfm.certified_point(point, models.geometry, 0.)
        event, fresh, index = measurements.query(point, step, "trial")
        reason = _refinement_rejection(clfm.values(event), current_drag, task)
        added = reason is not None and pool.add(index, time, event, models.surrogate, trial=True)
        trials.append({"scale": scale, "cst": point.tolist(), "query_index": index, "fresh": fresh,
                       "rejected_reason": reason, "observation_added": added})
        if reason is None:
            return point, trials
    return a, trials


def generate(case, task, *, models=None, steps=100, solver=measure_operating_points):
    """Grow a frozen case for its assigned task and return the trajectory and solver events."""
    shape = np.asarray(case["a"], dtype=float)
    if case["task"] != task["id"] or shape.shape != (16,) or not clfm.valid(shape):
        raise ValueError("Expected a certified 16-coefficient start assigned to this task")
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if models is None:
        root = Path(__file__).resolve().parent
        training = root / "stage_3_unseen_tasks"
        models = clfm.load_models(training / "coordinates.npz", root / "stage_2/surrogate10k.npz",
                                  training / "cfm_phys.npz")
    measurements = _Measurements(solver)
    goal = models.condition.task(task)
    pool = clfm.ObservationPool()
    response = _ResponseEstimate()
    path, trace = [shape], []
    previous = None
    delta, dt = clfm.INITIAL_DELTA, 1. / steps
    for k in range(steps):
        a, time = path[-1], k / steps
        event, fresh, index = measurements.query(a, k)
        truth = clfm.values(event)
        feasible = clfm.is_feasible(truth, task)
        stage = clfm.AFTER if feasible else clfm.BEFORE
        frozen = models.surrogate.jacobian(a, physical=True)
        estimate = response.update(a, event, truth, models.surrogate.predict(a))
        if truth is not None:
            pool.add(index, time, event, models.surrogate, frozen)

        delta, error, frozen_error, update = clfm.update_radius(delta, previous, a, truth, task, stage)
        radius = min(clfm.MAX_VELOCITY_RADIUS, delta/dt)
        jacobian, pairs, trial_pairs = pool.fit(a, time, frozen)
        nominal = models.flow.velocity(models.coords.to_z(a), time, goal)
        velocity, alpha, slack, fallback = clfm.solve_velocity(
            a, estimate, jacobian, task, models.geometry, nominal, dt, time, radius, feasible)
        proposed = a + (dt*velocity) @ models.geometry.inverse
        candidate = clfm.certified_point(proposed, models.geometry, dt*models.geometry.scale*clfm.QP_TOL)
        used_delta = delta
        after, trials = candidate, []
        if feasible:
            after, trials = _refine(a, candidate, truth, task, k, time, measurements, pool, models)
            if trials[-1]["rejected_reason"] is not None:
                delta, update = max(clfm.MIN_DELTA_POST, clfm.SHRINK*delta), "rejected_shrink"
        trace.append({"step": k, "time": time, "query_index": index, "fresh": fresh, "step_converged": truth is not None,
                      "real_joint_pass": feasible, "real_violation": clfm.violation(truth, task) if truth is not None else None,
                      "prediction_error": error, "frozen_prediction_error": frozen_error,
                      "delta": used_delta, "delta_next": delta, "radius": radius, "radius_update": update,
                      "alpha": alpha, "active_rows": len(slack), "slack_l2": float(np.linalg.norm(slack)),
                      "qp_fallback": fallback, "nominal_velocity": nominal.tolist(), "qp_velocity": velocity.tolist(),
                      "candidate": candidate.tolist(), "trial_checks": trials, "observation_pairs": pairs,
                      "trial_pairs": trial_pairs, "stay": clfm.surface_rms(after-a) <= clfm.REUSE_TOL})
        path.append(after)
        previous = clfm.Forecast(a, truth, jacobian, frozen, feasible)

    final, _, _ = measurements.query(path[-1], steps, "final")
    y = clfm.values(final)
    endpoint = clfm.terminal_metrics(y, task)
    endpoint["weighted_cd"] = weighted_drag(y) if y is not None else None
    stage = clfm.AFTER if endpoint["joint_pass"] else clfm.BEFORE
    _, error, frozen_error, _ = clfm.update_radius(delta, previous, path[-1], y, task, stage)
    first = next((s["step"] for s in trace if s["real_joint_pass"]), steps if endpoint["joint_pass"] else None)
    return endpoint | {"case": case["id"], "task": task["id"], "steps": steps, "path": np.asarray(path).tolist(),
                       "trace": trace, "final_values": final["values"], "first_real_pass_step": first,
                       "terminal_prediction_error": error, "terminal_frozen_prediction_error": frozen_error,
                       "point_calls": len(ALPHA)*len(measurements.events), "events": measurements.events}
