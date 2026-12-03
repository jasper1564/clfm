"""Unified closed-loop flow matching on the frozen CST and aerodynamic interfaces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, least_squares, linprog, minimize
from scipy.sparse import csr_matrix
from scipy.special import softmax

from current.multigoal_growth_10k.conditional_growth import FlowNetwork, load_context
from current.multigoal_growth_10k.dataset import ALPHA, label_job
from current.multigoal_growth_10k.geometry_pool import METRIC
from current.multigoal_growth_10k.growth_geometry import LIMITS, ROWS, bernstein_margins, valid
from current.multigoal_growth_10k.repartition import requirements
from current.multigoal_growth_10k.surrogate10k import Surrogate10k
from current.multigoal_growth_10k.task_gate import CP_GRID, pressure_features


MARGIN = .15
ALPHA_CAP, ALPHA_NUMERATOR, ALPHA_OFFSET = 12., 4., .15
DRAG_SCALE, WORST_TEMPERATURE = .0005, .20
MEAN_MIX, WORST_MIX = .60, .40
CURVE_RMS_WEIGHT = .50
INITIAL_DELTA, MIN_DELTA_PRE, MIN_DELTA_POST, MAX_DELTA = .08, .025, .005, .25
EXPAND, SHRINK, MAX_VELOCITY_RADIUS = 1.4, .6, 4.
ERROR_FLOOR, GOOD_ERROR, PROGRESS_ERROR, BAD_ERROR, PROGRESS = .05, .45, .75, .85, .05
WINDOW, SPANS, TIME_DECAY, DISTANCE_DECAY, RIDGE, ROW_CAP = .20, (.08, .16), .06, .006, .01, 1.
SURROGATE_BIAS_RADIUS, REUSE_TOL = .004, 1e-10
VERIFY_SCALES, DRAG_ALLOWANCE = (1., .5, .25), 1e-5
QP_TOL, QP_FTOL, QP_ITERATIONS, SEED_TOL = 1e-8, 1e-13, 300, 1e-10
QP_RECOVERY_ITERATIONS = 10 * QP_ITERATIONS
FRONT = np.flatnonzero(CP_GRID <= .25)
REAR, MIDDLE = (CP_GRID >= .55) & (CP_GRID <= .85), (CP_GRID >= .32) & (CP_GRID <= .52)
RECOVERY = REAR / REAR.sum() - MIDDLE / MIDDLE.sum()


@dataclass(frozen=True)
class Stage:
    beta: float
    gamma_drag: float
    rho_block: float
    min_delta: float


BEFORE = Stage(1., 0., 800., MIN_DELTA_PRE)
AFTER = Stage(.25, 2.5, 1600., MIN_DELTA_POST)


@dataclass(frozen=True)
class Arm:
    steps: int
    online_j: bool = True
    flow: bool = True


@dataclass(frozen=True)
class Models:
    coords: object
    condition: object
    geometry: object
    surrogate: Surrogate10k
    flow: FlowNetwork


def load_models(coordinates, surrogate, flow):
    coords, condition, geometry = load_context(coordinates)
    return Models(coords, condition, geometry, Surrogate10k.load(surrogate), FlowNetwork.load(flow))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def surface_rms(step):
    return float(np.linalg.norm(step @ METRIC.T))


def values(event):
    return None if event["values"] is None else np.asarray(event["values"])


def is_feasible(y, task):
    return y is not None and all(bool(x[0]) for x in requirements(y[None], task).values())


def terminal_metrics(y, task):
    status = {k: False for k in ("lift", "drag", "moment", "pressure")}
    metrics = dict.fromkeys(("mean_cd", "worst_cd", "cp_rms", "feature_rms", "cm_error"))
    if y is not None:
        pressure = y[7:] if task["mode"] == "curve" else pressure_features(y)
        pressure_key = "cp_rms" if task["mode"] == "curve" else "feature_rms"
        status = {k: bool(x[0]) for k, x in requirements(y[None], task).items()}
        metrics.update(mean_cd=float(y[3:6].mean()), worst_cd=float(y[3:6].max()),
                       cm_error=float(abs(y[6] - task["cm_target"])))
        metrics[pressure_key] = rms(pressure - task["cp_target"])
    return metrics | {"solver_converged": y is not None, "joint_pass": all(status.values()), "checks": status}


class Ledger:
    """Reuse only this trajectory's measured geometries, with a fresh terminal event."""

    def __init__(self, initial, prefix=()):
        self.initial = initial
        self.initial_vector = np.asarray(initial["cst"]) @ METRIC.T
        self.prefix = prefix
        self.events = []
        self.vectors = []

    def query(self, a, step, kind="step_eval"):
        vector = a @ METRIC.T
        if kind != "final":
            if np.linalg.norm(vector-self.initial_vector) <= REUSE_TOL:
                return self.initial, False, -1
            if self.vectors:
                close = np.flatnonzero(np.linalg.norm(np.asarray(self.vectors)-vector, axis=1) <= REUSE_TOL)
                if len(close):
                    index = int(close[-1])
                    return self.events[index], False, index
        index = len(self.events)
        if index < len(self.prefix):
            event = self.prefix[index]
            if (event["step"], event["kind"]) != (step, kind) or not np.array_equal(a, event["cst"]):
                raise RuntimeError(f"Saved ledger diverged at step {step}")
        else:
            _, y, status = label_job((step, a))
            event = {"step": step, "kind": kind, "cst": a.tolist(), "point_status": status,
                     "values": y.tolist() if np.isfinite(y).all() else None}
        self.events.append(event)
        self.vectors.append(vector)
        return event, True, index


def aerodynamic_rows(y, jacobian, task):
    """Return normalized gaps, directional derivatives and physical block IDs."""
    if task["mode"] == "curve":
        p, p_j = y[7:], jacobian[7:]
        tolerance = task["cp_point_cap"]
    else:
        weights = np.zeros((4, len(y)-7))
        weights[0, FRONT[np.argmin(y[7+FRONT])]] = 1.
        weights[1, len(CP_GRID)+FRONT] = 1./len(FRONT)
        weights[2, :len(CP_GRID)] = weights[3, len(CP_GRID):] = RECOVERY
        p, p_j = weights @ y[7:], weights @ jacobian[7:]
        tolerance = task["cp_half_width"]

    lift = (y[:3]-task["cl_target"]) / task["cl_half_width"]
    drag = (y[3:6]-task["cd_cap"]) / DRAG_SCALE
    moment = (y[6:7]-task["cm_target"]) / task["cm_half_width"]
    cp = (p-task["cp_target"]) / tolerance
    lift_j, drag_j = jacobian[:3]/task["cl_half_width"], jacobian[3:6]/DRAG_SCALE
    moment_j, cp_j = jacobian[6:7]/task["cm_half_width"], p_j/tolerance
    gaps = np.r_[lift-1., -lift-1., drag, moment-1., -moment-1., cp-1., -cp-1.]
    rates = np.vstack((lift_j, -lift_j, drag_j, moment_j, -moment_j, cp_j, -cp_j))
    blocks = np.repeat(np.arange(4), (2*len(lift), len(drag), 2*len(moment), 2*len(cp)))
    if task["mode"] == "curve":
        cp = (p-task["cp_target"]) / task["cp_rms"]
        error = rms(cp)
        rms_rate = cp @ (p_j/task["cp_rms"]) / (len(cp)*error) if error > 1e-12 else np.zeros(rates.shape[1])
        gaps, rates, blocks = np.r_[gaps, error-1.], np.vstack((rates, rms_rate)), np.r_[blocks, 3]
    return gaps, rates, blocks


def slack_weights(blocks, curve):
    counts = np.bincount(blocks, minlength=4)
    weights = 1./counts[blocks]
    if curve:
        weights[blocks == 3] = (1.-CURVE_RMS_WEIGHT)/(counts[3]-1)
        weights[-1] = CURVE_RMS_WEIGHT
    return weights


def normalized_gaps(y, task):
    return aerodynamic_rows(y, np.empty((len(y), 0)), task)[0]


def violation(y, task):
    """Task-wise violation used in the trust-radius update."""
    pressure = y[7:] if task["mode"] == "curve" else pressure_features(y)
    error = np.abs(pressure-task["cp_target"])
    tol = task["cp_point_cap"] if task["mode"] == "curve" else task["cp_half_width"]
    gaps = (np.abs(y[:3]-task["cl_target"])/task["cl_half_width"]-1., (y[3:6]-task["cd_cap"])/DRAG_SCALE,
            np.atleast_1d(abs(y[6]-task["cm_target"])/task["cm_half_width"]-1.), error/tol-1.)
    curve = 2.*max(0., rms(error)/task["cp_rms"]-1.)**2 if task["mode"] == "curve" else 0.
    return float(curve + sum((b.clip(0.)**2).mean()+max(0., b.max())**2 for b in gaps))


@dataclass(frozen=True)
class Observation:
    time: float
    shape: np.ndarray
    values: np.ndarray
    jacobian: np.ndarray
    trial: bool


class ObservationPool:
    def __init__(self):
        self.observations = {}

    def add(self, index, time, event, surrogate, jacobian=None, *, trial=False):
        y = values(event)
        if index in self.observations or y is None:
            return False
        shape = np.asarray(event["cst"])
        j0 = surrogate.jacobian(shape, physical=True) if jacobian is None else jacobian
        self.observations[index] = Observation(time, shape, y, j0, trial)
        return True

    def fit(self, shape, time, frozen):
        recent = [o for o in self.observations.values() if time-o.time <= WINDOW+1e-12]
        pairs = []
        for end, later in enumerate(recent[1:], 1):
            earlier = {end-1}
            for span in SPANS:
                index = next((i for i in range(end-1, -1, -1) if recent[i].time <= later.time-span+1e-12), None)
                if index is not None:
                    earlier.add(index)
            pairs.extend((recent[i], later) for i in sorted(earlier))
        pairs = [(left, right) for left, right in pairs if surface_rms(right.shape-left.shape) > REUSE_TOL]
        if not pairs:
            return frozen, 0, 0
        steps = np.stack([right.shape-left.shape for left, right in pairs])
        surface = steps @ METRIC.T
        scale = np.linalg.norm(surface, axis=1).max()
        design = surface/scale
        residual = np.stack([right.values-left.values-left.jacobian @ step for (left, right), step in zip(pairs, steps)])
        distances = np.array([max(surface_rms(left.shape-shape), surface_rms(right.shape-shape)) for left, right in pairs])
        age = np.array([max(0., time-right.time) for _, right in pairs])
        weighted = design.T * np.exp(-(distances/DISTANCE_DECAY)**2-age/TIME_DECAY)
        fit = np.linalg.solve(weighted @ design + RIDGE*np.eye(len(shape)), weighted @ residual).T @ METRIC / scale
        relative = np.linalg.norm(fit, axis=1)/np.maximum(np.linalg.norm(frozen, axis=1), 1e-6)
        fit *= np.minimum(1., ROW_CAP/np.maximum(relative, 1e-30))[:, None]
        return frozen+fit, len(pairs), sum(left.trial or right.trial for left, right in pairs)


@dataclass(frozen=True)
class Forecast:
    shape: np.ndarray
    measured: np.ndarray | None
    jacobian: np.ndarray
    frozen: np.ndarray
    feasible: bool


def update_radius(delta, previous, a, y, task, stage):
    delta = max(delta, stage.min_delta)
    if previous is None:
        return delta, None, None, "initial"
    if y is None:
        return max(stage.min_delta, SHRINK*delta), None, None, "unconverged"
    step = a-previous.shape
    origin = previous.measured
    if origin is None or surface_rms(step) <= REUSE_TOL:
        return delta, None, None, "no_comparable_move"
    observed = normalized_gaps(y, task)
    denominator = max(ERROR_FLOOR, rms(observed-normalized_gaps(origin, task)))
    error = rms(normalized_gaps(origin+previous.jacobian @ step, task)-observed)/denominator
    frozen_error = rms(normalized_gaps(origin+previous.frozen @ step, task)-observed)/denominator
    old, new = violation(origin, task), violation(y, task)
    progress = not previous.feasible and old > 0. and new <= (1.-PROGRESS)*old and error <= PROGRESS_ERROR
    if error <= GOOD_ERROR or progress:
        return min(MAX_DELTA, EXPAND*delta), error, frozen_error, "expand"
    if error >= BAD_ERROR and new >= old:
        return max(stage.min_delta, SHRINK*delta), error, frozen_error, "shrink"
    return delta, error, frozen_error, "keep"


def closing_rate(time):
    return min(ALPHA_CAP, ALPHA_NUMERATOR/(1.-time+ALPHA_OFFSET))


def solve_velocity(a, y, j, task, geometry, nominal, dt, time, radius, feasible):
    stage = AFTER if feasible else BEFORE
    center = np.zeros_like(nominal) if feasible else nominal
    bounds = Bounds(center-radius, center+radius)
    alpha = closing_rate(time)
    j_z = j @ geometry.inverse.T
    gaps, rates, blocks = aerodynamic_rows(y, j_z, task)
    upper = -alpha*(gaps+MARGIN)
    penalties = stage.rho_block * slack_weights(blocks, task["mode"] == "curve")
    drag = j_z[3:6]/DRAG_SCALE
    drag_rate = MEAN_MIX*drag.mean(axis=0) + WORST_MIX*(softmax(y[3:6]/(DRAG_SCALE*WORST_TEMPERATURE)) @ drag)
    drag_rate *= stage.gamma_drag
    normalization = stage.beta + penalties @ np.sum(rates**2, axis=1)
    geo_lower = (LIMITS-ROWS @ a)/(geometry.scale*dt)
    geometry_constraint = LinearConstraint(geometry.rows, geo_lower, np.inf)

    def objective(v):
        offset = v-nominal
        shortfall = np.maximum(rates @ v-upper, 0.)
        cost = .5*stage.beta*(offset @ offset) + drag_rate @ offset + .5*penalties @ (shortfall**2)
        grad = stage.beta*offset + drag_rate + (penalties*shortfall) @ rates
        return cost/normalization, grad/normalization

    def usable(v):
        return (np.isfinite(v).all() and np.min(geometry.rows @ v-geo_lower) >= -QP_TOL
                and np.max(np.abs(v-center)) <= radius+QP_TOL)

    seed = np.clip(np.zeros_like(nominal), bounds.lb, bounds.ub)
    if np.min(geometry.rows @ seed-geo_lower) < -SEED_TOL:
        seed_fit = linprog(np.zeros(len(nominal)), A_ub=-geometry.rows, b_ub=-geo_lower,
                           bounds=list(zip(bounds.lb, bounds.ub)), method="highs",
                           options={"primal_feasibility_tolerance": SEED_TOL})
        if not seed_fit.success or not usable(seed_fit.x):
            raise RuntimeError(f"Geometry and velocity box are incompatible at t={time:.5f}")
        seed = seed_fit.x
    solution = minimize(objective, seed, jac=True, method="SLSQP", bounds=bounds,
                        constraints=[geometry_constraint], options={"ftol": QP_FTOL, "maxiter": QP_ITERATIONS})
    fallback = not solution.success or not usable(solution.x)
    if fallback:
        first_fit = solution

        def curvature(v):
            active = (rates @ v-upper) > 0.
            rows = rates[active]
            return (stage.beta*np.eye(len(v)) + rows.T @ (penalties[active, None]*rows))/normalization

        solution = minimize(objective, seed, jac=True, hess=curvature, method="trust-constr", bounds=bounds,
                            constraints=[LinearConstraint(csr_matrix(geometry.rows), geo_lower, np.inf)],
                            options={"gtol": SEED_TOL, "barrier_tol": SEED_TOL, "maxiter": QP_ITERATIONS})
        if not solution.success or not usable(solution.x):
            # A half-space is redundant when even its worst corner in the box is feasible.
            box_minimum = geometry.rows @ center - radius*np.abs(geometry.rows).sum(axis=1)
            essential = box_minimum < geo_lower
            starts = (seed, first_fit.x, solution.x)
            start = min((v for v in starts if usable(v)), key=lambda v: objective(v)[0])
            if np.any(essential):
                inequalities = LinearConstraint(geometry.rows[essential], geo_lower[essential], np.inf)
                solution = minimize(objective, start, jac=True, method="SLSQP", bounds=bounds,
                                    constraints=[inequalities], options={"ftol": QP_FTOL, "maxiter": QP_RECOVERY_ITERATIONS})
            else:
                solution = minimize(objective, start, jac=True, method="TNC", bounds=bounds,
                                    options={"gtol": SEED_TOL, "ftol": QP_FTOL, "maxfun": QP_RECOVERY_ITERATIONS})
                if not solution.success or not usable(solution.x):
                    start = min((v for v in (start, solution.x) if usable(v)), key=lambda v: objective(v)[0])
                    # Complete the square in the drag term for a box-constrained least-squares solve.
                    target = nominal-drag_rate/stage.beta
                    prior_scale = np.sqrt(stage.beta/normalization)
                    slack_scale = np.sqrt(penalties/normalization)

                    def residual(v):
                        return np.r_[prior_scale*(v-target), slack_scale*np.maximum(rates @ v-upper, 0.)]

                    def residual_jacobian(v):
                        return np.vstack((prior_scale*np.eye(len(v)),
                                          (slack_scale*((rates @ v-upper) > 0.))[:, None]*rates))

                    solution = least_squares(residual, np.clip(start, bounds.lb, bounds.ub), jac=residual_jacobian,
                                             bounds=(bounds.lb, bounds.ub), ftol=None, xtol=QP_FTOL, gtol=SEED_TOL,
                                             x_scale="jac", max_nfev=QP_RECOVERY_ITERATIONS)
                    gradient = objective(solution.x)[1]
                    corner = np.where(gradient >= 0., bounds.lb, bounds.ub)
                    # Convex linearization certifies a lower bound on the true box minimum.
                    if gradient @ (solution.x-corner) > QP_TOL:
                        raise RuntimeError(f"Uncertified box objective at t={time:.5f}")
        if not solution.success or not usable(solution.x):
            raise RuntimeError(f"Velocity QP failed at t={time:.5f}: {solution.message}")
    shortfall = np.maximum(rates @ solution.x-upper, 0.)
    return solution.x, alpha, shortfall, fallback


def certified_point(proposed, geometry, numerical_residual):
    if valid(proposed):
        return proposed
    margins = ROWS @ proposed-LIMITS
    thickness = bernstein_margins(proposed)
    margins[:len(thickness)] = thickness
    uncertainty = 64*np.finfo(float).eps*(np.abs(ROWS) @ np.abs(proposed) + np.abs(LIMITS))
    if np.any(margins < -uncertainty-numerical_residual):
        raise RuntimeError("Velocity proposal violated the certified geometry beyond numerical tolerance")
    crossed = margins < 0.
    anchor_clearance = ROWS @ geometry.feasible-LIMITS
    if np.any(anchor_clearance <= 0.):
        raise RuntimeError("Frozen coordinate system lacks a strict geometry anchor")
    fraction = np.max((uncertainty[crossed]-margins[crossed])/(anchor_clearance[crossed]-margins[crossed]))
    repaired = proposed + fraction*(geometry.feasible-proposed)
    if not valid(repaired):
        raise RuntimeError("Rounding a QP boundary point into the geometry set failed")
    return repaired


def rejection(y, current, task):
    if y is None:
        return "nonconvergence"
    if not is_feasible(y, task):
        return "outside_hard_constraints"
    if y[3:6].mean() > current[3:6].mean()+DRAG_ALLOWANCE:
        return "drag_worsened"
    return None


def verify_candidate(a, candidate, current, task, step, time, ledger, pool, model):
    trials = []
    for scale in VERIFY_SCALES:
        point = candidate if scale == 1. else a+scale*(candidate-a)
        point = certified_point(point, model.geometry, 0.)
        event, fresh, index = ledger.query(point, step, "trial")
        reason = rejection(values(event), current, task)
        added = pool is not None and reason is not None and pool.add(index, time, event, model.surrogate, trial=True)
        trials.append({"scale": scale, "cst": point.tolist(), "query_index": index, "fresh": fresh,
                       "rejected_reason": reason, "observation_added": added})
        if reason is None:
            return point, trials
    return a, trials


def integrate(case, task, arm, model, ledger):
    dt = 1./arm.steps
    pool = ObservationPool() if arm.online_j else None
    goal = model.condition.task(task) if arm.flow else None
    path, trace = [np.asarray(case["a"])], []
    latest = previous = None
    delta = INITIAL_DELTA
    for k in range(arm.steps):
        time, a = k/arm.steps, path[-1]
        event, fresh, index = ledger.query(a, k)
        truth = values(event)
        feasible = is_feasible(truth, task)
        stage = AFTER if feasible else BEFORE
        j0 = model.surrogate.jacobian(a, physical=True)
        prediction = model.surrogate.predict(a)
        if truth is not None:
            latest = (a, truth-prediction)
            if pool is not None:
                pool.add(index, time, event, model.surrogate, j0)
        estimate = truth if truth is not None else prediction
        if truth is None and latest is not None:
            estimate = estimate + np.exp(-(surface_rms(a-latest[0])/SURROGATE_BIAS_RADIUS)**2)*latest[1]
        delta, error, frozen_error, update = update_radius(delta, previous, a, truth, task, stage)
        radius = min(MAX_VELOCITY_RADIUS, delta/dt)
        j, pairs, trial_pairs = pool.fit(a, time, j0) if pool is not None else (j0, 0, 0)
        nominal = model.flow.velocity(model.coords.to_z(a), time, goal) if arm.flow else np.zeros_like(a)
        velocity, alpha, slack, fallback = solve_velocity(a, estimate, j, task, model.geometry, nominal, dt, time, radius, feasible)
        proposed = a + (dt*velocity) @ model.geometry.inverse
        candidate = certified_point(proposed, model.geometry, dt*model.geometry.scale*QP_TOL)
        used_delta = delta
        if feasible:
            after, trials = verify_candidate(a, candidate, truth, task, k, time, ledger, pool, model)
            if trials[-1]["rejected_reason"] is not None:
                delta, update = max(MIN_DELTA_POST, SHRINK*delta), "rejected_shrink"
        else:
            after, trials = candidate, []
        trace.append({"step": k, "time": time, "query_index": index, "fresh": fresh, "step_converged": truth is not None,
                      "real_joint_pass": feasible, "real_violation": violation(truth, task) if truth is not None else None,
                      "prediction_error": error, "frozen_prediction_error": frozen_error,
                      "delta": used_delta, "delta_next": delta, "radius": radius, "radius_update": update,
                      "alpha": alpha, "active_rows": len(slack), "slack_l2": float(np.linalg.norm(slack)),
                      "qp_fallback": fallback, "nominal_velocity": nominal.tolist(), "qp_velocity": velocity.tolist(),
                      "candidate": candidate.tolist(), "trial_checks": trials, "observation_pairs": pairs,
                      "trial_pairs": trial_pairs, "stay": surface_rms(after-a) <= REUSE_TOL})
        path.append(after)
        previous = Forecast(a, truth, j, j0, feasible)
    final, _, _ = ledger.query(path[-1], arm.steps, "final")
    y = values(final)
    _, error, frozen_error, _ = update_radius(delta, previous, path[-1], y, task, AFTER if is_feasible(y, task) else BEFORE)
    endpoint = terminal_metrics(y, task)
    first = next((s["step"] for s in trace if s["real_joint_pass"]), arm.steps if endpoint["joint_pass"] else None)
    return endpoint | {"case": case["id"], "task": task["id"], "steps": arm.steps, "path": np.asarray(path).tolist(),
                       "trace": trace, "final_values": final["values"], "first_real_pass_step": first,
                       "terminal_prediction_error": error, "terminal_frozen_prediction_error": frozen_error,
                       "point_calls": len(ALPHA)*len(ledger.events)}


def audit(case, task, arm, row, events, model):
    path, trace = np.asarray(row["path"]), row["trace"]
    n, dt = arm.steps, 1./arm.steps
    if ((row["case"], row["task"], row["steps"]) != (case["id"], task["id"], n)
            or len(trace) != n or path.shape != (n+1, 16) or not np.array_equal(path[0], case["a"])
            or not all(valid(p) for p in path)):
        raise RuntimeError("Trajectory identity, length or geometry audit failed")
    if not events or (events[-1]["kind"], events[-1]["step"]) != ("final", n):
        raise RuntimeError("Missing independent terminal evaluation")
    terminal = events[-1]
    if (not np.array_equal(terminal["cst"], path[-1]) or row["point_calls"] != len(ALPHA)*len(events)
            or row["final_values"] != terminal["values"]
            or any(row[k] != v for k, v in terminal_metrics(values(terminal), task).items())):
        raise RuntimeError("Independent terminal evaluation or point count audit failed")
    for event in events:
        vector = values(event)
        if (len(event["point_status"]) != len(ALPHA) or not valid(np.asarray(event["cst"]))
                or (vector is not None and (vector.shape != (55,) or not np.isfinite(vector).all()))):
            raise RuntimeError("Invalid measured geometry or aerodynamic values")

    initial = case["initial"]
    used = [np.asarray(initial["cst"]) @ METRIC.T]
    cursor = 0
    observations = set()

    def check_event(index, point, fresh, kind, step):
        nonlocal cursor
        if not -1 <= index < len(events)-1:
            raise RuntimeError("Online event index out of bounds")
        event = initial if index == -1 else events[index]
        if fresh:
            vector = point @ METRIC.T
            if (index != cursor or (event["kind"], event["step"]) != (kind, step)
                    or not np.array_equal(point, event["cst"])
                    or np.min(np.linalg.norm(np.asarray(used)-vector, axis=1)) <= REUSE_TOL):
                raise RuntimeError("Fresh event chronology or duplicate geometry audit failed")
            used.append(vector)
            cursor += 1
        elif index >= cursor or surface_rms(point-np.asarray(event["cst"])) > REUSE_TOL+1e-15:
            raise RuntimeError("Reused measurement does not belong to this geometry")
        return values(event)

    air_rows = len(normalized_gaps(np.zeros(55), task))
    for k, step in enumerate(trace):
        a, after = path[k:k+2]
        index = step["query_index"]
        y = check_event(index, a, step["fresh"], "step_eval", k)
        feasible = is_feasible(y, task)
        stage = AFTER if feasible else BEFORE
        nominal, v = (np.asarray(step[key]) for key in ("nominal_velocity", "qp_velocity"))
        center = np.zeros_like(nominal) if feasible else nominal
        radius, delta = step["radius"], step["delta"]
        actual = ((after-a) @ model.coords.transform)/dt
        candidate = np.asarray(step["candidate"])
        proposed = a + (dt*v) @ model.geometry.inverse
        if (step["step"] != k or step["time"] != k/n or step["step_converged"] != (y is not None)
                or step["real_joint_pass"] != feasible or step["alpha"] != closing_rate(k/n) or step["active_rows"] != air_rows
                or not stage.min_delta <= delta <= MAX_DELTA or radius != min(MAX_VELOCITY_RADIUS, delta/dt)
                or not np.isfinite(v).all() or not np.isfinite(nominal).all() or (not arm.flow and np.any(nominal))
                or np.max(np.abs(v-center)) > radius+QP_TOL or np.max(np.abs(actual-center)) > radius+QP_TOL
                or not np.array_equal(candidate, certified_point(proposed, model.geometry, dt*model.geometry.scale*QP_TOL))
                or (not arm.online_j and (step["observation_pairs"] or step["trial_pairs"]
                                         or step["prediction_error"] != step["frozen_prediction_error"]))
                or step["stay"] != (surface_rms(after-a) <= REUSE_TOL)):
            raise RuntimeError(f"Velocity, feedback or certificate audit failed at step {k}")
        if y is not None and arm.online_j:
            observations.add(index)

        trials = step["trial_checks"]
        if bool(trials) != feasible or tuple(p["scale"] for p in trials) != VERIFY_SCALES[:len(trials)]:
            raise RuntimeError("Refinement trial scales audit failed")
        accepted = None
        for p in trials:
            if accepted is not None:
                raise RuntimeError("Refinement continued after acceptance")
            point = certified_point(candidate if p["scale"] == 1. else a+p["scale"]*(candidate-a), model.geometry, 0.)
            if not np.array_equal(point, p["cst"]):
                raise RuntimeError("Refinement candidate is not on the proposed segment")
            result = check_event(p["query_index"], point, p["fresh"], "trial", k)
            reason = rejection(result, y, task)
            index = p["query_index"]
            added = arm.online_j and result is not None and reason is not None and index not in observations
            if reason != p["rejected_reason"] or added != p["observation_added"]:
                raise RuntimeError("Refinement acceptance or observation audit failed")
            if added:
                observations.add(index)
            if reason is None:
                accepted = point
        rejected = feasible and accepted is None
        expected = candidate if not feasible else a if rejected else accepted
        expected_delta = max(MIN_DELTA_POST, SHRINK*delta) if rejected else delta
        if (not np.array_equal(after, expected) or (rejected and len(trials) != len(VERIFY_SCALES))
                or step["delta_next"] != expected_delta or (step["radius_update"] == "rejected_shrink") != rejected):
            raise RuntimeError("Committed geometry or rejected-step radius audit failed")
    if cursor != len(events)-1:
        raise RuntimeError("Unreferenced aerodynamic evaluations")
