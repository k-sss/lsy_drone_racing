"""SkyX state estimator: online command-delay estimation and delay compensation.

A command sent now acts only after the command latency ``d`` (control periods). The commands
already sent but not yet executed are known, so integrating a model of the drone with them gives
the state at the moment the new command takes effect (Smith-predictor idea); the policy and the
safety filter act on that predicted state.

* ``DelayEstimator`` estimates ``d`` online: an ARX model of the roll/pitch response (identified
  from delay-free simulation logs, coefficients below) predicts the measured attitude for every
  candidate delay; the candidate with the smallest exponentially-forgotten squared error
  (refined by a parabola) is the estimate. It only uses the controller's own commands and the
  measured attitude, so it runs unchanged in simulation and on the real drone.
* ``StatePredictor`` keeps the commands sent and the thrust state and predicts the state ``d``
  periods ahead (deployment, one drone, NumPy).
* ``predict_state`` is the same prediction batched with a per-world delay (training, JAX).

Model: crazyflow ``so_rpy_rotor_drag`` (second-order roll/pitch/yaw response, first-order thrust
lag, linear body drag), integrated with 2 ms sub-steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DT = 0.02
"""Control period (s)."""
N_SUB = 10
"""Integration sub-steps per control period (2 ms each)."""
COMMAND_HISTORY = 8
"""Commands kept by ``StatePredictor`` (maximum delay that can be represented)."""
DELAY_GRID = np.arange(0.0, 4.01, 0.5)
"""Candidate delays of ``DelayEstimator`` (control periods)."""

# ARX model of the attitude response, one row per axis (roll, pitch):
#   y[k] = sum_i a_i y[k-1-i] + sum_j b_j u[k-1-j] + c,  i < ARX_NA, j < ARX_NB
# (y: measured angle, u: commanded angle). Least-squares fit to delay-free logs of the official
# simulation, so the estimated delay is the latency in addition to the simulator's
# (0 in the official simulation).
ARX_NA = 4
ARX_NB = 8
ARX_THETA = np.array(
    [
        (2.8562125682288717, -3.4031886967593024, 2.0488265584741656, -0.5138921093890125,
         0.01341361231105942, 0.02983182452180766, -0.025478011082667007, -0.010796022011810402,
         0.00885331923206345, 0.0036837798379298903, -0.003823071311409798,
         -0.004019021638229869, 7.903957247194782e-06),
        (2.9454271697136747, -3.616905674437423, 2.2334367735142333, -0.5725756632336658,
         0.011838093025560825, 0.023046662898213333, -0.019377217521848067,
         -0.0048975381532430085, 0.003999857159526998, 0.002984002515932671,
         -0.0013618405212241225, -0.006073434350443829, -1.3476193936740044e-05),
    ]
)  # fmt: skip


@dataclass(frozen=True)
class StateEstimatorConfig:
    """Delay compensation settings (stored with the weights: the policy was trained with them)."""

    prediction: bool = True
    """Act on the predicted state (False: on the measured state)."""
    initial_delay: float = 1.5
    """Delay assumed until the estimator has enough data (control periods)."""
    horizon: int = 4
    """Prediction horizon of the estimator's error (control periods)."""
    forgetting_time: float = 1.0
    """Time constant of the exponential forgetting of the errors (s)."""
    min_updates: int = 5
    """Error updates before the estimate replaces ``initial_delay``."""
    min_height: float = 0.05
    """Only measurements above this height (airborne) are used (m)."""


def load_model_params(drone: str = "cf21B_500") -> dict:
    """Identified parameters of crazyflow's ``so_rpy_rotor_drag`` model as plain floats."""
    from crazyflow.dynamics import load_params

    p = load_params("so_rpy_rotor_drag", drone)
    as_list = lambda v: [float(x) for x in list(v)]  # noqa: E731
    return dict(
        mass=float(p["mass"]),
        g=-float(list(p["gravity_vec"])[2]),
        k_thr=float(p["thrust_dyn_coef"]),
        acc_coef=float(p["acc_coef"]),
        cmd_f_coef=float(p["cmd_f_coef"]),
        rpy_coef=as_list(p["rpy_coef"]),
        rpy_rates_coef=as_list(p["rpy_rates_coef"]),
        cmd_rpy_coef=as_list(p["cmd_rpy_coef"]),
        drag=[float(p["drag_matrix"][i][i]) for i in range(3)],
    )


# ------------------------------------------------------------------------------ model
def quat_to_rpy(q, xp):
    """xyzw quaternion -> extrinsic xyz Euler angles (roll, pitch, yaw)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = xp.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    p = xp.arcsin(xp.clip(2 * (w * y - z * x), -1.0, 1.0))
    yw = xp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return r, p, yw


def rpy_to_quat(r, p, y, xp):
    """Extrinsic xyz Euler angles -> xyzw quaternion."""
    cr, sr = xp.cos(r / 2), xp.sin(r / 2)
    cp, sp = xp.cos(p / 2), xp.sin(p / 2)
    cy, sy = xp.cos(y / 2), xp.sin(y / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    yy = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return xp.stack([x, yy, z, w], -1)


def _rpy_to_rotmat(r, p, y, xp):
    """World-from-body rotation matrix for extrinsic xyz Euler angles (..., 3, 3)."""
    cr, sr, cp, sp, cy, sy = xp.cos(r), xp.sin(r), xp.cos(p), xp.sin(p), xp.cos(y), xp.sin(y)
    row0 = xp.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1)
    row1 = xp.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1)
    row2 = xp.stack([-sp, cp * sr, cp * cr], -1)
    return xp.stack([row0, row1, row2], -2)


def thrust_update(thrust, command_thrust, prm):
    """Thrust state after one control period with the executed command (first-order lag)."""
    decay = math.exp(-prm["k_thr"] * DT)
    return command_thrust + (thrust - command_thrust) * decay


def euler_state(obs, xp):
    """(pos, vel, roll, pitch, yaw, roll rate, pitch rate, yaw rate) of an observation."""
    r, p, y = quat_to_rpy(obs["quat"], xp)
    w = obs["ang_vel"]  # body rates -> Euler angle rates
    t = xp.tan(p)
    dr = w[..., 0] + xp.sin(r) * t * w[..., 1] + xp.cos(r) * t * w[..., 2]
    dp = xp.cos(r) * w[..., 1] - xp.sin(r) * w[..., 2]
    dy = (xp.sin(r) * w[..., 1] + xp.cos(r) * w[..., 2]) / xp.cos(p)
    return obs["pos"], obs["vel"], r, p, y, dr, dp, dy


def state_to_obs(state, obs, xp):
    """Observation with pos / vel / quat / ang_vel replaced by the Euler state."""
    pos, vel, r, p, y, dr, dp, dy = state
    wx = dr - xp.sin(p) * dy
    wy = xp.cos(r) * dp + xp.sin(r) * xp.cos(p) * dy
    wz = -xp.sin(r) * dp + xp.cos(r) * xp.cos(p) * dy
    out = dict(obs)
    out.update(pos=pos, vel=vel, quat=rpy_to_quat(r, p, y, xp), ang_vel=xp.stack([wx, wy, wz], -1))
    return out


def integrate(state, thrust, sub_commands, prm, xp):
    """Integrate the model with one executed command per 2 ms sub-step.

    Args:
        state: Euler state (see ``euler_state``), batch n.
        thrust: Thrust state (n,).
        sub_commands: (n, S, 4) command ``[roll, pitch, yaw, thrust]`` for each sub-step.
        prm: Model parameters (``load_model_params``).
        xp: numpy or jax.numpy.

    Returns:
        (Euler state, thrust state) after S sub-steps.
    """
    pos, vel, r, p, y, dr, dp, dy = state
    a_r, a_p, a_y = prm["rpy_coef"]
    b_r, b_p, b_y = prm["rpy_rates_coef"]
    c_r, c_p, c_y = prm["cmd_rpy_coef"]
    drag = xp.asarray(prm["drag"], dtype=pos.dtype)
    m, g, h = prm["mass"], prm["g"], DT / N_SUB
    decay = math.exp(-prm["k_thr"] * h)
    for i in range(sub_commands.shape[1]):
        c = sub_commands[:, i]
        rw = _rpy_to_rotmat(r, p, y, xp)
        f = prm["acc_coef"] + prm["cmd_f_coef"] * thrust
        vb = xp.einsum("nji,nj->ni", rw, vel)  # body-frame velocity
        acc = (f / m)[:, None] * rw[..., :, 2] + xp.einsum("nij,nj->ni", rw, drag * vb) / m
        acc = acc - xp.asarray([0.0, 0.0, g], dtype=pos.dtype)
        ddr = a_r * r + b_r * dr + c_r * c[:, 0]
        ddp = a_p * p + b_p * dp + c_p * c[:, 1]
        ddy = a_y * y + b_y * dy + c_y * c[:, 2]
        pos = pos + h * vel + 0.5 * h * h * acc
        vel = vel + h * acc
        r, p, y = r + h * dr, p + h * dp, y + h * dy
        dr, dp, dy = dr + h * ddr, dp + h * ddp, dy + h * ddy
        thrust = c[:, 3] + (thrust - c[:, 3]) * decay
    return (pos, vel, r, p, y, dr, dp, dy), thrust


def predict_state(obs, sent_commands, thrust, delay, prev_vel, prm, xp):
    """Batched prediction with a per-world fractional delay (training).

    Same result as ``StatePredictor.predict`` for one drone.

    Args:
        obs: Measured observation, batch n.
        sent_commands: (n, K, 4) commands already sent, oldest first, newest last.
        thrust: (n,) thrust state.
        delay: (n,) delay in control periods (>= 0).
        prev_vel: (n, 3) velocity measured one period before now.
        prm: Model parameters.
        xp: numpy or jax.numpy.

    Returns:
        (predicted observation, velocity one period before the predicted time)
    """
    k = sent_commands.shape[1]
    n_steps = (k + 1) * N_SUB
    n_sub = xp.round(delay * N_SUB).astype(xp.int32)
    i = xp.arange(n_steps)
    offset = 1 + xp.floor(i[None, :] / N_SUB - delay[:, None] + 1e-9).astype(xp.int32)
    executed = xp.take_along_axis(
        sent_commands, xp.clip(k - 1 + offset, 0, k - 1)[..., None], axis=1
    )
    state = euler_state(obs, xp)
    # used if delay < 1 period: interpolation between the previous and the measured velocity
    pv = prev_vel + (xp.minimum(n_sub, N_SUB) / N_SUB)[:, None] * (obs["vel"] - prev_vel)
    for j in range(n_steps):
        on = j < n_sub
        if j > 0:  # velocity one period before the end of the prediction
            pv = xp.where(((n_sub - N_SUB) == j)[:, None], state[1], pv)
        new, thrust_new = integrate(state, thrust, executed[:, j : j + 1], prm, xp)
        state = tuple(xp.where(on[:, None] if a.ndim == 2 else on, a, b) for a, b in zip(new, state))
        thrust = xp.where(on, thrust_new, thrust)
    return state_to_obs(state, obs, xp), pv


# ------------------------------------------------------------------------------ deployment
class StatePredictor:
    """State prediction for one drone (NumPy); fractional delays allowed.

    Keeps the commands sent and the thrust state. ``predict`` returns the state at the time a
    command sent now starts to act, for the delay ``d`` in control periods (d = 0: measured state).
    """

    def __init__(self, prm: dict):
        """Start in hover (commands and thrust state)."""
        self.prm = prm
        hover = np.array([0.0, 0.0, 0.0, prm["mass"] * prm["g"]])
        self.history = [hover.copy() for _ in range(COMMAND_HISTORY)]  # oldest first
        self.thrust = np.array([prm["mass"] * prm["g"]])

    def _executed(self, start: int, delay: float, n_sub: int):
        """Commands of sub-steps i = 0..n_sub-1 at time (newest send step + start) + i / N_SUB."""
        offset = start + np.floor(np.arange(n_sub) / N_SUB - delay + 1e-9).astype(int)
        idx = np.clip(len(self.history) - 1 + offset, 0, len(self.history) - 1)
        return np.stack([self.history[i] for i in idx])[None]

    def sent(self, command, delay: float) -> None:
        """Register the command just sent and advance the thrust state over the coming period."""
        self.history = self.history[1:] + [np.asarray(command, float).copy()]
        executed = self._executed(0, delay, N_SUB)[0]
        decay = math.exp(-self.prm["k_thr"] * DT / N_SUB)
        for c in executed[:, 3]:
            self.thrust = c + (self.thrust - c) * decay

    def predict(self, obs: dict, prev_vel, delay: float):
        """(predicted observation, velocity one period before the predicted time); batch 1."""
        n_sub = int(round(delay * N_SUB))
        if n_sub <= 0:
            return obs, prev_vel
        executed = self._executed(1, delay, n_sub)
        state = euler_state(obs, np)
        thrust = self.thrust.copy()
        n1 = n_sub - N_SUB  # sub-step of (prediction end - one period)
        if n1 > 0:
            state1, thrust = integrate(state, thrust, executed[:, :n1], self.prm, np)
            pv = state1[1]
            state, thrust = integrate(state1, thrust, executed[:, n1:], self.prm, np)
        else:  # delay < 1: interpolate between the previous and the measured velocity
            pv = obs["vel"] if prev_vel is None else prev_vel + (n_sub / N_SUB) * (obs["vel"] - prev_vel)
            state, thrust = integrate(state, thrust, executed, self.prm, np)
        return state_to_obs(state, obs, np), pv


class DelayEstimator:
    """Online estimate of the command delay (control periods) with the ARX attitude model.

    For candidate delay d = n + f (n integer, 0 <= f < 1) the command acting in period k is
    (1 - f) u[k - n] + f u[k - n - 1]. Each step the measured roll/pitch is compared with the
    ``horizon``-step prediction from the earlier measurements.
    """

    def __init__(self, cfg: StateEstimatorConfig):
        """Empty history; the estimate starts at ``cfg.initial_delay``."""
        self.theta = ARX_THETA
        self.grid = DELAY_GRID
        self.horizon = int(cfg.horizon)
        self.forget = math.exp(-DT / cfg.forgetting_time)
        self.min_height, self.min_updates = cfg.min_height, int(cfg.min_updates)
        whole = np.floor(self.grid + 1e-9).astype(int)
        self.whole, self.frac = whole, self.grid - whole
        self.measured, self.commands, self.airborne = [], [], []
        self.cost = np.zeros(len(self.grid))
        self.n_updates = 0
        self.delay = float(cfg.initial_delay)

    def _shifted_command(self, s: int) -> np.ndarray:
        """(G, 2) command acting in period s -> s+1 for every candidate (index < 0: first one)."""
        i0 = np.clip(s - self.whole, 0, len(self.commands) - 1)
        i1 = np.clip(s - self.whole - 1, 0, len(self.commands) - 1)
        u = np.asarray(self.commands)
        return (1 - self.frac)[:, None] * u[i0] + self.frac[:, None] * u[i1]

    def update(self, obs: dict) -> float:
        """Call once per control step with the new measurement, before sending the command."""
        r, p, _ = quat_to_rpy(np.asarray(obs["quat"], float)[None], np)
        self.measured.append(np.array([r[0], p[0]]))
        self.airborne.append(float(np.asarray(obs["pos"])[2]) > self.min_height)
        k = len(self.measured) - 1
        na, nb, m = ARX_NA, ARX_NB, self.horizon
        needed = max(na, nb + int(self.grid.max()) + 1) + m
        if k >= needed and all(self.airborne[k - na - m :]):
            n_cand = len(self.grid)
            y = np.asarray(self.measured)
            hist = [np.repeat(y[k - m - na + i][None], n_cand, 0) for i in range(na)]
            a, b, c = self.theta[:, :na], self.theta[:, na : na + nb], self.theta[:, -1]
            for s in range(k - m, k + 1):
                yp = c[None].copy()
                for i in range(na):
                    yp = yp + a[None, :, i] * hist[-1 - i]
                for j in range(nb):
                    yp = yp + b[None, :, j] * self._shifted_command(s - 1 - j)
                hist.append(yp)
            error = np.sum((hist[-1] - y[k][None]) ** 2, -1)
            self.cost = self.forget * self.cost + error
            self.n_updates += 1
            if self.n_updates >= self.min_updates:
                self.delay = self._best_candidate()
        return self.delay

    def _best_candidate(self) -> float:
        i = int(np.argmin(self.cost))
        if 0 < i < len(self.grid) - 1:
            a, b, c = self.cost[i - 1], self.cost[i], self.cost[i + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if den > 1e-15 else 0.0
            return float(self.grid[i] + np.clip(off, -0.5, 0.5) * (self.grid[1] - self.grid[0]))
        return float(self.grid[i])

    def sent(self, command) -> None:
        """Call with the command that was just sent."""
        self.commands.append(np.asarray(command, float)[:2].copy())
