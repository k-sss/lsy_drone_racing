"""SkyX safety filter: predictive control barrier functions on the commanded acceleration.

The policy's desired horizontal acceleration (world frame) and collective thrust are corrected
just enough that the drone keeps clear of every known obstacle:

1. optional horizontal speed limit (first-order barrier on ``|v_xy|``; off in the race);
2. vertical cylinders: poles, gate side bars (3-4 circles along each bar, radius adapted to the
   drone's collision box and its yaw relative to the gate), gate stands; then the arena walls;
3. gate top/bottom bars as horizontal cylinders (3 per bar); the correction is weighted towards
   the vertical axis, i.e. it mainly changes the thrust (climb / descend instead of braking);
4. tilt limit close to the ground (take-off).

All barriers are *predictive*: ``h`` is the closest distance of the straight-line path over the
next ``horizon`` seconds to the obstacle minus its radius; a path that passes the obstacle is
left alone, one that would hit it is corrected (minimum-norm, closed form, obstacles processed
from the farthest to the nearest). The barriers are evaluated at the state ``attitude_lag`` +
``delay`` seconds ahead (the current attitude and thrust keep acting until a new command takes
effect). References: Ames et al. 2019 (CBF), Nguyen & Sreenath 2016 (exponential CBF), Cheng et
al. 2019 (RL + CBF).

Same code for NumPy (deployment) and ``jax.numpy`` (training): pass the array module as ``xp``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

GRAVITY = 9.81
ARENA_HALF_X = 2.5
"""Half size of the official arena in x (m)."""
ARENA_HALF_Y = 1.5
DRONE_BOX_HALF = 0.07
"""Half width of the drone's collision box in the simulator (m)."""
DRONE_SPHERE_RADIUS = 0.086
"""Drone radius the side-bar radius was tuned for (m); the box correction is relative to it."""
GATE_FRAME_BOTTOM = 0.36
"""Distance from the gate centre down to the lower edge of the frame (m)."""
POLE_ACTIVE_DISTANCE = 1.5
"""Vertical cylinders farther away than this (m) are ignored."""
BAR_ACTIVE_DISTANCE = 1.0
DESCENT_GAIN = 5.0
"""Gain of the descent-speed barrier (1/s)."""
"""Top/bottom bars farther away than this (m, also along the gate normal) are ignored."""


@dataclass(frozen=True)
class SafetyConfig:
    """Barrier parameters (stored with the weights: the policy was trained behind this filter)."""

    enabled: bool = True
    horizon: float = 0.2
    """Look-ahead of the predictive barriers (s)."""
    gain: float = 8.0
    """Barrier gain (1/s): allowed approach speed = gain * remaining clearance."""
    delay: float = 0.04
    """Barriers are evaluated at the position ``delay`` s ahead at constant velocity (s)."""
    attitude_lag: float = 0.05
    """... after first moving the state ``attitude_lag`` s ahead with the acceleration of the
    current attitude and thrust (s)."""
    max_horizontal_acc: float = 14.5
    """Horizontal acceleration limit after the filter (m/s^2)."""
    pole_radius: float = 0.14
    unseen_pole_margin: float = 0.15
    """Extra radius of poles not yet seen (their reported position may be off by 0.15 m)."""
    pole_top: float = 1.65
    """Poles are ignored above this height (m)."""
    side_bar_radius: float = 0.11
    """Radius of the circles along the gate side bars for a drone sphere of 0.086 m (m)."""
    side_bar_offsets: tuple[float, ...] = (0.22, 0.28, 0.34, 0.40)
    """Lateral positions of the circles along each side bar (gate frame, m)."""
    side_bar_extra: float = 0.01
    """Added to the box-adapted side-bar radius (m)."""
    side_bar_height_window: float = 0.45
    """Side bars count only while the drone is within this height of the gate centre (m)."""
    stand_radius: float = 0.17
    """Radius of the gate stands (0 = ignored) (m)."""
    stand_height_margin: float = 0.12
    """Stands count while the drone is below the lower frame edge + this margin (m)."""
    wall_margin: float = 0.1
    """Distance kept from the arena walls (0 = no wall barrier) (m)."""
    bar_radius: float = 0.11
    """Radius of the cylinders along the gate top/bottom bars (m)."""
    bar_offsets: tuple[float, ...] = (0.22, 0.28, 0.34)
    """Vertical positions of the cylinders along each top/bottom bar (gate frame, m)."""
    bar_half_length: float = 0.45
    """Top/bottom bars count while the drone is within this lateral distance (gate frame, m)."""
    bar_horizontal_weight: float = 0.1
    """Weight of the horizontal axes in the top/bottom-bar correction (vertical axis: 1)."""
    ground_height: float = 0.05
    """Height (m) up to which the take-off tilt limit is ramped (0 = no limit)."""
    ground_acc: float = 6.0
    """Horizontal acceleration allowed on the ground (m/s^2)."""
    speed_limit: float = 0.0
    """Horizontal speed limit (m/s, 0 = off; for cautious first flights)."""
    speed_gain: float = 3.0
    """Gain of the speed-limit barrier (1/s)."""
    solver_sweeps: int = 0
    """0: obstacles corrected one after the other, vertical cylinders and walls first, then the
    top/bottom bars (u22). > 0: all barriers solved jointly (minimum-change QP, Hildreth's method
    with this many sweeps), so that two barriers meeting at a gate corner cannot undo each other."""
    max_constraints: int = 12
    """Joint solver: only the nearest this many barriers are considered."""
    max_horizon: float = 0.0
    """Joint solver: look-ahead grows with speed, |v_xy| / max_horizontal_acc (stopping time),
    between ``horizon`` and this (s); 0 = fixed ``horizon``."""


def quat_to_rotmat(q, xp):
    """xyzw quaternion (..., 4) -> rotation matrix (..., 3, 3) (copy of ``skyx_policy``'s)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - z * w)
    r02 = 2 * (x * z + y * w)
    r10 = 2 * (x * y + z * w)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - x * w)
    r20 = 2 * (x * z - y * w)
    r21 = 2 * (y * z + x * w)
    r22 = 1 - 2 * (x * x + y * y)
    return xp.stack(
        [
            xp.stack([r00, r01, r02], -1),
            xp.stack([r10, r11, r12], -1),
            xp.stack([r20, r21, r22], -1),
        ],
        -2,
    )


def attitude_acceleration(quat, thrust, mass, xp):
    """Acceleration produced by the current attitude and collective thrust (N) (n, 3)."""
    zb = quat_to_rotmat(quat, xp)[..., :, 2]
    return zb * (thrust / mass)[..., None] - xp.asarray([0.0, 0.0, GRAVITY], dtype=zb.dtype)


def _look_ahead(obs, cfg: SafetyConfig):
    """State at which the barriers are evaluated (see ``attitude_lag`` and ``delay``)."""
    if cfg.attitude_lag > 0 and "acc" in obs:
        acc, lag = obs["acc"], cfg.attitude_lag
        obs = {**obs, "pos": obs["pos"] + 0.5 * lag**2 * acc, "vel": obs["vel"] + lag * acc}
    if cfg.delay <= 0:
        return obs
    return {**obs, "pos": obs["pos"] + cfg.delay * obs["vel"]}


def _cylinders(obs, cfg: SafetyConfig, xp):
    """Vertical cylinders: centres (n, K, 2), radii (n, K), active masks (n, K)."""
    p = obs["pos"]
    o = obs["obstacles_pos"]
    n, n_poles = o.shape[0], o.shape[1]
    centers = [o[..., :2]]
    if cfg.unseen_pole_margin > 0 and "obstacles_visited" in obs:
        unseen = 1.0 - obs["obstacles_visited"].astype(p.dtype)
        radii = [cfg.pole_radius + cfg.unseen_pole_margin * unseen]
    else:
        radii = [xp.full((n, n_poles), cfg.pole_radius)]
    active = [xp.broadcast_to((p[:, 2] < cfg.pole_top)[:, None], (n, n_poles))]
    # gate side bars
    gp, gq = obs["gates_pos"], obs["gates_quat"]
    n_gates = gp.shape[1]
    rg = quat_to_rotmat(gq.reshape(n * n_gates, 4), xp).reshape(n, n_gates, 3, 3)
    lateral = rg[:, :, :2, 1]  # gate y axis (horizontal part)
    near_z = xp.abs(p[:, None, 2] - gp[..., 2]) < cfg.side_bar_height_window
    # the simulator collides with a box rotating with the drone: its half width along the gate's
    # lateral axis is DRONE_BOX_HALF * (|bx.u| + |by.u|), 0.070 (aligned) .. 0.099 (45 deg)
    rd = quat_to_rotmat(obs["quat"], xp)
    drone_yaw = xp.arctan2(rd[:, 1, 0], rd[:, 0, 0])
    u = lateral / xp.sqrt((lateral**2).sum(-1, keepdims=True) + 1e-9)
    cb, sb = xp.cos(drone_yaw)[:, None], xp.sin(drone_yaw)[:, None]
    extent = DRONE_BOX_HALF * (
        xp.abs(cb * u[..., 0] + sb * u[..., 1]) + xp.abs(-sb * u[..., 0] + cb * u[..., 1])
    )
    side_radius = (
        xp.full((n, n_gates), cfg.side_bar_radius)
        + extent
        - DRONE_SPHERE_RADIUS
        + cfg.side_bar_extra
    )
    for sign in (1.0, -1.0):
        for offset in cfg.side_bar_offsets:
            centers.append(gp[..., :2] + sign * offset * lateral)
            radii.append(side_radius)
            active.append(near_z)
    if cfg.stand_radius > 0:  # stands: from the ground up to the lower frame edge
        centers.append(gp[..., :2])
        radii.append(xp.full(gp.shape[:2], cfg.stand_radius))
        active.append(p[:, None, 2] < gp[..., 2] - GATE_FRAME_BOTTOM + cfg.stand_height_margin)
    return xp.concatenate(centers, 1), xp.concatenate(radii, 1), xp.concatenate(active, 1)


def _vertical_barriers(acc_xy, obs, cfg: SafetyConfig, xp):
    """Predictive barriers for the vertical cylinders and the arena walls."""
    obs = _look_ahead(obs, cfg)
    p, v = obs["pos"], obs["vel"]
    centers, radii, active = _cylinders(obs, cfg, xp)
    horizon, gain = cfg.horizon, cfg.gain
    q_all = p[:, None, :2] - centers  # cylinder -> drone
    d = xp.sqrt((q_all**2).sum(-1)) + 1e-6
    order = xp.argsort(-d, axis=-1)  # farthest first, nearest last
    vxy = v[:, :2]
    vv = (vxy**2).sum(-1) + 1e-6
    for k in range(centers.shape[1]):
        j = order[:, k]
        q = xp.take_along_axis(q_all, j[:, None, None], 1)[:, 0]
        dj = xp.take_along_axis(d, j[:, None], 1)[:, 0]
        rj = xp.take_along_axis(radii, j[:, None], 1)[:, 0]
        aj = xp.take_along_axis(active, j[:, None], 1)[:, 0]
        # closest approach of the straight-line path within the horizon
        ts = xp.clip(-(q * vxy).sum(-1) / vv, 0.0, horizon)
        m = q + vxy * ts[:, None]
        dm = xp.sqrt((m**2).sum(-1)) + 1e-6
        nm = m / dm[:, None]
        h = dm - rj
        # h_dot = n.(v + a ts)  ->  ts n.a >= -gain h - n.v
        lhs = ts * (nm * acc_xy).sum(-1)
        b = -gain * h - (nm * vxy).sum(-1)
        on = aj & (dj < POLE_ACTIVE_DISTANCE) & (ts > 1e-3)
        corr = xp.where(on & (lhs < b), (b - lhs) / xp.maximum(ts, 1e-3), 0.0)
        acc_xy = acc_xy + corr[:, None] * nm
    if cfg.wall_margin > 0:
        for axis, limit in ((0, ARENA_HALF_X), (1, ARENA_HALF_Y)):
            for sign in (1.0, -1.0):
                vn = sign * vxy[:, axis]  # speed towards this wall
                h = limit - cfg.wall_margin - sign * p[:, axis] - horizon * xp.maximum(vn, 0.0)
                an = sign * acc_xy[:, axis]
                upper = (gain * h - vn) / horizon
                corr = xp.where((vn > 0) & (an > upper), an - upper, 0.0)
                unit = xp.asarray([1.0 - axis, float(axis)], dtype=acc_xy.dtype)
                acc_xy = acc_xy - (sign * corr)[:, None] * unit
    nrm = xp.sqrt((acc_xy**2).sum(-1, keepdims=True)) + 1e-9
    return acc_xy * xp.minimum(1.0, cfg.max_horizontal_acc / nrm)


def _bar_barriers(acc_xy, thrust, obs, cfg: SafetyConfig, mass, thrust_min, thrust_max, xp):
    """Predictive barriers for the gate top/bottom bars on the full 3-D acceleration.

    Returns the corrected horizontal acceleration, thrust and vertical-acceleration change.
    """
    obs = _look_ahead(obs, cfg)
    p, v = obs["pos"], obs["vel"]
    n = p.shape[0]
    cos_tilt = 1.0 / xp.sqrt(1.0 + (acc_xy**2).sum(-1) / GRAVITY**2)
    az0 = thrust * cos_tilt / mass - GRAVITY
    acc = xp.concatenate([acc_xy, az0[:, None]], -1)
    gp, gq = obs["gates_pos"], obs["gates_quat"]
    n_gates = gp.shape[1]
    rg = quat_to_rotmat(gq.reshape(n * n_gates, 4), xp).reshape(n, n_gates, 3, 3)
    axis = rg[..., 1]  # bar axis (world)
    up = rg[..., 2]
    loc = xp.einsum("ngji,ngj->ngi", rg, p[:, None, :] - gp)
    near = (xp.abs(loc[..., 1]) < cfg.bar_half_length) & (xp.abs(loc[..., 0]) < BAR_ACTIVE_DISTANCE)
    weight = xp.asarray([cfg.bar_horizontal_weight, cfg.bar_horizontal_weight, 1.0], dtype=p.dtype)
    for sign in (1.0, -1.0):
        for offset in cfg.bar_offsets:
            center = gp + sign * offset * up
            q = p[:, None, :] - center
            q = q - (q * axis).sum(-1, keepdims=True) * axis
            d = xp.sqrt((q**2).sum(-1)) + 1e-6
            vp = v[:, None, :] - (v[:, None, :] * axis).sum(-1, keepdims=True) * axis
            ts = xp.clip(-(q * vp).sum(-1) / ((vp**2).sum(-1) + 1e-6), 0.0, cfg.horizon)
            mm = q + vp * ts[..., None]
            dm = xp.sqrt((mm**2).sum(-1)) + 1e-6
            nm = mm / dm[..., None]
            bound = -cfg.gain * (dm - cfg.bar_radius) - (nm * vp).sum(-1)
            for j in range(n_gates):
                nj = nm[:, j]
                lhs = ts[:, j] * (nj * acc).sum(-1)
                den = ts[:, j] * (nj**2 * weight).sum(-1) + 1e-9
                ok = (
                    near[:, j]
                    & (d[:, j] < BAR_ACTIVE_DISTANCE)
                    & (ts[:, j] > 1e-3)
                    & (lhs < bound[:, j])
                )
                c = xp.where(ok, (bound[:, j] - lhs) / xp.maximum(den, 1e-4), 0.0)
                acc = acc + c[:, None] * weight * nj
    acc_new = acc[:, :2]
    nrm = xp.sqrt((acc_new**2).sum(-1, keepdims=True)) + 1e-9
    acc_new = acc_new * xp.minimum(1.0, cfg.max_horizontal_acc / nrm)
    cos_new = 1.0 / xp.sqrt(1.0 + (acc_new**2).sum(-1) / GRAVITY**2)
    thrust_new = xp.clip(mass * (acc[:, 2] + GRAVITY) / cos_new, thrust_min, thrust_max)
    return acc_new, thrust_new, acc[:, 2] - az0


def _barrier_constraints(acc_xy, thrust, obs, cfg: SafetyConfig, mass, xp):
    """All barriers as linear constraints g . a >= h on the 3-D acceleration a.

    Same barriers as ``_vertical_barriers`` and ``_bar_barriers`` (vertical cylinders, walls,
    top/bottom bars), evaluated at the look-ahead state.

    Returns:
        g (n, K, 3), h (n, K), distance used to pick the nearest (n, K; inf = inactive),
        acceleration before the filter (n, 3).
    """
    obs = _look_ahead(obs, cfg)
    p, v = obs["pos"], obs["vel"]
    n = p.shape[0]
    vxy = v[:, :2]
    if cfg.max_horizon > 0:
        speed = xp.sqrt((vxy**2).sum(-1))
        horizon = xp.clip(speed / cfg.max_horizontal_acc, cfg.horizon, cfg.max_horizon)
    else:
        horizon = xp.full((n,), cfg.horizon)
    gain = cfg.gain
    cos_tilt = 1.0 / xp.sqrt(1.0 + (acc_xy**2).sum(-1) / GRAVITY**2)
    az0 = thrust * cos_tilt / mass - GRAVITY
    acc0 = xp.concatenate([acc_xy, az0[:, None]], -1)
    gs, hs, ds = [], [], []
    # vertical cylinders: ts n . a_xy >= -gain (|m| - r) - n . v
    centers, radii, active = _cylinders(obs, cfg, xp)
    q = p[:, None, :2] - centers
    d = xp.sqrt((q**2).sum(-1)) + 1e-6
    vv = (vxy**2).sum(-1) + 1e-6
    ts = xp.clip(-(q * vxy[:, None]).sum(-1) / vv[:, None], 0.0, horizon[:, None])
    m = q + vxy[:, None] * ts[..., None]
    dm = xp.sqrt((m**2).sum(-1)) + 1e-6
    nm = m / dm[..., None]
    on = active & (d < POLE_ACTIVE_DISTANCE) & (ts > 1e-3)
    gs.append(xp.concatenate([ts[..., None] * nm, xp.zeros_like(ts)[..., None]], -1))
    hs.append(-gain * (dm - radii) - (nm * vxy[:, None]).sum(-1))
    ds.append(xp.where(on, d, xp.inf))
    # arena walls: sign * a_axis <= (gain h - v_n) / T while moving towards the wall
    if cfg.wall_margin > 0:
        for axis, limit in ((0, ARENA_HALF_X), (1, ARENA_HALF_Y)):
            for sign in (1.0, -1.0):
                vn = sign * vxy[:, axis]
                h = limit - cfg.wall_margin - sign * p[:, axis] - horizon * xp.maximum(vn, 0.0)
                upper = (gain * h - vn) / horizon
                unit = [0.0, 0.0, 0.0]
                unit[axis] = -sign
                gs.append(xp.broadcast_to(xp.asarray(unit, dtype=p.dtype), (n, 1, 3)))
                hs.append(-upper[:, None])
                ds.append(xp.where(vn > 0, limit - sign * p[:, axis], xp.inf)[:, None])
    # gate top/bottom bars (horizontal cylinders): ts n . a >= -gain (|m| - r) - n . v
    gp, gq = obs["gates_pos"], obs["gates_quat"]
    n_gates = gp.shape[1]
    rg = quat_to_rotmat(gq.reshape(n * n_gates, 4), xp).reshape(n, n_gates, 3, 3)
    axis, up = rg[..., 1], rg[..., 2]
    loc = xp.einsum("ngji,ngj->ngi", rg, p[:, None, :] - gp)
    near = (xp.abs(loc[..., 1]) < cfg.bar_half_length) & (xp.abs(loc[..., 0]) < BAR_ACTIVE_DISTANCE)
    vp = v[:, None, :] - (v[:, None, :] * axis).sum(-1, keepdims=True) * axis
    for sign in (1.0, -1.0):
        for offset in cfg.bar_offsets:
            qb = p[:, None, :] - (gp + sign * offset * up)
            qb = qb - (qb * axis).sum(-1, keepdims=True) * axis
            db = xp.sqrt((qb**2).sum(-1)) + 1e-6
            tb = xp.clip(-(qb * vp).sum(-1) / ((vp**2).sum(-1) + 1e-6), 0.0, horizon[:, None])
            mb = qb + vp * tb[..., None]
            dmb = xp.sqrt((mb**2).sum(-1)) + 1e-6
            nb = mb / dmb[..., None]
            ok = near & (db < BAR_ACTIVE_DISTANCE) & (tb > 1e-3)
            gs.append(tb[..., None] * nb)
            hs.append(-gain * (dmb - cfg.bar_radius) - (nb * vp).sum(-1))
            ds.append(xp.where(ok, db, xp.inf))
    return xp.concatenate(gs, 1), xp.concatenate(hs, 1), xp.concatenate(ds, 1), acc0


def _joint_barriers(acc_xy, thrust, obs, cfg: SafetyConfig, mass, thrust_min, thrust_max, xp):
    """All barriers at once: minimise (a - a0)^T W^-1 (a - a0) s.t. g_i . a >= h_i.

    W = diag(w, w, 1) with w = ``bar_horizontal_weight``: corrections prefer the vertical axis
    where a barrier allows it (bars), as in u22; for the vertical cylinders and walls (no vertical
    component) the weighting changes nothing. Hildreth's method: cyclic projections onto the
    constraints with dual variables, i.e. the sequential correction of u22 repeated until the
    corrections agree; one sweep without the dual memory is the old behaviour. Each barrier may
    change the acceleration by at most ``max_horizontal_acc`` (bounded dual variables, i.e. an exact
    penalty): when barriers contradict each other (no feasible acceleration) the result is a bounded
    compromise instead of diverging.

    Returns the corrected horizontal acceleration, thrust and vertical-acceleration change.
    """
    g, h, dist, acc0 = _barrier_constraints(acc_xy, thrust, obs, cfg, mass, xp)
    k = min(cfg.max_constraints, g.shape[1])
    pick = xp.argsort(dist, axis=1)[:, :k]
    g = xp.take_along_axis(g, pick[..., None], 1)
    used = xp.isfinite(xp.take_along_axis(dist, pick, 1))
    h = xp.where(used, xp.take_along_axis(h, pick, 1), -1e9)
    w = xp.asarray([cfg.bar_horizontal_weight, cfg.bar_horizontal_weight, 1.0], dtype=acc0.dtype)
    wg = g * w  # W g
    den = (g * wg).sum(-1) + 1e-9  # g^T W g
    cap = cfg.max_horizontal_acc / (xp.sqrt((wg**2).sum(-1)) + 1e-9)  # largest dual: |change| <= a_max
    acc = acc0
    lam = xp.zeros(h.shape, dtype=acc0.dtype)
    for _ in range(cfg.solver_sweeps):
        for i in range(k):
            step = (h[:, i] - (g[:, i] * acc).sum(-1)) / den[:, i]
            new = xp.clip(lam[:, i] + step, 0.0, cap[:, i])
            acc = acc + (new - lam[:, i])[:, None] * wg[:, i]
            lam = _set_column(lam, i, new, xp)
    acc_new = acc[:, :2]
    nrm = xp.sqrt((acc_new**2).sum(-1, keepdims=True)) + 1e-9
    acc_new = acc_new * xp.minimum(1.0, cfg.max_horizontal_acc / nrm)
    cos_new = 1.0 / xp.sqrt(1.0 + (acc_new**2).sum(-1) / GRAVITY**2)
    thrust_new = xp.clip(mass * (acc[:, 2] + GRAVITY) / cos_new, thrust_min, thrust_max)
    return acc_new, thrust_new, acc[:, 2] - acc0[:, 2]


def _set_column(a, i, value, xp):
    """``a`` with column i replaced (NumPy and JAX)."""
    if hasattr(a, "at"):
        return a.at[:, i].set(value)
    a = a.copy()
    a[:, i] = value
    return a


def _speed_limit(acc_xy, obs, cfg: SafetyConfig, xp):
    """First-order barrier h = v_lim - |v_xy|:  n.a <= k (v_lim - |v_xy|), n = v_xy / |v_xy|."""
    v = obs["vel"][..., :2]
    speed = xp.sqrt((v**2).sum(-1)) + 1e-6
    nv = v / speed[..., None]
    violation = (nv * acc_xy).sum(-1) - cfg.speed_gain * (cfg.speed_limit - speed)
    return acc_xy - xp.maximum(violation, 0.0)[..., None] * nv


def _descent_limit(acc_xy, thrust, obs, max_descent_speed, mass, thrust_min, thrust_max, xp):
    """First-order barrier h = v_max + v_z >= 0:  a_z >= -DESCENT_GAIN (v_max + v_z).

    A fast, nearly vertical descent runs into the rotors' own downwash and the real drone loses
    about a third of its thrust (vortex ring state; not in the simulator): it then cannot stop
    the descent in time. Only the thrust is raised; the horizontal acceleration is kept.
    """
    cos_tilt = 1.0 / xp.sqrt(1.0 + (acc_xy**2).sum(-1) / GRAVITY**2)
    az = thrust * cos_tilt / mass - GRAVITY
    az_min = -DESCENT_GAIN * (max_descent_speed + obs["vel"][:, 2])
    az_new = xp.maximum(az, az_min)
    thrust_new = xp.clip(mass * (az_new + GRAVITY) / cos_tilt, thrust_min, thrust_max)
    return thrust_new, (thrust_new - thrust) * cos_tilt / mass


def apply_safety(
    acc_xy,
    thrust,
    obs,
    thrust_state,
    cfg: SafetyConfig,
    max_tilt,
    mass,
    thrust_min,
    thrust_max,
    xp,
    max_descent_speed: float = 0.0,
):
    """Correct the desired horizontal acceleration (n, 2) and thrust (n,).

    Args:
        acc_xy: Desired horizontal acceleration (world frame, m/s^2).
        thrust: Desired collective thrust (N).
        obs: (Predicted) observation, batched.
        thrust_state: Current collective thrust of the drone (N) (n,), from the state estimator.
        cfg: Barrier parameters.
        max_tilt: The policy's tilt limit (rad); the take-off limit ramps up to it.
        mass: Nominal drone mass (kg).
        thrust_min: Collective thrust limits (N).
        thrust_max: Collective thrust limits (N).
        xp: numpy or jax.numpy.
        max_descent_speed: Descent-speed limit (m/s, 0 = off; set by the deployed controller, not
            stored with the weights: a property of the real drone, not of the training).

    Returns:
        (corrected acceleration, corrected thrust, size of the correction in m/s^2 (n,))
    """
    if not cfg.enabled:
        return acc_xy, thrust, xp.zeros(acc_xy.shape[0])
    if cfg.attitude_lag > 0:
        obs = {**obs, "acc": attitude_acceleration(obs["quat"], thrust_state, mass, xp)}
    acc = acc_xy
    if cfg.speed_limit > 0:
        acc = _speed_limit(acc, obs, cfg, xp)
    if cfg.solver_sweeps > 0:
        acc, thrust, dz = _joint_barriers(acc, thrust, obs, cfg, mass, thrust_min, thrust_max, xp)
    else:
        acc = _vertical_barriers(acc, obs, cfg, xp)
        acc, thrust, dz = _bar_barriers(acc, thrust, obs, cfg, mass, thrust_min, thrust_max, xp)
    if max_descent_speed > 0:
        thrust, dz_descent = _descent_limit(
            acc, thrust, obs, max_descent_speed, mass, thrust_min, thrust_max, xp
        )
        dz = dz + dz_descent
    correction = xp.sqrt(((acc - acc_xy) ** 2).sum(-1) + dz**2)
    if cfg.ground_height > 0:
        full = GRAVITY * math.tan(max_tilt)
        ramp = xp.clip(obs["pos"][:, 2] / cfg.ground_height, 0.0, 1.0)
        limit = cfg.ground_acc + ramp * (full - cfg.ground_acc)
        nrm = xp.sqrt((acc**2).sum(-1)) + 1e-9
        acc = acc * xp.minimum(1.0, limit / nrm)[:, None]
    return acc, thrust, correction
