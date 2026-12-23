"""SkyX safety layer, shared by training and deployment.

Everything in this module is written against an array namespace ``xp`` (``numpy`` or
``jax.numpy``) so that the training environment (batched, JAX) and the deployed controller
(single drone, NumPy) run exactly the same code. Only operations available in both namespaces are
used (no in-place updates, no ``.at[]``).

Mode ``"cbf"`` is the control barrier function filter of the teammate's u22 controller (its
deployed configuration, ``race_ppo.npz`` of u22), ported without changes to the logic:

1. The attitude command is turned into the horizontal acceleration it produces
   (``a = g * (dx / dz, dy / dz)`` for thrust axis ``d``).
2. Predictive barrier for vertical cylinders (poles, the side bars of every gate as four circles
   per bar, gate stands): ``h`` = closest distance of the constant-velocity path over the next
   ``lookahead_time`` to the cylinder axis minus its radius; a path that would hit a cylinder is
   corrected along the normal (``tau* n.a >= -gain h - n.v``), cylinders from far to near.
   Before that the state is moved ahead by the attitude lag and the command delay.
3. Predictive barriers for the arena walls; the horizontal acceleration is capped.
4. The top and bottom bars of every gate as horizontal cylinders (three per bar); the
   correction prefers the vertical direction (``bar_vertical_preference``), i.e. the thrust.
5. Close to the floor the tilt is limited (take-off).

Ref.: Ames et al. 2019 (CBF), Cheng et al. 2019 (RL + CBF). Object sizes come from
``skyx_reference_path`` (the lowest SkyX layer).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lsy_drone_racing.control.skyx_reference_path import GATE_STAND_TOP_Z, quat_to_rotmat

SAFETY_MODES = ("none", "cbf")
"""Implemented safety modes."""
GRAVITY = 9.81
SPEED_LIMIT_GAIN = 3.0
"""Gain of the speed-limit barrier ``h = v_max - |v_xy|`` (``debug_speed_limit``)."""
SPHERE_RADIUS = 0.086
"""Drone radius the u22 radii were designed for; the gate side bars use the drone's box instead."""


@dataclass(frozen=True)
class SafetyConfig:
    """Settings of the safety layer. Stored in the deployment npz together with the policy.

    Defaults of the ``"cbf"`` parameters are u22's deployed values.

    Attributes:
        mode: ``"none"`` passes the command through; ``"cbf"`` = barrier filter (module doc).
        debug_speed_limit: Horizontal speed limit in m/s for cautious test flights; ``0``
            disables it. Only set at deployment through the ``SKYX_DEBUG_SPEED_LIMIT``
            environment variable, never in a submitted configuration.
        pole_radius: Barrier radius of the poles (m, around the axis).
        unseen_pole_extra: Added to the pole radius while its exact position is not yet known.
        pole_top_z: Poles are ignored above this height.
        post_offsets: Lateral positions of the circles along each gate side bar (gate frame, m).
        post_radius: Barrier radius of these circles for the drone sphere; the drone's box
            half-width along the bar direction replaces the sphere radius (+ ``post_box_extra``).
        post_box_extra: Extra margin of the side-bar circles (m).
        post_active_dz: The side bars count while the drone is within this height of the gate.
        stand_radius: Barrier radius of the gate stands (m).
        stand_active_dz: The stand counts while the drone is below the lower frame edge + this.
        bar_offsets: Vertical positions of the cylinders along the top/bottom bars (gate frame).
        bar_radius: Barrier radius of these cylinders (m).
        bar_half_length: The bars count while the drone is within this lateral distance.
        bar_vertical_preference: Weight of the horizontal directions in the bar correction (the
            vertical one has weight 1): small values climb or descend instead of braking.
        free_next_gates: The next this many gates of the gate sequence (the ones the policy
            observes: 1 = the target gate, 2 = also the gate after it) get no frame barriers
            (side posts and top/bottom bars); their stands and all other gates keep them.
            0 = every gate has frame barriers.
        lookahead_time: Horizon of the predictive barriers (s).
        barrier_gain: Gain ``gamma`` of the predictive barriers (1/s).
        command_delay: The state is moved ahead by this command delay (s, constant velocity).
        attitude_lag: ...and by the current acceleration persisting this long (s).
        wall_margin: Distance kept from the arena walls (m).
        arena_half_extent: Arena walls at ``|x|, |y|`` = these values (official safety limits).
        max_horizontal_accel: Cap on the horizontal acceleration after the filter (m/s^2).
        ground_height: Below this height the tilt is limited (take-off).
        ground_accel: Horizontal acceleration allowed on the floor (m/s^2), rising linearly to
            ``max_horizontal_accel`` at ``ground_height``.
    """

    mode: str = "none"
    debug_speed_limit: float = 0.0
    pole_radius: float = 0.14
    unseen_pole_extra: float = 0.15
    pole_top_z: float = 1.65
    post_offsets: tuple[float, ...] = (0.22, 0.28, 0.34, 0.40)
    post_radius: float = 0.11
    post_box_extra: float = 0.01
    post_active_dz: float = 0.45
    stand_radius: float = 0.17
    stand_active_dz: float = 0.12
    bar_offsets: tuple[float, ...] = (0.22, 0.28, 0.34)
    bar_radius: float = 0.11
    bar_half_length: float = 0.45
    bar_vertical_preference: float = 0.1
    free_next_gates: int = 0
    lookahead_time: float = 0.2
    barrier_gain: float = 8.0
    command_delay: float = 0.04
    attitude_lag: float = 0.05
    wall_margin: float = 0.1
    arena_half_extent: tuple[float, float] = (2.5, 1.5)
    max_horizontal_accel: float = 14.5
    ground_height: float = 0.05
    ground_accel: float = 6.0

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.mode not in SAFETY_MODES:
            raise ValueError(f"Unknown safety mode {self.mode!r}, expected one of {SAFETY_MODES}")
        if self.debug_speed_limit < 0.0:
            raise ValueError("debug_speed_limit must be >= 0 (0 disables the limit)")
        if self.debug_speed_limit > 0.0 and self.mode != "cbf":
            raise ValueError("debug_speed_limit needs mode 'cbf'")


def apply_safety(
    command: Any,
    obs: dict[str, Any],
    cfg: SafetyConfig,
    thrust_min: float,
    thrust_max: float,
    mass: float,
    xp: Any,
) -> tuple[Any, dict[str, Any]]:
    """Apply the safety layer to a batch of attitude commands.

    Args:
        command: Attitude commands ``[roll, pitch, yaw, collective thrust]``, shape ``(B, 4)``,
            yaw 0.
        obs: Batched environment observation (see ``skyx_policy.policy_input``).
        cfg: Safety settings.
        thrust_min: Minimum collective thrust in N.
        thrust_max: Maximum collective thrust in N.
        mass: Nominal drone mass in kg.
        xp: Array namespace (``numpy`` or ``jax.numpy``).

    Returns:
        The (possibly modified) commands, shape ``(B, 4)``, and a dict with diagnostics:
        ``"correction"`` is the norm of the change of ``[roll, pitch, thrust]`` per drone, shape
        ``(B,)``.
    """
    if cfg.mode == "none":
        safe = command
    elif cfg.mode == "cbf":
        safe = _cbf_command(command, obs, cfg, thrust_min, thrust_max, mass, xp)
    else:  # pragma: no cover - guarded by SafetyConfig validation
        raise ValueError(f"Unknown safety mode {cfg.mode!r}")
    diff = safe - command
    delta = xp.concatenate([diff[:, :2], diff[:, 3:4]], axis=-1)  # roll, pitch, thrust
    correction = xp.sqrt(xp.sum(delta * delta, axis=-1))
    return safe, {"correction": correction}


# --------------------------------------------------------------------------------------------------
# CBF filter
# --------------------------------------------------------------------------------------------------
def _cbf_command(
    command: Any,
    obs: dict[str, Any],
    cfg: SafetyConfig,
    thrust_min: float,
    thrust_max: float,
    mass: float,
    xp: Any,
) -> Any:
    """Filtered attitude command (steps 1-5 of the module doc)."""
    roll, pitch, thrust = command[:, 0], command[:, 1], command[:, 3]
    dz = xp.cos(roll) * xp.cos(pitch)
    accel = GRAVITY * xp.stack([xp.cos(roll) * xp.sin(pitch), -xp.sin(roll)], axis=-1)
    accel = accel / dz[:, None]
    ahead = _predicted_state(obs, cfg, xp)
    if cfg.debug_speed_limit > 0.0:
        accel = _speed_limit(accel, obs["vel"], cfg.debug_speed_limit, xp)
    accel = _cylinder_filter(accel, ahead, obs, cfg, xp)
    accel, thrust = _bar_filter(accel, thrust, ahead, obs, cfg, thrust_min, thrust_max, mass, xp)
    floor_frac = xp.clip(obs["pos"][:, 2] / cfg.ground_height, 0.0, 1.0)
    limit = cfg.ground_accel + floor_frac * (cfg.max_horizontal_accel - cfg.ground_accel)
    accel = _cap_norm(accel, limit, xp)
    tx, ty = accel[:, 0] / GRAVITY, accel[:, 1] / GRAVITY
    norm = xp.sqrt(1.0 + tx * tx + ty * ty)
    new_roll = -xp.arcsin(xp.clip(ty / norm, -1.0, 1.0))
    new_pitch = xp.arctan2(tx / norm, 1.0 / norm)
    return xp.stack([new_roll, new_pitch, command[:, 2], thrust], axis=-1).astype(command.dtype)


def _cap_norm(vectors: Any, limit: Any, xp: Any) -> Any:
    """Scale ``(B, 2)`` vectors down to at most ``limit`` (scalar or ``(B,)``)."""
    norm = xp.sqrt(xp.sum(vectors * vectors, axis=-1)) + 1e-9
    return vectors * xp.minimum(1.0, limit / norm)[:, None]


def _predicted_state(obs: dict[str, Any], cfg: SafetyConfig, xp: Any) -> tuple[Any, Any]:
    """Position and velocity after the attitude lag and the command delay (u22's ``_pred_obs``).

    The current acceleration follows from the attitude at hover thrust (u22 without its state
    predictor); it persists for ``attitude_lag``, then the drone moves on for ``command_delay``.
    """
    up = quat_to_rotmat(obs["quat"], xp)[:, :, 2]
    accel = up * GRAVITY - xp.asarray([0.0, 0.0, GRAVITY], dtype=up.dtype)
    lag = cfg.attitude_lag
    pos = obs["pos"] + 0.5 * lag * lag * accel
    vel = obs["vel"] + lag * accel
    return pos + cfg.command_delay * vel, vel


def _speed_limit(accel: Any, vel: Any, v_max: float, xp: Any) -> Any:
    """First-order barrier ``h = v_max - |v_xy|``: ``n.a <= k (v_max - |v_xy|)``."""
    v = vel[:, :2]
    speed = xp.sqrt(xp.sum(v * v, axis=-1)) + 1e-6
    direction = v / speed[:, None]
    excess = xp.sum(direction * accel, axis=-1) - SPEED_LIMIT_GAIN * (v_max - speed)
    return accel - xp.maximum(excess, 0.0)[:, None] * direction


def _framed_gates(obs: dict[str, Any], cfg: SafetyConfig, n_gates: int, xp: Any) -> Any:
    """``(B, G)``: gates whose frames get barriers (all but the next ``free_next_gates``)."""
    batch = obs["pos"].shape[0]
    if cfg.free_next_gates <= 0:
        return xp.ones((batch, n_gates), dtype=bool)
    seq = xp.asarray(obs["gate_sequence"])
    seq = xp.broadcast_to(seq[None], (batch, seq.shape[0])) if seq.ndim == 1 else seq.reshape((batch, -1))
    passed = xp.asarray(obs["n_gates_passed"]).reshape((batch,)).astype(int)
    ids = xp.arange(n_gates)
    framed = xp.ones((batch, n_gates), dtype=bool)
    for k in range(cfg.free_next_gates):
        index = passed + k
        inside = index < seq.shape[1]
        gate = xp.take_along_axis(seq, xp.clip(index, 0, seq.shape[1] - 1)[:, None], axis=1)
        framed = framed & ~((ids[None, :] == gate) & inside[:, None])
    return framed


def _cylinders(pos: Any, obs: dict[str, Any], cfg: SafetyConfig, xp: Any) -> tuple[Any, Any, Any]:
    """Vertical cylinders: centres ``(B, K, 2)``, radii ``(B, K)``, active flags ``(B, K)``."""
    batch, n_poles = obs["obstacles_pos"].shape[:2]
    unseen = 1.0 - obs["obstacles_visited"].astype(pos.dtype)
    centres = [obs["obstacles_pos"][..., :2]]
    radii = [cfg.pole_radius + cfg.unseen_pole_extra * unseen]
    active = [xp.broadcast_to((pos[:, 2] < cfg.pole_top_z)[:, None], (batch, n_poles))]
    gates_pos = obs["gates_pos"]
    n_gates = gates_pos.shape[1]
    gate_rot = quat_to_rotmat(obs["gates_quat"].reshape((batch * n_gates, 4)), xp)
    lateral = gate_rot.reshape((batch, n_gates, 3, 3))[:, :, :2, 1]  # horizontal gate y axis
    near = xp.abs(pos[:, None, 2] - gates_pos[..., 2]) < cfg.post_active_dz
    near = near & _framed_gates(obs, cfg, n_gates, xp)
    # the env collides with the drone's box (half 0.07 m, turning with the drone), not a sphere:
    # its half-width along the bar direction replaces the sphere radius
    drone_rot = quat_to_rotmat(obs["quat"], xp)
    yaw = xp.arctan2(drone_rot[:, 1, 0], drone_rot[:, 0, 0])
    unit = lateral / xp.sqrt(xp.sum(lateral * lateral, axis=-1, keepdims=True) + 1e-9)
    c, s = xp.cos(yaw)[:, None], xp.sin(yaw)[:, None]
    half_width = 0.07 * (
        xp.abs(c * unit[..., 0] + s * unit[..., 1]) + xp.abs(-s * unit[..., 0] + c * unit[..., 1])
    )
    post_radius = cfg.post_radius + half_width - SPHERE_RADIUS + cfg.post_box_extra
    for sign in (1.0, -1.0):
        for offset in cfg.post_offsets:
            centres.append(gates_pos[..., :2] + sign * offset * lateral)
            radii.append(post_radius)
            active.append(near)
    centres.append(gates_pos[..., :2])
    radii.append(xp.zeros_like(post_radius) + cfg.stand_radius)
    active.append(pos[:, None, 2] < gates_pos[..., 2] + GATE_STAND_TOP_Z + cfg.stand_active_dz)
    return (
        xp.concatenate(centres, axis=1),
        xp.concatenate(radii, axis=1),
        xp.concatenate(active, axis=1),
    )


def _cylinder_filter(
    accel: Any, ahead: tuple[Any, Any], obs: dict[str, Any], cfg: SafetyConfig, xp: Any
) -> Any:
    """Predictive barriers for the vertical cylinders and the walls (u22's ``cbf_filter_pred``)."""
    pos, vel = ahead
    centres, radii, active = _cylinders(pos, obs, cfg, xp)
    horizon, gain = cfg.lookahead_time, cfg.barrier_gain
    offsets = pos[:, None, :2] - centres  # cylinder -> drone
    dist = xp.sqrt(xp.sum(offsets * offsets, axis=-1)) + 1e-6
    order = xp.argsort(-dist, axis=-1)  # farthest first, nearest last
    v = vel[:, :2]
    speed2 = xp.sum(v * v, axis=-1) + 1e-6
    for k in range(centres.shape[1]):
        j = order[:, k]
        q = xp.take_along_axis(offsets, j[:, None, None], axis=1)[:, 0]
        d = xp.take_along_axis(dist, j[:, None], axis=1)[:, 0]
        r = xp.take_along_axis(radii, j[:, None], axis=1)[:, 0]
        on = xp.take_along_axis(active, j[:, None], axis=1)[:, 0]
        t_closest = xp.clip(-xp.sum(q * v, axis=-1) / speed2, 0.0, horizon)
        m = q + v * t_closest[:, None]
        m_norm = xp.sqrt(xp.sum(m * m, axis=-1)) + 1e-6
        normal = m / m_norm[:, None]
        h = m_norm - r
        lhs = t_closest * xp.sum(normal * accel, axis=-1)
        bound = -gain * h - xp.sum(normal * v, axis=-1)
        violated = on & (d < 1.5) & (t_closest > 1e-3) & (lhs < bound)
        push = xp.where(violated, (bound - lhs) / xp.maximum(t_closest, 1e-3), 0.0)
        accel = accel + push[:, None] * normal
    for axis, limit in enumerate(cfg.arena_half_extent):
        unit = xp.asarray([1.0 - axis, float(axis)], dtype=accel.dtype)
        for sign in (1.0, -1.0):
            v_out = sign * v[:, axis]  # speed towards this wall
            h = limit - cfg.wall_margin - sign * pos[:, axis] - horizon * xp.maximum(v_out, 0.0)
            a_out = sign * accel[:, axis]
            upper = (gain * h - v_out) / horizon
            excess = xp.where((v_out > 0) & (a_out > upper), a_out - upper, 0.0)
            accel = accel - (sign * excess)[:, None] * unit
    return _cap_norm(accel, cfg.max_horizontal_accel, xp)


def _bar_filter(
    accel: Any,
    thrust: Any,
    ahead: tuple[Any, Any],
    obs: dict[str, Any],
    cfg: SafetyConfig,
    thrust_min: float,
    thrust_max: float,
    mass: float,
    xp: Any,
) -> tuple[Any, Any]:
    """Predictive barriers for the top/bottom gate bars (u22's ``bar_filter``, ``bar_pred``)."""
    pos, vel = ahead
    batch = pos.shape[0]
    cos_tilt = 1.0 / xp.sqrt(1.0 + xp.sum(accel * accel, axis=-1) / GRAVITY**2)
    accel_z0 = thrust * cos_tilt / mass - GRAVITY
    acc = xp.concatenate([accel, accel_z0[:, None]], axis=-1)
    gates_pos = obs["gates_pos"]
    n_gates = gates_pos.shape[1]
    gate_rot = quat_to_rotmat(obs["gates_quat"].reshape((batch * n_gates, 4)), xp)
    gate_rot = gate_rot.reshape((batch, n_gates, 3, 3))
    bar_axis, up = gate_rot[..., 1], gate_rot[..., 2]
    local = xp.einsum("bgji,bgj->bgi", gate_rot, pos[:, None, :] - gates_pos)
    near = (xp.abs(local[..., 1]) < cfg.bar_half_length) & (xp.abs(local[..., 0]) < 1.0)
    near = near & _framed_gates(obs, cfg, n_gates, xp)
    weight = xp.asarray(
        [cfg.bar_vertical_preference, cfg.bar_vertical_preference, 1.0], dtype=pos.dtype
    )
    v_rel = vel[:, None, :] - xp.sum(vel[:, None, :] * bar_axis, axis=-1, keepdims=True) * bar_axis
    for sign in (1.0, -1.0):
        for offset in cfg.bar_offsets:
            q = pos[:, None, :] - (gates_pos + sign * offset * up)
            q = q - xp.sum(q * bar_axis, axis=-1, keepdims=True) * bar_axis
            d = xp.sqrt(xp.sum(q * q, axis=-1)) + 1e-6
            t_closest = xp.clip(
                -xp.sum(q * v_rel, axis=-1) / (xp.sum(v_rel * v_rel, axis=-1) + 1e-6),
                0.0,
                cfg.lookahead_time,
            )
            m = q + v_rel * t_closest[..., None]
            m_norm = xp.sqrt(xp.sum(m * m, axis=-1)) + 1e-6
            normal = m / m_norm[..., None]
            bound = -cfg.barrier_gain * (m_norm - cfg.bar_radius) - xp.sum(normal * v_rel, axis=-1)
            for g in range(n_gates):
                n_g = normal[:, g]
                lhs = t_closest[:, g] * xp.sum(n_g * acc, axis=-1)
                denom = t_closest[:, g] * xp.sum(n_g * n_g * weight, axis=-1) + 1e-9
                violated = near[:, g] & (d[:, g] < 1.0) & (t_closest[:, g] > 1e-3)
                violated = violated & (lhs < bound[:, g])
                push = xp.where(violated, (bound[:, g] - lhs) / xp.maximum(denom, 1e-4), 0.0)
                acc = acc + push[:, None] * weight * n_g
    new_accel = _cap_norm(acc[:, :2], cfg.max_horizontal_accel, xp)
    cos_new = 1.0 / xp.sqrt(1.0 + xp.sum(new_accel * new_accel, axis=-1) / GRAVITY**2)
    new_thrust = xp.clip(mass * (acc[:, 2] + GRAVITY) / cos_new, thrust_min, thrust_max)
    return new_accel, new_thrust
