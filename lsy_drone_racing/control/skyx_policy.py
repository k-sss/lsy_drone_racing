"""SkyX policy: gate geometry, network input, network forward pass and action decoding.

The same functions run with NumPy (deployment) and ``jax.numpy`` (training): pass the array
module as ``xp``. All arrays are batched (leading dimension = number of drones / worlds).

Pipeline of one control step (``skyx_racer.py``)::

    observation -> policy_input -> policy_mean -> action_to_acceleration
                -> [skyx_safety.apply_safety] -> acceleration_to_command

Network input (77 values + 6 optional, "canonical frame": all horizontal vectors are rotated into the frame
whose x axis is the horizontal passing direction of the next gate, so the policy is invariant to
the yaw of the track):

=====================================================================  ====
world position                                                            3
heading of the canonical frame (cos, sin)                                 2
velocity, previous velocity                                             3+3
drone body axes (rotation matrix)                                         9
angular velocity (rotated to the world frame, then canonical)             3
next gate: 4 corners relative to the drone, vertical part of its normal  12+1
drone position and velocity in the frame of the next gate               3+3
gate after next: 4 corners, normal                                      12+3
2 nearest poles: offset, closest-approach offset, time to closest app.  4+4+2
previous action                                                           3
drone position and velocity in the frame of the gate passed last        3+3
speed level / 3                                                           1
optional: nearest other gate: centre offset / 2, normal (unsigned)        3+3
=====================================================================  ====

``policy_input`` always returns all 83 values; ``policy_mean`` uses as many as the weights were
trained with (77 for every policy trained before the optional block existed), so old weight
files work unchanged. "Other gate" = any gate except the next gate, the gate after next and the
gate passed last (those three are already in the input).

Action (3 values in [-1, 1]): tilt along the canonical x and y axes (``tan(a * max_tilt)``, i.e.
a desired horizontal acceleration) and collective thrust between the thrust limits.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

GATE_HALF = 0.2
"""Half width of the square gate opening (m)."""
GRAVITY = 9.81
N_INPUTS = 77
"""Network inputs without the optional block."""
N_OTHER_GATE_INPUTS = 6
"""Optional block: nearest other gate (centre offset / 2 and normal, canonical frame)."""
N_ACTIONS = 3
_CORNERS = ((0.0, 1.0, 1.0), (0.0, -1.0, 1.0), (0.0, -1.0, -1.0), (0.0, 1.0, -1.0))
"""Gate opening corners in the gate frame (x = normal), in units of ``GATE_HALF``."""
FIRST_GATE_PREVIOUS_POSITION = (2.0, 0.0, 0.0)
"""Placeholder for "position in the frame of the gate passed last" before the first gate."""


@dataclass(frozen=True)
class PolicyConfig:
    """Settings the policy was trained with (stored with the weights)."""

    max_tilt: float = 1.0
    """Tilt (rad) that corresponds to action +-1."""
    speed_level: float = 4.0
    """Speed level (m/s) given to the policy as input; in training also the speed above which
    the overspeed penalty starts."""


# ------------------------------------------------------------------------------ geometry
def quat_to_rotmat(q, xp):
    """xyzw quaternion (..., 4) -> rotation matrix (..., 3, 3) (body -> world).

    Same function as in ``skyx_safety`` (each module keeps its own copy so that neither imports
    the other; ``training/tests`` checks that the copies agree).
    """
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


def gate_targets(obs, xp):
    """Gate indices and passing directions (+-1) of the next two gates in the sequence."""
    seq = obs["gate_sequence"]
    sdir = obs["gate_sequence_direction"]
    n_seq = seq.shape[-1]
    k1 = xp.clip(obs["n_gates_passed"], 0, n_seq - 1)
    k2 = xp.clip(k1 + 1, 0, n_seq - 1)
    ar = xp.arange(seq.shape[0])
    return seq[ar, k1], sdir[ar, k1], seq[ar, k2], sdir[ar, k2]


def gate_corners(obs, gate, direction, xp):
    """Corners of gate ``gate`` relative to the drone (n, 12) and its signed normal (n, 3)."""
    ar = xp.arange(gate.shape[0])
    center = obs["gates_pos"][ar, gate]
    rot = quat_to_rotmat(obs["gates_quat"][ar, gate], xp)
    corners = xp.asarray(_CORNERS, dtype=center.dtype) * GATE_HALF
    world = center[:, None, :] + xp.einsum("nij,kj->nki", rot, corners)
    rel = world - obs["pos"][:, None, :]
    normal = rot[:, :, 0] * direction[:, None].astype(center.dtype)
    return rel.reshape(rel.shape[0], 12), normal


def gate_local(obs, xp, previous=False):
    """Drone position and velocity in the frame of the next gate (x = passing direction).

    With ``previous=True``: in the frame of the gate passed last.
    """
    gate, direction, _, _ = gate_targets(obs, xp)
    if previous:
        k0 = xp.clip(obs["n_gates_passed"] - 1, 0, obs["gate_sequence"].shape[-1] - 1)
        ar_ = xp.arange(gate.shape[0])
        gate = obs["gate_sequence"][ar_, k0]
        direction = obs["gate_sequence_direction"][ar_, k0]
    ar = xp.arange(gate.shape[0])
    center = obs["gates_pos"][ar, gate]
    rot = quat_to_rotmat(obs["gates_quat"][ar, gate], xp)
    sign = xp.stack([direction, direction, xp.ones_like(direction)], -1).astype(center.dtype)
    local_pos = xp.einsum("nji,nj->ni", rot, obs["pos"] - center) * sign
    local_vel = xp.einsum("nji,nj->ni", rot, obs["vel"]) * sign
    return local_pos, local_vel


def target_center(obs, xp):
    """Centre of the next gate (n, 3)."""
    gate, _, _, _ = gate_targets(obs, xp)
    return obs["gates_pos"][xp.arange(gate.shape[0]), gate]


def frame_yaw(obs, xp):
    """Yaw of the canonical frame = horizontal passing direction of the next gate."""
    gate, direction, _, _ = gate_targets(obs, xp)
    rot = quat_to_rotmat(obs["gates_quat"][xp.arange(gate.shape[0]), gate], xp)
    return xp.arctan2(rot[:, 1, 0] * direction, rot[:, 0, 0] * direction)


def _to_frame(v, c, s, xp):
    """World vectors (..., 2 or 3) -> canonical frame with heading (cos c, sin s)."""
    x, y = v[..., 0], v[..., 1]
    xr, yr = c * x + s * y, -s * x + c * y
    if v.shape[-1] == 2:
        return xp.stack([xr, yr], -1)
    return xp.stack([xr, yr, v[..., 2]], -1)


def nearest_other_gate(obs, c, s, xp):
    """Centre offset / 2 and unsigned normal (canonical frame) of the nearest gate that is not
    the next gate, the gate after next or the gate passed last, (n, 6).

    If no such gate exists (track with at most 3 gates), a gate 10 m ahead is reported.
    """
    seq = obs["gate_sequence"]
    n, n_seq = seq.shape[0], seq.shape[-1]
    ar = xp.arange(n)
    k1 = xp.clip(obs["n_gates_passed"], 0, n_seq - 1)
    k2 = xp.clip(k1 + 1, 0, n_seq - 1)
    k0 = xp.clip(obs["n_gates_passed"] - 1, 0, n_seq - 1)
    excluded = xp.stack([seq[ar, k1], seq[ar, k2], seq[ar, k0]], -1)  # (n, 3)
    rel = obs["gates_pos"] - obs["pos"][:, None, :]
    dist = (rel**2).sum(-1)
    ids = xp.arange(rel.shape[1])
    is_excluded = (ids[None, :, None] == excluded[:, None, :]).any(-1)
    dist = xp.where(is_excluded, xp.inf, dist)
    nearest = xp.argmin(dist, axis=1)
    found = xp.isfinite(dist[ar, nearest])[:, None]
    offset = _to_frame(rel[ar, nearest], c, s, xp) / 2.0
    normal = _to_frame(quat_to_rotmat(obs["gates_quat"][ar, nearest], xp)[:, :, 0], c, s, xp)
    offset = xp.where(found, offset, xp.asarray((5.0, 0.0, 0.0), dtype=offset.dtype))
    normal = xp.where(found, normal, xp.asarray((1.0, 0.0, 0.0), dtype=normal.dtype))
    return xp.concatenate([offset, normal], -1)


# ------------------------------------------------------------------------------ network input
def policy_input(obs, previous_action, previous_vel, speed_level, xp):
    """Network input (n, 83) = 77 base values + nearest other gate (6); ``speed_level`` (n,) in
    m/s. Networks trained without the optional block use only the first 77 (``policy_mean``)."""
    n = obs["pos"].shape[0]
    yaw = frame_yaw(obs, xp)
    c, s = xp.cos(yaw), xp.sin(yaw)
    pos, vel = obs["pos"], obs["vel"]
    rot = quat_to_rotmat(obs["quat"], xp)
    body_axes = xp.stack([_to_frame(rot[:, :, j], c, s, xp) for j in range(3)], -1).reshape(n, 9)
    vel_h = _to_frame(vel, c, s, xp)
    previous_vel_h = _to_frame(previous_vel, c, s, xp)
    ang_vel_world = xp.einsum("nij,nj->ni", rot, obs["ang_vel"])  # obs["ang_vel"] is body frame
    ang_vel_h = _to_frame(ang_vel_world, c, s, xp)
    g1, d1, g2, d2 = gate_targets(obs, xp)
    corners1, normal1 = gate_corners(obs, g1, d1, xp)
    corners2, normal2 = gate_corners(obs, g2, d2, xp)
    corners1_h = _to_frame(corners1.reshape(n, 4, 3), c[:, None], s[:, None], xp).reshape(n, 12)
    corners2_h = _to_frame(corners2.reshape(n, 4, 3), c[:, None], s[:, None], xp).reshape(n, 12)
    normal2_h = _to_frame(normal2, c, s, xp)
    normal1_z = normal1[:, 2:3]  # horizontal part of the next gate's normal is (1, 0) by construction
    local_pos, local_vel = gate_local(obs, xp)
    prev_pos, prev_vel = gate_local(obs, xp, previous=True)
    first = (obs["n_gates_passed"] == 0)[:, None]
    prev_pos = xp.where(first, xp.asarray(FIRST_GATE_PREVIOUS_POSITION, dtype=pos.dtype), prev_pos)
    prev_vel = xp.where(first, xp.zeros_like(prev_vel), prev_vel)
    dxy = obs["obstacles_pos"][:, :, :2] - pos[:, None, :2]
    dist = xp.sqrt((dxy**2).sum(-1))
    order = xp.argsort(dist, axis=-1)[:, :2]
    near = xp.take_along_axis(dxy, order[:, :, None], axis=1)
    near_h = _to_frame(near, c[:, None], s[:, None], xp)
    vxy = vel_h[:, None, :2]
    t_cpa = xp.clip((near_h * vxy).sum(-1) / ((vxy**2).sum(-1) + 1e-3), 0.0, 2.0)
    miss = near_h - vxy * t_cpa[..., None]  # signed closest-approach offset
    level = xp.reshape(speed_level, (-1, 1)).astype(pos.dtype)
    return xp.concatenate(
        [
            pos,
            xp.stack([c, s], -1),
            vel_h,
            previous_vel_h,
            body_axes,
            ang_vel_h,
            corners1_h,
            normal1_z,
            local_pos,
            local_vel,
            corners2_h,
            normal2_h,
            near_h.reshape(n, 4),
            miss.reshape(n, 4),
            t_cpa,
            previous_action,
            prev_pos,
            prev_vel,
            level / 3.0,
            nearest_other_gate(obs, c, s, xp),
        ],
        -1,
    )


# ------------------------------------------------------------------------------ network
def policy_mean(weights: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Deterministic action (NumPy): normalised input -> tanh MLP -> + hover offset.

    ``x`` may hold more values than the network was trained with (the optional input block):
    only the first ``len(weights["mean"])`` are used.
    """
    n_in = weights["mean"].shape[-1]
    if x.shape[-1] < n_in:
        raise ValueError(f"policy input has {x.shape[-1]} values, the weights expect {n_in}")
    x = x[..., :n_in]
    x = np.clip((x - weights["mean"]) / np.sqrt(weights["var"] + 1e-8), -10.0, 10.0)
    n_layers = sum(1 for k in weights if k.startswith("W"))
    for i in range(n_layers):
        x = x @ weights[f"W{i}"] + weights[f"b{i}"]
        if i < n_layers - 1:
            x = np.tanh(x)
    return x + weights["act_offset"]


# ------------------------------------------------------------------------------ action
def thrust_from_action(a, thrust_min, thrust_max):
    """Normalised thrust action in [-1, 1] -> collective thrust (N)."""
    return thrust_min + (a + 1.0) * 0.5 * (thrust_max - thrust_min)


def action_to_acceleration(action, obs, cfg: PolicyConfig, thrust_min, thrust_max, xp):
    """Action (n, 3) -> desired horizontal acceleration (world, n x 2, m/s^2) and thrust (n,)."""
    a = xp.clip(action, -1.0, 1.0)
    yaw = frame_yaw(obs, xp)
    tx_h, ty_h = xp.tan(a[..., 0] * cfg.max_tilt), xp.tan(a[..., 1] * cfg.max_tilt)
    c, s = xp.cos(yaw), xp.sin(yaw)
    acc_xy = GRAVITY * xp.stack([c * tx_h - s * ty_h, s * tx_h + c * ty_h], -1)
    return acc_xy, thrust_from_action(a[..., 2], thrust_min, thrust_max)


def acceleration_to_command(acc_xy, thrust, xp):
    """Horizontal acceleration + thrust -> attitude command ``[roll, pitch, yaw=0, thrust]``."""
    tx, ty = acc_xy[:, 0] / GRAVITY, acc_xy[:, 1] / GRAVITY
    nrm = xp.sqrt(1.0 + tx**2 + ty**2)
    dx, dy, dz = tx / nrm, ty / nrm, 1.0 / nrm  # desired thrust direction
    roll = -xp.arcsin(xp.clip(dy, -1.0, 1.0))
    pitch = xp.arctan2(dx, dz)
    return xp.stack([roll, pitch, xp.zeros_like(roll), thrust], -1)


# ------------------------------------------------------------------------------ policy file
def save_policy_file(path, weights: dict[str, np.ndarray], configs: dict, source: str) -> None:
    """Write weights + the settings they were trained with (``configs``: name -> dataclass)."""
    out = {k: np.asarray(v) for k, v in weights.items()}
    for name, cfg in configs.items():
        for f in dataclasses.fields(cfg):
            out[f"{name}.{f.name}"] = np.asarray(getattr(cfg, f.name))
    out["source"] = np.asarray(source)
    np.savez(path, **out)


def load_policy_file(path, config_classes: dict) -> tuple[dict, dict, str]:
    """Read a file written by ``save_policy_file``; every setting must be present.

    Returns:
        (weights, configs: name -> dataclass instance, source description)
    """
    with np.load(path) as f:
        arrays = {k: f[k] for k in f.files}
    configs = {}
    for name, cls in config_classes.items():
        values = {}
        for fld in dataclasses.fields(cls):
            key = f"{name}.{fld.name}"
            if key not in arrays:
                raise KeyError(f"{path}: setting {key} missing (file from an older version?)")
            v = arrays.pop(key)
            values[fld.name] = tuple(float(x) for x in v) if v.ndim else v.item()
        configs[name] = cls(**values)
    source = str(arrays.pop("source", "unknown"))
    unknown = [k for k in arrays if "." in k]
    if unknown:
        raise KeyError(f"{path}: unknown settings {unknown}")
    weights = {k: v.astype(np.float64) for k, v in arrays.items()}
    return weights, configs, source

# ------------------------------------------------------------------------------ takeoff (deployment)
TAKEOFF_MAX_TILT = 0.5236
"""Tilt limit (rad, 30 deg) of the deployed command until the drone is ``TAKEOFF_HEIGHT`` above the
ground before the first gate: the real motors deliver 65-84 % of the nominal thrust, and the
policy's takeoff tilt (up to 60 deg) then lacks lift and drags the drone over the floor (official
simulation with the thrust capped at 70 %: real track 45 % -> 90 % success with the limit; no change
at full thrust)."""
TAKEOFF_HEIGHT = 0.25


def takeoff_tilt_limit(command, obs):
    """Attitude command ``[roll, pitch, yaw, thrust]`` with the takeoff tilt limit (NumPy, one drone)."""
    if obs["pos"][2] >= TAKEOFF_HEIGHT or int(obs["n_gates_passed"]) > 0:
        return command
    tilt = np.arccos(np.clip(np.cos(command[0]) * np.cos(command[1]), -1.0, 1.0))
    if tilt <= TAKEOFF_MAX_TILT:
        return command
    scale = TAKEOFF_MAX_TILT / tilt
    out = np.array(command, dtype=np.float64)
    out[:2] = out[:2] * scale
    return out
