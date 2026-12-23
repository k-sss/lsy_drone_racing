"""SkyX racing policy: the per-step computation shared by training and deployment.

One control step (every 20 ms) is

    observation ─► policy_input ─► mlp_forward ─► command_from_action ─► attitude command
                   (features)       (network)      (decode + safety)

``act`` chains these steps for the deployed controller. The training environment calls the same
three functions, only adding exploration noise between ``mlp_forward`` and
``command_from_action``. This keeps the order of operations in one place.

All functions take an array namespace ``xp`` (``numpy`` or ``jax.numpy``) and work on batches
(leading dimension ``B``). Only operations available in both namespaces are used, so NumPy and JAX
give identical results (checked by ``training/tests/test_skyx_consistency.py``).

The deployment file format (``skyx_racer.npz``) is defined here as well
(``policy_to_npz_dict`` / ``policy_from_npz_dict``), so writer and reader cannot drift apart.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, NamedTuple

import numpy as np

from lsy_drone_racing.control.skyx_reference_path import (
    GATE_OPENING_HALF_SIZE,
    PATH_GATE_OFFSET,
    gather_rows,
    quat_to_rotmat,
    reference_path,
    sequence_gate_pose,
)
from lsy_drone_racing.control.skyx_safety import SafetyConfig, apply_safety

ACTION_DIM = 3
"""Network outputs: roll, pitch, collective thrust (yaw is always commanded to 0)."""
FEATURE_VERSIONS = (1, 2, 3, 4)
"""Implemented feature versions (layouts in ``policy_input``). Version 1 gives the full attitude
and body-frame rates; version 2 is yaw invariant (used with ``action_frame = "heading"``); version
3 adds the reference path (``reference_path``); version 4 plans the path around the gates' frame
bars too and gives the policy a speed command (an upper speed it is trained to respect)."""
ACTION_FRAMES = ("body", "heading")
"""Meaning of the network's first two outputs. ``"body"``: roll and pitch, sent unchanged (yaw is
commanded to 0, so this is the world frame). ``"heading"``: desired horizontal tilt of the thrust
axis (forward, left) relative to the target gate's passing direction; it is rotated into the world
frame and converted exactly to roll/pitch, so features and actions share one frame."""
LATENCY_COMPENSATIONS = ("none",)
"""Implemented latency compensations. ``"state_prediction"`` is added only if experiment E1 shows
that the action history is not enough (see ``training/README.md``)."""
SPEED_COMMAND_SCALE = 8.0
"""Speed commands (m/s) are divided by this in the features."""
N_NEAREST_POLES = 2
"""Number of nearest obstacle poles given to the policy."""
NPZ_FORMAT_VERSION = 1
"""Version of the deployment file layout written by ``policy_to_npz_dict``."""


@dataclass(frozen=True)
class PolicyConfig:
    """Settings that define what the policy sees and how its output is turned into a command.

    These settings are fixed when a policy is trained and are stored in the deployment npz, so the
    controller always runs a policy with the settings it was trained with.

    Attributes:
        feature_version: Version of the observation features (see ``FEATURE_VERSIONS``).
        action_history_len: Number of previous network outputs included in the features. Together
            with random command delays in training, this lets the policy compensate for latency.
        max_tilt: Maximum tilt angle in rad. With a thrust-to-weight ratio of about 1.88, altitude
            can no longer be held above roughly 1.0 rad (cos 1.0 * 1.88 = 1.02).
        latency_compensation: Latency handling in the controller (see ``LATENCY_COMPENSATIONS``).
        action_frame: Frame of the roll/pitch output (see ``ACTION_FRAMES``). ``"heading"``
            requires ``feature_version >= 2`` and vice versa.
        speed_command: Feature version 4: speed limit in m/s given to the policy in deployment
            (in training it is drawn per episode). The default 8 m/s is about the top speed
            reachable on the longest Level 3 straight, i.e. practically no limit. Lower it for
            first real flights; the controller also reads ``SKYX_SPEED_COMMAND``.
        path_gate_offset: Feature versions 3-4: distance of the reference path's entry and
            exit points from the gate centre (``reference_path``; m).
    """

    feature_version: int = 1
    action_history_len: int = 2
    max_tilt: float = 1.0
    latency_compensation: str = "none"
    action_frame: str = "body"
    speed_command: float = 8.0
    path_gate_offset: float = PATH_GATE_OFFSET

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not 0.0 < self.path_gate_offset <= 1.0:
            raise ValueError("path_gate_offset must be in (0, 1] m")
        if self.feature_version not in FEATURE_VERSIONS:
            raise ValueError(f"Unknown feature_version {self.feature_version}")
        if self.action_history_len < 0:
            raise ValueError("action_history_len must be >= 0")
        if not 0.0 < self.max_tilt < np.pi / 2:
            raise ValueError("max_tilt must be in (0, pi/2)")
        if self.latency_compensation not in LATENCY_COMPENSATIONS:
            raise ValueError(f"Unknown latency_compensation {self.latency_compensation!r}")
        if self.action_frame not in ACTION_FRAMES:
            raise ValueError(f"Unknown action_frame {self.action_frame!r}")
        if (self.feature_version >= 2) != (self.action_frame == "heading"):
            raise ValueError("feature_version >= 2 and action_frame 'heading' go together")


class PolicyMemory(NamedTuple):
    """Per-drone state the policy carries from one step to the next.

    Attributes:
        action_history: Previous network outputs, newest first, shape
            ``(B, action_history_len, 3)``. With ``action_frame = "heading"`` the roll/pitch part
            is stored rotated into the world frame, so it stays meaningful when the target gate
            (and with it the heading frame) changes.
        prev_vel: Velocity (world frame) observed in the previous step, shape ``(B, 3)``. With the
            current velocity it gives the acceleration actually achieved, from which the policy can
            infer mass and thrust deviations.
        start_pos: Drone position at the start of the episode, ``(B, 3)``: where the reference
            path to the first gate starts (feature versions 3 and 4).
        speed_command: Speed limit in m/s for this episode, ``(B,)`` (feature version 4).
    """

    action_history: Any
    prev_vel: Any
    start_pos: Any = None
    speed_command: Any = None


def feature_dim(cfg: PolicyConfig) -> int:
    """Length of the feature vector produced by ``policy_input``.

    Args:
        cfg: Policy settings.

    Returns:
        Number of features.
    """
    if cfg.feature_version in FEATURE_VERSIONS:
        attitude = 9 if cfg.feature_version == 1 else 3  # rotation matrix | thrust axis
        drone = 3 + 2 + 3 + 3 + attitude + 3  # pos, heading, vel, prev vel, attitude, body rates
        gates = 2 * 16 + 6  # next two gates, drone in target-gate frame
        surroundings = 3 * N_NEAREST_POLES + 6 + 1  # poles, nearest other gate, remaining passes
        if cfg.feature_version >= 2:
            gates += 6  # drone in the frame of the gate just passed
            surroundings += 3 * N_NEAREST_POLES  # closest approach to the nearest poles
        path = 5 * 3 + 2 if cfg.feature_version >= 3 else 0  # path points, detour flags
        path += 1 if cfg.feature_version == 4 else 0  # speed command
        return drone + gates + surroundings + path + ACTION_DIM * cfg.action_history_len
    raise ValueError(f"Unknown feature_version {cfg.feature_version}")


def init_memory(
    obs: dict[str, Any], cfg: PolicyConfig, xp: Any, speed_command: Any = None
) -> PolicyMemory:
    """Memory at the start of an episode.

    The previous velocity is set to the current one, so the first step does not see a fake
    acceleration (episodes in training may start in the air with a velocity).

    Args:
        obs: Batched observation at the start of the episode.
        cfg: Policy settings.
        xp: Array namespace.
        speed_command: Speed limit per drone ``(B,)``; default ``cfg.speed_command``.

    Returns:
        Initial memory.
    """
    batch = obs["pos"].shape[0]
    if speed_command is None:
        speed_command = xp.full((batch,), cfg.speed_command, dtype=xp.float32)
    return PolicyMemory(
        action_history=xp.zeros((batch, cfg.action_history_len, ACTION_DIM), dtype=xp.float32),
        prev_vel=obs["vel"].astype(xp.float32),
        start_pos=obs["pos"].astype(xp.float32),
        speed_command=speed_command,
    )


def update_memory(
    memory: PolicyMemory, action: Any, obs: dict[str, Any], cfg: PolicyConfig, xp: Any
) -> PolicyMemory:
    """Store this step's network output and observed velocity for the next step.

    Args:
        memory: Memory before the step.
        action: Network output of this step in ``[-1, 1]``, shape ``(B, 3)``.
        obs: Batched observation of this step.
        cfg: Policy settings.
        xp: Array namespace.

    Returns:
        Memory after the step.
    """
    history = memory.action_history
    if history.shape[1] > 0:
        newest = action_in_world_frame(action, obs, cfg, xp).astype(history.dtype)[:, None, :]
        history = xp.concatenate([newest, history[:, :-1]], axis=1)
    return PolicyMemory(
        action_history=history,
        prev_vel=obs["vel"].astype(xp.float32),
        start_pos=memory.start_pos,
        speed_command=memory.speed_command,
    )


# --------------------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------------------
def _to_frame(vectors: Any, rotmat: Any, xp: Any) -> Any:
    """Express world-frame vectors in the frame whose axes are the columns of ``rotmat``.

    Args:
        vectors: Shape ``(B, 3)``.
        rotmat: Shape ``(B, 3, 3)``.
        xp: Array namespace.

    Returns:
        Shape ``(B, 3)``.
    """
    return xp.einsum("bij,bi->bj", rotmat, vectors)


def _gate_features(obs: dict[str, Any], pass_index: Any, xp: Any) -> Any:
    """Corners, passing direction and pose flag of one gate of the sequence (16 values).

    Args:
        obs: Batched observation.
        pass_index: Index into the gate sequence, shape ``(B,)``.
        xp: Array namespace.

    Returns:
        Shape ``(B, 16)``: four opening corners relative to the drone (``/2``), passing direction,
        exact-pose flag.
    """
    _, center, frame, known = sequence_gate_pose(obs, pass_index, xp)
    h = GATE_OPENING_HALF_SIZE
    ey, ez = frame[..., :, 1], frame[..., :, 2]
    rel = center - obs["pos"]
    corners = [rel + sy * h * ey + sz * h * ez for sy, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    return xp.concatenate([c / 2.0 for c in corners] + [frame[..., :, 0], known[:, None]], axis=-1)


def _nearest_poles(obs: dict[str, Any], heading: Any, xp: Any) -> Any:
    """Horizontal offset and exact-position flag of the nearest obstacle poles.

    Args:
        obs: Batched observation.
        heading: Function rotating ``(B, ..., 2|3)`` world vectors into the heading frame.
        xp: Array namespace.

    Returns:
        Shape ``(B, 3 * N_NEAREST_POLES)``: per pole ``dx/2, dy/2, known``, nearest first.
    """
    rel = obs["obstacles_pos"][..., :2] - obs["pos"][:, None, :2]
    order = xp.argsort(xp.sum(rel * rel, axis=-1), axis=1)[:, :N_NEAREST_POLES]
    rel = heading(xp.take_along_axis(rel, order[..., None], axis=1))
    known = xp.take_along_axis(obs["obstacles_visited"].astype(rel.dtype), order, axis=1)
    per_pole = xp.concatenate([rel / 2.0, known[..., None]], axis=-1)
    return per_pole.reshape((rel.shape[0], -1))


def _nearest_other_gate(obs: dict[str, Any], target_id: Any, heading: Any, xp: Any) -> Any:
    """Centre offset and normal of the nearest gate that is not the current target.

    Other gates are obstacles too: most failures of earlier policies on unseen tracks were
    collisions with the frame or stand of a gate that was not being passed.

    Args:
        obs: Batched observation.
        target_id: Id of the current target gate, shape ``(B,)``.
        heading: Function rotating ``(B, ..., 3)`` world vectors into the heading frame.
        xp: Array namespace.

    Returns:
        Shape ``(B, 6)``: centre offset ``/2`` and gate normal, in the heading frame.
    """
    rel = obs["gates_pos"] - obs["pos"][:, None, :]
    dist = xp.sum(rel * rel, axis=-1)
    is_target = xp.arange(rel.shape[1])[None, :] == target_id[:, None]
    nearest = xp.argmin(xp.where(is_target, xp.inf, dist), axis=1)
    normal = quat_to_rotmat(gather_rows(obs["gates_quat"], nearest, xp), xp)[..., :, 0]
    return xp.concatenate([heading(gather_rows(rel, nearest, xp)) / 2.0, heading(normal)], axis=-1)


def _heading(frame: Any, xp: Any) -> tuple[Any, Any]:
    """Cosine and sine of the horizontal passing direction of a gate frame.

    Args:
        frame: Gate frame from ``_target_gate``, shape ``(B, 3, 3)``.
        xp: Array namespace.

    Returns:
        ``cos`` and ``sin`` of the heading, each of shape ``(B,)``.
    """
    nx, ny = frame[:, 0, 0], frame[:, 1, 0]
    norm = xp.sqrt(nx * nx + ny * ny) + 1e-9
    return nx / norm, ny / norm


def _rotate_yaw(vectors: Any, cos: Any, sin: Any, xp: Any) -> Any:
    """Rotate world vectors by ``-heading`` about z, i.e. express them in the heading frame.

    Args:
        vectors: Shape ``(B, ..., 3)``, or ``(B, ..., 2)`` for horizontal vectors.
        cos: Cosine of the heading, shape ``(B,)``.
        sin: Sine of the heading, shape ``(B,)``.
        xp: Array namespace.

    Returns:
        Rotated vectors with the shape of ``vectors``.
    """
    shape = (-1,) + (1,) * (vectors.ndim - 2)
    c, s = cos.reshape(shape), sin.reshape(shape)
    x, y = vectors[..., 0], vectors[..., 1]
    parts = [c * x + s * y, -s * x + c * y]
    if vectors.shape[-1] == 3:
        parts.append(vectors[..., 2])
    return xp.stack(parts, axis=-1)


def _target_heading(obs: dict[str, Any], xp: Any) -> tuple[Any, Any]:
    """Cosine and sine of the passing direction of the current target gate, each ``(B,)``."""
    n_passes = obs["gate_sequence"].shape[-1]
    passed = obs["n_gates_passed"].astype(xp.int32).reshape((-1,))
    _, _, frame, _ = sequence_gate_pose(obs, xp.clip(passed, 0, n_passes - 1), xp)
    return _heading(frame, xp)


def action_in_world_frame(action: Any, obs: dict[str, Any], cfg: PolicyConfig, xp: Any) -> Any:
    """Clipped network output with its horizontal part expressed in the world frame.

    For ``action_frame = "heading"`` the first two outputs are a horizontal vector in the heading
    frame (forward, left), so changing the frame is a planar rotation.

    Args:
        action: Network output, shape ``(B, 3)``.
        obs: Batched observation.
        cfg: Policy settings.
        xp: Array namespace.

    Returns:
        Shape ``(B, 3)``. Unchanged (only clipped) for ``action_frame = "body"``.
    """
    a = xp.clip(action, -1.0, 1.0)
    if cfg.action_frame == "body":
        return a
    cos, sin = _target_heading(obs, xp)
    tilt = _rotate_yaw(a[:, :2], cos, -sin, xp)  # heading frame -> world frame
    return xp.concatenate([tilt, a[:, 2:]], axis=-1)


def _previous_gate_local(obs: dict[str, Any], xp: Any) -> Any:
    """Drone position and velocity (/3) in the frame of the gate just passed (6 values).

    Right after a gate the drone must clear its frame before turning towards the next gate.
    Before the first gate: position ``[2, 0, 0]`` (far behind the gate) and zero velocity.
    """
    passed = obs["n_gates_passed"].astype(xp.int32).reshape((-1,))
    n_passes = obs["gate_sequence"].shape[-1]
    _, center, frame, _ = sequence_gate_pose(obs, xp.clip(passed - 1, 0, n_passes - 1), xp)
    local_pos = xp.clip(_to_frame(obs["pos"] - center, frame, xp), -2.0, 2.0)
    local_vel = _to_frame(obs["vel"], frame, xp) / 3.0
    first = (passed <= 0)[:, None]
    placeholder = xp.zeros_like(local_pos) + xp.asarray([2.0, 0.0, 0.0], dtype=local_pos.dtype)
    return xp.concatenate(
        [xp.where(first, placeholder, local_pos), xp.where(first, 0.0 * local_vel, local_vel)],
        axis=-1,
    )


def _pole_approach(obs: dict[str, Any], heading: Any, xp: Any) -> Any:
    """Closest approach to the nearest poles if the drone kept its horizontal velocity.

    Per pole (nearest first): offset at closest approach in the heading frame (/2) and time to
    closest approach in s (clipped to [0, 2], /2). ``3 * N_NEAREST_POLES`` values.
    """
    rel = obs["obstacles_pos"][..., :2] - obs["pos"][:, None, :2]
    order = xp.argsort(xp.sum(rel * rel, axis=-1), axis=1)[:, :N_NEAREST_POLES]
    rel = heading(xp.take_along_axis(rel, order[..., None], axis=1))  # (B, P, 2)
    vel = heading(obs["vel"][:, :2])[:, None, :]  # (B, 1, 2)
    speed2 = xp.sum(vel * vel, axis=-1) + 1e-3
    t = xp.clip(xp.sum(rel * vel, axis=-1) / speed2, 0.0, 2.0)  # (B, P)
    miss = rel - vel * t[..., None]
    per_pole = xp.concatenate([miss / 2.0, t[..., None] / 2.0], axis=-1)
    return per_pole.reshape((rel.shape[0], -1))


def _path_features(
    obs: dict[str, Any],
    memory: PolicyMemory,
    heading: Any,
    xp: Any,
    include_gate_posts: bool,
    gate_offset: float,
) -> Any:
    """Reference path features (17 values).

    Detour 1, entry 1, exit 1, detour 2, entry 2 relative to the drone (/2, heading frame) and
    the two detour flags.
    """
    path = reference_path(obs, memory.start_pos, xp, include_gate_posts, gate_offset)
    points = path["points"][:, (1, 2, 4, 5, 6)]  # the gate centre is in the gate features
    rel = heading(points - obs["pos"][:, None, :]) / 2.0
    return xp.concatenate([rel.reshape((rel.shape[0], -1)), path["detour_flags"]], axis=-1)


def policy_input(obs: dict[str, Any], memory: PolicyMemory, cfg: PolicyConfig, xp: Any) -> Any:
    """Feature vector of the policy.

    The track is described only by relative quantities, so a policy cannot memorise one layout.
    World-frame vectors are rotated into the *heading frame* of the target gate (z up, x along the
    horizontal passing direction): the same situation on a rotated track then gives the same
    features. The absolute position and the heading itself are kept because the arena walls and
    the ground are fixed in the world.

    Version 1 gives the full rotation matrix and body-frame rates. Since yaw is held at 0, both
    depend on the world direction, so version 1 is not truly rotation invariant. Version 2 (with
    heading-frame actions) gives only the thrust axis and the rates in the heading frame, and the
    action history rotated into the heading frame: everything the policy sees and outputs is then
    relative to the target gate.

    Version 2 also adds the drone state in the frame of the gate just passed (to clear its frame
    before turning) and the closest approach to the nearest poles at the current velocity.

    Version 3 = version 2 + the reference path (``reference_path``): 17 values after index 79
    (detour 1, entry 1, exit 1, detour 2, entry 2 relative to the drone, /2, and two detour
    flags); the action history follows (103 values). Version 4 = version 3 with the path also
    avoiding the gates' frame bars, plus the speed command (/6) before the action history (104
    values).

    Layout of version 2 (``action_history_len = 2``: 86 values): 0-10 as in version 1; 11-13
    thrust axis; 14-16 body rates in the heading frame (/10); 17-48 target gate and gate after it;
    49-54 drone in target-gate frame; 55-60 drone in the frame of the gate just passed; 61-66
    nearest poles; 67-72 closest approach to them; 73-78 nearest other gate; 79 remaining passes;
    80-85 action history (rotated into the heading frame).

    Layout of version 1 (``action_history_len = 2``: 80 values):

    ==========  ====  =========================================================================
    index       size  content
    ==========  ====  =========================================================================
    0-2         3     position, world frame (/2)
    3-4         2     heading of the target gate (cos, sin)
    5-7         3     velocity (/3)
    8-10        3     velocity of the previous step (/3)
    11-19       9     body axes (rotation matrix columns)
    20-22       3     body rates (/10)
    23-38       16    target gate: 4 opening corners relative to the drone (/2), passing
                      direction, exact-pose flag
    39-54       16    gate after the target gate, same layout
    55-60       6     drone position and velocity (/3) in the target-gate frame
    61-66       6     2 nearest poles: horizontal offset (/2), exact-position flag
    67-72       6     nearest gate that is not the target: centre offset (/2), normal
    73          1     share of gate passes still to do
    74-79       6     previous 2 network outputs
    ==========  ====  =========================================================================

    All vectors except the position (0-2) and the target-gate frame (55-60) are in the heading
    frame.

    Args:
        obs: Batched observation with the keys of the race environment (``pos``, ``quat``, ``vel``,
            ``ang_vel``, ``n_gates_passed``, ``gate_sequence``, ``gate_sequence_direction``,
            ``gates_pos``, ``gates_quat``, ``gates_visited``, ``obstacles_pos``,
            ``obstacles_visited``), each with leading batch dimension ``B``.
        memory: Policy memory.
        cfg: Policy settings.
        xp: Array namespace.

    Returns:
        Features, shape ``(B, feature_dim(cfg))``, dtype float32.
    """
    if cfg.feature_version not in FEATURE_VERSIONS:
        raise ValueError(f"Unknown feature_version {cfg.feature_version}")
    n_passes = obs["gate_sequence"].shape[-1]
    passed = obs["n_gates_passed"].astype(xp.int32).reshape((-1,))
    k1 = xp.clip(passed, 0, n_passes - 1)
    k2 = xp.clip(passed + 1, 0, n_passes - 1)
    target_id, center, frame, _ = sequence_gate_pose(obs, k1, xp)
    cos, sin = _heading(frame, xp)
    batch = obs["pos"].shape[0]

    def heading(vectors: Any) -> Any:
        return _rotate_yaw(vectors, cos, sin, xp)

    rotmat = quat_to_rotmat(obs["quat"], xp)
    history = memory.action_history
    if cfg.feature_version == 1:
        attitude = heading(xp.swapaxes(rotmat, 1, 2)).reshape((batch, 9))  # rows = axes
        rates = obs["ang_vel"]
    else:
        attitude = heading(rotmat[:, :, 2])  # thrust axis
        rates = heading(xp.einsum("bij,bj->bi", rotmat, obs["ang_vel"]))  # body -> world -> heading
        history = xp.concatenate([heading(history[..., :2]), history[..., 2:]], axis=-1)
    gate1 = _gate_features(obs, k1, xp).reshape((batch, 16))
    gate2 = _gate_features(obs, k2, xp).reshape((batch, 16))
    feats = [
        obs["pos"] / 2.0,
        xp.stack([cos, sin], axis=-1),
        heading(obs["vel"]) / 3.0,
        heading(memory.prev_vel) / 3.0,
        attitude,
        rates / 10.0,
        _rotate_gate_features(gate1, heading, xp),
        _rotate_gate_features(gate2, heading, xp),
        _to_frame(obs["pos"] - center, frame, xp),
        _to_frame(obs["vel"], frame, xp) / 3.0,
    ]
    if cfg.feature_version >= 2:
        feats.append(_previous_gate_local(obs, xp))
    feats.append(_nearest_poles(obs, heading, xp))
    if cfg.feature_version >= 2:
        feats.append(_pole_approach(obs, heading, xp))
    feats += [
        _nearest_other_gate(obs, target_id, heading, xp),
        ((n_passes - passed) / n_passes).astype(obs["pos"].dtype)[:, None],
    ]
    if cfg.feature_version >= 3:
        feats.append(
            _path_features(obs, memory, heading, xp, cfg.feature_version == 4, cfg.path_gate_offset)
        )
    if cfg.feature_version == 4:
        speed = xp.reshape(memory.speed_command, (-1, 1)).astype(obs["pos"].dtype)
        feats.append(speed / SPEED_COMMAND_SCALE)
    feats += [history.reshape((batch, -1))]
    return xp.concatenate([f.astype(xp.float32) for f in feats], axis=-1)


def _rotate_gate_features(gate: Any, heading: Any, xp: Any) -> Any:
    """Rotate the corner offsets and passing direction of ``_gate_features`` output.

    Args:
        gate: Output of ``_gate_features``, shape ``(B, 16)``.
        heading: Function rotating ``(B, ..., 3)`` world vectors into the heading frame.
        xp: Array namespace.

    Returns:
        Shape ``(B, 16)``.
    """
    batch = gate.shape[0]
    vectors = heading(gate[:, :15].reshape((batch, 5, 3))).reshape((batch, 15))
    return xp.concatenate([vectors, gate[:, 15:]], axis=-1)


# --------------------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------------------
LAYER_NORM_EPS = 1e-5
"""Epsilon of the layer normalisation."""


def mlp_linear_output(params: dict[str, Any], h: Any, xp: Any) -> Any:
    """Hidden layers and the linear output layer of an MLP (input already normalised).

    Every hidden layer is ``tanh(LayerNorm(h W + b))`` if the layer has ``ln{i}_scale`` /
    ``ln{i}_bias`` parameters, else ``tanh(h W + b)``. Used by the actor (``mlp_forward``) and the
    critic (training).

    Args:
        params: Layer weights ``w0, b0, w1, b1, ...`` and optional ``ln{i}_scale, ln{i}_bias``.
        h: Normalised input, shape ``(B, D)``.
        xp: Array namespace.

    Returns:
        Output of the last (linear) layer, shape ``(B, out_dim)``.
    """
    n_layers = sum(1 for key in params if key.startswith("w"))
    for i in range(n_layers):
        h = h @ params[f"w{i}"] + params[f"b{i}"]
        if i == n_layers - 1:
            return h
        if f"ln{i}_scale" in params:
            mean = h.mean(axis=-1, keepdims=True)
            var = ((h - mean) ** 2).mean(axis=-1, keepdims=True)
            h = (h - mean) / xp.sqrt(var + LAYER_NORM_EPS)
            h = h * params[f"ln{i}_scale"] + params[f"ln{i}_bias"]
        h = xp.tanh(h)
    raise ValueError("MLP without layers")


def mlp_forward(params: dict[str, Any], x: Any, xp: Any) -> Any:
    """Actor network: normalise the input, run the MLP, map the output to an action.

    Output: with an ``action_offset`` parameter the linear output plus that fixed offset (the
    thrust offset makes an untrained policy hover; values outside ``[-1, 1]`` are clipped when the
    action is decoded); without it (older policies) the output squashed by ``tanh``.

    The same function is used for the actor in training (JAX, differentiated) and deployment
    (NumPy), so the two cannot diverge.

    Args:
        params: ``obs_mean``, ``obs_std``, layer weights (see ``mlp_linear_output``) and the
            optional ``action_offset``.
        x: Input, shape ``(B, D)``.
        xp: Array namespace.

    Returns:
        Output, shape ``(B, out_dim)``.
    """
    h = xp.clip((x - params["obs_mean"]) / params["obs_std"], -10.0, 10.0)
    out = mlp_linear_output(params, h, xp)
    if "action_offset" in params:
        return out + params["action_offset"]
    return xp.tanh(out)


# --------------------------------------------------------------------------------------------------
# Left-right mirror (training: symmetry loss)
# --------------------------------------------------------------------------------------------------
def _mirror_signs_and_order(cfg: PolicyConfig) -> tuple[np.ndarray, np.ndarray]:
    """Index order and signs that map features to the features of the mirrored scene.

    Mirror = reflection of the whole scene at the world plane ``y = 0`` (the arena is symmetric
    to it). Heading-frame and gate-frame vectors flip their lateral component, the heading angle
    flips its sine, angular velocities (pseudovectors) flip their forward and up components, and
    the left and right corners of each gate swap. Checked against features computed from mirrored
    observations in ``test_skyx_consistency``.
    """
    if cfg.feature_version < 2 or cfg.action_frame != "heading":
        raise ValueError("Mirroring needs feature_version >= 2 and heading-frame actions")
    vec = [(0, 1.0), (1, -1.0), (2, 1.0)]  # (offset, sign) of a vector with a lateral component
    blocks: list[list[tuple[int, float]]] = []

    def add(entries: list[tuple[int, float]], size: int) -> None:
        start = sum(len(b) for b in blocks)
        blocks.append([(start + o, sgn) for o, sgn in entries] if entries else [])
        assert len(blocks[-1]) == size

    def vector() -> None:
        add(vec, 3)

    vector()  # position (world)
    add([(0, 1.0), (1, -1.0)], 2)  # heading cos, sin
    vector()  # velocity
    vector()  # previous velocity
    vector()  # thrust axis
    add([(0, -1.0), (1, 1.0), (2, -1.0)], 3)  # body rates (pseudovector)
    for _ in range(2):  # target gate and the gate after it
        corners = [(3 * swap + o, sgn) for swap in (1, 0, 3, 2) for o, sgn in vec]
        add([*corners, *[(12 + o, sgn) for o, sgn in vec], (15, 1.0)], 16)
    add([*vec, *[(3 + o, sgn) for o, sgn in vec]], 6)  # drone in target-gate frame
    add([*vec, *[(3 + o, sgn) for o, sgn in vec]], 6)  # drone in previous-gate frame
    add([(3 * k + o, sgn) for k in range(N_NEAREST_POLES) for o, sgn in vec], 3 * N_NEAREST_POLES)
    add([(3 * k + o, sgn) for k in range(N_NEAREST_POLES) for o, sgn in vec], 3 * N_NEAREST_POLES)
    add([*vec, *[(3 + o, sgn) for o, sgn in vec]], 6)  # nearest other gate
    add([(0, 1.0)], 1)  # remaining passes
    if cfg.feature_version >= 3:
        add([*[(3 * k + o, sgn) for k in range(5) for o, sgn in vec], (15, 1.0), (16, 1.0)], 17)
    if cfg.feature_version == 4:
        add([(0, 1.0)], 1)  # speed command
    add(
        [(3 * k + o, sgn) for k in range(cfg.action_history_len) for o, sgn in vec],
        ACTION_DIM * cfg.action_history_len,
    )
    entries = [e for b in blocks for e in b]
    assert len(entries) == feature_dim(cfg)
    order = np.array([i for i, _ in entries])
    signs = np.array([sgn for _, sgn in entries], dtype=np.float32)
    return order, signs


def mirror_features(features: Any, cfg: PolicyConfig, xp: Any) -> Any:
    """Features of the left-right mirrored scene (see ``_mirror_signs_and_order``).

    Args:
        features: Output of ``policy_input``, shape ``(B, feature_dim(cfg))``.
        cfg: Policy settings (feature version >= 2, heading-frame actions).
        xp: Array namespace.

    Returns:
        Mirrored features, same shape.
    """
    order, signs = _mirror_signs_and_order(cfg)
    return features[:, order] * xp.asarray(signs)


def mirror_action(action: Any, xp: Any) -> Any:
    """Heading-frame network output (forward, left, thrust) of the mirrored scene."""
    return action * xp.asarray(np.array([1.0, -1.0, 1.0], dtype=np.float32))


# --------------------------------------------------------------------------------------------------
# Action -> command
# --------------------------------------------------------------------------------------------------
def decode_action(
    action: Any, cfg: PolicyConfig, thrust_min: float, thrust_max: float, xp: Any
) -> Any:
    """Body-frame network output in ``[-1, 1]`` -> attitude command ``[roll, pitch, yaw, thrust]``.

    The roll/pitch vector is scaled by ``max_tilt`` and limited to a total tilt of ``max_tilt``.
    Thrust maps linearly onto ``[thrust_min, thrust_max]`` (total of all four motors, in N).

    Args:
        action: Shape ``(B, 3)``.
        cfg: Policy settings.
        thrust_min: Minimum collective thrust in N.
        thrust_max: Maximum collective thrust in N.
        xp: Array namespace.

    Returns:
        Attitude commands, shape ``(B, 4)``.
    """
    a = xp.clip(action, -1.0, 1.0)
    tilt = a[:, :2] * cfg.max_tilt
    tilt_norm = xp.sqrt(xp.sum(tilt * tilt, axis=-1, keepdims=True))
    tilt = tilt * xp.minimum(1.0, cfg.max_tilt / xp.maximum(tilt_norm, 1e-9))
    thrust = thrust_min + 0.5 * (a[:, 2:3] + 1.0) * (thrust_max - thrust_min)
    return xp.concatenate([tilt, xp.zeros_like(thrust), thrust], axis=-1).astype(xp.float32)


def decode_heading_action(
    world_action: Any, cfg: PolicyConfig, thrust_min: float, thrust_max: float, xp: Any
) -> Any:
    """Heading-frame network output (already rotated to the world) -> attitude command.

    The horizontal vector times ``tan(max_tilt)`` is the horizontal part of the desired thrust
    axis ``(tx, ty, 1)``; its length is limited so the tilt never exceeds ``max_tilt``. With the
    yaw command fixed to 0, roll/pitch follow exactly from that axis (the attitude target is
    ``R = Ry(pitch) Rx(roll)``, whose z column is ``(cos r sin p, -sin r, cos r cos p)``).

    Args:
        world_action: Output of ``action_in_world_frame``, shape ``(B, 3)``.
        cfg: Policy settings.
        thrust_min: Minimum collective thrust in N.
        thrust_max: Maximum collective thrust in N.
        xp: Array namespace.

    Returns:
        Attitude commands ``[roll, pitch, yaw, thrust]``, shape ``(B, 4)``.
    """
    limit = float(np.tan(cfg.max_tilt))
    tilt = world_action[:, :2] * limit
    norm = xp.sqrt(xp.sum(tilt * tilt, axis=-1, keepdims=True))
    tilt = tilt * xp.minimum(1.0, limit / xp.maximum(norm, 1e-9))
    axis_norm = xp.sqrt(1.0 + xp.sum(tilt * tilt, axis=-1))
    dx, dy, dz = tilt[:, 0] / axis_norm, tilt[:, 1] / axis_norm, 1.0 / axis_norm
    roll = -xp.arcsin(xp.clip(dy, -1.0, 1.0))
    pitch = xp.arctan2(dx, dz)
    thrust_action = xp.clip(world_action[:, 2], -1.0, 1.0)
    thrust = thrust_min + 0.5 * (thrust_action + 1.0) * (thrust_max - thrust_min)
    command = xp.stack([roll, pitch, xp.zeros_like(roll), thrust], axis=-1)
    return command.astype(xp.float32)


def heading_action_from_command(
    command: Any,
    obs: dict[str, Any],
    cfg: PolicyConfig,
    thrust_min: float,
    thrust_max: float,
    xp: Any,
) -> Any:
    """Network output that ``command_from_action`` (without safety layer) turns into ``command``.

    Inverse of ``decode_heading_action`` + ``action_in_world_frame`` for commands inside the tilt
    limit. Training uses it to express the safety layer's corrected command as a network output
    (target of the imitation loss, ``PhaseConfig.cbf_imitation_coef``).

    Args:
        command: Attitude commands ``[roll, pitch, yaw, thrust]``, shape ``(B, 4)``.
        obs: Batched observation.
        cfg: Policy settings (heading-frame actions).
        thrust_min: Minimum collective thrust in N.
        thrust_max: Maximum collective thrust in N.
        xp: Array namespace.

    Returns:
        Network outputs ``(B, 3)`` in ``[-1, 1]``.
    """
    roll, pitch = command[:, 0], command[:, 1]
    dz = xp.cos(roll) * xp.cos(pitch)
    tilt = xp.stack([xp.cos(roll) * xp.sin(pitch), -xp.sin(roll)], axis=-1) / dz[:, None]
    world = tilt / float(np.tan(cfg.max_tilt))
    cos, sin = _target_heading(obs, xp)
    horizontal = _rotate_yaw(world, cos, sin, xp)  # world -> heading frame
    thrust = 2.0 * (command[:, 3:4] - thrust_min) / (thrust_max - thrust_min) - 1.0
    return xp.clip(xp.concatenate([horizontal, thrust], axis=-1), -1.0, 1.0)


def command_from_action(
    action: Any,
    obs: dict[str, Any],
    cfg: PolicyConfig,
    safety_cfg: SafetyConfig,
    thrust_min: float,
    thrust_max: float,
    mass: float,
    xp: Any,
) -> tuple[Any, dict[str, Any]]:
    """Decode a network output and pass it through the safety layer.

    Args:
        action: Network output, shape ``(B, 3)``.
        obs: Batched observation.
        cfg: Policy settings.
        safety_cfg: Safety settings.
        thrust_min: Minimum collective thrust in N.
        thrust_max: Maximum collective thrust in N.
        mass: Nominal drone mass in kg (safety layer).
        xp: Array namespace.

    Returns:
        Attitude commands ``(B, 4)`` and diagnostics (``raw_command``, ``safety_correction``).
    """
    if cfg.action_frame == "heading":
        world = action_in_world_frame(action, obs, cfg, xp)
        raw = decode_heading_action(world, cfg, thrust_min, thrust_max, xp)
    else:
        raw = decode_action(xp.clip(action, -1.0, 1.0), cfg, thrust_min, thrust_max, xp)
    command, safety_info = apply_safety(raw, obs, safety_cfg, thrust_min, thrust_max, mass, xp)
    return command, {"raw_command": raw, "safety_correction": safety_info["correction"]}


def act(
    obs: dict[str, Any],
    memory: PolicyMemory,
    params: dict[str, Any],
    cfg: PolicyConfig,
    safety_cfg: SafetyConfig,
    thrust_min: float,
    thrust_max: float,
    mass: float,
    xp: Any,
) -> tuple[Any, PolicyMemory, dict[str, Any]]:
    """One deterministic control step: observation -> attitude command.

    Args:
        obs: Batched observation.
        memory: Policy memory before the step.
        params: Actor parameters (see ``mlp_forward``).
        cfg: Policy settings.
        safety_cfg: Safety settings.
        thrust_min: Minimum collective thrust in N.
        thrust_max: Maximum collective thrust in N.
        mass: Nominal drone mass in kg (safety layer).
        xp: Array namespace.

    Returns:
        Attitude commands ``(B, 4)``, memory after the step, and diagnostics (``features``,
        ``action``, ``raw_command``, ``safety_correction``) for traces and flight logs.
    """
    features = policy_input(obs, memory, cfg, xp)
    action = mlp_forward(params, features, xp)
    command, info = command_from_action(
        action, obs, cfg, safety_cfg, thrust_min, thrust_max, mass, xp
    )
    info = {"features": features, "action": action, **info}
    # the memory stores the clipped output, as in training (training_teacher/skyx_train_env.py
    # clips the network output before decoding it and before updating the memory)
    return command, update_memory(memory, xp.clip(action, -1.0, 1.0), obs, cfg, xp), info


# --------------------------------------------------------------------------------------------------
# Deployment file format
# --------------------------------------------------------------------------------------------------
def policy_to_npz_dict(
    actor_params: dict[str, Any],
    cfg: PolicyConfig,
    safety_cfg: SafetyConfig,
    provenance: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Arrays to store in ``skyx_racer.npz``.

    Args:
        actor_params: Actor parameters (see ``mlp_forward``).
        cfg: Policy settings the actor was trained with.
        safety_cfg: Safety settings for deployment.
        provenance: Where the policy comes from (run name, checkpoint, step, git commit, ...).

    Returns:
        Dict of NumPy arrays for ``np.savez``.
    """
    meta = {
        "npz_format_version": NPZ_FORMAT_VERSION,
        "policy_config": asdict(cfg),
        "safety_config": asdict(safety_cfg),
        "provenance": provenance,
    }
    arrays = {f"actor/{k}": np.asarray(v, dtype=np.float32) for k, v in actor_params.items()}
    arrays["meta_json"] = np.array(json.dumps(meta, sort_keys=True))
    return arrays


def policy_from_npz_dict(
    arrays: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], PolicyConfig, SafetyConfig, dict[str, Any]]:
    """Read the content of ``skyx_racer.npz`` written by ``policy_to_npz_dict``.

    Args:
        arrays: Loaded npz content (e.g. ``dict(np.load(path))``).

    Returns:
        Actor parameters, policy settings, safety settings, provenance.
    """
    meta = json.loads(str(arrays["meta_json"]))
    if meta["npz_format_version"] != NPZ_FORMAT_VERSION:
        raise ValueError(f"Unsupported npz format version {meta['npz_format_version']}")
    actor = {k.split("/", 1)[1]: v for k, v in arrays.items() if k.startswith("actor/")}

    def settings(values: dict[str, Any]) -> dict[str, Any]:  # JSON stores tuples as lists
        return {k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}

    return (
        actor,
        PolicyConfig(**settings(meta["policy_config"])),
        SafetyConfig(**settings(meta["safety_config"])),
        meta["provenance"],
    )
