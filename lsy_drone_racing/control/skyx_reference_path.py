"""SkyX track geometry and reference path, shared by training and deployment.

Lowest layer of the SkyX modules (imports no other SkyX module): object sizes, gate poses along the
gate sequence and the reference path through the gates. ``skyx_safety`` and ``skyx_policy`` build
on it. Written against an array namespace ``xp`` (``numpy`` or ``jax.numpy``), using only
operations available in both (no in-place updates, no ``.at[]``).

The collision geometry is the single place where object sizes are defined. Values are taken from
``lsy_drone_racing/envs/assets/gate.xml`` and ``obstacle.xml`` and from the drone collision box that
the race environment enables (``use_box_collision``).
"""

from __future__ import annotations

from typing import Any

# --------------------------------------------------------------------------------------------------
# Collision geometry (metres, gate-local frame: x = gate normal, y = left/right, z = up/down)
# --------------------------------------------------------------------------------------------------
GATE_OPENING_HALF_SIZE = 0.20
"""Half size of the square gate opening."""
GATE_FRAME_OUTER_HALF_SIZE = 0.36
"""Half size of the outer edge of the gate frame collision boxes."""
GATE_FRAME_HALF_THICKNESS = 0.01
"""Half thickness of the gate frame collision boxes along the gate normal."""
GATE_STAND_HALF_WIDTH = 0.05
"""Half width of the square gate stand below the frame."""
GATE_STAND_TOP_Z = -0.36
"""Top of the gate stand relative to the gate centre; the stand reaches down to the ground."""
POLE_RADIUS = 0.015
"""Radius of the vertical obstacle poles."""
DRONE_BOX_HALF_EXTENTS = (0.07, 0.07, 0.02)
"""Half extents of the drone collision box in the body frame."""

# --------------------------------------------------------------------------------------------------
# Reference path settings
# --------------------------------------------------------------------------------------------------
PATH_GATE_OFFSET = 0.4
"""Distance in m of the reference path's entry/exit points in front of/behind each gate. The
Level 2 style generator keeps this space free; Level 3 gates are >= 1 m apart."""
PATH_POLE_CLEARANCE = 0.35
"""A path segment that passes closer than this (m, horizontal) to a pole axis gets a detour."""
PATH_AXIS_POLE_LATERAL = 0.2
"""A pole closer than this (m) to a gate's axis stands in the way of its entry/exit point: that
point is then moved towards the gate to keep ``PATH_POLE_CLEARANCE`` (but stays >= 0.1 m from
the gate). Level 2 style tracks often have a pole on the axis 0.45-0.75 m from the gate."""
GATE_POST_OFFSET = 0.5 * (GATE_OPENING_HALF_SIZE + GATE_FRAME_OUTER_HALF_SIZE)
"""Distance of the middle of a gate's left/right frame bar from the gate centre (0.28 m). With
``include_gate_posts`` the path treats these bars like poles (as u22's safety filter does)."""
PATH_DETOUR_OFFSET = 0.35
"""Horizontal distance in m of a detour point from the pole axis (pole radius + drone half width
+ 0.25 m)."""


# --------------------------------------------------------------------------------------------------
# Gate poses
# --------------------------------------------------------------------------------------------------
def quat_to_rotmat(quat: Any, xp: Any) -> Any:
    """Rotation matrices from quaternions in ``[x, y, z, w]`` order.

    Args:
        quat: Quaternions, shape ``(..., 4)``.
        xp: Array namespace.

    Returns:
        Rotation matrices, shape ``(..., 3, 3)``; column ``i`` is body axis ``i`` in world frame.
    """
    norm = xp.sqrt(xp.sum(quat * quat, axis=-1, keepdims=True)) + 1e-9
    x, y, z, w = (
        (quat / norm)[..., 0],
        (quat / norm)[..., 1],
        (quat / norm)[..., 2],
        (quat / norm)[..., 3],
    )
    row0 = xp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1)
    row1 = xp.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1)
    row2 = xp.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return xp.stack([row0, row1, row2], axis=-2)


def gather_rows(values: Any, index: Any, xp: Any) -> Any:
    """Pick ``values[b, index[b]]`` for every batch element.

    Args:
        values: Array of shape ``(B, N, ...)``.
        index: Integer array of shape ``(B,)``.
        xp: Array namespace.

    Returns:
        Array of shape ``(B, ...)``.
    """
    idx = index.reshape((-1,) + (1,) * (values.ndim - 1))
    return xp.take_along_axis(values, idx, axis=1)[:, 0]


def sequence_gate_pose(obs: dict[str, Any], pass_index: Any, xp: Any) -> tuple[Any, Any, Any, Any]:
    """Pose of the gate to be passed at entry ``pass_index`` of the gate sequence.

    Args:
        obs: Batched observation.
        pass_index: Index into the gate sequence, shape ``(B,)``.
        xp: Array namespace.

    Returns:
        Gate id ``(B,)``, gate centre ``(B, 3)``, gate frame ``(B, 3, 3)`` whose first column points
        in the required passing direction, and the "exact pose known" flag ``(B,)``.
    """
    seq = obs["gate_sequence"].astype(xp.int32)
    gate_id = xp.take_along_axis(seq, pass_index[:, None], axis=1)[:, 0]
    direction = xp.take_along_axis(obs["gate_sequence_direction"], pass_index[:, None], axis=1)[
        :, 0
    ]
    direction = direction.astype(obs["pos"].dtype)
    center = gather_rows(obs["gates_pos"], gate_id, xp)
    frame = quat_to_rotmat(gather_rows(obs["gates_quat"], gate_id, xp), xp)
    # Flip x (passing direction) and y together so the frame stays right-handed.
    flip = xp.stack([direction, direction, xp.ones_like(direction)], axis=-1)[:, None, :]
    known = gather_rows(obs["gates_visited"].astype(obs["pos"].dtype), gate_id, xp)
    return gate_id, center, frame * flip, known


# --------------------------------------------------------------------------------------------------
# Reference path
# --------------------------------------------------------------------------------------------------
def planning_obstacles(obs: dict[str, Any], include_gate_posts: bool, xp: Any) -> Any:
    """Horizontal positions of the vertical obstacles the path avoids.

    Args:
        obs: Batched observation (positions as the drone knows them).
        include_gate_posts: Also the left and right frame bars of every gate.
        xp: Array namespace.

    Returns:
        Shape ``(B, K, 2)``: the poles, then (optionally) two bars per gate.
    """
    poles = obs["obstacles_pos"][..., :2]
    if not include_gate_posts:
        return poles
    lateral = quat_to_rotmat(obs["gates_quat"], xp)[..., :2, 1]  # gate y axis, (B, G, 2)
    centers = obs["gates_pos"][..., :2]
    posts = xp.concatenate(
        [centers + GATE_POST_OFFSET * lateral, centers - GATE_POST_OFFSET * lateral], axis=1
    )
    return xp.concatenate([poles, posts.astype(poles.dtype)], axis=1)


def _detour_point(a: Any, b: Any, obstacles: Any, xp: Any) -> tuple[Any, Any]:
    """Detour point for the straight segment ``a -> b`` around the first obstacle that blocks it.

    An obstacle blocks the segment if its axis is closer than ``PATH_POLE_CLEARANCE``
    (horizontally) to the segment between its ends. The detour point lies
    ``PATH_DETOUR_OFFSET`` beside the first blocking obstacle, on the side the segment already
    passes; its height is interpolated along the segment. Without a blocking obstacle the
    midpoint is returned, so the path has a fixed number of points.

    Args:
        a: Segment start, ``(B, 3)``.
        b: Segment end, ``(B, 3)``.
        obstacles: Output of ``planning_obstacles``, ``(B, K, 2)``.
        xp: Array namespace.

    Returns:
        Detour point ``(B, 3)`` and flag ``(B,)`` (1 if an obstacle blocks the segment).
    """
    seg = b[:, :2] - a[:, :2]
    length2 = xp.sum(seg * seg, axis=-1) + 1e-6
    poles = obstacles
    u = xp.sum((poles - a[:, None, :2]) * seg[:, None, :], axis=-1) / length2[:, None]
    closest = a[:, None, :2] + u[..., None] * seg[:, None, :]
    dist = xp.sqrt(xp.sum((poles - closest) ** 2, axis=-1))
    blocking = (u > 0.0) & (u < 1.0) & (dist < PATH_POLE_CLEARANCE)
    first = xp.argmin(xp.where(blocking, u, 9.0), axis=1)
    pole = xp.take_along_axis(poles, first[:, None, None], axis=1)[:, 0]
    u_pole = xp.take_along_axis(u, first[:, None], axis=1)[:, 0]
    left = xp.stack([-seg[:, 1], seg[:, 0]], axis=-1) / xp.sqrt(length2)[:, None]
    side = xp.where(xp.sum((pole - a[:, :2]) * left, axis=-1) > 0.0, -1.0, 1.0)  # away from pole
    detour_xy = pole + (side * PATH_DETOUR_OFFSET)[:, None] * left
    detour_z = a[:, 2] + u_pole * (b[:, 2] - a[:, 2])
    detour = xp.concatenate([detour_xy, detour_z[:, None]], axis=-1)
    flag = xp.any(blocking, axis=1)
    return xp.where(flag[:, None], detour, 0.5 * (a + b)), flag.astype(a.dtype)


def _axis_offsets(
    center: Any, normal: Any, obstacles: Any, gate_offset: float, xp: Any
) -> tuple[Any, Any]:
    """Distances of a gate's entry and exit points, shortened for obstacles on the gate axis.

    Args:
        center: Gate centres, ``(B, 3)``.
        normal: Passing directions, ``(B, 3)``.
        obstacles: Output of ``planning_obstacles``, ``(B, K, 2)``.
        gate_offset: Distance of the entry/exit points without obstacles (m).
        xp: Array namespace.

    Returns:
        Entry and exit offsets in m, each ``(B, 1)``.
    """
    n_xy = normal[:, :2] / (xp.sqrt(xp.sum(normal[:, :2] ** 2, axis=-1, keepdims=True)) + 1e-9)
    rel = obstacles - center[:, None, :2]  # (B, K, 2)
    along = xp.sum(rel * n_xy[:, None, :], axis=-1)
    lateral = xp.sqrt(xp.sum((rel - along[..., None] * n_xy[:, None, :]) ** 2, axis=-1))
    on_axis = lateral < PATH_AXIS_POLE_LATERAL

    def offset(distance: Any) -> Any:  # distance > 0 on the side of interest
        blocking = on_axis & (distance > 0.0)
        room = xp.where(blocking, distance - PATH_POLE_CLEARANCE, gate_offset)
        return xp.clip(xp.min(room, axis=1), min(0.1, gate_offset), gate_offset)[:, None]

    return offset(-along), offset(along)


def reference_path(
    obs: dict[str, Any],
    start_pos: Any,
    xp: Any,
    include_gate_posts: bool = False,
    gate_offset: float = PATH_GATE_OFFSET,
) -> dict[str, Any]:
    """Reference path through the target gate and to the gate after it.

    The path goes from the exit point of the gate just passed (or the start position before the
    first gate) via a detour point to the target gate's entry point, through the gate centre to
    its exit point, and on via a second detour point to the next gate's entry point. Entry and
    exit points lie ``gate_offset`` in front of/behind the gate on its axis (closer if a pole
    stands on the axis, see ``_axis_offsets``). All positions
    are those the drone knows (nominal until within sensor range, then exact), so the path
    follows the true layout as it is revealed. Recomputed every step; no state but the start.

    Args:
        obs: Batched observation.
        start_pos: Drone position at the start of the episode, ``(B, 3)`` (start of the path to
            the first gate; ``PolicyMemory.start_pos`` in the controller).
        xp: Array namespace.
        include_gate_posts: Also avoid the left/right frame bars of all gates (feature version
            4); without them the path can pass close to another gate.
        gate_offset: Distance of the entry/exit points from the gate centre (m). Long offsets
            make the path pass gates straight and turn far behind them (about 30 % longer than
            the gate-centre polyline at 0.4 m); short ones allow turning close to the gate.

    Returns:
        ``points``: ``(B, 7, 3)`` = start of segment, detour 1, entry 1, centre 1, exit 1,
        detour 2, entry 2; ``detour_flags``: ``(B, 2)``.
    """
    n_passes = obs["gate_sequence"].shape[-1]
    passed = obs["n_gates_passed"].astype(xp.int32).reshape((-1,))
    k1 = xp.clip(passed, 0, n_passes - 1)
    obstacles = planning_obstacles(obs, include_gate_posts, xp)

    def entry_center_exit(k: Any) -> tuple[Any, Any, Any]:
        _, center, frame, _ = sequence_gate_pose(obs, k, xp)
        normal = frame[:, :, 0]
        entry_offset, exit_offset = _axis_offsets(center, normal, obstacles, gate_offset, xp)
        return center - entry_offset * normal, center, center + exit_offset * normal

    _, _, prev_exit = entry_center_exit(xp.clip(passed - 1, 0, n_passes - 1))
    start = xp.where((passed <= 0)[:, None], start_pos.astype(prev_exit.dtype), prev_exit)
    entry1, center1, exit1 = entry_center_exit(k1)
    entry2, _, _ = entry_center_exit(xp.clip(passed + 1, 0, n_passes - 1))
    detour1, flag1 = _detour_point(start, entry1, obstacles, xp)
    detour2, flag2 = _detour_point(exit1, entry2, obstacles, xp)
    points = xp.stack([start, detour1, entry1, center1, exit1, detour2, entry2], axis=1)
    return {"points": points, "detour_flags": xp.stack([flag1, flag2], axis=-1)}
