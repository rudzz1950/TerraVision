# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Closed-loop MuJoCo rover navigation trials on the reconstructed street.

Builds a MuJoCo heightfield physics world directly from the reconstructed street road surface
(traversability.npz) plus physical static roadside obstacle barriers clustered from hard_obstacle
cells, and benchmarks three navigation policies across three road scenarios:
  Scenarios:
    1. corridor_clear      - nominal drive along the cleared street corridor
    2. parked_two_wheeler  - unmapped roadside scooter/barricade intruding into the centerline
    3. narrow_squeeze      - staggered bilateral lane narrowing (parked obstacle + roadside verge)
  Policies:
    1. naive_straight          - open-loop straight baseline along corridor axis
    2. geometry_only           - geometry-only traversability planner + pure-pursuit + local replan
    3. fused_semantic_planner  - continuous semantic+geometric traversability A* + replanning + veto
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import mujoco as mj  # noqa: E402
import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.spatial.transform import Rotation

from .clearance import astar_grid
from .common import (
    ROVER_CIRCUMSCRIBED_RADIUS_M,
    json_default,
    resolve_stage_dir,
)

WHEEL_OFFSETS = (
    (0.21, -0.265, -0.05),
    (0.21, 0.265, -0.05),
    (-0.21, -0.265, -0.05),
    (-0.21, 0.265, -0.05),
)


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _build_mujoco_world(
    patch_h: np.ndarray,
    patch_origin: np.ndarray,
    cell: float,
    spawn_xyz: tuple[float, float, float],
    spawn_yaw: float,
    scenario_obstacles: list[dict[str, Any]],
    static_boxes: list[tuple[float, float, float, float, float, float]],
) -> tuple[mj.MjModel, mj.MjData, list[int], list[int]]:
    """Construct MuJoCo model with reconstructed street heightfield, rover, and obstacles."""
    nrow, ncol = patch_h.shape
    z_min = float(patch_h.min())
    z_span = max(float(np.ptp(patch_h)), 0.05)
    half_x = 0.5 * (ncol - 1) * cell
    half_y = 0.5 * (nrow - 1) * cell
    cx = float(patch_origin[0] + half_x)
    cy = float(patch_origin[1] + half_y)

    wheels_xml = ""
    motors_xml = ""
    for i, (wx, wy, wz) in enumerate(WHEEL_OFFSETS):
        wheels_xml += (
            f'<body pos="{wx} {wy} {wz}">'
            f'<joint name="w{i}" axis="0 1 0"/>'
            f'<geom type="cylinder" size=".125 .045" euler="90 0 0" mass="1" '
            f'friction=".75 .005 .0001" priority="2"/></body>'
        )
        motors_xml += f'<velocity joint="w{i}" kv="8" ctrlrange="-6 6" forcerange="-14 14"/>'

    obs_xml = ""
    for idx, obs in enumerate(scenario_obstacles):
        px, py, pz = obs["pos"]
        sx, sy, sz = obs["half_extents"]
        obs_xml += (
            f'<geom name="dyn_obs_{idx}" type="box" pos="{px:.4f} {py:.4f} {pz:.4f}" '
            f'size="{sx:.4f} {sy:.4f} {sz:.4f}" rgba="0.95 0.35 0.12 1"/>'
        )
    for idx, (px, py, pz, sx, sy, sz) in enumerate(static_boxes):
        obs_xml += (
            f'<geom name="static_obs_{idx}" type="box" pos="{px:.4f} {py:.4f} {pz:.4f}" '
            f'size="{sx:.4f} {sy:.4f} {sz:.4f}" rgba="0.65 0.25 0.25 0.9"/>'
        )

    q_spawn = Rotation.from_euler("z", spawn_yaw).as_quat()  # xyzw
    quat_wxyz = f"{q_spawn[3]:.6f} {q_spawn[0]:.6f} {q_spawn[1]:.6f} {q_spawn[2]:.6f}"
    xml = f"""<mujoco>
<option timestep=".002" cone="elliptic"/>
<asset>
  <hfield name="street" nrow="{nrow}" ncol="{ncol}" size="{half_x:.4f} {half_y:.4f} {z_span:.4f} 0.1"/>
</asset>
<worldbody>
  <geom name="ground" type="hfield" hfield="street" pos="{cx:.4f} {cy:.4f} {z_min:.4f}" friction="0.8 0.005 0.0001"/>
  {obs_xml}
  <body name="rover" pos="{spawn_xyz[0]:.4f} {spawn_xyz[1]:.4f} {spawn_xyz[2]:.4f}" quat="{quat_wxyz}">
    <freejoint/>
    <geom name="chassis" type="box" size=".30 .21 .07" mass="12"/>
    {wheels_xml}
  </body>
</worldbody>
<actuator>{motors_xml}</actuator>
</mujoco>"""

    model = mj.MjModel.from_xml_string(xml)
    model.hfield_data[:] = ((patch_h - z_min) / z_span).ravel()
    data = mj.MjData(model)

    dyn_ids = [model.geom(f"dyn_obs_{i}").id for i in range(len(scenario_obstacles))]
    static_ids = [model.geom(f"static_obs_{i}").id for i in range(len(static_boxes))]
    return model, data, dyn_ids, static_ids


def _extract_static_roadside_boxes(
    hard_obs: np.ndarray,
    cont_h: np.ndarray,
    origin: np.ndarray,
    cell: float,
    wp_uv: np.ndarray,
    max_boxes: int = 36,
) -> list[tuple[float, float, float, float, float, float]]:
    """Cluster reconstructed hard_obstacle cells near the route into physical MuJoCo barrier boxes."""
    H, W = hard_obs.shape
    ys, xs = np.where(hard_obs)
    if len(ys) == 0:
        return []
    # Keep obstacle cells within 3.5 m of the planned route (and at least 0.65 m away so spawn is clear)
    uv_obs = origin + np.column_stack([xs, ys]) * cell
    dists = np.min(np.linalg.norm(uv_obs[:, None, :] - wp_uv[None, :, :], axis=2), axis=1)
    near = (dists <= 3.2) & (dists >= ROVER_CIRCUMSCRIBED_RADIUS_M + 0.12)
    mask = np.zeros_like(hard_obs)
    mask[ys[near], xs[near]] = True
    labeled, n = label(mask)
    boxes = []
    for cid in range(1, n + 1):
        cy_i, cx_i = np.where(labeled == cid)
        if len(cy_i) < 2:
            continue
        x0, x1 = origin[0] + cx_i.min() * cell, origin[0] + cx_i.max() * cell
        y0, y1 = origin[1] + cy_i.min() * cell, origin[1] + cy_i.max() * cell
        # Cap box size to avoid giant bounding boxes spanning across concave road bends
        if (x1 - x0) > 2.4 or (y1 - y0) > 2.4:
            # Subsample smaller 0.4 m blocks along this component
            for k in range(0, len(cy_i), max(1, len(cy_i) // 4)):
                px = origin[0] + cx_i[k] * cell
                py = origin[1] + cy_i[k] * cell
                z_val = float(np.nanmedian(cont_h[cy_i, cx_i]))
                if np.isfinite(z_val):
                    boxes.append((float(px), float(py), z_val + 0.40, 0.18, 0.18, 0.40))
            continue
        z_vals = cont_h[cy_i, cx_i]
        z_base = float(np.nanmedian(z_vals)) if np.any(np.isfinite(z_vals)) else 0.0
        boxes.append(
            (
                float(0.5 * (x0 + x1)),
                float(0.5 * (y0 + y1)),
                z_base + 0.40,
                max(0.12, 0.5 * (x1 - x0) + 0.05),
                max(0.12, 0.5 * (y1 - y0) + 0.05),
                0.40,
            )
        )
    # Sort by closeness to route and cap count
    boxes.sort(key=lambda b: float(np.min(np.linalg.norm(wp_uv - np.array([b[0], b[1]]), axis=1))))
    return boxes[:max_boxes]


def _make_geometry_only_cost(t_npz: Any) -> np.ndarray:
    """Geometry-only footprint-inflated cost (ignores semantic classes, uses slope/step/roughness only)."""
    cell = float(t_npz["cell"])
    h = t_npz["continuous_height"]
    slope = t_npz["slope_deg"]
    step = t_npz["step_m"]
    rough = t_npz["roughness_m"]
    valid = np.isfinite(h)
    geom_haz = (
        (~valid)
        | (np.nan_to_num(slope, nan=45.0) > 16.0)
        | (np.nan_to_num(step, nan=1.0) > 0.13)
        | (np.nan_to_num(rough, nan=1.0) > 0.05)
    )
    dist_m = distance_transform_edt(~geom_haz) * cell
    safe = dist_m > ROVER_CIRCUMSCRIBED_RADIUS_M
    cost = np.full(h.shape, np.inf, dtype=np.float64)
    cost[safe] = (
        1.0
        + 0.08 * np.nan_to_num(slope[safe], nan=0.0)
        + np.clip((1.0 - dist_m[safe]) / 0.5, 0.0, 2.0)
    )
    return cost


def _plan_path_uv(
    cost_grid: np.ndarray,
    origin: np.ndarray,
    cell: float,
    start_uv: np.ndarray,
    goal_uv: np.ndarray,
) -> np.ndarray | None:
    """Plan a path on cost_grid between arbitrary start_uv and goal_uv, snapping slightly if needed."""
    H, W = cost_grid.shape

    def snap(uv: np.ndarray) -> tuple[int, int] | None:
        c0 = int(np.clip(np.rint((uv[0] - origin[0]) / cell), 0, W - 1))
        r0 = int(np.clip(np.rint((uv[1] - origin[1]) / cell), 0, H - 1))
        if np.isfinite(cost_grid[r0, c0]):
            return (r0, c0)
        # Search within 3 cells (~0.6 m) for nearest finite cell
        best = None
        best_d = 999
        for dr in range(-3, 4):
            for dc in range(-3, 4):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < H and 0 <= c < W and np.isfinite(cost_grid[r, c]):
                    d = dr * dr + dc * dc
                    if d < best_d:
                        best_d = d
                        best = (r, c)
        return best

    s_rc = snap(start_uv)
    g_rc = snap(goal_uv)
    if s_rc is None or g_rc is None:
        return None
    raw = astar_grid(cost_grid, s_rc, g_rc)
    if raw is None:
        return None
    return np.array(
        [[origin[0] + c * cell, origin[1] + r * cell] for r, c in raw], dtype=np.float64
    )


def _inflate_detected_obstacle(
    cost_grid: np.ndarray,
    origin: np.ndarray,
    cell: float,
    obs: dict[str, Any],
    margin: float = 0.14,
) -> np.ndarray:
    """Mark a newly detected scenario obstacle + rover footprint radius as impassable on a cost grid."""
    out = cost_grid.copy()
    H, W = out.shape
    px, py = obs["pos"][0], obs["pos"][1]
    sx, sy = obs["half_extents"][0], obs["half_extents"][1]
    rx = sx + ROVER_CIRCUMSCRIBED_RADIUS_M + margin
    ry = sy + ROVER_CIRCUMSCRIBED_RADIUS_M + margin
    c0 = max(0, int(np.floor((px - rx - origin[0]) / cell)))
    c1 = min(W - 1, int(np.ceil((px + rx - origin[0]) / cell)))
    r0 = max(0, int(np.floor((py - ry - origin[1]) / cell)))
    r1 = min(H - 1, int(np.ceil((py + ry - origin[1]) / cell)))
    out[r0 : r1 + 1, c0 : c1 + 1] = np.inf
    return out


def _run_trial(
    scenario_name: str,
    policy_name: str,
    base_cost: np.ndarray,
    patch_h: np.ndarray,
    patch_origin: np.ndarray,
    grid_origin: np.ndarray,
    cell: float,
    start_uv: np.ndarray,
    goal_uv: np.ndarray,
    init_yaw: float,
    scenario_obstacles: list[dict[str, Any]],
    static_boxes: list[tuple[float, float, float, float, float, float]],
    log_csv: Path,
    max_steps: int = 420,
) -> dict[str, Any]:
    """Run one closed-loop MuJoCo navigation trial."""
    # Height at spawn
    sc = int(np.clip(np.rint((start_uv[0] - patch_origin[0]) / cell), 0, patch_h.shape[1] - 1))
    sr = int(np.clip(np.rint((start_uv[1] - patch_origin[1]) / cell), 0, patch_h.shape[0] - 1))
    spawn_z = float(patch_h[sr, sc] + 0.22)
    model, data, dyn_ids, static_ids = _build_mujoco_world(
        patch_h,
        patch_origin,
        cell,
        (float(start_uv[0]), float(start_uv[1]), spawn_z),
        init_yaw,
        scenario_obstacles,
        static_boxes,
    )
    dyn_set = set(dyn_ids)
    static_set = set(static_ids)

    # Settle rover onto street surface
    for _ in range(180):
        mj.mj_step(model, data)

    active_cost = base_cost.copy()
    detected_obs: set[int] = set()
    plan_uv: np.ndarray | None = None
    if policy_name != "naive_straight":
        plan_uv = _plan_path_uv(active_cost, grid_origin, cell, start_uv, goal_uv)

    telemetry = []
    dyn_contacts = 0
    static_contacts = 0
    max_roll = 0.0
    max_pitch = 0.0
    replan_count = 0
    outcome = "TIMEOUT"
    start_pos = data.qpos[:2].copy()
    goal_dir = goal_uv - start_uv
    goal_dist_init = float(np.linalg.norm(goal_dir))
    goal_unit = goal_dir / max(goal_dist_init, 1e-6)
    nominal_yaw = float(np.arctan2(goal_unit[1], goal_unit[0]))

    for tick in range(max_steps):
        mj.mj_forward(model, data)
        pos = data.qpos[:3].copy()
        quat_xyzw = data.qpos[[4, 5, 6, 3]]
        roll, pitch, yaw = Rotation.from_quat(quat_xyzw).as_euler("xyz", degrees=False)
        roll_deg, pitch_deg = abs(float(np.degrees(roll))), abs(float(np.degrees(pitch)))
        max_roll = max(max_roll, roll_deg)
        max_pitch = max(max_pitch, pitch_deg)
        speed = float(np.linalg.norm(data.qvel[:2]))
        dist_goal = float(np.linalg.norm(pos[:2] - goal_uv))

        # Check termination conditions
        if roll_deg > 42.0 or pitch_deg > 42.0:
            outcome = "TIPPED"
            break
        if dist_goal <= 0.85:
            outcome = "GOAL_REACHED"
            telemetry.append(
                [
                    tick * 0.1,
                    pos[0],
                    pos[1],
                    pos[2],
                    yaw,
                    roll_deg,
                    pitch_deg,
                    speed,
                    0,
                    0,
                    0,
                    0,
                    "GOAL",
                    dyn_contacts,
                    static_contacts,
                    dist_goal,
                ]
            )
            break

        # Onboard forward range-sensor check for unmapped scenario obstacles (range 4.8 m, FOV +/- 48 deg)
        newly_detected = False
        for oi, obs in enumerate(scenario_obstacles):
            if oi in detected_obs:
                continue
            rel = np.array([obs["pos"][0] - pos[0], obs["pos"][1] - pos[1]])
            rng_m = float(np.linalg.norm(rel))
            bearing = abs(_wrap_angle(float(np.arctan2(rel[1], rel[0])) - yaw))
            if rng_m <= 4.8 and bearing <= np.deg2rad(48.0):
                detected_obs.add(oi)
                newly_detected = True
                active_cost = _inflate_detected_obstacle(active_cost, grid_origin, cell, obs)

        mode = "CRUISE"
        if policy_name == "naive_straight":
            err = _wrap_angle(nominal_yaw - yaw)
            turn = float(np.clip(3.2 * err, -2.0, 2.0))
            v_cmd = 4.6 - 0.25 * abs(turn)
            ctrl = np.clip(v_cmd + turn * np.array([1.0, -1.0, 1.0, -1.0]), -6.0, 6.0)
            mode = "STRAIGHT"
        else:
            if newly_detected or plan_uv is None:
                plan_uv = _plan_path_uv(active_cost, grid_origin, cell, pos[:2], goal_uv)
                replan_count += 1
            if plan_uv is None or len(plan_uv) < 2:
                ctrl = np.zeros(4)
                mode = "MAP_VETO"
                telemetry.append(
                    [
                        tick * 0.1,
                        pos[0],
                        pos[1],
                        pos[2],
                        yaw,
                        roll_deg,
                        pitch_deg,
                        speed,
                        0,
                        0,
                        0,
                        0,
                        mode,
                        dyn_contacts,
                        static_contacts,
                        dist_goal,
                    ]
                )
                outcome = "SAFE_VETO"
                break
            # Pure pursuit lookahead target (~1.1 m ahead along current plan)
            d_plan = np.linalg.norm(plan_uv - pos[:2], axis=1)
            nearest_i = int(np.argmin(d_plan))
            target_i = nearest_i
            acc = 0.0
            while target_i + 1 < len(plan_uv) and acc < 1.15:
                acc += float(np.linalg.norm(plan_uv[target_i + 1] - plan_uv[target_i]))
                target_i += 1
            target = plan_uv[target_i]
            desired_yaw = float(np.arctan2(target[1] - pos[1], target[0] - pos[0]))
            err = _wrap_angle(desired_yaw - yaw)

            # Emergency short-range proximity check against detected obstacles
            stop_now = False
            for oi in detected_obs:
                obs = scenario_obstacles[oi]
                dx_o = obs["pos"][0] - pos[0]
                dy_o = obs["pos"][1] - pos[1]
                # Transform into rover frame
                fwd_d = dx_o * np.cos(yaw) + dy_o * np.sin(yaw)
                lat_d = -dx_o * np.sin(yaw) + dy_o * np.cos(yaw)
                if 0.0 < fwd_d < (obs["half_extents"][0] + 0.52) and abs(lat_d) < (
                    obs["half_extents"][1] + 0.32
                ):
                    stop_now = True
                    break

            if stop_now:
                ctrl = np.zeros(4)
                mode = "EMERGENCY_STOP"
            else:
                turn = float(np.clip(3.8 * err, -3.2, 3.2))
                # Slow down on sharp turns so differential wheels track tightly
                v_cmd = max(1.6, 4.8 - 1.1 * abs(err))
                if abs(err) > 0.75:
                    v_cmd = 0.4
                # Wheel order: FL(y=-), FR(y=+), RL(y=-), RR(y=+) -> positive yaw (CCW/+y) needs left slower, right faster
                # Note: wheel y=-0.265 is right side in standard Z-up RH frame (X forward, Y left)!
                # Wait: in RH Z-up, X=forward, Y=left, Z=up -> y=+0.265 is LEFT wheel, y=-0.265 is RIGHT wheel!
                # Turning +yaw (CCW, left) requires RIGHT wheels (+cmd) faster than LEFT wheels (-cmd).
                # WHEEL_OFFSETS: 0=(+,-) right-front, 1=(+,+) left-front, 2=(-,-) right-rear, 3=(-,+) left-rear
                ctrl = np.clip(v_cmd + turn * np.array([1.0, -1.0, 1.0, -1.0]), -6.0, 6.0)
                mode = "REPLAN" if newly_detected else "FOLLOW"

        telemetry.append(
            [
                tick * 0.1,
                pos[0],
                pos[1],
                pos[2],
                yaw,
                roll_deg,
                pitch_deg,
                speed,
                *ctrl.tolist(),
                mode,
                dyn_contacts,
                static_contacts,
                dist_goal,
            ]
        )
        data.ctrl[:] = ctrl
        for _ in range(50):
            mj.mj_step(model, data)
            for c_idx in range(data.ncon):
                con = data.contact[c_idx]
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 in dyn_set or g2 in dyn_set:
                    dyn_contacts += 1
                if g1 in static_set or g2 in static_set:
                    static_contacts += 1

    # Save telemetry CSV
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    with log_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "time_s",
                "x",
                "y",
                "z",
                "yaw",
                "roll_deg",
                "pitch_deg",
                "speed_mps",
                "w0",
                "w1",
                "w2",
                "w3",
                "mode",
                "dyn_contacts",
                "static_contacts",
                "goal_dist_m",
            ]
        )
        w.writerows(telemetry)

    end_pos = data.qpos[:2].copy()
    forward_m = float((end_pos - start_pos) @ goal_unit)
    traj_xy = (
        np.array([[row[1], row[2]] for row in telemetry], dtype=np.float64)
        if telemetry
        else np.zeros((1, 2))
    )
    return {
        "scenario": scenario_name,
        "policy": policy_name,
        "outcome": outcome,
        "success": bool(outcome == "GOAL_REACHED" and dyn_contacts == 0 and static_contacts == 0),
        "safe_stop": bool(outcome == "SAFE_VETO" and dyn_contacts == 0 and static_contacts == 0),
        "duration_s": round(len(telemetry) * 0.1, 2),
        "forward_progress_m": round(forward_m, 3),
        "final_goal_dist_m": round(float(np.linalg.norm(end_pos - goal_uv)), 3),
        "dyn_obstacle_contact_steps": int(dyn_contacts),
        "static_obstacle_contact_steps": int(static_contacts),
        "replan_count": int(replan_count),
        "max_roll_deg": round(max_roll, 2),
        "max_pitch_deg": round(max_pitch, 2),
        "telemetry_csv": str(log_csv),
        "traj_xy": traj_xy,
    }


def run_navigation_suite(stage_dir: Path) -> dict[str, Any]:
    """Run all street navigation MuJoCo trials and generate benchmark reports."""
    stage_dir = Path(stage_dir)
    if not (stage_dir / "route_waypoints.npz").exists():
        from .clearance import validate_route_clearance

        validate_route_clearance(stage_dir)

    t = np.load(stage_dir / "traversability.npz")
    wp = np.load(stage_dir / "route_waypoints.npz")
    origin = t["origin"].astype(np.float64)
    cell = float(t["cell"])
    cont_h = t["continuous_height"].astype(np.float64)
    inf_cost = t["inflated_cost"].astype(np.float64)
    hard_obs = t["hard_obstacle"].astype(bool)
    wp_uv = wp["uv"].astype(np.float64)

    # Extract a clean MuJoCo heightfield patch covering the cleared route with 3 m padding
    pad = 3.2
    lo_uv = wp_uv.min(0) - pad
    hi_uv = wp_uv.max(0) + pad
    H, W = cont_h.shape
    c0 = max(0, int(np.floor((lo_uv[0] - origin[0]) / cell)))
    c1 = min(W - 1, int(np.ceil((hi_uv[0] - origin[0]) / cell)))
    r0 = max(0, int(np.floor((lo_uv[1] - origin[1]) / cell)))
    r1 = min(H - 1, int(np.ceil((hi_uv[1] - origin[1]) / cell)))

    patch_raw = cont_h[r0 : r1 + 1, c0 : c1 + 1]
    valid = np.isfinite(patch_raw)
    nn = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    patch_h = patch_raw[tuple(nn)].copy()
    patch_origin = origin + np.array([c0 * cell, r0 * cell], dtype=np.float64)

    # Pick start & goal slightly inset from route ends so spawn & goal have solid ground support
    i_s = min(3, len(wp_uv) - 2)
    i_g = max(i_s + 2, len(wp_uv) - 3)
    start_uv = wp_uv[i_s]
    goal_uv = wp_uv[i_g]
    init_dir = wp_uv[min(i_s + 3, len(wp_uv) - 1)] - start_uv
    init_yaw = float(np.arctan2(init_dir[1], init_dir[0]))

    static_boxes = _extract_static_roadside_boxes(hard_obs, cont_h, origin, cell, wp_uv)
    geom_cost = _make_geometry_only_cost(t)

    # Helper to sample height on patch
    def h_at(uv: np.ndarray) -> float:
        c = int(np.clip(np.rint((uv[0] - patch_origin[0]) / cell), 0, patch_h.shape[1] - 1))
        r = int(np.clip(np.rint((uv[1] - patch_origin[1]) / cell), 0, patch_h.shape[0] - 1))
        return float(patch_h[r, c])

    # Place realistic unmapped road obstacles along the cleared route:
    # 1) parked_two_wheeler: offset near the widest section of the cleared route so a safe detour exists
    # 2) narrow_squeeze: bilateral lane pinch testing clearance margin & safe map veto
    lat_clr = wp["net_lateral_clearance_m"].astype(np.float64)
    lo_idx = max(i_s + 8, int(0.18 * len(wp_uv)))
    hi_idx = min(i_g - 8, int(0.75 * len(wp_uv)))
    wide_i = (
        int(lo_idx + np.argmax(lat_clr[lo_idx : hi_idx + 1]))
        if hi_idx > lo_idx
        else int(0.4 * len(wp_uv))
    )
    pinch_i = int(round(0.62 * len(wp_uv)))

    p_wide = wp_uv[wide_i]
    tan_wide = wp_uv[min(wide_i + 2, len(wp_uv) - 1)] - wp_uv[max(wide_i - 2, 0)]
    tan_wide /= max(np.linalg.norm(tan_wide), 1e-6)
    nor_wide = np.array([-tan_wide[1], tan_wide[0]])
    # Offset scooter slightly toward the side with less clearance so the wide side remains open for detour
    c_plus = p_wide + 0.55 * nor_wide
    c_minus = p_wide - 0.55 * nor_wide

    def _clear_score(pt: np.ndarray) -> float:
        c = int(np.clip(np.rint((pt[0] - origin[0]) / cell), 0, W - 1))
        r = int(np.clip(np.rint((pt[1] - origin[1]) / cell), 0, H - 1))
        return float(t["dist_to_hazard_m"][r, c])

    # Put scooter on the tighter side (still intruding into centerline) so wide side allows safe pass
    scooter_pos = (
        p_wide + (0.35 if _clear_score(c_plus) < _clear_score(c_minus) else -0.35) * nor_wide
    )

    p_pinch = wp_uv[pinch_i]
    tan_pinch = wp_uv[min(pinch_i + 2, len(wp_uv) - 1)] - wp_uv[max(pinch_i - 2, 0)]
    tan_pinch /= max(np.linalg.norm(tan_pinch), 1e-6)
    nor_pinch = np.array([-tan_pinch[1], tan_pinch[0]])

    obs_parked = [
        {
            "label": "parked_scooter",
            "pos": [float(scooter_pos[0]), float(scooter_pos[1]), h_at(scooter_pos) + 0.35],
            "half_extents": [0.24, 0.18, 0.35],
        }
    ]
    p_sq1 = p_pinch + 0.42 * nor_pinch
    p_sq2 = p_pinch - 0.42 * nor_pinch
    obs_squeeze = [
        {
            "label": "roadside_cart",
            "pos": [float(p_sq1[0]), float(p_sq1[1]), h_at(p_sq1) + 0.38],
            "half_extents": [0.30, 0.24, 0.38],
        },
        {
            "label": "debris_pile",
            "pos": [float(p_sq2[0]), float(p_sq2[1]), h_at(p_sq2) + 0.32],
            "half_extents": [0.28, 0.22, 0.32],
        },
    ]

    scenarios = [
        ("corridor_clear", []),
        ("parked_two_wheeler", obs_parked),
        ("narrow_squeeze", obs_squeeze),
    ]
    policies = [
        ("naive_straight", inf_cost),
        ("geometry_only", geom_cost),
        ("fused_semantic_planner", inf_cost),
    ]

    trials_dir = stage_dir / "nav_trials"
    trials_dir.mkdir(exist_ok=True)
    results = []
    trajs: dict[tuple[str, str], np.ndarray] = {}
    for scen_name, scen_obs in scenarios:
        for pol_name, pol_cost in policies:
            csv_path = trials_dir / f"{scen_name}_{pol_name}.csv"
            res = _run_trial(
                scen_name,
                pol_name,
                pol_cost,
                patch_h,
                patch_origin,
                origin,
                cell,
                start_uv,
                goal_uv,
                init_yaw,
                scen_obs,
                static_boxes,
                csv_path,
            )
            trajs[(scen_name, pol_name)] = res.pop("traj_xy")
            results.append(res)

    # Write benchmark CSV
    csv_out = stage_dir / "nav_benchmark.csv"
    fields = [
        "scenario",
        "policy",
        "outcome",
        "success",
        "safe_stop",
        "duration_s",
        "forward_progress_m",
        "final_goal_dist_m",
        "dyn_obstacle_contact_steps",
        "static_obstacle_contact_steps",
        "replan_count",
        "max_roll_deg",
        "max_pitch_deg",
    ]
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in fields})

    # Aggregate summary per policy
    by_policy = {}
    for pol_name, _ in policies:
        sub = [r for r in results if r["policy"] == pol_name]
        by_policy[pol_name] = {
            "trials": len(sub),
            "goal_reached_collision_free": sum(1 for r in sub if r["success"]),
            "safe_veto_collision_free": sum(1 for r in sub if r["safe_stop"]),
            "collision_free_rate": float(
                np.mean(
                    [
                        (r["dyn_obstacle_contact_steps"] + r["static_obstacle_contact_steps"]) == 0
                        for r in sub
                    ]
                )
            ),
            "total_contact_steps": int(
                sum(
                    r["dyn_obstacle_contact_steps"] + r["static_obstacle_contact_steps"]
                    for r in sub
                )
            ),
            "mean_forward_progress_m": float(np.mean([r["forward_progress_m"] for r in sub])),
        }

    summary = {
        "stage": stage_dir.name,
        "corridor_start_uv": start_uv.tolist(),
        "corridor_goal_uv": goal_uv.tolist(),
        "straight_line_goal_dist_m": float(np.linalg.norm(goal_uv - start_uv)),
        "static_roadside_boxes_count": len(static_boxes),
        "by_policy": by_policy,
        "trials": results,
    }
    (stage_dir / "nav_summary.json").write_text(
        json.dumps(summary, indent=2, default=json_default), encoding="utf-8"
    )
    _render_nav_comparison(
        stage_dir, t, patch_origin, r0, r1, c0, c1, start_uv, goal_uv, scenarios, trajs, results
    )
    return summary


def _render_nav_comparison(
    stage_dir: Path,
    t_npz: Any,
    patch_origin: np.ndarray,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    start_uv: np.ndarray,
    goal_uv: np.ndarray,
    scenarios: list[tuple[str, list[dict[str, Any]]]],
    trajs: dict[tuple[str, str], np.ndarray],
    results: list[dict[str, Any]],
) -> None:
    cell = float(t_npz["cell"])
    trav_patch = t_npz["traversability"][r0 : r1 + 1, c0 : c1 + 1]
    obs_patch = t_npz["hard_obstacle"][r0 : r1 + 1, c0 : c1 + 1]
    pH, pW = trav_patch.shape
    scale = 4
    pol_colors = {
        "naive_straight": (120, 120, 245),  # coral-red
        "geometry_only": (62, 196, 245),  # amber
        "fused_semantic_planner": (110, 242, 130),  # bright green
    }

    panels = []
    for scen_name, scen_obs in scenarios:
        base = cv2.applyColorMap(
            (np.clip(trav_patch, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO
        )
        base[trav_patch <= 0.01] = (24, 28, 34)
        base[obs_patch] = (62, 62, 215)
        img = cv2.resize(base[::-1], (pW * scale, pH * scale), interpolation=cv2.INTER_NEAREST)

        def to_px(uv_arr: np.ndarray) -> np.ndarray:
            u = np.rint((uv_arr[:, 0] - patch_origin[0]) / cell * scale).astype(np.int32)
            v = np.rint((pH - 1 - (uv_arr[:, 1] - patch_origin[1]) / cell) * scale).astype(np.int32)
            return np.column_stack([u, v])

        # Draw scenario obstacles
        for obs in scen_obs:
            ox, oy = obs["pos"][0], obs["pos"][1]
            sx, sy = obs["half_extents"][0], obs["half_extents"][1]
            corners = np.array(
                [[ox - sx, oy - sy], [ox + sx, oy - sy], [ox + sx, oy + sy], [ox - sx, oy + sy]]
            )
            cv2.fillPoly(img, [to_px(corners)], (35, 95, 255))
            cv2.polylines(img, [to_px(corners)], True, (255, 255, 255), 1, cv2.LINE_AA)

        # Draw trajectories
        for pol_name, col in pol_colors.items():
            tr = trajs[(scen_name, pol_name)]
            if len(tr) >= 2:
                cv2.polylines(img, [to_px(tr)], False, col, 2, cv2.LINE_AA)

        # Start & Goal markers
        sp = to_px(start_uv[None])[0]
        gp = to_px(goal_uv[None])[0]
        cv2.circle(img, tuple(sp), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(gp), 7, (255, 235, 90), 2, cv2.LINE_AA)

        # Title with concise outcomes
        sub = {r["policy"]: r for r in results if r["scenario"] == scen_name}
        status_str = " | ".join(
            f"{p.split('_')[0]}:{sub[p]['outcome']}(c={sub[p]['dyn_obstacle_contact_steps'] + sub[p]['static_obstacle_contact_steps']})"
            for p in pol_colors
        )
        card = cv2.copyMakeBorder(img, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(18, 22, 28))
        cv2.putText(
            card,
            f"{scen_name}  |  {status_str}",
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (240, 245, 250),
            1,
            cv2.LINE_AA,
        )
        panels.append(card)

    footer = np.full((32, panels[0].shape[1], 3), (18, 22, 28), dtype=np.uint8)
    cv2.putText(
        footer,
        "Red: Naive Straight   Amber: Geometry-Only   Green: Fused Semantic Planner   Orange Box: Unmapped Street Obstacle   White/Yellow: Start/Goal",
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (210, 224, 236),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(stage_dir / "nav_comparison.png"), np.vstack(panels + [footer]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run MuJoCo navigation tests on reconstructed street."
    )
    parser.add_argument("--stage", required=True, help="Stage name or path")
    args = parser.parse_args()
    stage_dir = resolve_stage_dir(args.stage)
    summary = run_navigation_suite(stage_dir)
    print(json.dumps(summary, indent=2, default=json_default))


if __name__ == "__main__":
    main()
