# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Rover route planning and full 3D swept-volume route clearance validation.

Plans a minimum-cost path through the street corridor on the footprint-inflated
continuous traversability grid (drone3d.mapping.traversability), then audits every waypoint
against the actual 3D point cloud (dense.ply) for:
  - Net lateral clearance from rover body envelope to nearest 3D obstacle in body height band.
  - Overhead vertical clearance beneath overhanging vegetation / structures.
  - 4-wheel contact patch pitch, roll, slope, and underbody roughness.
  - Observation provenance along the route (multi-view vs single-view vs interpolated gap).
Also evaluates strict multi-view-only reachability honestly for comparison.
"""

from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from scipy.ndimage import label
from scipy.spatial import cKDTree

from .common import (
    ROVER_CIRCUMSCRIBED_RADIUS_M,
    ROVER_DEFAULT_MARGIN_M,
    ROVER_HEIGHT_M,
    ROVER_MAX_SLOPE_DEG,
    json_default,
    load_poses,
    resolve_stage_dir,
    street_to_world_xy,
    world_to_street_xy,
)


def astar_grid(
    cost_grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]
) -> list[tuple[int, int]] | None:
    """8-connected A* on a 2D cost grid (row, col). Inf cells are impassable."""
    H, W = cost_grid.shape
    sr, sc = start
    gr, gc = goal
    if not (np.isfinite(cost_grid[sr, sc]) and np.isfinite(cost_grid[gr, gc])):
        return None
    min_c = float(np.nanmin(cost_grid[np.isfinite(cost_grid)]))
    g_score = np.full((H, W), np.inf, dtype=np.float64)
    g_score[sr, sc] = 0.0
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    pq: list[tuple[float, int, int]] = [(float(np.hypot(gr - sr, gc - sc)) * min_c, sr, sc)]
    neighbors = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.41421356),
        (-1, 1, 1.41421356),
        (1, -1, 1.41421356),
        (1, 1, 1.41421356),
    ]
    closed = np.zeros((H, W), dtype=bool)
    while pq:
        _, r, c = heapq.heappop(pq)
        if closed[r, c]:
            continue
        closed[r, c] = True
        if (r, c) == (gr, gc):
            path = [(r, c)]
            while (r, c) in came_from:
                r, c = came_from[(r, c)]
                path.append((r, c))
            path.reverse()
            return path
        base_g = g_score[r, c]
        for dr, dc, step_len in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and not closed[nr, nc]:
                c_val = cost_grid[nr, nc]
                if not np.isfinite(c_val):
                    continue
                tentative = base_g + 0.5 * (cost_grid[r, c] + c_val) * step_len
                if tentative < g_score[nr, nc]:
                    g_score[nr, nc] = tentative
                    came_from[(nr, nc)] = (r, c)
                    h = float(np.hypot(gr - nr, gc - nc)) * min_c
                    heapq.heappush(pq, (tentative + h, nr, nc))
    return None


def _smooth_and_resample(uv_pts: np.ndarray, spacing_m: float = 0.25) -> np.ndarray:
    """Gentle moving-average smoothing + uniform arc-length resampling."""
    if len(uv_pts) < 3:
        return uv_pts.copy()
    pts = uv_pts.copy()
    for _ in range(4):
        nxt = pts.copy()
        nxt[1:-1] = 0.25 * pts[:-2] + 0.50 * pts[1:-1] + 0.25 * pts[2:]
        pts = nxt
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total < spacing_m:
        return pts
    n_samples = max(2, int(np.ceil(total / spacing_m)) + 1)
    s_new = np.linspace(0.0, total, n_samples)
    out = np.column_stack([np.interp(s_new, s, pts[:, 0]), np.interp(s_new, s, pts[:, 1])])
    return out


def _pick_corridor_endpoints(
    passable: np.ndarray,
    cam_uv: np.ndarray,
    origin: np.ndarray,
    cell: float,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Choose start and goal cells in the largest passable component nearest the corridor ends."""
    labeled, n = label(passable)
    if n == 0:
        return None
    sizes = np.bincount(labeled.ravel())[1:]
    # Prefer the component with largest along-track span that contains >= 20 cells
    best_comp = None
    best_span = -1.0
    for cid in range(1, n + 1):
        if sizes[cid - 1] < 15:
            continue
        ys, xs = np.where(labeled == cid)
        span = float((xs.max() - xs.min()) * cell)
        if span > best_span:
            best_span = span
            best_comp = cid
    if best_comp is None:
        best_comp = int(np.argmax(sizes)) + 1

    ys, xs = np.where(labeled == best_comp)
    uv_comp = origin + np.column_stack([xs, ys]) * cell
    start_ref = cam_uv[0]
    goal_ref = cam_uv[-1]
    # Pick cells in the main component closest to corridor start and corridor goal
    i_start = int(np.argmin(np.linalg.norm(uv_comp - start_ref, axis=1)))
    i_goal = int(np.argmin(np.linalg.norm(uv_comp - goal_ref, axis=1)))
    return (int(ys[i_start]), int(xs[i_start])), (int(ys[i_goal]), int(xs[i_goal]))


def validate_route_clearance(
    stage_dir: Path,
    safety_margin_m: float = ROVER_DEFAULT_MARGIN_M,
) -> dict[str, Any]:
    """Plan corridor route and perform full 3D swept-volume rover clearance audit."""
    stage_dir = Path(stage_dir)
    trav_path = stage_dir / "traversability.npz"
    if not trav_path.exists():
        from .traversability import build_traversability

        build_traversability(stage_dir)

    t = np.load(trav_path)
    origin = t["origin"].astype(np.float64)
    basis = t["basis"].astype(np.float64)
    offset = t["offset"].astype(np.float64)
    cell = float(t["cell"])
    inf_cost = t["inflated_cost"].astype(np.float64)
    inf_passable = t["inflated_passable"].astype(bool)
    cont_h = t["continuous_height"].astype(np.float64)
    slope_deg = t["slope_deg"].astype(np.float64)
    rough_m = t["roughness_m"].astype(np.float64)
    step_m = t["step_m"].astype(np.float64)
    prov = t["provenance"].astype(np.uint8)
    trav_score = t["traversability"].astype(np.float64)
    strict_safe = t["strict_safe"].astype(bool)
    H, W = inf_cost.shape

    _, _, _, C_all = load_poses(stage_dir)
    cam_uv = world_to_street_xy(
        C_all[: len(np.load(stage_dir / "registration.npz")["fit"]), :2], offset, basis
    )

    # Check strict multi-view-only contiguous span (honest baseline)
    s_lab, s_n = label(strict_safe)
    strict_max_span_m = 0.0
    for cid in range(1, s_n + 1):
        _, xs = np.where(s_lab == cid)
        if len(xs):
            strict_max_span_m = max(strict_max_span_m, float((xs.max() - xs.min()) * cell))

    # Plan continuous-cost route via A*
    endpoints = _pick_corridor_endpoints(inf_passable, cam_uv, origin, cell)
    if endpoints is None:
        raise RuntimeError(f"No passable corridor component found in {stage_dir}")
    start_rc, goal_rc = endpoints
    raw_path = astar_grid(inf_cost, start_rc, goal_rc)
    if raw_path is None:
        raise RuntimeError(f"A* failed to connect {start_rc} -> {goal_rc} in {stage_dir}")

    raw_uv = np.array(
        [[origin[0] + c * cell, origin[1] + r * cell] for r, c in raw_path], dtype=np.float64
    )
    wp_uv = _smooth_and_resample(raw_uv, spacing_m=0.25)
    # Keep smoothed waypoints within valid finite height cells
    w_cols = np.clip(np.rint((wp_uv[:, 0] - origin[0]) / cell).astype(int), 0, W - 1)
    w_rows = np.clip(np.rint((wp_uv[:, 1] - origin[1]) / cell).astype(int), 0, H - 1)
    wp_z = cont_h[w_rows, w_cols]
    # Fill any tiny NaN edge with linear interpolation
    if not np.all(np.isfinite(wp_z)):
        good = np.isfinite(wp_z)
        wp_z = np.interp(np.arange(len(wp_z)), np.flatnonzero(good), wp_z[good])

    wp_world_xy = street_to_world_xy(wp_uv, offset, basis)
    wp_world = np.column_stack([wp_world_xy, wp_z])

    # Heading along route (street frame)
    duv = np.gradient(wp_uv, axis=0)
    headings = np.arctan2(duv[:, 1], duv[:, 0])
    seg_lens = np.linalg.norm(np.diff(wp_uv, axis=0), axis=1)
    arc_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    route_length_m = float(arc_s[-1])

    # Full 3D swept-volume clearance against actual 3D point cloud
    cloud = trimesh.load(str(stage_dir / "dense.ply"), process=False)
    xyz = np.asarray(cloud.vertices, dtype=np.float64)
    sem = np.load(stage_dir / "semantics.npz")
    z_above = sem["z_above_ground"].astype(np.float64)
    pred_cls = sem["pred_class"]

    # Points in rover lateral collision band: 0.16m .. ROVER_HEIGHT + 0.15m above local ground
    body_obs_mask = ((z_above >= 0.16) & (z_above <= ROVER_HEIGHT_M + 0.15)) | (
        (z_above >= 0.08) & np.isin(pred_cls, [5, 6]) & (z_above <= ROVER_HEIGHT_M + 0.15)
    )
    body_obs_xy = xyz[body_obs_mask, :2]
    overhead_mask = z_above > (ROVER_HEIGHT_M + 0.15)
    overhead_xyz = xyz[overhead_mask]

    if len(body_obs_xy) > 0:
        obs_tree = cKDTree(body_obs_xy)
        center_to_obs_m, _ = obs_tree.query(wp_world_xy, workers=3)
    else:
        center_to_obs_m = np.full(len(wp_uv), 9.9, dtype=np.float64)
    net_lateral_clearance_m = center_to_obs_m - ROVER_CIRCUMSCRIBED_RADIUS_M

    # Overhead clearance directly above rover footprint at each waypoint
    overhead_clearance_m = np.full(len(wp_uv), 9.9, dtype=np.float64)
    if len(overhead_xyz) > 0:
        oh_tree = cKDTree(overhead_xyz[:, :2])
        oh_lists = oh_tree.query_ball_point(wp_world_xy, r=ROVER_CIRCUMSCRIBED_RADIUS_M)
        for i, idxs in enumerate(oh_lists):
            if idxs:
                dz = overhead_xyz[idxs, 2] - wp_z[i]
                above = dz[dz > 0.2]
                if len(above):
                    overhead_clearance_m[i] = float(np.min(above))

    # 4-wheel contact patch pitch & roll audit from continuous heightfield
    wheel_local = np.array(
        [[0.21, -0.265], [0.21, 0.265], [-0.21, -0.265], [-0.21, 0.265]]
    )  # FL, FR, RL, RR
    pitch_deg = np.zeros(len(wp_uv), dtype=np.float64)
    roll_deg = np.zeros(len(wp_uv), dtype=np.float64)
    for i in range(len(wp_uv)):
        c, s = np.cos(headings[i]), np.sin(headings[i])
        R2 = np.array([[c, -s], [s, c]])
        w_uv = wp_uv[i] + wheel_local @ R2.T
        wc = np.clip(np.rint((w_uv[:, 0] - origin[0]) / cell).astype(int), 0, W - 1)
        wr = np.clip(np.rint((w_uv[:, 1] - origin[1]) / cell).astype(int), 0, H - 1)
        wz = cont_h[wr, wc]
        if np.all(np.isfinite(wz)):
            front_z = 0.5 * (wz[0] + wz[1])
            rear_z = 0.5 * (wz[2] + wz[3])
            left_z = 0.5 * (wz[0] + wz[2])
            right_z = 0.5 * (wz[1] + wz[3])
            pitch_deg[i] = np.degrees(np.arctan2(front_z - rear_z, 0.42))
            roll_deg[i] = np.degrees(np.arctan2(left_z - right_z, 0.53))

    wp_slope = np.nan_to_num(slope_deg[w_rows, w_cols], nan=0.0)
    wp_rough = np.nan_to_num(rough_m[w_rows, w_cols], nan=0.0)
    wp_step = np.nan_to_num(step_m[w_rows, w_cols], nan=0.0)
    wp_prov = prov[w_rows, w_cols]
    wp_trav = trav_score[w_rows, w_cols]

    # Per-waypoint pass/fail
    lat_ok = net_lateral_clearance_m >= safety_margin_m
    oh_ok = overhead_clearance_m >= (ROVER_HEIGHT_M + 0.25)
    slope_ok = (
        (np.abs(pitch_deg) <= ROVER_MAX_SLOPE_DEG)
        & (np.abs(roll_deg) <= ROVER_MAX_SLOPE_DEG)
        & (wp_slope <= ROVER_MAX_SLOPE_DEG)
    )
    wp_cleared = lat_ok & oh_ok & slope_ok

    # Find longest contiguous cleared sub-segment
    best_seg_len_m = 0.0
    cur_start = None
    for i, ok_i in enumerate(wp_cleared):
        if ok_i and cur_start is None:
            cur_start = i
        elif not ok_i and cur_start is not None:
            best_seg_len_m = max(best_seg_len_m, float(arc_s[i - 1] - arc_s[cur_start]))
            cur_start = None
    if cur_start is not None:
        best_seg_len_m = max(best_seg_len_m, float(arc_s[-1] - arc_s[cur_start]))

    np.savez_compressed(
        stage_dir / "route_waypoints.npz",
        uv=wp_uv,
        world_xyz=wp_world,
        heading_street=headings,
        arc_s=arc_s,
        net_lateral_clearance_m=net_lateral_clearance_m,
        overhead_clearance_m=overhead_clearance_m,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        slope_deg=wp_slope,
        roughness_m=wp_rough,
        step_m=wp_step,
        provenance=wp_prov,
        traversability=wp_trav,
        cleared=wp_cleared,
    )

    n_wp = len(wp_uv)
    report: dict[str, Any] = {
        "stage": stage_dir.name,
        "rover_envelope": {
            "circumscribed_radius_m": ROVER_CIRCUMSCRIBED_RADIUS_M,
            "height_m": ROVER_HEIGHT_M,
            "safety_margin_m": safety_margin_m,
            "max_slope_deg": ROVER_MAX_SLOPE_DEG,
        },
        "corridor_coverage": {
            "camera_trajectory_span_m": float(cam_uv[-1, 0] - cam_uv[0, 0]),
            "planned_route_length_m": route_length_m,
            "longest_cleared_segment_m": best_seg_len_m,
            "strict_multiview_only_max_span_m": strict_max_span_m,
            "waypoint_count": n_wp,
        },
        "clearance_metrics": {
            "min_net_lateral_clearance_m": float(np.min(net_lateral_clearance_m)),
            "p05_net_lateral_clearance_m": float(np.percentile(net_lateral_clearance_m, 5)),
            "median_net_lateral_clearance_m": float(np.median(net_lateral_clearance_m)),
            "min_overhead_clearance_m": float(np.min(overhead_clearance_m)),
            "max_abs_pitch_deg": float(np.max(np.abs(pitch_deg))),
            "max_abs_roll_deg": float(np.max(np.abs(roll_deg))),
            "max_slope_deg": float(np.max(wp_slope)),
            "p95_roughness_m": float(np.percentile(wp_rough, 95)),
            "max_step_m": float(np.max(wp_step)),
            "mean_traversability": float(np.mean(wp_trav)),
        },
        "pass_rates": {
            "lateral_clearance_pct": float(100.0 * np.mean(lat_ok)),
            "overhead_clearance_pct": float(100.0 * np.mean(oh_ok)),
            "slope_pitch_roll_pct": float(100.0 * np.mean(slope_ok)),
            "overall_cleared_pct": float(100.0 * np.mean(wp_cleared)),
        },
        "route_provenance_pct": {
            "multi_view_observed": float(100.0 * np.mean(wp_prov == 1)),
            "observed_single_or_unverified": float(100.0 * np.mean(wp_prov == 2)),
            "bounded_interpolated_gap": float(100.0 * np.mean(wp_prov == 3)),
            "unknown": float(100.0 * np.mean(wp_prov == 0)),
        },
        "caveats": [
            "Clearance is audited against the reconstructed static 3D cloud; masked dynamic vehicles and occluded regions are not physical guarantees.",
            "Waypoints marked 'bounded_interpolated_gap' rely on local height/semantic interpolation and require onboard RGB-D verification during execution.",
        ],
    }

    (stage_dir / "clearance_report.json").write_text(
        json.dumps(report, indent=2, default=json_default), encoding="utf-8"
    )
    _render_clearance_figure(
        stage_dir,
        t,
        wp_uv,
        arc_s,
        net_lateral_clearance_m,
        wp_slope,
        wp_prov,
        wp_cleared,
        safety_margin_m,
        report,
    )
    return report


def _render_clearance_figure(
    stage_dir: Path,
    trav_npz: Any,
    wp_uv: np.ndarray,
    arc_s: np.ndarray,
    lat_clr: np.ndarray,
    wp_slope: np.ndarray,
    wp_prov: np.ndarray,
    wp_cleared: np.ndarray,
    safety_margin_m: float,
    report: dict[str, Any],
) -> None:
    origin = trav_npz["origin"].astype(np.float64)
    cell = float(trav_npz["cell"])
    trav = trav_npz["traversability"]
    hard_obs = trav_npz["hard_obstacle"]
    H, W = trav.shape

    base = cv2.applyColorMap((np.clip(trav, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    base[trav <= 0.01] = (24, 28, 34)
    base[hard_obs] = (62, 62, 215)
    scale = 3
    canvas = cv2.resize(base[::-1], (W * scale, H * scale), interpolation=cv2.INTER_NEAREST)

    # Draw rover swept envelope and centerline
    px = np.rint((wp_uv[:, 0] - origin[0]) / cell * scale).astype(np.int32)
    py = np.rint((H - 1 - (wp_uv[:, 1] - origin[1]) / cell) * scale).astype(np.int32)
    r_px = max(2, int(round((ROVER_CIRCUMSCRIBED_RADIUS_M / cell) * scale)))
    for i in range(len(px)):
        col = (110, 245, 130) if wp_cleared[i] else (75, 130, 255)
        cv2.circle(canvas, (int(px[i]), int(py[i])), r_px, col, 1, cv2.LINE_AA)
    pts = np.column_stack([px, py])
    cv2.polylines(canvas, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)

    # Header
    hdr = np.full((40, canvas.shape[1], 3), (18, 22, 28), dtype=np.uint8)
    title = (
        f"Rover 3D Route Clearance ({stage_dir.name}) | "
        f"Length: {report['corridor_coverage']['planned_route_length_m']:.1f} m | "
        f"Cleared: {report['pass_rates']['overall_cleared_pct']:.1f}% | "
        f"Min Lat Clr: {report['clearance_metrics']['min_net_lateral_clearance_m']:.2f} m | "
        f"Max Slope: {report['clearance_metrics']['max_slope_deg']:.1f} deg"
    )
    cv2.putText(
        hdr, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 250), 1, cv2.LINE_AA
    )

    # Bottom profile strip (lateral clearance & slope vs arc length)
    pH = 190
    pW = canvas.shape[1]
    prof = np.full((pH, pW, 3), (20, 24, 30), dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 54, 24, 28, 30
    plot_w = pW - pad_l - pad_r
    plot_h = pH - pad_t - pad_b
    s_max = max(float(arc_s[-1]), 1.0)
    y_max = max(2.5, float(np.percentile(lat_clr, 95)) * 1.15)

    # Safety margin line
    y_safe = int(round(pad_t + plot_h * (1.0 - np.clip(safety_margin_m / y_max, 0, 1))))
    cv2.line(prof, (pad_l, y_safe), (pW - pad_r, y_safe), (80, 120, 240), 1, cv2.LINE_AA)
    cv2.putText(
        prof,
        f"margin {safety_margin_m:.2f}m",
        (pad_l + 6, y_safe - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (120, 160, 255),
        1,
        cv2.LINE_AA,
    )

    # Provenance background bar along bottom
    prov_colors = {0: (40, 40, 40), 1: (96, 224, 118), 2: (230, 190, 72), 3: (72, 165, 240)}
    for i in range(len(arc_s) - 1):
        x0 = int(round(pad_l + plot_w * (arc_s[i] / s_max)))
        x1 = int(round(pad_l + plot_w * (arc_s[i + 1] / s_max)))
        cv2.rectangle(
            prof, (x0, pH - 18), (max(x0 + 1, x1), pH - 8), prov_colors[int(wp_prov[i])], -1
        )

    # Lateral clearance curve (green) and slope curve (amber, scaled 0..20 deg)
    c_pts = []
    s_pts = []
    for i in range(len(arc_s)):
        xi = int(round(pad_l + plot_w * (arc_s[i] / s_max)))
        yc = int(round(pad_t + plot_h * (1.0 - np.clip(lat_clr[i] / y_max, 0, 1))))
        ys = int(round(pad_t + plot_h * (1.0 - np.clip(wp_slope[i] / 20.0, 0, 1))))
        c_pts.append([xi, yc])
        s_pts.append([xi, ys])
    cv2.polylines(prof, [np.array(c_pts, dtype=np.int32)], False, (104, 235, 142), 2, cv2.LINE_AA)
    cv2.polylines(prof, [np.array(s_pts, dtype=np.int32)], False, (62, 188, 246), 1, cv2.LINE_AA)
    cv2.putText(
        prof,
        "Along-Route Profile | Green: Net Lateral Clearance (m) | Amber: Local Slope (0-20 deg) | Bottom Bar: Provenance",
        (pad_l, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (220, 230, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(stage_dir / "clearance_report.png"), np.vstack([hdr, canvas, prof]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate rover 3D route clearance on street stage."
    )
    parser.add_argument("--stage", required=True, help="Stage name or path")
    parser.add_argument(
        "--margin",
        type=float,
        default=ROVER_DEFAULT_MARGIN_M,
        help="Required net lateral margin (m)",
    )
    args = parser.parse_args()
    stage_dir = resolve_stage_dir(args.stage)
    report = validate_route_clearance(stage_dir, safety_margin_m=args.margin)
    print(json.dumps(report, indent=2, default=json_default))


if __name__ == "__main__":
    main()
