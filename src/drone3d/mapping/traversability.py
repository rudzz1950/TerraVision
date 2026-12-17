# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Continuous traversability mapping for six-view reconstructions.

Produces a 20 cm street-aligned Z-up traversability map that combines:
- Observed ground elevation, multi-view consistency, and bounded gap interpolation
  (with explicit provenance tracking: multi-view observed / single-view / interpolated / unknown).
- Local 3D terrain geometry: surface normals, slope, roughness, step height, relative relief,
  and overhead vertical clearance (separating high canopy from low-hanging obstacles).
- Improved road / shoulder / sidewalk / obstacle probabilities from .classify.
- Continuous traversability score in [0, 1], continuous navigation cost, and rover footprint-inflated
  safety layers (using ROVER_CIRCUMSCRIBED_RADIUS_M = 0.456 m).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    grey_dilation,
    grey_erosion,
    label,
    maximum_filter,
    minimum_filter,
)

from .common import (
    ROVER_CIRCUMSCRIBED_RADIUS_M,
    ROVER_HEIGHT_M,
    ROVER_MAX_ROUGHNESS_M,
    ROVER_MAX_SLOPE_DEG,
    ROVER_MAX_STEP_M,
    STREET_CLASSES,
    STREET_PALETTE_RGB,
    compute_street_frame,
    json_default,
    resolve_stage_dir,
    world_to_street_xy,
)


def _disk_footprint(radius_cells: int) -> np.ndarray:
    r = max(1, int(radius_cells))
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return (x * x + y * y) <= (r * r)


def build_traversability(
    stage_dir: Path,
    cell: float = 0.20,
    max_gap_m: float = 1.40,
) -> dict[str, Any]:
    """Generate continuous traversability and geometry layers for a street stage."""
    stage_dir = Path(stage_dir)
    sem_path = stage_dir / "semantics.npz"
    if not sem_path.exists():
        from .classify import classify_stage

        classify_stage(stage_dir)

    cloud = trimesh.load(str(stage_dir / "dense.ply"), process=False)
    xyz = np.asarray(cloud.vertices, dtype=np.float64)
    rgb = np.asarray(cloud.colors[:, :3], dtype=np.uint8)
    cls_npz = np.load(stage_dir / "classes.npz")
    sem_npz = np.load(sem_path)
    pred_class = sem_npz["pred_class"]
    road_prob = sem_npz["road_prob"].astype(np.float32)
    shoulder_prob = sem_npz["shoulder_prob"].astype(np.float32)
    sidewalk_prob = sem_npz["sidewalk_prob"].astype(np.float32)
    obstacle_prob = sem_npz["obstacle_prob"].astype(np.float32)
    z_above = sem_npz["z_above_ground"].astype(np.float32)
    frames = cls_npz["frame"].astype(np.int32)

    support_path = stage_dir / "consistency" / "support.npz"
    if support_path.exists():
        votes = np.load(support_path)["votes"]
        consistent_pt = votes > 0
    else:
        consistent_pt = np.ones(len(xyz), dtype=bool)

    offset, basis = compute_street_frame(stage_dir)
    uv = world_to_street_xy(xyz[:, :2], offset, basis)

    # Align grid origin & bounds with existing six/grid.npz when available
    road_like = (pred_class == 1) | (cls_npz["ade"] == 6)
    origin = np.floor(uv[road_like].min(0)) - 2.0
    end = np.ceil(uv[road_like].max(0)) + 2.0
    ref_grid = stage_dir.parent / "six" / "grid.npz"
    if ref_grid.exists():
        ref = np.load(ref_grid)
        ref_origin = ref["origin"].astype(np.float64)
        ref_end = ref_origin + np.array(ref["state"].shape[::-1], dtype=np.float64) * float(
            ref["cell"]
        )
        origin = np.minimum(origin, ref_origin)
        end = np.maximum(end, ref_end)
    size = np.ceil((end - origin) / cell).astype(int) + 1
    W, H = int(size[0]), int(size[1])
    shape = (H, W)

    gx = np.rint((uv[:, 0] - origin[0]) / cell).astype(int)
    gy = np.rint((uv[:, 1] - origin[1]) / cell).astype(int)
    inb = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
    keys = gy * W + gx

    # Separate points into: ground surface, ground-level obstacle (0.18m..1.4m), and overhead (>=1.4m)
    is_ground_pt = inb & (z_above <= 0.22) & (z_above >= -0.45) & np.isin(pred_class, [1, 2, 3])
    is_obs_pt = inb & (
        ((z_above > 0.18) & (z_above < 1.45)) | ((z_above <= 0.22) & np.isin(pred_class, [5, 6]))
    )
    is_overhead_pt = inb & (z_above >= 1.45)

    def bincount_2d(mask: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        idx = keys[mask]
        if weights is None:
            return np.bincount(idx, minlength=H * W).reshape(shape)
        return np.bincount(idx, weights=weights[mask], minlength=H * W).reshape(shape)

    total_low = bincount_2d(inb & (z_above < 1.45))
    ground_cnt = bincount_2d(is_ground_pt)
    obs_cnt = bincount_2d(is_obs_pt)
    cons_ground_cnt = bincount_2d(is_ground_pt & consistent_pt)

    # Unique frames observing ground in each cell
    if np.any(is_ground_pt):
        uniq_gf = np.unique(keys[is_ground_pt].astype(np.int64) * 100 + frames[is_ground_pt])
        ground_frames = np.bincount((uniq_gf // 100).astype(np.int64), minlength=H * W).reshape(
            shape
        )
    else:
        ground_frames = np.zeros(shape, dtype=np.int32)

    # Per-cell semantic probability averages over ground/low points
    low_mask = inb & (z_above < 1.45)
    denom_low = np.maximum(total_low.astype(np.float32), 1.0)
    cell_road_p = (bincount_2d(low_mask, road_prob) / denom_low).astype(np.float32)
    cell_shoulder_p = (bincount_2d(low_mask, shoulder_prob) / denom_low).astype(np.float32)
    cell_sidewalk_p = (bincount_2d(low_mask, sidewalk_prob) / denom_low).astype(np.float32)
    cell_obs_p = (bincount_2d(low_mask, obstacle_prob) / denom_low).astype(np.float32)

    # Majority low-level semantic class & RGB per cell
    sem_hist = np.zeros((H * W, len(STREET_CLASSES)), dtype=np.int32)
    np.add.at(sem_hist, (keys[low_mask], pred_class[low_mask]), 1)
    cell_sem_class = np.where(total_low > 0, sem_hist.argmax(axis=1).reshape(shape), 0).astype(
        np.uint8
    )

    # Observed median ground height, IQR, and median RGB
    raw_height = np.full(shape, np.nan, dtype=np.float32)
    height_iqr = np.zeros(shape, dtype=np.float32)
    cell_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    if np.any(is_ground_pt):
        gk = keys[is_ground_pt]
        gz = xyz[is_ground_pt, 2]
        grgb = rgb[is_ground_pt]
        order = np.lexsort((gz, gk))
        uk, start, cnt = np.unique(gk[order], return_index=True, return_counts=True)
        mid = order[start + cnt // 2]
        raw_height.flat[uk] = gz[mid]
        height_iqr.flat[uk] = gz[order[start + (3 * cnt) // 4]] - gz[order[start + cnt // 4]]
        cell_rgb.reshape(-1, 3)[uk] = grgb[mid]

    # Minimum overhead clearance above local ground per cell (for low branches / overhangs)
    overhead_min_z = np.full(shape, np.inf, dtype=np.float32)
    if np.any(is_overhead_pt):
        np.minimum.at(overhead_min_z.ravel(), keys[is_overhead_pt], z_above[is_overhead_pt])
    overhead_clearance = np.where(np.isfinite(overhead_min_z), overhead_min_z, 9.9).astype(
        np.float32
    )

    # Valid observed ground cells
    obs_ground = np.isfinite(raw_height) & (ground_cnt >= 2)
    multi_view_ground = obs_ground & (cons_ground_cnt >= 2) & (ground_frames >= 2)

    # Bounded continuous gap interpolation (up to max_gap_m from observed ground)
    gap_dist_m = (distance_transform_edt(~obs_ground) * cell).astype(np.float32)
    in_corridor = gap_dist_m <= max_gap_m

    # Normalized Gaussian interpolation across small gaps (preserves observed heights smoothly)
    sigma_cells = 1.6
    w_obs = np.where(obs_ground, np.minimum(ground_cnt.astype(np.float64), 10.0), 0.0)
    h_num = gaussian_filter(
        np.where(obs_ground, raw_height.astype(np.float64), 0.0) * w_obs, sigma=sigma_cells
    )
    h_den = gaussian_filter(w_obs, sigma=sigma_cells)
    interp_height = np.where(h_den > 1e-6, h_num / np.maximum(h_den, 1e-6), np.nan)

    # Fall back to nearest-neighbor inside max_gap_m if Gaussian support is tiny
    nn_idx = distance_transform_edt(~obs_ground, return_distances=False, return_indices=True)
    nn_height = raw_height[tuple(nn_idx)]
    continuous_height = np.where(
        obs_ground,
        0.75 * raw_height + 0.25 * np.where(np.isfinite(interp_height), interp_height, raw_height),
        np.where(
            in_corridor, np.where(np.isfinite(interp_height), interp_height, nn_height), np.nan
        ),
    ).astype(np.float32)

    from .interpolation import road_spans

    blocked = (obs_cnt > 0) | (cell_obs_p > 0.35)
    spans = road_spans(
        np.where(obs_ground, raw_height, np.nan),
        multi_view_ground & (cell_road_p >= 0.55),
        blocked,
        cell,
        max_gap_m,
        ROVER_MAX_SLOPE_DEG,
    )
    bracketed = np.isfinite(spans)
    continuous_height[bracketed] = spans[bracketed]
    # These estimates retain provenance code 3. They never create observed evidence.

    # Propagate smooth semantic road probability into bounded gaps (decayed with distance)
    semantic_den = gaussian_filter(w_obs, sigma=2.0)
    rp_num = gaussian_filter(
        np.where(obs_ground, cell_road_p.astype(np.float64), 0.0) * w_obs, sigma=2.0
    )
    rp_smooth = np.where(semantic_den > 1e-6, rp_num / np.maximum(semantic_den, 1e-6), 0.0).astype(
        np.float32
    )
    sp_num = gaussian_filter(
        np.where(obs_ground, cell_shoulder_p.astype(np.float64), 0.0) * w_obs, sigma=2.0
    )
    sp_smooth = np.where(semantic_den > 1e-6, sp_num / np.maximum(semantic_den, 1e-6), 0.0).astype(
        np.float32
    )
    sw_num = gaussian_filter(
        np.where(obs_ground, cell_sidewalk_p.astype(np.float64), 0.0) * w_obs, sigma=2.0
    )
    sw_smooth = np.where(semantic_den > 1e-6, sw_num / np.maximum(semantic_den, 1e-6), 0.0).astype(
        np.float32
    )

    eff_road_p = np.where(obs_ground, cell_road_p, np.where(in_corridor, rp_smooth, 0.0))
    eff_shoulder_p = np.where(obs_ground, cell_shoulder_p, np.where(in_corridor, sp_smooth, 0.0))
    eff_sidewalk_p = np.where(obs_ground, cell_sidewalk_p, np.where(in_corridor, sw_smooth, 0.0))

    # Local 3D terrain geometry on continuous heightfield
    valid_h = np.isfinite(continuous_height)
    nn_h_idx = distance_transform_edt(~valid_h, return_distances=False, return_indices=True)
    h_fill = continuous_height[tuple(nn_h_idx)].astype(np.float64)
    h_smooth = gaussian_filter(h_fill, sigma=0.9)
    dy, dx = np.gradient(h_smooth, cell)
    normal = np.stack([-dx, -dy, np.ones_like(dx)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    slope_deg = np.degrees(np.arccos(np.clip(normal[:, :, 2], -1.0, 1.0))).astype(np.float32)
    roughness_m = np.sqrt(
        np.maximum(0.0, gaussian_filter((h_fill - h_smooth) ** 2, sigma=1.2))
    ).astype(np.float32)
    step_m = (maximum_filter(h_fill, size=3) - minimum_filter(h_fill, size=3)).astype(np.float32)
    rel_relief_m = (h_fill - minimum_filter(h_fill, size=2 * int(round(1.0 / cell)) + 1)).astype(
        np.float32
    )

    for arr in (slope_deg, roughness_m, step_m, rel_relief_m):
        arr[~valid_h] = np.nan

    # Observation provenance layer:
    # 0 = unknown, 1 = multi-view consistent observed, 2 = observed (single-view/unverified), 3 = bounded interpolated
    provenance = np.zeros(shape, dtype=np.uint8)
    provenance[in_corridor] = 3
    provenance[obs_ground] = 2
    provenance[multi_view_ground] = 1

    # Support confidence in [0, 1]
    local_obs_density = gaussian_filter(obs_ground.astype(np.float32), sigma=1.5)
    support_conf = np.where(
        multi_view_ground,
        np.clip(0.85 + 0.15 * np.minimum(ground_frames / 4.0, 1.0), 0.0, 1.0),
        np.where(
            obs_ground,
            np.clip(0.55 + 0.25 * local_obs_density, 0.0, 0.85),
            np.where(
                in_corridor,
                np.clip(0.55 * np.exp(-gap_dist_m / 0.85) * local_obs_density, 0.05, 0.55),
                0.0,
            ),
        ),
    ).astype(np.float32)

    # Hard obstacle mask: ground-level vertical obstacles, extreme slopes/steps, or low overhangs (< ROVER_HEIGHT + 0.25 m)
    obs_frac = obs_cnt / np.maximum(total_low, 1)
    hard_obstacle = (
        ((obs_cnt >= 3) & ((obs_frac >= 0.35) | (cell_obs_p >= 0.55)))
        | (valid_h & (slope_deg > 22.0))
        | (valid_h & (step_m > 0.18))
        | (valid_h & (height_iqr > 0.18) & obs_ground)
        | (overhead_clearance < (ROVER_HEIGHT_M + 0.25))
    )

    # Continuous traversability score in [0, 1]
    slope_score = np.exp(-np.square(np.nan_to_num(slope_deg, nan=45.0) / ROVER_MAX_SLOPE_DEG))
    rough_score = np.exp(
        -np.square(np.nan_to_num(roughness_m, nan=0.2) / (ROVER_MAX_ROUGHNESS_M * 1.4))
    )
    step_score = np.exp(-np.square(np.nan_to_num(step_m, nan=0.3) / (ROVER_MAX_STEP_M * 1.2)))
    geom_score = (slope_score * rough_score * step_score).astype(np.float32)

    # Semantic drivable preference: road >> shoulder_dirt > sidewalk_curb
    sem_score = np.clip(
        1.0 * eff_road_p + 0.48 * eff_shoulder_p + 0.22 * eff_sidewalk_p, 0.0, 1.0
    ).astype(np.float32)
    obs_penalty = np.exp(-3.5 * obs_frac).astype(np.float32)
    # Gap uncertainty penalty (prefers observed over interpolated while keeping corridor continuous)
    gap_factor = np.where(obs_ground, 1.0, np.exp(-gap_dist_m / 1.6)).astype(np.float32)

    traversability = (geom_score * sem_score * obs_penalty * gap_factor).astype(np.float32)
    traversability[~valid_h] = 0.0
    traversability[hard_obstacle] = 0.0

    # Discrete 4-state map: 0 unknown, 1 traversable candidate, 2 blocked obstacle, 3 marginal/uncertain
    state = np.zeros(shape, dtype=np.uint8)
    state[valid_h] = 3
    state[valid_h & (traversability >= 0.28)] = 1
    state[hard_obstacle] = 2

    # Continuous navigation cost (finite on traversable/marginal cells, inf on blocked/unknown)
    cost = np.full(shape, np.inf, dtype=np.float32)
    passable = valid_h & (~hard_obstacle) & (traversability >= 0.14)
    # Smooth cost: 1.0 for ideal road (trav=1), rising smoothly up to ~12 for marginal/interpolated
    cost[passable] = (
        1.0 / np.maximum(traversability[passable], 0.08)
        - 0.85
        + 0.6 * (1.0 - support_conf[passable])
    ).astype(np.float32)

    # Rover footprint inflation (conservative circular envelope R = 0.456 m)
    r_cells = int(np.ceil(ROVER_CIRCUMSCRIBED_RADIUS_M / cell))
    fp = _disk_footprint(r_cells)
    inflated_traversability = grey_erosion(traversability, footprint=fp).astype(np.float32)
    blocked_or_unknown = (state == 2) | (~valid_h)
    dist_to_hazard_m = (distance_transform_edt(~blocked_or_unknown) * cell).astype(np.float32)
    inflated_passable = (dist_to_hazard_m > ROVER_CIRCUMSCRIBED_RADIUS_M) & (
        inflated_traversability >= 0.12
    )

    inflated_cost = np.full(shape, np.inf, dtype=np.float32)
    # Add soft clearance repulsion near hazards (within 1.0 m of obstacle/edge)
    clearance_penalty = np.clip((1.0 - dist_to_hazard_m) / 0.55, 0.0, 2.5)
    inflated_cost[inflated_passable] = (
        grey_dilation(np.where(np.isfinite(cost), cost, 25.0), footprint=fp)[inflated_passable]
        + clearance_penalty[inflated_passable]
    ).astype(np.float32)

    # Strict multi-view observed footprint mask (for honest comparison vs continuous map)
    strict_valid = multi_view_ground & (~hard_obstacle) & (traversability >= 0.35)
    strict_safe = (distance_transform_edt(strict_valid) * cell) > ROVER_CIRCUMSCRIBED_RADIUS_M

    # Connected component statistics
    cont_labels, cont_n = label(inflated_passable)
    cont_sizes = np.bincount(cont_labels.ravel())[1:] if cont_n > 0 else np.array([], dtype=int)
    strict_labels, strict_n = label(strict_safe)
    strict_sizes = (
        np.bincount(strict_labels.ravel())[1:] if strict_n > 0 else np.array([], dtype=int)
    )

    np.savez_compressed(
        stage_dir / "traversability.npz",
        origin=origin,
        basis=basis,
        offset=offset,
        cell=np.float64(cell),
        raw_height=raw_height,
        continuous_height=continuous_height,
        bracketed_road=bracketed,
        height_iqr=height_iqr,
        normal=normal.astype(np.float32),
        slope_deg=slope_deg,
        roughness_m=roughness_m,
        step_m=step_m,
        relative_relief_m=rel_relief_m,
        overhead_clearance_m=overhead_clearance,
        provenance=provenance,
        gap_distance_m=gap_dist_m,
        support_conf=support_conf,
        ground_count=ground_cnt.astype(np.int32),
        ground_frames=ground_frames.astype(np.int32),
        consistent_ground_count=cons_ground_cnt.astype(np.int32),
        obstacle_count=obs_cnt.astype(np.int32),
        cell_sem_class=cell_sem_class,
        cell_rgb=cell_rgb,
        road_prob=eff_road_p.astype(np.float32),
        traversability=traversability,
        cost=cost,
        state=state,
        hard_obstacle=hard_obstacle,
        inflated_traversability=inflated_traversability,
        inflated_cost=inflated_cost,
        inflated_passable=inflated_passable,
        dist_to_hazard_m=dist_to_hazard_m,
        strict_valid=strict_valid,
        strict_safe=strict_safe,
    )

    cell_area_m2 = cell * cell
    summary = {
        "stage": stage_dir.name,
        "grid_shape": [H, W],
        "cell_m": cell,
        "max_gap_interpolation_m": max_gap_m,
        "rover_radius_m": ROVER_CIRCUMSCRIBED_RADIUS_M,
        "areas_m2": {
            "observed_ground": float(np.sum(obs_ground) * cell_area_m2),
            "multi_view_consistent_ground": float(np.sum(multi_view_ground) * cell_area_m2),
            "bounded_interpolated_gaps": float(np.sum(provenance == 3) * cell_area_m2),
            "continuous_traversable_raw": float(np.sum(passable) * cell_area_m2),
            "continuous_traversable_footprint_safe": float(
                np.sum(inflated_passable) * cell_area_m2
            ),
            "strict_multiview_footprint_safe": float(np.sum(strict_safe) * cell_area_m2),
            "hard_obstacles": float(np.sum(hard_obstacle) * cell_area_m2),
        },
        "components": {
            "continuous_footprint_safe_count": int(cont_n),
            "continuous_largest_component_cells": int(cont_sizes.max(initial=0)),
            "continuous_largest_component_m2": float(cont_sizes.max(initial=0) * cell_area_m2),
            "strict_multiview_largest_component_cells": int(strict_sizes.max(initial=0)),
        },
        "terrain_stats_on_passable": {
            "slope_median_deg": float(np.nanmedian(slope_deg[inflated_passable]))
            if np.any(inflated_passable)
            else None,
            "slope_p95_deg": float(np.nanpercentile(slope_deg[inflated_passable], 95))
            if np.any(inflated_passable)
            else None,
            "roughness_median_m": float(np.nanmedian(roughness_m[inflated_passable]))
            if np.any(inflated_passable)
            else None,
            "step_p95_m": float(np.nanpercentile(step_m[inflated_passable], 95))
            if np.any(inflated_passable)
            else None,
            "mean_traversability": float(np.mean(traversability[inflated_passable]))
            if np.any(inflated_passable)
            else None,
        },
        "provenance_counts": {
            "unknown": int(np.sum(provenance == 0)),
            "multi_view_observed": int(np.sum(provenance == 1)),
            "observed_single_or_unverified": int(np.sum(provenance == 2)),
            "bounded_interpolated": int(np.sum(provenance == 3)),
        },
    }
    (stage_dir / "traversability_summary.json").write_text(
        json.dumps(summary, indent=2, default=json_default), encoding="utf-8"
    )
    _render_traversability_dashboard(
        stage_dir,
        continuous_height,
        slope_deg,
        cell_sem_class,
        traversability,
        inflated_traversability,
        provenance,
        hard_obstacle,
    )
    return summary


def _render_traversability_dashboard(
    stage_dir: Path,
    height: np.ndarray,
    slope: np.ndarray,
    sem_cls: np.ndarray,
    trav: np.ndarray,
    inf_trav: np.ndarray,
    prov: np.ndarray,
    hard_obs: np.ndarray,
) -> None:
    """Render a 6-panel visual dashboard of the continuous traversability map."""

    def card(bgr: np.ndarray, title: str) -> np.ndarray:
        up = cv2.resize(bgr[::-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        out = cv2.copyMakeBorder(up, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(18, 22, 28))
        cv2.putText(
            out, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (238, 244, 248), 1, cv2.LINE_AA
        )
        return out

    # 1. Continuous elevation
    valid = np.isfinite(height)
    lo, hi = np.nanpercentile(height, [2, 98]) if np.any(valid) else (0.0, 1.0)
    h_norm = np.clip((np.nan_to_num(height, nan=lo) - lo) / max(hi - lo, 0.1), 0, 1)
    h_col = cv2.applyColorMap((h_norm * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    h_col[~valid] = (24, 28, 34)

    # 2. Local slope (0..25 deg)
    s_norm = np.clip(np.nan_to_num(slope, nan=0.0) / 25.0, 0, 1)
    s_col = cv2.applyColorMap((s_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    s_col[~valid] = (24, 28, 34)

    # 3. Semantic classes
    sem_col = STREET_PALETTE_RGB[:, ::-1][sem_cls]
    sem_col[sem_cls == 0] = (24, 28, 34)

    # 4. Continuous traversability
    t_col = cv2.applyColorMap((np.clip(trav, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    t_col[~valid] = (24, 28, 34)
    t_col[hard_obs] = (62, 62, 215)

    # 5. Footprint-inflated traversability
    it_col = cv2.applyColorMap((np.clip(inf_trav, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    it_col[~valid] = (24, 28, 34)
    it_col[inf_trav < 0.12] = (34, 38, 46)
    it_col[hard_obs] = (62, 62, 215)

    # 6. Observation provenance (0 dark, 1 green multi-view, 2 cyan observed, 3 amber interpolated)
    prov_pal = np.array(
        [[24, 28, 34], [96, 224, 118], [230, 190, 72], [72, 165, 240]], dtype=np.uint8
    )
    p_col = prov_pal[prov]
    p_col[hard_obs] = (68, 72, 210)

    row1 = np.hstack(
        [card(h_col, "Continuous Height (m)"), card(s_col, "Terrain Slope (0-25 deg)")]
    )
    row2 = np.hstack(
        [
            card(sem_col, "Street Semantic Classes"),
            card(p_col, "Provenance (Green=MV, Cyan=Obs, Amber=Interp)"),
        ]
    )
    row3 = np.hstack(
        [
            card(t_col, "Continuous Traversability [0-1]"),
            card(it_col, "Footprint-Inflated Traversability (R=0.46m)"),
        ]
    )
    cv2.imwrite(str(stage_dir / "traversability_maps.png"), np.vstack([row1, row2, row3]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build continuous traversability maps.")
    parser.add_argument("--stage", required=True, help="Stage name or path")
    parser.add_argument("--cell", type=float, default=0.20, help="Grid cell size in metres")
    parser.add_argument(
        "--max-gap", type=float, default=1.40, help="Max bounded gap interpolation distance (m)"
    )
    args = parser.parse_args()
    stage_dir = resolve_stage_dir(args.stage)
    summary = build_traversability(stage_dir, cell=args.cell, max_gap_m=args.max_gap)
    print(json.dumps(summary, indent=2, default=json_default))


if __name__ == "__main__":
    main()
