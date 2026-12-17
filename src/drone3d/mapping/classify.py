# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Improved road and obstacle classification fusing 2D semantics, 3D geometry, and local adaptation.

Combines:
- ADE20K semantic priors mapped to the 7-class Road taxonomy.
- Local 3D ground-surface estimation (height above ground, vertical spread, elevation rank).
- Corridor geometry (cross-track distance from camera trajectory) and RGB/color cues.
- Local adaptation trained strictly on spatial fold 1 (train), temperature-calibrated on fold 2 (cal),
  and evaluated out-of-sample on fold 3 (eval).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import trimesh
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from .common import (
    ADE_TO_STREET,
    STREET_CLASSES,
    STREET_PALETTE_RGB,
    compute_street_frame,
    json_default,
    load_poses,
    resolve_stage_dir,
    world_to_street_xy,
)


def estimate_local_ground_surface(
    xyz: np.ndarray,
    ade: np.ndarray,
    cam_centers: np.ndarray,
    offset: np.ndarray,
    basis: np.ndarray,
    cell: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate smooth local ground elevation Z(x,y) and per-point height above ground & cell spread.

    Returns:
      z_above_ground: (N,) height of each point above local estimated ground plane (metres).
      cell_z_iqr:     (N,) vertical interquartile spread in each point's 0.5 m column (metres).
      cross_track:    (N,) signed lateral offset from the street trajectory centerline (metres).
    """
    uv = world_to_street_xy(xyz[:, :2], offset, basis)
    cam_uv = world_to_street_xy(cam_centers[:, :2], offset, basis)

    # Interpolate camera trajectory lateral y(x) and approximate road height z_cam(x) - 1.05 m
    order_c = np.argsort(cam_uv[:, 0])
    cam_x = cam_uv[order_c, 0]
    cam_y = cam_uv[order_c, 1]
    cam_z = cam_centers[order_c, 2]
    traj_y = np.interp(uv[:, 0], cam_x, cam_y)
    traj_ground_z = np.interp(uv[:, 0], cam_x, cam_z) - 1.05
    cross_track = uv[:, 1] - traj_y

    # Coarse 0.5 m grid to extract ground-candidate elevations (road, sidewalk, earth, floor)
    lo = np.floor(uv.min(0)) - 1.0
    hi = np.ceil(uv.max(0)) + 1.0
    size = np.ceil((hi - lo) / cell).astype(int) + 1
    gx = np.clip(np.floor((uv[:, 0] - lo[0]) / cell).astype(int), 0, size[0] - 1)
    gy = np.clip(np.floor((uv[:, 1] - lo[1]) / cell).astype(int), 0, size[1] - 1)
    keys = gy * size[0] + gx
    shape = (int(size[1]), int(size[0]))

    # Compute per-cell vertical IQR across all points
    order_all = np.lexsort((xyz[:, 2], keys))
    uk, start, cnt = np.unique(keys[order_all], return_index=True, return_counts=True)
    z_sorted = xyz[order_all, 2]
    iqr_grid = np.zeros(shape, dtype=np.float32)
    iqr_grid.flat[uk] = z_sorted[start + (3 * cnt) // 4] - z_sorted[start + cnt // 4]
    cell_z_iqr = iqr_grid[gy, gx]

    # Ground candidates: semantic ground classes near expected ground elevation (within +-1.2 m of prior)
    ground_sem = np.isin(ade, [3, 6, 9, 11, 13, 52])
    near_prior = np.abs(xyz[:, 2] - traj_ground_z) < 1.2
    g_mask = ground_sem & near_prior
    if np.sum(g_mask) < 500:
        g_mask = near_prior

    gk = keys[g_mask]
    gz = xyz[g_mask, 2]
    ord_g = np.lexsort((gz, gk))
    guk, gstart, gcnt = np.unique(gk[ord_g], return_index=True, return_counts=True)
    gz_s = gz[ord_g]

    ground_grid = np.full(shape, np.nan, dtype=np.float64)
    # Use 35th percentile of ground candidates per cell to resist low curb/noise upward bias
    ground_grid.flat[guk] = gz_s[gstart + (gcnt * 35) // 100]
    valid = np.isfinite(ground_grid)

    if np.any(valid):
        # Nearest-neighbor fill + smooth Gaussian regularization
        nn_idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        filled = ground_grid[tuple(nn_idx)]
        smooth_ground = gaussian_filter(filled, sigma=1.5)
        z_ground = smooth_ground[gy, gx]
    else:
        z_ground = traj_ground_z

    z_above_ground = (xyz[:, 2] - z_ground).astype(np.float32)
    return z_above_ground, cell_z_iqr.astype(np.float32), cross_track.astype(np.float32)


def extract_features(
    xyz: np.ndarray,
    rgb_u8: np.ndarray,
    ade: np.ndarray,
    z_above_ground: np.ndarray,
    cell_z_iqr: np.ndarray,
    cross_track: np.ndarray,
) -> np.ndarray:
    """Build 18-dim normalized feature matrix for per-point Road classification."""
    n = len(xyz)
    ade_clamped = np.clip(ade, 0, 149)
    ade_group = ADE_TO_STREET[ade_clamped]
    onehot = np.zeros((n, len(STREET_CLASSES)), dtype=np.float32)
    onehot[np.arange(n), ade_group] = 1.0

    rgb = rgb_u8[:, :3].astype(np.float32) / 255.0
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    exg = 2.0 * g - r - b  # excess green (strong vegetation cue)
    warmth = r - b  # warm ochre/dirt cue

    z_clip = np.clip(z_above_ground, -0.5, 4.0)
    z_near_ground = np.exp(-np.square(z_above_ground / 0.18))
    z_elevated = np.clip((z_above_ground - 0.15) / 1.5, 0.0, 1.0)
    iqr_clip = np.clip(cell_z_iqr, 0.0, 2.0)
    abs_cross = np.clip(np.abs(cross_track) / 6.0, 0.0, 2.0)

    geom_rgb = np.column_stack(
        [
            z_clip / 2.0,
            z_near_ground,
            z_elevated,
            iqr_clip,
            abs_cross,
            r,
            g,
            b,
            luma,
            sat,
            exg,
            warmth,
        ]
    ).astype(np.float32)
    return np.hstack([onehot, geom_rgb])  # (N, 19)


def _compute_metrics(
    y_true: np.ndarray, probs: np.ndarray, active_classes: list[int]
) -> dict[str, Any]:
    pred = probs.argmax(axis=1)
    per_class = {}
    f1s = []
    for c in active_classes:
        tp = int(np.sum((y_true == c) & (pred == c)))
        fp = int(np.sum((y_true != c) & (pred == c)))
        fn = int(np.sum((y_true == c) & (pred != c)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        iou = tp / max(tp + fp + fn, 1)
        per_class[STREET_CLASSES[c]] = {
            "support": int(np.sum(y_true == c)),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "iou": float(iou),
        }
        if np.sum(y_true == c) > 0:
            f1s.append(f1)

    # Binary road (class 1) vs non-road obstacle/verge
    road_true = y_true == 1
    road_pred = pred == 1
    rtp = int(np.sum(road_true & road_pred))
    rfp = int(np.sum(~road_true & road_pred))
    rfn = int(np.sum(road_true & ~road_pred))
    road_prec = rtp / max(rtp + rfp, 1)
    road_rec = rtp / max(rtp + rfn, 1)
    road_f1 = 2 * road_prec * road_rec / max(road_prec + road_rec, 1e-9)
    road_iou = rtp / max(rtp + rfp + rfn, 1)

    # Binary obstacle (classes 4, 5, 6: vegetation, static_obstacle, dynamic_residual)
    obs_true = np.isin(y_true, [4, 5, 6])
    obs_pred = np.isin(pred, [4, 5, 6])
    otp = int(np.sum(obs_true & obs_pred))
    ofp = int(np.sum(~obs_true & obs_pred))
    ofn = int(np.sum(obs_true & ~obs_pred))
    obs_prec = otp / max(otp + ofp, 1)
    obs_rec = otp / max(otp + ofn, 1)
    obs_f1 = 2 * obs_prec * obs_rec / max(obs_prec + obs_rec, 1e-9)

    nll = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)).mean())
    acc = float(np.mean(pred == y_true))
    return {
        "n_points": int(len(y_true)),
        "accuracy": acc,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "nll": nll,
        "road_binary": {
            "precision": float(road_prec),
            "recall": float(road_rec),
            "f1": float(road_f1),
            "iou": float(road_iou),
        },
        "obstacle_binary": {
            "precision": float(obs_prec),
            "recall": float(obs_rec),
            "f1": float(obs_f1),
        },
        "per_class": per_class,
    }


def classify_stage(stage_dir: Path) -> dict[str, Any]:
    """Run improved road & obstacle classification on a six-view stage."""
    stage_dir = Path(stage_dir)
    label_file = stage_dir / "local_labels" / "point_labels.npz"
    if not label_file.exists():
        from .labels import build_local_labels

        build_local_labels(stage_dir)

    cloud = trimesh.load(str(stage_dir / "dense.ply"), process=False)
    xyz = np.asarray(cloud.vertices, dtype=np.float64)
    rgb = np.asarray(cloud.colors[:, :3], dtype=np.uint8)
    ade = np.load(stage_dir / "classes.npz")["ade"].astype(np.int64)
    _, _, _, C_all = load_poses(stage_dir)
    cam_centers = C_all[: len(np.load(stage_dir / "registration.npz")["fit"])]
    offset, basis = compute_street_frame(stage_dir)

    z_above_ground, cell_z_iqr, cross_track = estimate_local_ground_surface(
        xyz, ade, cam_centers, offset, basis
    )
    feats = extract_features(xyz, rgb, ade, z_above_ground, cell_z_iqr, cross_track)

    lbl_npz = np.load(label_file)
    y_lbl = lbl_npz["label"].astype(np.int64)
    fold = lbl_npz["fold"].astype(np.int64)

    # Standardize continuous features (indices 7..18) using train split only
    tr_mask = fold == 1
    cal_mask = fold == 2
    ev_mask = fold == 3
    assert np.any(tr_mask) and np.any(cal_mask) and np.any(ev_mask), (
        "All three spatial folds must be non-empty"
    )

    # Build strong prior logits from ADE20K taxonomy + geometric elevation priors
    raw_cls = ADE_TO_STREET[np.clip(ade, 0, 149)]
    n_cls = len(STREET_CLASSES)
    prior_logits = np.full((len(xyz), n_cls), -2.2, dtype=np.float32)
    prior_logits[np.arange(len(xyz)), raw_cls] = 2.6
    # Weak geometric prior adjustments (universal across all street segments):
    # - Clearly elevated points (> 0.25 m) are strongly unlikely to be road/shoulder/sidewalk
    elev_mask = z_above_ground > 0.25
    prior_logits[elev_mask, 1] -= 2.5
    prior_logits[elev_mask, 2] -= 2.0
    prior_logits[elev_mask, 3] -= 2.0
    # - Ground-level points (< 0.15 m) are unlikely to be tall vegetation canopy
    low_g = z_above_ground < 0.15
    prior_logits[low_g, 4] -= 1.2

    # Compact, domain-invariant residual feature subset (no raw R/G/B that overfit building paint):
    # [onehot(7), z_clip, z_near_ground, z_elevated, iqr_clip, abs_cross, luma, sat, exg, warmth]
    keep_cols = list(range(7)) + [7, 8, 9, 10, 11, 15, 16, 17, 18]
    F_sub = feats[:, keep_cols].copy()
    mean = F_sub[tr_mask, 7:].mean(axis=0)
    std = np.maximum(F_sub[tr_mask, 7:].std(axis=0), 1e-4)
    X_all = F_sub.copy()
    X_all[:, 7:] = np.clip((X_all[:, 7:] - mean) / std, -4.0, 4.0)

    # Prior-anchored regularized linear residual adapter trained on fold 1 (train)
    # logits = prior_logits + delta_linear(X), with strong L2 penalty keeping delta close to 0
    torch.manual_seed(7)
    n_in = X_all.shape[1]
    train_classes = sorted(int(c) for c in np.unique(y_lbl[tr_mask]) if c > 0)

    rng = np.random.default_rng(7)
    tr_indices = []
    for c in train_classes:
        c_idx = np.flatnonzero(tr_mask & (y_lbl == c))
        take = min(len(c_idx), 10000)
        tr_indices.append(rng.choice(c_idx, take, replace=False))
    tr_idx = np.concatenate(tr_indices)

    X_tr = torch.tensor(X_all[tr_idx], dtype=torch.float32)
    P_tr = torch.tensor(prior_logits[tr_idx], dtype=torch.float32)
    y_tr = torch.tensor(y_lbl[tr_idx], dtype=torch.long)

    # Gentle class weights (sqrt inverse frequency) to avoid exploding rare classes
    counts = np.bincount(y_lbl[tr_idx], minlength=n_cls).astype(np.float64)
    weights = np.zeros(n_cls, dtype=np.float32)
    for c in train_classes:
        weights[c] = min(
            2.2, float(np.sqrt(len(tr_idx) / (len(train_classes) * max(counts[c], 1.0))))
        )
    w_tensor = torch.tensor(weights, dtype=torch.float32)

    adapter = torch.nn.Linear(n_in, n_cls)
    torch.nn.init.zeros_(adapter.weight)
    torch.nn.init.zeros_(adapter.bias)
    opt = torch.optim.Adam(adapter.parameters(), lr=0.015)
    for _ in range(160):
        opt.zero_grad()
        logits = P_tr + adapter(X_tr)
        ce = torch.nn.functional.cross_entropy(logits, y_tr, weight=w_tensor)
        reg = 0.08 * (adapter.weight.square().sum() + adapter.bias.square().sum())
        loss = ce + reg
        loss.backward()
        opt.step()

    adapter.eval()
    logits_all = np.empty((len(X_all), n_cls), dtype=np.float32)
    with torch.inference_mode():
        bs = 65536
        for i in range(0, len(X_all), bs):
            xb = torch.tensor(X_all[i : i + bs], dtype=torch.float32)
            pb = torch.tensor(prior_logits[i : i + bs], dtype=torch.float32)
            logits_all[i : i + bs] = (pb + adapter(xb)).numpy()

    # Temperature calibration on fold 2 (cal)
    cal_logits = logits_all[cal_mask]
    cal_y = y_lbl[cal_mask]

    def cal_nll(temp: float) -> float:
        p = softmax(cal_logits / temp, axis=1)
        return float(-np.log(np.clip(p[np.arange(len(cal_y)), cal_y], 1e-7, 1.0)).mean())

    opt_t = minimize_scalar(cal_nll, bounds=(0.4, 5.0), method="bounded")
    temperature = float(opt_t.x)
    probs_cal = softmax(logits_all / temperature, axis=1).astype(np.float32)

    # Geometric safety guardrails:
    # 1) Ground obstacles (0.20m < z_above_ground < 1.6m) cannot be labeled drivable road
    # 2) High overhead points (z_above_ground >= 1.6m) cannot be ground classes (road/shoulder/sidewalk)
    probs_guarded = probs_cal.copy()
    is_ground_obs_geom = (z_above_ground > 0.20) & (z_above_ground < 1.60)
    is_overhead = z_above_ground >= 1.60

    road_suppression = np.where(is_overhead, 0.02, np.where(is_ground_obs_geom, 0.08, 1.0)).astype(
        np.float32
    )
    probs_guarded[:, 1] *= road_suppression
    probs_guarded[:, 2] *= np.where(is_overhead, 0.02, 1.0).astype(np.float32)
    probs_guarded[:, 3] *= np.where(is_overhead, 0.02, 1.0).astype(np.float32)
    probs_guarded /= np.maximum(probs_guarded.sum(axis=1, keepdims=True), 1e-7)

    # Evaluate on held-out spatial fold 3 (eval)
    ev_y = y_lbl[ev_mask]
    active_eval = sorted(int(c) for c in np.unique(ev_y) if c > 0)

    # Baseline 1: raw ADE20K mapped to 7-class street taxonomy (hard one-hot smoothed)
    raw_probs = np.full((len(ev_y), n_cls), 0.02 / (n_cls - 1), dtype=np.float32)
    raw_probs[np.arange(len(ev_y)), raw_cls[ev_mask]] = 0.98

    # Baseline 2: naive ade==6 road vs obstacle
    naive_probs = np.full((len(ev_y), n_cls), 0.01, dtype=np.float32)
    is_ade6 = ade[ev_mask] == 6
    naive_probs[is_ade6, 1] = 0.94
    naive_probs[~is_ade6, 5] = 0.94

    metrics = {
        "stage": stage_dir.name,
        "temperature": temperature,
        "train_points": int(np.sum(tr_mask)),
        "cal_points": int(np.sum(cal_mask)),
        "eval_points": int(np.sum(ev_mask)),
        "eval_baselines": {
            "naive_ade_road_only": _compute_metrics(ev_y, naive_probs, active_eval),
            "ade_taxonomy_raw": _compute_metrics(ev_y, raw_probs, active_eval),
        },
        "eval_adapted_uncalibrated": _compute_metrics(
            ev_y, softmax(logits_all[ev_mask], axis=1), active_eval
        ),
        "eval_adapted_calibrated_guarded": _compute_metrics(
            ev_y, probs_guarded[ev_mask], active_eval
        ),
    }

    pred_class = probs_guarded.argmax(axis=1).astype(np.uint8)
    road_prob = probs_guarded[:, 1].astype(np.float16)
    obstacle_prob = probs_guarded[:, [4, 5, 6]].sum(axis=1).astype(np.float16)
    sidewalk_prob = probs_guarded[:, 3].astype(np.float16)
    shoulder_prob = probs_guarded[:, 2].astype(np.float16)

    # Save per-point outputs & trained model weights
    np.savez_compressed(
        stage_dir / "semantics.npz",
        pred_class=pred_class,
        raw_class=raw_cls.astype(np.uint8),
        road_prob=road_prob,
        obstacle_prob=obstacle_prob,
        sidewalk_prob=sidewalk_prob,
        shoulder_prob=shoulder_prob,
        z_above_ground=z_above_ground.astype(np.float32),
        cell_z_iqr=cell_z_iqr.astype(np.float32),
        cross_track=cross_track.astype(np.float32),
        is_ground_obstacle=(is_ground_obs_geom | np.isin(pred_class, [5, 6])),
        is_overhead=is_overhead,
    )
    torch.save(
        {
            "state_dict": adapter.state_dict(),
            "mean": mean,
            "std": std,
            "temperature": temperature,
            "keep_cols": keep_cols,
        },
        stage_dir / "street_classifier.pt",
    )

    # Summary distribution across full point cloud
    full_dist = {STREET_CLASSES[c]: int(np.sum(pred_class == c)) for c in range(n_cls)}
    raw_dist = {STREET_CLASSES[c]: int(np.sum(raw_cls == c)) for c in range(n_cls)}
    metrics["full_scene_counts"] = {"raw_ade_taxonomy": raw_dist, "adapted_classified": full_dist}

    (stage_dir / "classification_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=json_default), encoding="utf-8"
    )

    _render_classification_comparison(
        stage_dir, xyz, raw_cls, pred_class, z_above_ground, offset, basis
    )
    return metrics


def _render_classification_comparison(
    stage_dir: Path,
    xyz: np.ndarray,
    raw_cls: np.ndarray,
    pred_cls: np.ndarray,
    z_above: np.ndarray,
    offset: np.ndarray,
    basis: np.ndarray,
) -> None:
    """Render top-down comparison of raw ADE taxonomy vs improved road & obstacle classification."""
    uv = world_to_street_xy(xyz[:, :2], offset, basis)
    # Focus on ground & low obstacles (< 2.0 m) so overhanging tree canopies don't hide the street
    low = z_above < 2.0
    uv_l = uv[low]
    lo = np.array([-4.0, -10.0])
    hi = np.array([52.0, 10.0])
    cell = 0.2
    W = int(np.ceil((hi[0] - lo[0]) / cell))
    H = int(np.ceil((hi[1] - lo[1]) / cell))
    gx = np.rint((uv_l[:, 0] - lo[0]) / cell).astype(int)
    gy = np.rint((uv_l[:, 1] - lo[1]) / cell).astype(int)
    ok = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
    gx, gy = gx[ok], gy[ok]

    def paint(cls_arr: np.ndarray, title: str) -> np.ndarray:
        vals = cls_arr[low][ok]
        # Majority class per cell
        counts = np.zeros((H * W, len(STREET_CLASSES)), dtype=np.int32)
        np.add.at(counts, (gy * W + gx, vals), 1)
        has = counts.sum(axis=1) > 0
        maj = counts.argmax(axis=1).reshape(H, W)
        img = np.full((H, W, 3), (24, 28, 34), dtype=np.uint8)
        pal_bgr = STREET_PALETTE_RGB[:, ::-1]
        img[has.reshape(H, W)] = pal_bgr[maj[has.reshape(H, W)]]
        img = cv2.resize(img[::-1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        card = cv2.copyMakeBorder(img, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(18, 22, 28))
        cv2.putText(
            card, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (238, 244, 248), 1, cv2.LINE_AA
        )
        return card

    top = paint(raw_cls, "Raw ADE20K Taxonomy (< 2.0 m height)")
    bot = paint(pred_cls, "Improved Geo-Semantic Adapted Classifier (< 2.0 m height)")
    footer = np.full((34, top.shape[1], 3), (18, 22, 28), dtype=np.uint8)
    x_pos = 12
    for cid in range(1, len(STREET_CLASSES)):
        c_bgr = tuple(int(c) for c in STREET_PALETTE_RGB[cid][::-1])
        cv2.rectangle(footer, (x_pos, 9), (x_pos + 15, 25), c_bgr, -1)
        cv2.putText(
            footer,
            STREET_CLASSES[cid],
            (x_pos + 21, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (235, 240, 246),
            1,
            cv2.LINE_AA,
        )
        x_pos += 21 + len(STREET_CLASSES[cid]) * 9 + 16
    cv2.imwrite(str(stage_dir / "classification_comparison.png"), np.vstack([top, bot, footer]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run improved road and obstacle classification.")
    parser.add_argument("--stage", required=True, help="Stage name or path")
    args = parser.parse_args()
    stage_dir = resolve_stage_dir(args.stage)
    metrics = classify_stage(stage_dir)
    print(json.dumps(metrics, indent=2, default=json_default))


if __name__ == "__main__":
    main()
