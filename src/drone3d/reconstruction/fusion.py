# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Multi-view geometric-photometric depth fusion and 3D voxel collapse before Gaussian init."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _edge_discontinuity_mask(depth: np.ndarray, rel_jump: float = 0.08) -> np.ndarray:
    """Reject flying-pixel depth discontinuities along object silhouettes."""
    valid = np.isfinite(depth) & (depth > 0.05)
    inv_d = np.where(valid, 1.0 / np.maximum(depth, 0.05), 0.0).astype(np.float32)
    gx = cv2.Sobel(inv_d, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(inv_d, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad = np.hypot(gx, gy)
    # Relative depth change per pixel ~ grad * depth
    return valid & ((grad * depth) < rel_jump)


def _select_neighbors(centers: np.ndarray, views: list[dict], k: int = 4) -> list[list[int]]:
    """Select up to k overlapping neighbors per view (temporal neighbors + closest spatial)."""
    n = len(views)
    out = []
    for i in range(n):
        dists = np.linalg.norm(centers - centers[i], axis=1)
        dists[i] = np.inf
        # Prefer close spatial neighbors that also have non-trivial parallax
        order = np.argsort(dists)
        chosen = [int(j) for j in order[: min(k, n - 1)] if np.isfinite(dists[j])]
        out.append(chosen)
    return out


def _statistical_outlier_mask(xyz: np.ndarray, k: int = 12, iqr_mult: float = 2.5) -> np.ndarray:
    """Remove isolated floating 3D points via k-NN mean distance IQR filtering."""
    if len(xyz) <= k + 1:
        return np.ones(len(xyz), dtype=bool)
    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=k + 1, workers=3)
    mean_d = dists[:, 1:].mean(axis=1)
    q25, q50, q75 = np.percentile(mean_d, [25, 50, 75])
    iqr = max(float(q75 - q25), 1e-6)
    return mean_d <= (q50 + iqr_mult * iqr)


def fuse_multiview_depth(
    model_dir: Path,
    *,
    neighbors_k: int = 4,
    depth_rel_tol: float = 0.035,
    color_tol: float = 34.0,
    min_support: int = 1,
    conf_percentile: float = 20.0,
    far_percentile: float = 86.0,
    voxel_size: float | None = None,
    sor_iqr: float = 2.5,
) -> dict[str, Any]:
    """Fuse multi-view depth maps into consistent per-view depth and a denoised dense.ply.

    Steps:
      1. Confidence, far-tail (sky), and silhouette flying-pixel filtering per view.
      2. Cross-view geometric + photometric consistency check across top-k neighbors.
      3. Confidence-weighted depth averaging across agreeing views -> overwrites depth/*.npy.
      4. 3D adaptive voxel collapse (weighted average of XYZ + RGB) + k-NN statistical outlier
         removal -> overwrites dense.ply for clean, deduplicated Gaussian initialization.
    """
    model_dir = Path(model_dir)
    info = json.loads((model_dir / "poses.json").read_text(encoding="utf-8"))
    views = info["views"]
    n = len(views)
    if n < 2:
        raise ValueError("Multi-view depth fusion requires at least two views")

    imgs = []
    depths = []
    confs = []
    masks = []
    P = np.array([v["world_to_camera"] for v in views], dtype=np.float64)
    K = np.array([v["K"] for v in views], dtype=np.float64)
    K_inv = np.linalg.inv(K)
    R = P[:, :, :3]
    t = P[:, :, 3]
    C = -(R.transpose(0, 2, 1) @ t[:, :, None])[:, :, 0]

    for v in views:
        im = cv2.imread(str(model_dir / "scene/images" / v["name"]))
        if im is None:
            raise FileNotFoundError(v["name"])
        imgs.append(im)
        d_path = model_dir / "depth" / (v["name"] + ".npy")
        if not d_path.exists():
            raise FileNotFoundError(d_path)
        d = np.load(d_path).astype(np.float32)
        if d.shape != im.shape[:2]:
            d = cv2.resize(d, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        depths.append(d)

        c_path = model_dir / "depth_conf" / (v["name"] + ".npy")
        if c_path.exists():
            c = np.load(c_path).astype(np.float32)
            if c.shape != im.shape[:2]:
                c = cv2.resize(c, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)
        else:
            c = np.ones_like(d, dtype=np.float32)
        confs.append(c)

        if "mask" in v and (model_dir / v["mask"]).exists():
            m = cv2.imread(str(model_dir / v["mask"]), 0)
            if m.shape != im.shape[:2]:
                m = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
            masks.append(m == 0)
        else:
            masks.append(np.ones(im.shape[:2], dtype=bool))

    # Pre-filter each view: valid positive depth, unmasked, confidence floor, far-tail & silhouette filter
    valid_masks = []
    raw_valid_total = 0
    for i in range(n):
        d = depths[i]
        c = confs[i]
        base = masks[i] & np.isfinite(d) & (d > 0.06)
        raw_valid_total += int(base.sum())
        if np.any(base):
            far_cut = (
                float(np.percentile(d[base], far_percentile)) if far_percentile < 100.0 else np.inf
            )
            c_vals = c[base]
            c_cut = (
                float(np.percentile(c_vals, conf_percentile)) if np.ptp(c_vals) > 1e-6 else -np.inf
            )
            edge_ok = _edge_discontinuity_mask(d, rel_jump=0.09)
            vm = base & edge_ok & (d <= far_cut) & (c >= c_cut)
        else:
            vm = base
        valid_masks.append(vm)

    neighbors = _select_neighbors(C, views, k=neighbors_k)
    fused_depths = []
    cloud_xyz = []
    cloud_rgb = []
    cloud_w = []
    pixel_footprints = []
    fused_pixel_total = 0
    support_sum = 0

    for i in range(n):
        h, w = depths[i].shape
        y, x = np.where(valid_masks[i])
        fused_d = np.zeros((h, w), dtype=np.float32)
        if len(x) == 0:
            fused_depths.append(fused_d)
            continue

        d_i = depths[i][y, x].astype(np.float64)
        c_i = np.clip(confs[i][y, x].astype(np.float64), 0.1, 100.0)
        rgb_i = imgs[i][y, x, ::-1].astype(np.float64)  # RGB
        rays_i = np.column_stack([x, y, np.ones(len(x))]) @ K_inv[i].T
        xyz_i = (rays_i * d_i[:, None]) @ R[i] + C[i]

        d_num = d_i * c_i
        d_den = c_i.copy()
        rgb_num = rgb_i * c_i[:, None]
        votes = np.zeros(len(x), dtype=np.int32)

        for j in neighbors[i]:
            hj, wj = depths[j].shape
            qj = (xyz_i - C[j]) @ R[j].T
            zj = qj[:, 2]
            in_front = zj > 0.06
            if not np.any(in_front):
                continue
            uvj = qj[in_front] @ K[j].T
            uj = np.rint(uvj[:, 0] / uvj[:, 2]).astype(int)
            vj = np.rint(uvj[:, 1] / uvj[:, 2]).astype(int)
            inb = (uj >= 0) & (uj < wj) & (vj >= 0) & (vj < hj)
            if not np.any(inb):
                continue
            idx_sub = np.flatnonzero(in_front)[inb]
            u_ok, v_ok = uj[inb], vj[inb]
            d_j = depths[j][v_ok, u_ok].astype(np.float64)
            z_pred = zj[idx_sub]

            # Reject ego-vehicle / camera-rig artifacts (handlebars, mirrors, drone legs):
            # close points should exhibit real parallax when the camera translates.
            cam_shift = float(np.linalg.norm(C[i] - C[j]))
            if cam_shift > 1e-4:
                pix_disp = np.hypot(u_ok - x[idx_sub], v_ok - y[idx_sub])
                expected_close = z_pred < (2.5 * cam_shift)
                not_ego_rig = (~expected_close) | (pix_disp >= 1.5)
            else:
                not_ego_rig = np.ones(len(idx_sub), dtype=bool)

            geom_ok = (
                valid_masks[j][v_ok, u_ok]
                & not_ego_rig
                & (np.abs(d_j - z_pred) <= depth_rel_tol * z_pred)
            )
            if not np.any(geom_ok):
                continue
            idx_g = idx_sub[geom_ok]
            u_g, v_g = u_ok[geom_ok], v_ok[geom_ok]
            d_jg = d_j[geom_ok]
            rgb_j = imgs[j][v_g, u_g, ::-1].astype(np.float64)
            photo_err = np.mean(np.abs(rgb_i[idx_g] - rgb_j), axis=1)
            both_ok = photo_err <= color_tol
            if not np.any(both_ok):
                continue

            idx_b = idx_g[both_ok]
            u_b, v_b = u_g[both_ok], v_g[both_ok]
            d_jb = d_jg[both_ok]
            # Unproject neighbor point into world and measure its Z along camera i's optical axis
            rays_j = np.column_stack([u_b, v_b, np.ones(len(u_b))]) @ K_inv[j].T
            xyz_j = (rays_j * d_jb[:, None]) @ R[j] + C[j]
            z_from_j = (xyz_j - C[i]) @ R[i, 2]
            c_jb = np.clip(confs[j][v_b, u_b].astype(np.float64), 0.1, 100.0)
            w_pair = c_jb * np.exp(-photo_err[both_ok] / max(color_tol, 1.0))

            d_num[idx_b] += w_pair * z_from_j
            d_den[idx_b] += w_pair
            rgb_num[idx_b] += w_pair[:, None] * rgb_j[both_ok]
            votes[idx_b] += 1

        req_votes = min(min_support, len(neighbors[i]))
        keep = votes >= req_votes
        if np.any(keep):
            d_f = (d_num[keep] / d_den[keep]).astype(np.float32)
            rgb_f = np.clip(rgb_num[keep] / d_den[keep, None], 0.0, 255.0)
            fused_d[y[keep], x[keep]] = d_f
            xyz_f = (rays_i[keep] * d_f[:, None]) @ R[i] + C[i]
            cloud_xyz.append(xyz_f)
            cloud_rgb.append(rgb_f)
            cloud_w.append(d_den[keep])
            f_eff = 0.5 * (K[i, 0, 0] + K[i, 1, 1])
            pixel_footprints.append(float(np.median(d_f) / max(f_eff, 1.0)))
            fused_pixel_total += int(keep.sum())
            support_sum += int(votes[keep].sum())
        fused_depths.append(fused_d)

    if not cloud_xyz:
        raise ValueError("Multi-view depth fusion kept zero consistent points")

    all_xyz = np.vstack(cloud_xyz)
    all_rgb = np.vstack(cloud_rgb)
    all_w = np.concatenate(cloud_w)

    # Adaptive 3D voxel collapse: average multi-view redundant surface points into crisp voxels
    if voxel_size is None:
        cam_span = float(np.linalg.norm(np.ptp(C, axis=0)))
        med_foot = float(np.median(pixel_footprints)) if pixel_footprints else 0.01
        voxel_size = max(
            1e-4, min(max(med_foot * 0.85, cam_span / 900.0), max(cam_span / 80.0, med_foot * 2.0))
        )

    # Hash 3D voxel coordinates into unique integer keys via lexicographic unique
    v_idx = np.floor(all_xyz / voxel_size).astype(np.int64)
    v_idx -= v_idx.min(axis=0)
    # Compact unique voxel grouping
    _, inv, counts = np.unique(v_idx, axis=0, return_inverse=True, return_counts=True)
    n_vox = len(counts)
    w_sum = np.bincount(inv, weights=all_w, minlength=n_vox)
    vox_xyz = np.column_stack(
        [
            np.bincount(inv, weights=all_xyz[:, ax] * all_w, minlength=n_vox) / w_sum
            for ax in range(3)
        ]
    )
    vox_rgb = np.column_stack(
        [
            np.bincount(inv, weights=all_rgb[:, ch] * all_w, minlength=n_vox) / w_sum
            for ch in range(3)
        ]
    )
    vox_rgb = np.clip(np.rint(vox_rgb), 0, 255).astype(np.uint8)

    # Statistical Outlier Removal (k-NN IQR) to strip isolated floating points
    sor_keep = _statistical_outlier_mask(vox_xyz, k=12, iqr_mult=sor_iqr)
    final_xyz = vox_xyz[sor_keep]
    final_rgb = vox_rgb[sor_keep]

    # Write fused per-view depth maps & denoised dense.ply
    depth_dir = model_dir / "depth"
    depth_dir.mkdir(exist_ok=True)
    for v, fd in zip(views, fused_depths):
        np.save(depth_dir / (v["name"] + ".npy"), fd)

    trimesh.PointCloud(final_xyz, colors=final_rgb).export(str(model_dir / "dense.ply"))

    summary = {
        "views": n,
        "raw_valid_pixels": raw_valid_total,
        "fused_pixels": fused_pixel_total,
        "mean_neighbor_support": float(support_sum / max(fused_pixel_total, 1)),
        "voxel_size": float(voxel_size),
        "voxels_before_sor": int(n_vox),
        "sor_pruned": int((~sor_keep).sum()),
        "final_dense_points": int(len(final_xyz)),
    }
    (model_dir / "fusion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
