# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Streaming neural depth/pose estimation and scale alignment for TerraVision models."""

from __future__ import annotations

import functools
import importlib
import json
import sys
import unittest.mock
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_checkpoint() -> Path:
    models_dir = _repo_root() / "models"
    if models_dir.exists():
        pts = sorted(models_dir.glob("*.pt"))
        if pts:
            return pts[0]
    return models_dir / "depth_model.pt"


def _load_backend_modules():
    vendor_dir = _repo_root() / "vendor"
    if vendor_dir.exists():
        for child in sorted(vendor_dir.iterdir()):
            if child.is_dir() and str(child) not in sys.path:
                sys.path.insert(0, str(child))
    # Locate the vendored streaming depth package dynamically
    pkg_name = None
    if vendor_dir.exists():
        for child in sorted(vendor_dir.iterdir()):
            if child.is_dir():
                for sub in child.iterdir():
                    if sub.is_dir() and (sub / "models" / "gct_stream.py").exists():
                        pkg_name = sub.name
                        break
    if pkg_name is None:
        raise ImportError("Streaming depth model backend not found under vendor/")
    mod_stream = importlib.import_module(f"{pkg_name}.models.gct_stream")
    mod_geom = importlib.import_module(f"{pkg_name}.utils.geometry")
    mod_pose = importlib.import_module(f"{pkg_name}.utils.pose_enc")
    return (
        mod_stream.GCTStream,
        mod_geom.closed_form_inverse_se3_general,
        mod_pose.pose_encoding_to_extri_intri,
    )


def _prepare_tensor(
    images_bgr: list[np.ndarray], max_size: int = 336, patch: int = 14
) -> torch.Tensor:
    """Resize BGR images to aspect-preserving multiples of patch (no cropping) -> [N,3,H,W]."""
    h0, w0 = images_bgr[0].shape[:2]
    scale = min(1.0, max_size / max(h0, w0))
    w = max(patch, int(round(w0 * scale / patch)) * patch)
    h = max(patch, int(round(h0 * scale / patch)) * patch)
    frames = []
    for im in images_bgr:
        resized = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        frames.append(np.transpose(rgb, (2, 0, 1)))
    return torch.from_numpy(np.stack(frames, axis=0))


def predict_sequence(
    image_paths: list[Path],
    checkpoint: Path | None = None,
    *,
    image_size: int = 308,
    kv_window: int = 8,
    scale_frames: int = 4,
) -> dict[str, np.ndarray]:
    """Run streaming neural depth inference on an ordered list of image paths.

    Uses meta-device construction + memory-mapped checkpoint loading + fp16 trunk
    so peak CPU RAM and GPU VRAM stay low on consumer hardware.
    """
    GCTStream, closed_form_inverse_se3_general, pose_encoding_to_extri_intri = (
        _load_backend_modules()
    )

    ckpt_path = Path(checkpoint) if checkpoint is not None else default_checkpoint()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Depth model checkpoint not found: {ckpt_path}")

    imgs_bgr = []
    for p in image_paths:
        im = cv2.imread(str(p))
        if im is None:
            raise FileNotFoundError(p)
        imgs_bgr.append(im)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.float32

    images = _prepare_tensor(imgs_bgr, max_size=image_size, patch=14)
    n_frames = len(image_paths)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True, mmap=True)
    state_dict = ckpt.get("model", ckpt)
    with (
        unittest.mock.patch.object(
            torch, "linspace", functools.partial(torch.linspace, device="cpu")
        ),
        torch.device("meta"),
    ):
        model = GCTStream(
            img_size=518,
            patch_size=14,
            enable_3d_rope=True,
            max_frame_num=max(n_frames + 8, 64),
            kv_cache_sliding_window=kv_window,
            kv_cache_scale_frames=min(scale_frames, max(1, n_frames - 1)),
            kv_cache_cross_frame_special=True,
            kv_cache_include_scale_frames=True,
            use_sdpa=True,
            camera_num_iterations=4,
        )
    model.load_state_dict(state_dict, strict=False, assign=True)
    if hasattr(model, "aggregator") and hasattr(model.aggregator, "rope3d"):
        rope = model.aggregator.rope3d
        model.aggregator.rope3d = type(rope)(
            rope.attention_head_dim, rope.patch_size, rope.max_seq_len, fhw_dim=rope.fhw_dim
        )
    if dtype != torch.float32 and getattr(model, "aggregator", None) is not None:
        model.aggregator.to(device=device, dtype=dtype)
    model = model.to(device).eval()
    del state_dict, ckpt

    try:
        images_dev = images.to(device)
        with (
            torch.no_grad(),
            torch.amp.autocast(device.type, dtype=dtype, enabled=(dtype != torch.float32)),
        ):
            preds = model.inference_streaming(
                images_dev,
                num_scale_frames=min(scale_frames, max(1, n_frames - 1)),
                keyframe_interval=1,
                output_device=torch.device("cpu"),
            )
        pose_enc = preds["pose_enc"]
        if pose_enc.ndim == 2:
            pose_enc = pose_enc.unsqueeze(0)
        extri_c2w, intri = pose_encoding_to_extri_intri(pose_enc.float(), images.shape[-2:])
        extri_4 = torch.zeros((*extri_c2w.shape[:-2], 4, 4), dtype=torch.float32)
        extri_4[..., :3, :4] = extri_c2w.float()
        extri_4[..., 3, 3] = 1.0
        w2c = closed_form_inverse_se3_general(extri_4)[..., :3, :4]

        depth = preds["depth"]
        if depth.ndim == 5:
            depth = depth[0]
        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        conf = preds["depth_conf"]
        if conf.ndim == 4:
            conf = conf[0]

        out = {
            "depth": depth.float().cpu().numpy(),
            "depth_conf": conf.float().cpu().numpy(),
            "extrinsic": w2c[0].cpu().numpy(),
            "intrinsic": intri[0].float().cpu().numpy(),
        }
    finally:
        if hasattr(model, "clean_kv_cache"):
            model.clean_kv_cache()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


def align_depth_to_sparse(
    depth_raw: np.ndarray,
    conf_raw: np.ndarray,
    views: list[dict],
    sparse_xyz: np.ndarray,
    target_shapes: list[tuple[int, int]],
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, object]]:
    """Align predicted depth maps onto the registered coordinate scale using sparse 3D points."""
    n = len(views)
    resized_d = []
    resized_c = []
    all_ratios = []
    per_view_ratios: list[np.ndarray] = []

    for i, (view, (h, w)) in enumerate(zip(views, target_shapes)):
        d_i = cv2.resize(depth_raw[i].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        c_i = cv2.resize(conf_raw[i].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        resized_d.append(d_i)
        resized_c.append(c_i)

        if len(sparse_xyz) < 10:
            per_view_ratios.append(np.empty(0, dtype=np.float64))
            continue

        P = np.asarray(view["world_to_camera"], dtype=np.float64)
        K = np.asarray(view["K"], dtype=np.float64)
        q = sparse_xyz @ P[:, :3].T + P[:, 3]
        z_ref = q[:, 2]
        front = z_ref > 0.05
        if not np.any(front):
            per_view_ratios.append(np.empty(0, dtype=np.float64))
            continue
        uv = q[front] @ K.T
        u = np.rint(uv[:, 0] / uv[:, 2]).astype(int)
        v = np.rint(uv[:, 1] / uv[:, 2]).astype(int)
        inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if not np.any(inb):
            per_view_ratios.append(np.empty(0, dtype=np.float64))
            continue
        zr = z_ref[front][inb]
        zp = d_i[v[inb], u[inb]]
        cp = c_i[v[inb], u[inb]]
        c_thr = float(np.percentile(c_i, 20))
        good = np.isfinite(zp) & (zp > 0.05) & (cp >= c_thr)
        if np.sum(good) >= 8:
            ratios = zr[good] / zp[good]
            lo, hi = np.percentile(ratios, [10, 90])
            clean = ratios[(ratios >= lo) & (ratios <= hi)]
            per_view_ratios.append(clean)
            all_ratios.append(clean)
        else:
            per_view_ratios.append(np.empty(0, dtype=np.float64))

    global_scale = float(np.median(np.concatenate(all_ratios))) if all_ratios else 1.0

    aligned_depths = []
    per_view_scales = []
    rel_residuals = []
    for i in range(n):
        if len(per_view_ratios[i]) >= 12:
            local_s = float(np.median(per_view_ratios[i]))
            s_i = float(
                np.clip(
                    0.55 * local_s + 0.45 * global_scale, 0.82 * global_scale, 1.18 * global_scale
                )
            )
            rel_residuals.append(
                float(np.median(np.abs(per_view_ratios[i] - s_i) / max(s_i, 1e-6)))
            )
        else:
            s_i = global_scale
        per_view_scales.append(s_i)
        aligned_depths.append((resized_d[i] * s_i).astype(np.float32))

    stats: dict[str, object] = {
        "method": "sparse_ratio",
        "global_scale": global_scale,
        "per_view_scale_min": float(min(per_view_scales)),
        "per_view_scale_max": float(max(per_view_scales)),
        "median_sparse_rel_err": float(np.median(rel_residuals)) if rel_residuals else None,
    }
    return aligned_depths, resized_c, stats


def align_depth_to_trajectory(
    depth_raw: np.ndarray,
    conf_raw: np.ndarray,
    pred_extrinsic: np.ndarray,
    views: list[dict],
    sparse_xyz: np.ndarray,
    target_shapes: list[tuple[int, int]],
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, object]]:
    """Align predicted depth maps to the registered camera scale via 3D trajectory Umeyama fit."""
    n = len(views)
    resized_d = []
    resized_c = []
    for i, (h, w) in enumerate(target_shapes):
        resized_d.append(
            cv2.resize(depth_raw[i].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        )
        resized_c.append(
            cv2.resize(conf_raw[i].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        )

    P_ref = np.array([v["world_to_camera"] for v in views], dtype=np.float64)
    C_ref = -(P_ref[:, :, :3].transpose(0, 2, 1) @ P_ref[:, :, 3:])[:, :, 0]
    P_pred = np.asarray(pred_extrinsic, dtype=np.float64)
    C_pred = -(P_pred[:, :, :3].transpose(0, 2, 1) @ P_pred[:, :, 3:])[:, :, 0]

    Xc = C_pred - C_pred.mean(axis=0)
    Yc = C_ref - C_ref.mean(axis=0)
    pred_var = float(np.sum(Xc * Xc))
    ref_var = float(np.sum(Yc * Yc))

    if n >= 3 and pred_var > 1e-8 and ref_var > 1e-8:
        u, s_sv, vt = np.linalg.svd(Xc.T @ Yc)
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
            s_sv[-1] *= -1
        R_sim = u @ vt
        global_scale = float(s_sv.sum() / pred_var)
        fit = global_scale * (Xc @ R_sim) + C_ref.mean(axis=0)
        traj_rmse = float(np.sqrt(np.mean(np.sum((fit - C_ref) ** 2, axis=1))))
        ref_span = float(np.linalg.norm(np.ptp(C_ref, axis=0)))
    else:
        return align_depth_to_sparse(depth_raw, conf_raw, views, sparse_xyz, target_shapes)

    aligned_depths = [(d * global_scale).astype(np.float32) for d in resized_d]
    stats: dict[str, object] = {
        "method": "trajectory_umeyama",
        "global_scale": global_scale,
        "trajectory_rmse": traj_rmse,
        "trajectory_rel_rmse": float(traj_rmse / max(ref_span, 1e-6)),
    }
    return aligned_depths, resized_c, stats


def estimate_depths_for_model(
    model_dir: Path,
    checkpoint: Path | None = None,
    *,
    image_size: int = 308,
) -> dict[str, object]:
    """Run streaming neural depth estimation on a registered model and write aligned depth & conf."""
    model_dir = Path(model_dir)
    info = json.loads((model_dir / "poses.json").read_text(encoding="utf-8"))
    views = info["views"]
    img_paths = [model_dir / "scene/images" / v["name"] for v in views]
    target_shapes = []
    for p in img_paths:
        im = cv2.imread(str(p))
        if im is None:
            raise FileNotFoundError(p)
        target_shapes.append(im.shape[:2])

    sparse_path = model_dir / "sparse.ply"
    if sparse_path.exists():
        sparse_xyz = np.asarray(
            trimesh.load(str(sparse_path), process=False).vertices, dtype=np.float64
        )
    else:
        sparse_xyz = np.empty((0, 3), dtype=np.float64)

    preds = predict_sequence(img_paths, checkpoint=checkpoint, image_size=image_size)
    depths, confs, align_stats = align_depth_to_trajectory(
        preds["depth"], preds["depth_conf"], preds["extrinsic"], views, sparse_xyz, target_shapes
    )

    depth_dir = model_dir / "depth"
    conf_dir = model_dir / "depth_conf"
    depth_dir.mkdir(exist_ok=True)
    conf_dir.mkdir(exist_ok=True)
    for view, d_arr, c_arr in zip(views, depths, confs):
        np.save(depth_dir / (view["name"] + ".npy"), d_arr)
        np.save(conf_dir / (view["name"] + ".npy"), c_arr)

    return {
        "views": len(views),
        "image_size": image_size,
        "alignment": align_stats,
    }
