# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""A/B benchmark: Baseline (plane-sweep + standard 3DGS) vs Neural Depth + Multi-view Depth Fusion + Depth-Reg Antialiased 3DGS."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from drone3d.gaussians.ellipsoids import compute_filter_3d, parameters, refine, render
from drone3d.gaussians.isotropic import train as fit_isotropic
from drone3d.gaussians.playback import render_path
from drone3d.gaussians.temporal import depth_weights
from drone3d.reconstruction.fusion import fuse_multiview_depth
from drone3d.reconstruction.neural_depth import estimate_depths_for_model
from drone3d.reconstruction.photogrammetry import reconstruct as colmap_reconstruct
from drone3d.reconstruction.video import extract


def _eval_model(model_dir: Path, ckpt_path: Path, antialias: bool) -> dict[str, float]:
    views = sorted(
        json.loads((model_dir / "poses.json").read_text())["views"], key=lambda v: v["name"]
    )
    params, unit, base = parameters(ckpt_path)
    sizes = []
    imgs = []
    for v in views:
        im = cv2.imread(str(model_dir / "scene/images" / v["name"]))
        imgs.append(im)
        sizes.append(im.shape[:2])

    filter_3d = compute_filter_3d(base, views, sizes) if antialias else None
    psnrs, maes, ssims, lap_diffs = [], [], [], []
    rendered = []
    with torch.no_grad():
        for v, im in zip(views, imgs):
            h, w = im.shape[:2]
            cam = torch.tensor(v["world_to_camera"], device="cuda", dtype=torch.float32)
            intr = torch.tensor(v["K"], device="cuda", dtype=torch.float32)
            pred = render(
                params, unit, base, cam, intr, h, w, antialias=antialias, filter_3d=filter_3d
            )
            p_np = (pred.clamp(0, 1).cpu().numpy() * 255.0).astype(np.float32)
            t_np = im[:, :, ::-1].astype(np.float32)
            rendered.append(p_np[:, :, ::-1].astype(np.uint8))

            mse = float(np.mean((p_np - t_np) ** 2))
            psnrs.append(10.0 * np.log10((255.0**2) / max(mse, 1e-6)))
            maes.append(float(np.mean(np.abs(p_np - t_np))))

            # Luminance SSIM
            pg = cv2.cvtColor(p_np.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
            tg = cv2.cvtColor(t_np.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
            mx, my = pg.mean(), tg.mean()
            vx, vy = pg.var(), tg.var()
            cov = float(np.mean((pg - mx) * (tg - my)))
            c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
            ssims.append(
                float(
                    ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
                )
            )

            # High-frequency noise residual (excess Laplacian energy vs GT)
            lap_p = float(np.mean(np.abs(cv2.Laplacian(pg, cv2.CV_64F))))
            lap_t = float(np.mean(np.abs(cv2.Laplacian(tg, cv2.CV_64F))))
            lap_diffs.append(abs(lap_p - lap_t))

    # Count depth-conflicting foreground floaters against fused depth
    dw = depth_weights(model_dir, views, base.cpu().numpy())
    floater_count = int((dw < 1.0).sum())
    return {
        "splat_count": int(len(base)),
        "mean_psnr_db": round(float(np.mean(psnrs)), 3),
        "mean_mae": round(float(np.mean(maes)), 3),
        "mean_ssim": round(float(np.mean(ssims)), 4),
        "mean_laplacian_err": round(float(np.mean(lap_diffs)), 3),
        "depth_conflict_floaters": floater_count,
        "rendered_sample": rendered[len(rendered) // 2],
        "truth_sample": imgs[len(imgs) // 2],
    }


def _video_flicker(mp4_path: Path) -> float:
    """Measure mean frame-to-frame temporal pixel difference on interpolated 24 fps video."""
    cap = cv2.VideoCapture(str(mp4_path))
    prev = None
    diffs = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if prev is not None:
            diffs.append(float(np.mean(np.abs(frame.astype(np.float32) - prev.astype(np.float32)))))
        prev = frame
    cap.release()
    return round(float(np.mean(diffs)) if diffs else 0.0, 3)


def main() -> None:
    video_src = Path("runs/india/hump20.mp4")
    if not video_src.exists():
        raise FileNotFoundError(video_src)
    root = Path("runs/ab_denoise")
    root.mkdir(parents=True, exist_ok=True)

    # 1. Sample 10s @ 2fps (20 frames) and register once via COLMAP (reuse if cached)
    frames = root / "frames"
    base_model = root / "baseline_model"
    t_colmap = 0.0
    if not (base_model / "poses.json").exists():
        if frames.exists():
            shutil.rmtree(frames)
        if base_model.exists():
            shutil.rmtree(base_model)
        extract(video_src, frames, 10, 2)
        t0 = time.perf_counter()
        colmap_reconstruct(
            frames, base_model, baseline=None, size=384, depth_source="plane_sweep", fuse=False
        )
        t_colmap = round(time.perf_counter() - t0, 2)

    # Copy COLMAP registered model to upgraded_model so BOTH share identical COLMAP poses!
    upg_model = root / "upgraded_model"
    if upg_model.exists():
        shutil.rmtree(upg_model)
    shutil.copytree(base_model, upg_model)

    # Measure plane-sweep depth coverage
    views = json.loads((base_model / "poses.json").read_text())["views"]
    ps_cov = float(
        np.mean([(np.load(base_model / "depth" / (v["name"] + ".npy")) > 0).mean() for v in views])
    )

    # 2. Baseline A: isotropic fit -> baseline refine (no antialias, no depth reg, no prune) -> render
    base_ckpt = root / "baseline_refined.ply"
    base_mp4 = root / "baseline_24fps.mp4"
    t_base = 0.0
    if not (base_ckpt.exists() and base_mp4.exists()):
        t1 = time.perf_counter()
        if not (base_model / "splats.ply").exists():
            fit_isotropic(base_model, steps=24, limit=40000, enhanced=True)
        if base_ckpt.exists():
            base_ckpt.unlink()
        if base_mp4.exists():
            base_mp4.unlink()
        refine(
            base_model,
            base_ckpt,
            steps=400,
            detail=True,
            antialias=False,
            depth_weight=0.0,
            prune=False,
        )
        render_path(base_model, base_ckpt, base_mp4, fps=24, sample_rate=2, antialias=False)
        t_base = round(time.perf_counter() - t1, 2)

    # 3. Upgraded B: Neural Depth -> Multi-view Depth Fusion -> isotropic fit -> Depth-Reg Antialiased 3DGS -> render
    upg_ckpt = root / "upgraded_refined.ply"
    upg_mp4 = root / "upgraded_24fps.mp4"
    if upg_ckpt.exists():
        upg_ckpt.unlink()
    if upg_mp4.exists():
        upg_mp4.unlink()
    t2 = time.perf_counter()
    nd_cache = root / "neural_depth_cache"
    if (nd_cache / "alignment.json").exists():
        shutil.copytree(nd_cache / "depth", upg_model / "depth", dirs_exist_ok=True)
        shutil.copytree(nd_cache / "depth_conf", upg_model / "depth_conf", dirs_exist_ok=True)
        nd_info = {"alignment": json.loads((nd_cache / "alignment.json").read_text())}
    else:
        nd_info = estimate_depths_for_model(upg_model, image_size=308)
        nd_cache.mkdir(exist_ok=True)
        shutil.copytree(upg_model / "depth", nd_cache / "depth", dirs_exist_ok=True)
        shutil.copytree(upg_model / "depth_conf", nd_cache / "depth_conf", dirs_exist_ok=True)
        (nd_cache / "alignment.json").write_text(json.dumps(nd_info["alignment"], indent=2))
    fuse_info = fuse_multiview_depth(upg_model, min_support=1)
    nd_cov = float(
        np.mean([(np.load(upg_model / "depth" / (v["name"] + ".npy")) > 0).mean() for v in views])
    )
    fit_isotropic(upg_model, steps=24, limit=40000, enhanced=True)
    refine(
        upg_model, upg_ckpt, steps=400, detail=True, antialias=True, depth_weight=0.08, prune=True
    )
    render_path(upg_model, upg_ckpt, upg_mp4, fps=24, sample_rate=2, antialias=True)
    t_upg = round(time.perf_counter() - t2, 2)

    # 4. Evaluate BOTH against the SAME fused depth for fair floater comparison, and against GT images
    res_base = _eval_model(upg_model, base_ckpt, antialias=False)
    res_upg = _eval_model(upg_model, upg_ckpt, antialias=True)

    # Save side-by-side comparison card
    truth_im = res_upg.pop("truth_sample")
    base_im = res_base.pop("rendered_sample")
    res_base.pop("truth_sample")
    upg_im = res_upg.pop("rendered_sample")

    def card(im: np.ndarray, title: str) -> np.ndarray:
        c = cv2.copyMakeBorder(im, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 26, 34))
        cv2.putText(
            c, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 246, 250), 1, cv2.LINE_AA
        )
        return c

    comp = np.hstack(
        [
            card(truth_im, "Undistorted Input (Mid Frame)"),
            card(
                base_im,
                f"Baseline 3DGS (PSNR {res_base['mean_psnr_db']:.2f} dB, floaters {res_base['depth_conflict_floaters']})",
            ),
            card(
                upg_im,
                f"Neural+Fusion+DepthReg+AA (PSNR {res_upg['mean_psnr_db']:.2f} dB, floaters {res_upg['depth_conflict_floaters']})",
            ),
        ]
    )
    cv2.imwrite(str(root / "comparison.png"), comp)

    report = {
        "colmap_s": t_colmap,
        "depth_coverage_pct": {
            "plane_sweep": round(100.0 * ps_cov, 2),
            "neural_fused": round(100.0 * nd_cov, 2),
        },
        "neural_alignment": nd_info["alignment"],
        "fusion_summary": fuse_info,
        "baseline": {**res_base, "flicker_24fps": _video_flicker(base_mp4), "elapsed_s": t_base},
        "upgraded_neural_fusion_depthreg": {
            **res_upg,
            "flicker_24fps": _video_flicker(upg_mp4),
            "elapsed_s": t_upg,
        },
    }
    (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
