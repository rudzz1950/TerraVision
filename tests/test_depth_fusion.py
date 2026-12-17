# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Tests for 3D/2D antialiasing, differentiable CUDA RGB-D, neural depth alignment, and depth fusion."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from drone3d.reconstruction.fusion import fuse_multiview_depth
from drone3d.reconstruction.neural_depth import align_depth_to_sparse


def test_align_depth_to_sparse_recovers_scale():
    h, w = 48, 64
    K = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]])
    views = []
    for i in range(3):
        P = np.eye(3, 4)
        P[0, 3] = -0.3 * i
        views.append({"name": f"{i}.png", "K": K.tolist(), "world_to_camera": P.tolist()})
    # True plane at z = 6.0 m; relative depth predicts z = 2.0 (true scale = 3.0)
    rng = np.random.default_rng(7)
    xs = rng.uniform(-2.0, 2.5, 200)
    ys = rng.uniform(-1.5, 1.5, 200)
    sparse_xyz = np.column_stack([xs, ys, np.full(200, 6.0)])
    depth_raw = np.full((3, 24, 32), 2.0, dtype=np.float32)
    conf_raw = np.ones((3, 24, 32), dtype=np.float32)

    aligned, _, stats = align_depth_to_sparse(depth_raw, conf_raw, views, sparse_xyz, [(h, w)] * 3)
    assert stats["global_scale"] == pytest.approx(3.0, abs=0.05)
    for d in aligned:
        assert d.shape == (h, w)
        assert float(np.median(d)) == pytest.approx(6.0, abs=0.1)


def test_multiview_depth_fusion_rejects_floaters_and_collapses_voxels(tmp_path: Path):
    h, w = 48, 64
    K = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]])
    (tmp_path / "scene/images").mkdir(parents=True)
    (tmp_path / "depth").mkdir()
    views = []
    rng = np.random.default_rng(12)
    for i in range(4):
        P = np.eye(3, 4)
        P[0, 3] = -0.15 * i
        name = f"{i:02d}.png"
        views.append({"name": name, "K": K.tolist(), "world_to_camera": P.tolist()})
        img = np.full((h, w, 3), 120, dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "scene/images" / name), img)
        # Consistent plane at z = 5.0 m with tiny sensor noise, plus a floating outlier patch in view 0
        d = (5.0 + rng.normal(0.0, 0.01, (h, w))).astype(np.float32)
        if i == 0:
            d[18:24, 24:32] = 1.8  # inconsistent foreground floater
        np.save(tmp_path / "depth" / (name + ".npy"), d)
    (tmp_path / "poses.json").write_text(json.dumps({"views": views}))

    summary = fuse_multiview_depth(
        tmp_path, min_support=2, depth_rel_tol=0.03, far_percentile=100.0
    )
    assert summary["final_dense_points"] > 100
    assert summary["final_dense_points"] < summary["fused_pixels"]  # voxel collapse deduplicated
    # Verify inconsistent floater patch in view 0 was completely rejected
    fused_0 = np.load(tmp_path / "depth" / "00.png.npy")
    assert float(fused_0[20, 28]) == 0.0
    # Valid plane pixels remain close to 5.0 m
    valid = fused_0 > 0
    assert valid.sum() > 500
    assert float(np.median(fused_0[valid])) == pytest.approx(5.0, abs=0.03)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_rgbd_gradient_and_antialiasing():
    from drone3d.gaussians.cuda_backend import DrawRGBD
    from drone3d.gaussians.ellipsoids import compute_filter_3d, render

    p = torch.tensor(
        [
            [4.1, 4.2, 1.0, 0.0, 1.0, 0.5, 1.0, 0.0, 0.0, 1.5],
            [4.0, 4.0, 1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 3.0],
        ],
        device="cuda",
        requires_grad=True,
    )
    z = p[:, 9].detach()

    def run():
        img, dep, alpha = DrawRGBD.apply(p, z, z * 6, 12, 12)
        assert alpha[4, 4] > 0.2
        return img[4, 4].sum() + 0.7 * dep[4, 4]

    loss = run()
    loss.backward()
    with torch.no_grad():
        for j in range(10):
            p[0, j] += 0.001
            up = run()
            p[0, j] -= 0.002
            dn = run()
            p[0, j] += 0.001
            assert abs((up - dn) / 0.002 - p.grad[0, j]) < 0.002

    # 3D Nyquist filter + 2D opacity attenuation smoke & finite-grad check
    base = torch.tensor([[0.0, 0.0, 4.0], [0.2, -0.1, 8.0]], device="cuda")
    unit = torch.full((2, 3), 0.05, device="cuda")
    params = [
        torch.zeros_like(base, requires_grad=True),
        torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], device="cuda", requires_grad=True
        ),
        torch.zeros_like(base, requires_grad=True),
        torch.zeros_like(base, requires_grad=True),
        torch.zeros((2, 1), device="cuda", requires_grad=True),
    ]
    cam = torch.eye(3, 4, device="cuda")
    intr = torch.tensor([[50.0, 0.0, 16.0], [0.0, 50.0, 16.0], [0.0, 0.0, 1.0]], device="cuda")
    views = [{"world_to_camera": cam.cpu().tolist(), "K": intr.cpu().tolist()}]
    f3d = compute_filter_3d(base, views, [(32, 32)])
    assert torch.isfinite(f3d).all() and (f3d > 0).all()
    img, dep, alp = render(
        params, unit, base, cam, intr, 32, 32, antialias=True, filter_3d=f3d, return_depth=True
    )
    assert img.shape == (32, 32, 3) and dep.shape == (32, 32) and alp.shape == (32, 32)
    (img.mean() + dep.mean()).backward()
    for v in params:
        assert torch.isfinite(v.grad).all()
