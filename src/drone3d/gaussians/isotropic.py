# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Small fixed-center isotropic Gaussian fitter with normalized depth-aware blending."""

import json

import cv2
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree


def train(
    out,
    steps,
    *,
    limit=40000,
    dest=None,
    previews=(),
    holdout=None,
    eligible=None,
    enhanced=False,
    unmasked_previews=False,
):
    dest = dest or out
    dest.mkdir(exist_ok=True, parents=True)
    if steps < 1:
        raise ValueError("steps must be positive")
    cloud = trimesh.load(str(out / "dense.ply"), process=False)
    pool = np.arange(len(cloud.vertices)) if eligible is None else np.flatnonzero(eligible)
    if holdout is not None:
        frame = np.load(out / "classes.npz")["frame"]
        pool = pool[frame[pool] != holdout]
    ids = np.random.default_rng(7).choice(pool, min(limit, len(pool)), replace=False)
    if enhanced or holdout is not None:
        np.save(dest / "indices.npy", ids)
    if len(ids) < 5:
        raise ValueError("At least five points are required")
    pts = np.asarray(cloud.vertices)[ids]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def tensor(x):
        return torch.tensor(np.ascontiguousarray(x), device=dev, dtype=torch.float32)

    xyz = tensor(pts)
    radius = cKDTree(pts).query(pts, k=5)[0][:, -1] * 0.55
    base = tensor(radius).clamp_min(1e-7).log()
    scale = base.clone().requires_grad_()
    opacity = torch.ones_like(base, requires_grad=True)
    rgb = torch.logit(tensor(cloud.colors[ids, :3]) / 255, eps=0.01).requires_grad_()
    opt = torch.optim.Adam([rgb, scale, opacity], lr=0.025)
    offsets = torch.cartesian_prod(torch.arange(-3, 4), torch.arange(-3, 4)).to(dev)
    views = json.loads((out / "poses.json").read_text())["views"]
    training = [v for v in views if holdout is None or v["time"] != holdout]

    def render(view, apply_mask=True):
        im = cv2.imread(str(out / "scene/images" / view["name"]))
        h, w = im.shape[:2]
        ratio = min(1, 320 / max(h, w))
        W, H = round(w * ratio), round(h * ratio)
        target = tensor(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1]) / 255
        P, K = tensor(view["world_to_camera"]), tensor(view["K"])
        q = (xyz @ P[:, :3].T + P[:, 3]) @ K.T
        z = q[:, 2]
        uv = (q[:, :2] / z[:, None] + 0.5) * tensor([W / w, H / h]) - 0.5
        pick = torch.where(
            (z > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < W) & (uv[:, 1] < H)
        )[0]
        pix = uv[pick, None].round().long() + offsets
        x, y = pix.unbind(-1)
        valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        index = (y * W + x).clamp(0, W * H - 1).flatten()
        sigma = (scale[pick].exp() * K[0, 0] * ratio / z[pick]).clamp(0.35, 2.0)
        dist = (pix - uv[pick, None]).square().sum(-1)
        weight = (
            torch.exp(-0.5 * dist / sigma[:, None].square()) * opacity[pick, None].sigmoid() * valid
        )
        depth = z[pick, None].expand_as(weight)
        nearest = xyz.new_full((W * H,), float("inf"))
        nearest.scatter_reduce_(0, index, depth.masked_fill(~valid, float("inf")).flatten(), "amin")
        weight = weight * torch.exp(
            -40 * (depth / nearest[index].reshape_as(depth) - 1).clamp_min(0)
        )
        accum = xyz.new_zeros((W * H, 4))
        features = torch.cat([rgb[pick].sigmoid(), torch.ones_like(sigma[:, None])], 1)
        accum.index_add_(0, index, (weight[:, :, None] * features[:, None]).reshape(-1, 4))
        pred = accum[:, :3] / accum[:, 3:].clamp_min(0.05)
        pred = pred.view(H, W, 3)
        if apply_mask and "mask" in view:
            ignored = cv2.imread(str(out / view["mask"]), 0)
            keep = tensor(cv2.resize(ignored, (W, H), interpolation=cv2.INTER_NEAREST) == 0)
            pred = pred * keep[:, :, None]
            target = target * keep[:, :, None]
        return pred, target

    for step in range(steps):
        opt.zero_grad()
        pred, target = render(training[step % len(training)])
        loss = (pred - target).abs().mean() + 0.001 * (scale - base).square().mean()
        if enhanced:
            # Preserve local contrast and penalize blurred edges.
            for axis in (0, 1):
                loss = loss + 0.12 * (pred.diff(dim=axis) - target.diff(dim=axis)).abs().mean()
        loss.backward()
        opt.step()
        if step in (0, steps - 1):
            print(dev, step, loss.item())
    with torch.no_grad():
        pred, _ = render(views[0])
        cv2.imwrite(
            str(dest / "preview.png"), (pred.cpu().numpy()[:, :, ::-1] * 255).astype("uint8")
        )
        for index in previews:
            image, _ = render(views[index], apply_mask=not unmasked_previews)
            cv2.imwrite(
                str(dest / f"view_{index:02}.png"),
                (image.cpu().numpy()[:, :, ::-1] * 255).astype("uint8"),
            )
        values = np.column_stack(
            (
                pts,
                np.zeros_like(pts),
                ((rgb.sigmoid() - 0.5) / 0.28209479).cpu().numpy(),
                opacity.cpu().numpy(),
                np.repeat(scale.cpu().numpy()[:, None], 3, 1),
                np.ones(len(ids)),
                np.zeros_like(pts),
            )
        )
    from .ply import save

    save(dest / "splats.ply", values)
