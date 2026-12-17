# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Differentiable antialiased Gaussian rendering and depth-regularized refinement."""

import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import ply
from .temporal import depth_weights


def compute_filter_3d(points, views, sizes, kernel_scale=0.04):
    """Compute per-Gaussian 3D Nyquist smoothing variance (var_3d).

    Each Gaussian's minimum sampling interval across all training cameras where it is
    visible determines a 3D low-pass Gaussian variance var_3d = kernel_scale * (min_k (z_k / f_k))^2
    that prevents sub-Nyquist aliasing.
    """
    n = len(points)
    max_rate = torch.zeros(n, device=points.device, dtype=torch.float32)
    for view, (h, w) in zip(views, sizes):
        cam = torch.as_tensor(view["world_to_camera"], device=points.device, dtype=torch.float32)
        intr = torch.as_tensor(view["K"], device=points.device, dtype=torch.float32)
        q = points @ cam[:, :3].T + cam[:, 3]
        z = q[:, 2]
        uv = q[:, :2] / z.clamp_min(0.01)[:, None]
        px = uv * intr.diagonal()[:2] + intr[:2, 2]
        pad_x, pad_y = 0.15 * w, 0.15 * h
        vis = (
            (z > 0.06)
            & (px[:, 0] > -pad_x)
            & (px[:, 0] < w + pad_x)
            & (px[:, 1] > -pad_y)
            & (px[:, 1] < h + pad_y)
        )
        f_eff = 0.5 * (intr[0, 0] + intr[1, 1])
        rate = torch.where(vis, f_eff / z.clamp_min(0.06), torch.zeros_like(z))
        max_rate = torch.maximum(max_rate, rate)
    seen = max_rate > 0
    fallback = max_rate[seen].median() if seen.any() else torch.tensor(100.0, device=points.device)
    eff_rate = torch.where(seen, max_rate, fallback.clamp_min(1.0))
    # var_3d = kernel_scale * (1 / eff_rate)^2
    return (kernel_scale / eff_rate.square().clamp_min(1.0)).detach()


def _ssim_loss(pred, target):
    """Differentiable 7x7 Gaussian-windowed 1 - SSIM loss on HxWx3 tensors in [0, 1]."""
    x = pred.permute(2, 0, 1).unsqueeze(0)
    y = target.permute(2, 0, 1).unsqueeze(0)
    coords = torch.arange(-3, 4, device=pred.device, dtype=pred.dtype)
    g1 = torch.exp(-0.5 * (coords / 1.5).square())
    g1 = g1 / g1.sum()
    win = (g1[:, None] * g1[None, :]).expand(3, 1, 7, 7).contiguous()
    mu_x = F.conv2d(x, win, padding=3, groups=3)
    mu_y = F.conv2d(y, win, padding=3, groups=3)
    mu_x2, mu_y2, mu_xy = mu_x.square(), mu_y.square(), mu_x * mu_y
    sig_x2 = F.conv2d(x * x, win, padding=3, groups=3) - mu_x2
    sig_y2 = F.conv2d(y * y, win, padding=3, groups=3) - mu_y2
    sig_xy = F.conv2d(x * y, win, padding=3, groups=3) - mu_xy
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sig_x2.clamp_min(0.0) + sig_y2.clamp_min(0.0) + c2)
    )
    return (1.0 - ssim).mean()


def render(
    parameters,
    unit,
    base,
    camera,
    intr,
    h,
    w,
    *,
    antialias=True,
    filter_3d=None,
    return_depth=False,
    filter_2d=0.1,
):
    """Render RGB (or RGB + expected depth + accumulated alpha) with optional 3D/2D antialiasing."""
    from .cuda_backend import Draw, DrawRGBD

    delta, rot, logscale, rgb, alpha = parameters
    R = camera[:, :3]
    q = (base + delta * unit) @ R.T + camera[:, 3]
    uv = q[:, :2] / q[:, 2:].clamp_min(0.01)
    pixel = uv * intr.diagonal()[:2] + intr[:2, 2]
    idx = torch.where(
        (q[:, 2] > 0.06)
        & (pixel[:, 0] > -20)
        & (pixel[:, 0] < w + 20)
        & (pixel[:, 1] > -20)
        & (pixel[:, 1] < h + 20)
    )[0]
    if len(idx) == 0:
        empty_img = base.new_zeros((h, w, 3))
        if return_depth:
            return empty_img, base.new_zeros((h, w)), base.new_zeros((h, w))
        return empty_img

    z = q[idx, 2]
    qw, a, b, c = F.normalize(rot[idx]).unbind(1)
    T = torch.stack(
        [
            1 - 2 * (b * b + c * c),
            2 * (a * b - c * qw),
            2 * (a * c + b * qw),
            2 * (a * b + c * qw),
            1 - 2 * (a * a + c * c),
            2 * (b * c - a * qw),
            2 * (a * c - b * qw),
            2 * (b * c + a * qw),
            1 - 2 * (a * a + b * b),
        ],
        1,
    ).reshape(-1, 3, 3)

    raw_scale = unit[idx] * logscale[idx].clamp(-3, 2).exp()
    if antialias and filter_3d is not None:
        v3 = filter_3d[idx, None]
        raw_var = raw_scale.square().clamp_min(1e-10)
        filt_var = raw_var + v3
        eff_scale = filt_var.sqrt()
        # Volume-preserving 3D low-pass opacity compensation
        comp_3d = (raw_var / filt_var).prod(dim=1, keepdim=True).clamp(1e-4, 1.0).sqrt()
    else:
        eff_scale = raw_scale
        comp_3d = 1.0

    axes = (R @ T) * eff_scale[:, None, :]
    J = (
        (axes[:, :2] - uv[idx, :, None] * axes[:, 2:])
        * intr.diagonal()[:2, None]
        / z[:, None, None]
    )
    A0 = (J[:, 0] ** 2).sum(1)
    B = (J[:, 0] * J[:, 1]).sum(1)
    D0 = (J[:, 1] ** 2).sum(1)

    if antialias:
        s2d = float(filter_2d)
        det_raw = (A0 * D0 - B * B).clamp_min(1e-8)
        A = A0 + s2d
        D = D0 + s2d
        det = (A * D - B * B).clamp_min(1e-4)
        # Area-preserving 2D screen-space opacity attenuation
        comp_2d = (det_raw / det).clamp(1e-4, 1.0).sqrt()[:, None]
        eff_alpha = (alpha[idx].sigmoid() * comp_3d * comp_2d).clamp(0.001, 0.995)
    else:
        A = A0 + 0.16
        D = D0 + 0.16
        det = (A * D - B * B).clamp_min(0.0001)
        eff_alpha = alpha[idx].sigmoid().clamp(0.001, 0.995)

    conic = torch.stack([D, -B, A], 1) / det[:, None]
    radius = (3.2 * torch.maximum(A, D).sqrt()).clamp_max(max(h, w)).detach()

    if return_depth:
        params_rgbd = torch.cat(
            [pixel[idx], conic, eff_alpha, rgb[idx].sigmoid(), z[:, None]], 1
        ).contiguous()
        return DrawRGBD.apply(params_rgbd, z.detach(), radius, h, w)

    params_rgb = torch.cat([pixel[idx], conic, eff_alpha, rgb[idx].sigmoid()], 1).contiguous()
    return Draw.apply(params_rgb, z.detach(), radius, h, w)


def parameters(path, views=None):
    data = ply.load(path)
    if views is not None:
        from .detail import seed

        data = seed(path.parent, views, data)
    data = torch.as_tensor(data, device="cuda")
    base = data[:, :3]
    unit = data[:, 10:13].exp()
    color = torch.logit(0.5 + 0.28209479 * data[:, 6:9], eps=1e-5)
    values = (torch.zeros_like(base), data[:, 13:], torch.zeros_like(base), color, data[:, 9:10])
    return [v.contiguous().detach() for v in values], unit, base


def _load_view_cache(model, views):
    """Preload training images, masks, and optional per-view depth maps onto CPU/GPU."""
    cache = []
    sizes = []
    has_depth = False
    for view in views:
        image = cv2.imread(str(model / "scene/images" / view["name"]))
        if image is None:
            raise FileNotFoundError(view["name"])
        h, w = image.shape[:2]
        sizes.append((h, w))
        truth = torch.tensor(image[:, :, ::-1].copy(), device="cuda", dtype=torch.float32) / 255.0
        camera = torch.tensor(view["world_to_camera"], device="cuda", dtype=torch.float32)
        intr = torch.tensor(view["K"], device="cuda", dtype=torch.float32)
        keep = None
        if "mask" in view:
            keep = torch.tensor(cv2.imread(str(model / view["mask"]), 0) == 0, device="cuda")
        depth_t = None
        depth_path = model / "depth" / (view["name"] + ".npy")
        if depth_path.exists():
            d_np = np.load(depth_path).astype(np.float32)
            if d_np.shape != (h, w):
                d_np = cv2.resize(d_np, (w, h), interpolation=cv2.INTER_NEAREST)
            d_np = np.where(np.isfinite(d_np) & (d_np > 0.05), d_np, 0.0)
            if np.any(d_np > 0):
                depth_t = torch.tensor(d_np, device="cuda", dtype=torch.float32)
                has_depth = True
        cache.append((truth, camera, intr, h, w, keep, depth_t))
    return cache, sizes, has_depth


def refine(
    model,
    output,
    steps=300,
    additions=10000,
    detail=False,
    *,
    antialias=True,
    depth_weight=0.08,
    prune=True,
):
    """Fit anisotropic Gaussians with 3D/2D antialiasing, depth regularization, D-SSIM, and floater pruning."""
    if steps < 1 or additions < 0:
        raise ValueError("Invalid optimization settings")
    if output.exists():
        raise FileExistsError(output)
    views = json.loads((model / "poses.json").read_text())["views"]
    params, unit, base = parameters(model / "splats.ply", views if detail else None)
    view_cache, sizes, has_depth = _load_view_cache(model, views)
    use_depth = has_depth and depth_weight > 0.0

    filter_3d = compute_filter_3d(base, views, sizes) if antialias else None
    rng = np.random.default_rng(42)
    generator = torch.Generator(device="cuda").manual_seed(42)

    def optimizer():
        return torch.optim.Adam(
            [
                dict(params=[v.requires_grad_()], lr=lr)
                for v, lr in zip(params, [0.009, 0.006, 0.012, 0.03, 0.018])
            ]
        )

    opt = optimizer()
    score = torch.zeros_like(base[:, 0])
    prune_step = max(2, int(steps * 0.35)) if prune and steps >= 8 else -1
    densify_step = steps // 2 if additions and steps >= 4 else -1

    for step in range(steps):
        if step % len(views) == 0:
            order = rng.permutation(len(views))
        truth, camera, intr, h, w, keep, depth_gt = view_cache[int(order[step % len(views)])]

        opt.zero_grad()
        if use_depth and depth_gt is not None:
            pred, pred_depth, accum_alpha = render(
                params,
                unit,
                base,
                camera,
                intr,
                h,
                w,
                antialias=antialias,
                filter_3d=filter_3d,
                return_depth=True,
            )
        else:
            pred = render(
                params,
                unit,
                base,
                camera,
                intr,
                h,
                w,
                antialias=antialias,
                filter_3d=filter_3d,
                return_depth=False,
            )
            pred_depth = accum_alpha = None

        if keep is not None:
            pred_eval = torch.where(keep[:, :, None], pred, truth)
        else:
            pred_eval = pred

        # Core photometric loss: Charbonnier L1 + D-SSIM (preserves detail while suppressing speckle)
        l1_loss = ((pred_eval - truth).square() + 0.00006).sqrt().mean()
        ssim_l = _ssim_loss(pred_eval, truth)
        loss = 0.80 * l1_loss + 0.20 * ssim_l

        # Edge-aware gradient consistency
        for axis in (0, 1):
            grad = pred_eval.diff(dim=axis)
            ref = truth.diff(dim=axis)
            loss = (
                loss
                + 0.08 * (grad - ref).abs().mean()
                + 0.08 * (grad.abs() * torch.exp(-25.0 * ref.abs())).mean()
            )

        # Depth-regularized training: inverse-depth Huber loss suppresses foreground floaters
        if use_depth and depth_gt is not None and pred_depth is not None:
            valid_d = (depth_gt > 0.05) & (accum_alpha.detach() > 0.30)
            if keep is not None:
                valid_d = valid_d & keep
            if valid_d.any():
                d_norm = (
                    pred_depth[valid_d] / accum_alpha[valid_d].detach().clamp_min(0.10)
                ).clamp_min(0.05)
                inv_pred = 1.0 / d_norm
                inv_gt = 1.0 / depth_gt[valid_d].clamp_min(0.05)
                # Decay depth regularization from 1.0x -> 0.2x across training
                decay = 0.20 + 0.80 * float(np.exp(-2.5 * step / max(steps, 1)))
                loss = loss + (depth_weight * decay) * F.smooth_l1_loss(inv_pred, inv_gt, beta=0.05)

        # Gentle anisotropy & scale regularization to suppress needle/spiky aliasing splats
        if antialias:
            s_clamped = params[2].clamp(-3, 2)
            aniso = (s_clamped.max(dim=1).values - s_clamped.min(dim=1).values - 2.1).clamp_min(0.0)
            loss = loss + 0.002 * aniso.square().mean()

        loss.backward()
        with torch.no_grad():
            score += params[0].grad.norm(dim=1)
            opt.step()

            # Prune transparent & depth-contradicted foreground floaters
            if step == prune_step:
                pts_now = base + params[0] * unit
                keep_g = params[4][:, 0].sigmoid() > 0.015
                if has_depth:
                    dw = depth_weights(model, views, pts_now.cpu().numpy())
                    keep_g = keep_g & (torch.as_tensor(dw, device="cuda") > 0.5)
                if keep_g.sum() >= 32 and (~keep_g).any():
                    base = base[keep_g].contiguous()
                    unit = unit[keep_g].contiguous()
                    params = [v[keep_g].contiguous().detach() for v in params]
                    score = score[keep_g].contiguous()
                    if antialias:
                        filter_3d = compute_filter_3d(base + params[0] * unit, views, sizes)
                    opt = optimizer()

            # Gradient-driven densification
            if step == densify_step:
                selected = score.topk(min(additions, len(score))).indices
                selected = selected[score[selected] > 0]
                if len(selected):
                    shift = (
                        torch.randn((len(selected), 3), generator=generator, device="cuda") * 0.3
                    )
                    base = torch.cat([base, base[selected] + shift * unit[selected]])
                    unit = torch.cat([unit, unit[selected]])
                    params[2][selected] -= 0.2
                    params = [torch.cat([v, v[selected]]).contiguous().detach() for v in params]
                    score = torch.zeros_like(base[:, 0])
                    if antialias:
                        filter_3d = compute_filter_3d(base + params[0] * unit, views, sizes)
                    opt = optimizer()

    with torch.no_grad():
        delta, rot, scale, rgb, alpha = params
        final_pts = base + delta * unit
        # Final light cleanup of completely invisible dead Gaussians
        alive = alpha[:, 0].sigmoid() > 0.008
        if prune and alive.sum() >= 32 and (~alive).any():
            final_pts = final_pts[alive]
            rgb = rgb[alive]
            alpha = alpha[alive]
            unit = unit[alive]
            scale = scale[alive]
            rot = rot[alive]
        values = torch.cat(
            [
                final_pts,
                torch.zeros_like(final_pts),
                (rgb.sigmoid() - 0.5) / 0.28209479,
                alpha,
                unit.log() + scale.clamp(-3, 2),
                F.normalize(rot),
            ],
            1,
        )
        output.parent.mkdir(exist_ok=True, parents=True)
        ply.save(output, values.cpu().numpy())
