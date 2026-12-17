"""Differentiable rendering and adaptive refinement of an existing Gaussian model."""

import json

import cv2
import numpy as np
import torch

from . import ply


def render(parameters, unit, base, camera, intr, h, w):
    from .cuda_backend import Draw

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
    z = q[idx, 2]
    qw, a, b, c = torch.nn.functional.normalize(rot[idx]).unbind(1)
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
    axes = (R @ T) * (unit[idx] * logscale[idx].clamp(-3, 2).exp())[:, None, :]
    J = (
        (axes[:, :2] - uv[idx, :, None] * axes[:, 2:])
        * intr.diagonal()[:2, None]
        / z[:, None, None]
    )
    A = (J[:, 0] ** 2).sum(1) + 0.16
    B = (J[:, 0] * J[:, 1]).sum(1)
    D = (J[:, 1] ** 2).sum(1) + 0.16
    det = (A * D - B**2).clamp_min(0.0001)
    conic = torch.stack([D, -B, A], 1) / det[:, None]
    params = torch.cat(
        [pixel[idx], conic, alpha[idx].sigmoid().clamp(0.001, 0.995), rgb[idx].sigmoid()], 1
    )
    pred = Draw.apply(
        params, z.detach(), (3.2 * torch.maximum(A, D).sqrt()).clamp_max(max(h, w)).detach(), h, w
    )
    return pred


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


def refine(model, output, steps=300, additions=10000, detail=False):
    """Fit positions, rotations, axes, appearance and opacity with edge-aware smoothing."""
    if steps < 1 or additions < 0:
        raise ValueError("Invalid optimization settings")
    if output.exists():
        raise FileExistsError(output)
    views = json.loads((model / "poses.json").read_text())["views"]
    params, unit, base = parameters(model / "splats.ply", views if detail else None)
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
    for step in range(steps):
        if step % len(views) == 0:
            order = rng.permutation(len(views))
        view = views[int(order[step % len(views)])]
        image = cv2.imread(str(model / "scene/images" / view["name"]))
        if image is None:
            raise FileNotFoundError(view["name"])
        h, w = image.shape[:2]
        truth = torch.tensor(image[:, :, ::-1].copy(), device="cuda", dtype=torch.float32) / 255
        camera, intr = [
            torch.tensor(view[key], device="cuda", dtype=torch.float32)
            for key in ("world_to_camera", "K")
        ]
        opt.zero_grad()
        pred = render(params, unit, base, camera, intr, h, w)
        if "mask" in view:
            keep = torch.tensor(cv2.imread(str(model / view["mask"]), 0) == 0, device="cuda")
            pred = torch.where(keep[:, :, None], pred, truth)
        loss = ((pred - truth).square() + 0.00006).sqrt().mean()
        for axis in (0, 1):
            grad = pred.diff(dim=axis)
            ref = truth.diff(dim=axis)
            loss = (
                loss
                + 0.12 * (grad - ref).abs().mean()
                + 0.18 * (grad.abs() * torch.exp(-25 * ref.abs())).mean()
            )
        loss.backward()
        with torch.no_grad():
            score += params[0].grad.norm(dim=1)
            opt.step()
            if step == steps // 2 and additions and steps >= 4:
                selected = score.topk(min(additions, len(score))).indices
                selected = selected[score[selected] > 0]
                shift = torch.randn((len(selected), 3), generator=generator, device="cuda") * 0.3
                base = torch.cat([base, base[selected] + shift * unit[selected]])
                unit = torch.cat([unit, unit[selected]])
                params[2][selected] -= 0.2
                params = [torch.cat([v, v[selected]]) for v in params]
                score = torch.zeros_like(base[:, 0])
                opt = optimizer()
    with torch.no_grad():
        delta, rot, scale, rgb, alpha = params
        values = torch.cat(
            [
                base + delta * unit,
                torch.zeros_like(base),
                (rgb.sigmoid() - 0.5) / 0.28209479,
                alpha,
                unit.log() + scale.clamp(-3, 2),
                torch.nn.functional.normalize(rot),
            ],
            1,
        )
        output.parent.mkdir(exist_ok=True, parents=True)
        ply.save(output, values.cpu().numpy())
