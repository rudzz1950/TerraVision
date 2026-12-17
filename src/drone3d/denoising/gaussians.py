# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import numpy as np

from .geometry import project


def fit(a, im, D, E, K, masks, views, steps):
    """Optimize appearance, radius and opacity with fixed-center Gaussian compositing."""
    import torch as t

    device = "cuda" if t.cuda.is_available() else "cpu"

    def tensor(x):
        return t.as_tensor(x, device=device, dtype=t.float32)

    base = tensor(a[:, 3:6] / 255)
    logits = t.logit(base, eps=0.002).requires_grad_()
    width = t.zeros(len(a), device=device, requires_grad=True)
    opacity = t.full_like(width, 1.8, requires_grad=True)
    optimizer = t.optim.Adam([logits, width, opacity], lr=0.019)
    h, w = D.shape[1:]
    offsets = np.indices((7, 7)).reshape(2, -1).T - 3
    cache = []
    for j in views:
        uv, z = project(a[:, :3], E[j], K[j])
        xy = np.rint(uv).astype(int)
        x, y = xy.T
        valid = np.where((x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0))[0]
        valid = valid[
            masks[j, y[valid], x[valid]] & (np.abs(D[j, y[valid], x[valid]] / z[valid] - 1) < 0.04)
        ]
        if not len(valid):
            continue
        # Sort by pixel then depth. Use exclusive cumulative log transmittance for alpha blending.
        pix = xy[valid, None, :] + offsets
        u, v = pix.transpose(2, 0, 1)
        rows, cols = np.where((u >= 0) & (u < w) & (v >= 0) & (v < h))
        idx = valid[rows]
        pixels = v[rows, cols] * w + u[rows, cols]
        order = np.lexsort((z[idx], pixels))
        pixels = pixels[order]
        idx = idx[order]
        p, first, group = np.unique(pixels, return_index=True, return_inverse=True)
        delta = ((uv[idx] - pix[rows[order], cols[order]]) ** 2).sum(1)

        def ids(x):
            return t.as_tensor(x, device=device, dtype=t.long)

        # Only supervise valid architecture. Reserve a fixed subset of pixels for diagnostics.
        region = masks[j].ravel()[p]
        test = region & (((p * 37 + j * 13) % 17) == 0)
        cache.append(
            (
                ids(idx),
                ids(group),
                ids(first),
                tensor(delta),
                tensor(a[:, 6] * K[j, 0, 0] / np.maximum(z, 1e-6)),
                tensor(im[j].reshape(-1, 3)[p] / 255),
                ids(np.where(region & ~test)[0]),
                ids(np.where(test)[0]),
            )
        )
    if not cache:
        raise ValueError("No visible points")

    def render(batch):
        idx, group, first, delta, factor, target, train, test = batch
        sigma = 0.72 * t.exp(width.clamp(-0.65, 0.56)) * factor
        alpha = opacity.sigmoid()[idx] * t.exp(-0.5 * delta / (sigma.square()[idx] + 0.16))
        log = t.log1p(-alpha.clamp_max(0.997))
        # FP64 prefix prevents cancellation in long cumulative sums.
        pre = t.cat([log.new_zeros(1, dtype=t.float64), t.cumsum(log, 0, dtype=t.float64)[:-1]])
        weight = alpha * t.exp((pre - pre[first][group]).float())
        result = t.zeros_like(target).index_add_(0, group, weight[:, None] * logits.sigmoid()[idx])
        return result - target

    def score():
        with t.no_grad():
            return float(
                np.mean([render(b)[b[-1]].square().mean().item() for b in cache if len(b[-1])])
            )

    initial = score()
    for it in range(steps):
        optimizer.zero_grad()
        b = cache[it % len(cache)]
        diff = render(b)[b[-2]]
        loss = (
            diff.abs().mean()
            + 0.05 * width.square().mean()
            + 0.85 * (logits.sigmoid() - base).square().mean()
            + 0.007 * (opacity - 1.8).square().mean()
        )
        loss.backward()
        optimizer.step()
        with t.no_grad():
            width.clamp_(-0.18, 0.25)
            opacity.clamp_(0.9, 2.7)
            logits.copy_(t.logit(logits.sigmoid().clamp(base - 0.04, base + 0.04), eps=0.002))
    final = score()
    print("Optimization", device, initial, final, flush=True)
    if not np.isfinite(final) or final > initial:
        return (
            a[:, 3:6] / 255,
            0.72 * a[:, 6],
            np.full(len(a), 1.8),
            dict(initial=initial, final=final, accepted=False),
        )
    return (
        logits.detach().sigmoid().cpu().numpy(),
        0.72 * a[:, 6] * np.exp(width.detach().clamp(-0.65, 0.56).cpu().numpy()),
        opacity.detach().cpu().numpy(),
        dict(initial=initial, final=final, accepted=True, views=len(cache), steps=steps),
    )


def export(path, a, rgb, radius, opacity):
    rec = np.zeros((len(a), 17), "<f4")
    rec[:, :3] = a[:, :3]
    rec[:, 6:9] = (rgb - 0.5) / 0.28209479
    rec[:, 9] = opacity
    rec[:, 10:13] = np.log(radius[:, None])
    rec[:, 13] = 1
    if not np.isfinite(rec).all():
        raise ValueError("Invalid Gaussian")
    fields = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
    with path.open("wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\nelement vertex "
                + str(len(a))
                + "\n"
                + "".join("property float " + k + "\n" for k in fields.split())
                + "end_header\n"
            ).encode()
        )
        rec.tofile(f)
