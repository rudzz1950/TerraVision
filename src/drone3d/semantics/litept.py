# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Sparse 3D point cloud backbone inference. One scene tile per forward pass."""

import hashlib
import itertools
from pathlib import Path

import torch as t
import torch.nn.functional as F

SHA = "d757ad0b8591f85fda6cf26f0f78598693b575245756f53aa755bdb52c6f0ce1"


def keys(g):
    return (g[:, 0].long() * 65536 + g[:, 1]) * 65536 + g[:, 2]


def neighbors(g, size):
    # Nonnegative XYZ with room on each side to prevent row wrapping.
    assert g.min() >= 0 and g.max() < 65530
    base = keys(g + 3)
    sortedkeys, ids = base.sort()
    for idx, delta in enumerate(itertools.product(range(-size // 2 + 1, size // 2 + 1), repeat=3)):
        q = base + (delta[0] * 65536 + delta[1]) * 65536 + delta[2]
        loc = t.searchsorted(sortedkeys, q).clamp_max(len(g) - 1)
        dst = t.where(sortedkeys[loc] == q)[0]
        if len(dst):
            yield idx, dst, ids[loc[dst]]


def subm(x, w, b, pairs):
    kernel = w.flatten(1, 3).transpose(0, 1).contiguous()
    y = x.new_zeros(len(x), w.size(0))
    for idx, dst, src in pairs:
        y.index_add_(0, dst, F.linear(x[src], kernel[idx]))
    if b is not None:
        y += b
    return y


def rope(x, pos):
    a = pos.float()[:, :, None] * (100 ** (-t.arange(3, device=x.device) / 3))
    a = t.cat([a, a], -1)[:, None, :, :]
    q = x.float().reshape(len(pos), -1, 3, 6)
    rot = t.cat((-q[..., 3:], q[..., :3]), -1)
    return (q * a.cos() + rot * a.sin()).flatten(2).to(x.dtype)


def attention(qkv, g, order):
    n = len(g)
    size = min(n, 1024)
    inv = order.argsort()
    if n % size:
        order = t.cat([order, order[n - size : n - n % size]])
    q, k, v = qkv[order].half().reshape(len(order), 3, -1, 18).unbind(1)
    pos = g[order]

    def split(x):
        return x.reshape(-1, size, x.size(1), 18).transpose(1, 2).float()

    out = F.scaled_dot_product_attention(split(rope(q, pos)), split(rope(k, pos)), split(v))
    return out.transpose(1, 2).reshape(len(order), -1)[inv].half().float()


class LitePT:
    def __init__(self, checkpoint, device=None):
        self.device = device or ("cuda" if t.cuda.is_available() else "cpu")
        path = Path(checkpoint)
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
            raise ValueError("Invalid checkpoint")
        state = t.load(path, map_location="cpu", weights_only=True)["state_dict"]
        self.sd = {k.removeprefix("backbone."): v.to(self.device) for k, v in state.items()}
        assert len(self.sd) == 372

    @t.inference_mode()
    def __call__(self, grid, xyz, rgb, return_features=False):
        from serialization import encode

        sd = self.sd

        def linear(x, s):
            return F.linear(x, sd[s + ".weight"], sd[s + ".bias"])

        def ln(x, s):
            return F.layer_norm(x, (x.size(1),), sd[s + ".weight"], sd[s + ".bias"])

        def bn(x, s):
            return F.gelu(
                F.batch_norm(
                    x,
                    sd[s + ".running_mean"],
                    sd[s + ".running_var"],
                    sd[s + ".weight"],
                    sd[s + ".bias"],
                    eps=0.001,
                )
            )

        g = t.as_tensor(grid, device=self.device, dtype=t.long)
        coord = t.as_tensor(xyz, device=self.device, dtype=t.float32)
        color = t.as_tensor(rgb, device=self.device, dtype=t.float32) / 255
        feat = t.cat([coord * 0.01, color, sd["strength_mask_value"].expand(len(g), 1)], 1)
        x = bn(
            subm(feat, sd["embedding.stem.conv.weight"], None, neighbors(g, 5)),
            "embedding.stem.norm",
        )
        stack = []
        for stage, depth in enumerate((3, 3, 3, 12, 3)):
            prefix = f"enc.enc{stage}."
            if stage:
                coarse = g // 3
                _, inv = t.unique(keys(coarse), return_inverse=True)
                g = coarse[t.argsort(inv)[t.bincount(inv).cumsum(0) - 1]]
                stack.append((x, inv))
                x = linear(x, prefix + "down.proj")
                out = x.new_full((len(g), x.size(1)), -t.inf)
                out.scatter_reduce_(0, inv[:, None].expand_as(x), x, "amax")
                x = bn(out, prefix + "down.norm.0")
                del out
            if stage < 3:
                pairs = list(neighbors(g, 3))
            else:
                bits = int(g.max() + 1).bit_length()
                orders = [
                    encode(g, depth=bits, order=o).argsort()
                    for o in ("z", "z-trans", "hilbert", "hilbert-trans")
                ]
            for block in range(depth):
                s = prefix + f"block{block}."
                if stage < 3:
                    y = subm(x, sd[s + "conv.0.weight"], sd[s + "conv.0.bias"], pairs)
                    x = x + ln(linear(y, s + "conv.1"), s + "conv.2")
                    del y
                else:
                    x = ln(x, s + "norm0.0")
                    qkv = linear(ln(x, s + "norm1.0"), s + "attn.qkv")
                    x = x + linear(attention(qkv, g, orders[block % 4]), s + "attn.proj")
                    x = x + linear(
                        F.gelu(linear(ln(x, s + "norm2.0"), s + "mlp.0.fc1")), s + "mlp.0.fc2"
                    )
            if stage < 3:
                del pairs
        for stage in reversed(range(4)):
            skip, inv = stack.pop()
            s = f"dec.dec{stage}.up."
            x = (
                bn(linear(skip, s + "proj_skip.0"), s + "proj_skip.1")
                + bn(linear(x, s + "proj.0"), s + "proj.1")[inv]
            )
        if return_features:
            return x.cpu().numpy()
        scores = linear(x, "seg_heads.segment")
        if not t.isfinite(scores).all():
            raise RuntimeError("Nonfinite logits")
        return scores.softmax(1).cpu().numpy()
