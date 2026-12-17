# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import unittest

import torch as t
import torch.nn.functional as F

from drone3d.semantics.litept import attention, neighbors, subm


class Tests(unittest.TestCase):
    def test_sparse(self):
        t.manual_seed(11)
        g = t.nonzero(t.rand(7, 6, 5) < 0.3)
        x = t.randn(len(g), 3)
        dense = t.zeros((7, 6, 5, 3))
        dense[tuple(g.T)] = x
        for s in [3, 5]:
            w = t.randn(4, s, s, s, 3)
            b = t.randn(4)
            ref = F.conv3d(
                dense.permute(3, 0, 1, 2)[None], w.permute(0, 4, 1, 2, 3), b, padding=s // 2
            )
            want = ref[0].permute(1, 2, 3, 0)[tuple(g.T)]
            t.testing.assert_close(subm(x, w, b, neighbors(g, s)), want, atol=1e-5, rtol=1e-5)

    def test_attention(self):
        t.manual_seed(7)
        grid = t.randint(0, 40, (21, 3))
        x = t.randn(21, 3 * 36)
        q, k, v = x.half().reshape(21, 3, 2, 18).unbind(1)

        def rotate(a):
            parts = []
            for axis, b in enumerate(a.float().chunk(3, dim=-1)):
                theta = grid[:, axis, None, None] * 100 ** (-t.arange(0, 6, 2) / 6)
                left, r = b.chunk(2, dim=-1)
                parts.append(
                    t.cat(
                        [
                            left * theta.cos() - r * theta.sin(),
                            left * theta.sin() + r * theta.cos(),
                        ],
                        dim=-1,
                    )
                )
            return t.cat(parts, dim=-1).half().float().transpose(0, 1)

        att = (rotate(q) @ rotate(k).transpose(1, 2) / 18**0.5).softmax(-1)
        expected = (att @ v.float().transpose(0, 1)).transpose(0, 1).reshape(21, 36)
        t.testing.assert_close(attention(x, grid, t.randperm(21)), expected, atol=0.001, rtol=0.001)
