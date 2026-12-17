# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Joint optimisation of smooth log depth corrections across time and rig faces."""

import cv2
import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve

L = 6


def weights(i, x, y, w, h):
    u = x * (L - 1) / (w - 1)
    v = y * (L - 1) / (h - 1)
    a = np.minimum(u.astype(int), L - 2)
    b = np.minimum(v.astype(int), L - 2)
    u -= a
    v -= b
    return (i * L * L + b * L + a)[:, None] + [0, 1, L, L + 1], np.stack(
        [(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], 1
    )


def adjust(depth, valid, mat, center, K, iterations=10):
    """Correct aligned per-face depth fields. Inputs use a common world scale."""
    D = np.asarray(depth, dtype=float)
    count, h, w = D.shape
    if count % 6 or count < 12 or min(h, w) < 2 or iterations < 1:
        raise ValueError("Invalid depth stack or iteration count")
    N = count // 6
    idx = np.arange(count)
    Y, X = np.indices((h, w))
    rays = np.stack([X, Y, np.ones_like(X)], axis=-1) @ np.linalg.inv(K).T
    n = count * L * L
    mask = np.asarray(valid, dtype=bool) & np.isfinite(D) & (D > 0)
    ids = np.arange(n).reshape(count, L, L)
    links = np.concatenate(
        [
            np.stack([ids[:, :-1].ravel(), ids[:, 1:].ravel()], 1),
            np.stack([ids[:, :, :-1].ravel(), ids[:, :, 1:].ravel()], 1),
        ]
    )
    G = coo_matrix(
        (np.tile([1.0, -1.0], len(links)), (np.arange(len(links)).repeat(2), links.ravel())),
        shape=(len(links), n),
    ).tocsr()
    prior = 2 * eye(n) + 12 * G.T @ G
    z = D.copy()
    par = np.zeros(n)
    for iteration in range(iterations):
        step = iteration % 6
        rows = []
        targets = []
        coef = []
        pairs = np.zeros((6, 6), int)
        for i in idx:
            y, x = np.where(mask[i] & (X % 6 == step) & (Y % 6 == step))
            ray = rays[y, x] @ mat[i]
            for j in idx[(abs(idx % N - i % N) <= 1) & (idx != i)]:
                direction = ray @ mat[j].T
                q = (direction * z[i, y, x, None] + (center[i] - center[j]) @ mat[j].T) @ K.T
                u, v = np.rint(q[:, :2] / np.maximum(0.01, q[:, 2:])).astype(int).T
                k = np.where((q[:, 2] > 0.2) & (u >= 0) & (u < w) & (v >= 0) & (v < h))[0]
                k = k[mask[j, v[k], u[k]]]
                if not len(k):
                    continue
                r = np.log(q[k, 2] / z[j, v[k], u[k]])
                keep = abs(r) < 0.38
                k = k[keep]
                r = r[keep]
                if not len(k):
                    continue
                a, wa = weights(i, x[k], y[k], w, h)
                b, wb = weights(j, u[k], v[k], w, h)
                deriv = direction[k, 2] * z[i, y[k], x[k]] / q[k, 2]
                robust = (1 + (r / 0.065) ** 2) ** (-0.25)
                rows.append(np.c_[a, b])
                targets.append(-r * robust)
                coef.append(np.c_[wa * deriv[:, None], -wb] * robust[:, None])
                pairs[i // N, j // N] += len(k)
        if not targets:
            continue
        b = np.concatenate(targets)
        J = coo_matrix(
            (np.vstack(coef).ravel(), (np.arange(len(b)).repeat(8), np.vstack(rows).ravel())),
            shape=(len(b), n),
        ).tocsr()
        par = np.clip(par + 0.8 * spsolve(J.T @ J + prior, J.T @ b - prior @ par), -0.32, 0.32)
        for i in idx:
            grid = par.reshape(count, L, L)[i]
            z[i] = D[i] * np.exp(
                cv2.remap(
                    grid,
                    (X * (L - 1) / (w - 1)).astype("f"),
                    (Y * (L - 1) / (h - 1)).astype("f"),
                    cv2.INTER_LINEAR,
                )
            )
        print(step, len(b), pairs.sum(1), np.median(abs(par)), flush=True)
    return z, par.reshape(count, L, L), pairs
