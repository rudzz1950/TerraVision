# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Rigid six-face bundle adjustment with GPS and cross-face constraints."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def optimize(root, output, enhanced=True):
    """Fit a face-major sequence. Images share the same pinhole calibration."""
    root, output = Path(root), Path(output)
    rot = Rotation.from_euler(
        "xyz",
        [[0, 0, 0], [0, 90, 0], [0, 180, 0], [0, -90, 0], [90, 0, 0], [-90, 0, 0]],
        degrees=True,
    ).as_matrix()
    views = json.loads((root / "poses.json").read_text())["views"]
    M = np.array([v["world_to_camera"] for v in views])
    N = len(views) // 6
    if len(views) != N * 6 or N < 2:
        raise ValueError("Expected at least two captures per face")
    K = np.asarray(views[0]["K"])
    R = M[:N, :, :3]
    C = -np.einsum("nji,nj->ni", R, M[:N, :, 3])
    gps = np.load(root / "registration.npz")["xy"]
    D = (
        np.load(root / "sequence.npz")["depth"][..., 0]
        * np.load(root / "registration.npz")["scale"]
    )

    def rms(a):
        return np.sqrt(np.mean(np.sum(a * a, axis=1)))

    def solve(enhanced=False):
        sift = cv2.SIFT_create(900)
        matcher = cv2.BFMatcher()
        tracks = []
        prev = old = None
        for i, v in enumerate(views):
            im = cv2.imread(str(root / "scene/images" / v["name"]), 0)
            mask = cv2.imread(str(root / v["mask"]), 0)
            keys, desc = sift.detectAndCompute(im, cv2.erode(255 - mask, np.ones((11, 11), "u1")))
            pts = np.array([k.pt for k in keys])
            if i % N and desc is not None and old is not None and len(desc) > 1:
                pairs = [
                    (a.queryIdx, a.trainIdx)
                    for a, b in matcher.knnMatch(old, desc, k=2)
                    if a.distance < 0.74 * b.distance
                ]
                if len(pairs) >= 8:
                    u, w = map(np.array, zip(*pairs))
                    _, ok = cv2.findFundamentalMat(prev[u], pts[w], cv2.FM_RANSAC, 1.2, 0.995)
                    if ok is not None:
                        for j, point_index in np.array(pairs)[ok.ravel() > 0][:50]:
                            tracks.append((i - 1, i, *prev[j], *pts[point_index]))
            prev, old = pts, desc
        if enhanced:
            tracks.extend(extra_tracks())
            from .tracking import flow_tracks

            for face in (2, 5):
                for i in range(N * face, N * face + N - 1):
                    pair = views[i : i + 2]
                    frames = [cv2.imread(str(root / "scene/images" / v["name"]), 0) for v in pair]
                    masks = [cv2.imread(str(root / v["mask"]), 0) == 0 for v in pair]
                    flow = flow_tracks(*frames, *masks)
                    for x, y, u, v in flow[:60]:
                        if np.hypot(x - u, y - v) < 0.7:
                            continue
                        ray = M[i, :, :3].T @ np.linalg.solve(K, [x, y, 1])
                        point = C[i % N] + ray * D[i, round(y), round(x)]
                        q = K @ (M[i + 1, :, :3] @ point + M[i + 1, :, 3])
                        if q[2] > 0.2 and np.linalg.norm(q[:2] / q[2] - [u, v]) < 10:
                            tracks.append((i, i + 1, x, y, u, v))
        if len(tracks) < 20:
            raise ValueError("Insufficient static tracks for bundle adjustment")
        t = np.array(tracks)
        ids = t[:, :2].astype(int)
        uv = t[:, 2:].reshape(-1, 2, 2)
        i = ids[:, 0]
        x, y = np.rint(uv[:, 0]).astype(int).T
        xyz = (
            C[i % N]
            + np.einsum(
                "nji,nj->ni", M[i, :, :3], np.c_[uv[:, 0], np.ones(len(t))] @ np.linalg.inv(K).T
            )
            * D[i, y, x, None]
        )

        def errors(z):
            cam = z[: 6 * N].reshape(N, 6)
            c = cam[:, :3]
            r = Rotation.from_rotvec(cam[:, 3:]).as_matrix() @ R
            m = rot[ids // N].swapaxes(2, 3) @ r[ids % N]
            q = np.einsum("...ij,...j->...i", m, z[6 * N :].reshape(-1, 1, 3) - c[ids % N]) @ K.T
            return q[:, :, :2] / np.maximum(0.2, q[:, :, 2:]) - uv

        z = np.r_[np.c_[C, np.zeros_like(C)].ravel(), xyz.ravel()]
        good = np.linalg.norm(errors(z)[:, 1], axis=1) < 70
        ids, uv, xyz = ids[good], uv[good], xyz[good]
        z = np.r_[z[: 6 * N], xyz.ravel()]
        n = len(ids)
        if n < 20:
            raise ValueError("Too few geometrically consistent tracks")

        def residual(q):
            cam = q[: 6 * N].reshape(N, 6)
            return np.r_[
                errors(q).ravel() / 2,
                ((cam[:, :2] - gps) / (0.95 if enhanced else 1.8)).ravel(),
                ((cam[:, :3] - C) / [1.2, 1.2, 0.3]).ravel(),
                (cam[:, 3:] / 0.07).ravel(),
                ((q[6 * N :] - z[6 * N :]) / 4),
            ]

        J = lil_matrix((len(residual(z)), len(z)), dtype="i1")
        for a in range(n):
            J[4 * a : 4 * a + 4, 6 * N + 3 * a : 6 * N + 3 + 3 * a] = 1
            for b in range(2):
                j = ids[a, b] % N
                J[4 * a + 2 * b : 4 * a + 2 * b + 2, 6 * j : 6 * j + 6] = 1
        for a in range(N):
            for start, size, offset in [
                (4 * n, 2, 0),
                (4 * n + 2 * N, 3, 0),
                (4 * n + 5 * N, 3, 3),
            ]:
                J[
                    start + size * a : start + size * (a + 1),
                    6 * a + offset : 6 * a + offset + size,
                ] = 1
        J[4 * n + 8 * N :, 6 * N :].setdiag(1)
        for k in range(3 * n):
            J[4 * n + 8 * N + k, 6 * N + k] = 1
        res = least_squares(
            residual,
            z,
            jac_sparsity=J.tocsr(),
            loss="soft_l1",
            max_nfev=60,
            x_scale="jac",
            ftol=1e-5,
        )
        cam = res.x[: 6 * N].reshape(N, 6)
        c = cam[:, :3]
        r = Rotation.from_rotvec(cam[:, 3:]).as_matrix() @ R
        stats = dict(
            tracks=n,
            by_face=np.bincount(ids[:, 0] // N, minlength=6).tolist(),
            gps_rmse=[rms(x[:, :2] - gps) for x in [C, c]],
            median_pair_mean_px=[
                np.median(np.linalg.norm(errors(v), axis=2).mean(1)) for v in [z, res.x]
            ],
            evaluations=res.nfev,
            status=res.message,
        )
        print(stats)
        p = output
        p.mkdir(exist_ok=True, parents=True)
        (p / "fit.json").write_text(json.dumps(stats, indent=2))
        np.savez(p / "rig.npz", R=r, C=c, ids=ids, points=res.x[6 * N :].reshape(-1, 3))

    def extra_tracks():
        """Match sparse faces across time, including adjacent directions."""
        sift = cv2.SIFT_create(2500, contrastThreshold=0.008)
        matcher = cv2.BFMatcher(crossCheck=True)
        features = []
        for v in views:
            im = cv2.imread(str(root / "scene/images" / v["name"]), 0)
            mask = cv2.imread(str(root / v["mask"]), 0)
            keys, d = sift.detectAndCompute(
                cv2.equalizeHist(im), cv2.erode(255 - mask, np.ones((7, 7), "u1"))
            )
            features.append((np.array([k.pt for k in keys]), d))
        for i, (uv, d) in enumerate(features):
            if i // N not in (2, 4, 5) or d is None:
                continue
            for j, (xy, e) in enumerate(features):
                if abs(i % N - j % N) != 1 or e is None or (i // N == j // N and i > j):
                    continue
                a, b = divmod(i, N)
                r = rot[a].T @ R[b]
                t = rot[j // N].T @ R[j % N]
                delta = t @ (C[b] - C[j % N])
                for m in sorted(matcher.match(d, e), key=lambda x: x.distance)[:120]:
                    if m.distance > 220:
                        break
                    u = uv[m.queryIdx]
                    w = xy[m.trainIdx]
                    ray = t @ r.T @ np.linalg.solve(K, [*u, 1])
                    line = np.linalg.solve(K.T, np.cross(delta, ray))
                    if abs(line @ [*w, 1]) > 2 * np.linalg.norm(line[:2]):
                        continue
                    x, y = np.rint(u).astype(int)
                    q = K @ (ray * D[i, y, x] + delta)
                    if q[2] > 0.2 and np.linalg.norm(q[:2] / q[2] - w) < 15:
                        yield (i, j, *u, *w)

    solve(enhanced)
    return output / "rig.npz"
