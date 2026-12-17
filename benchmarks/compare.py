# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Compare identical workloads with and without optional native acceleration."""

import sys
import tracemalloc
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from drone3d import backend
from drone3d.denoising.geometry import filter_views
from drone3d.multiview.projection import project
from drone3d.reconstruction.photogrammetry import update_plane


def measure(name, fn, gpu=False):
    native = backend.cpu
    enabled = backend.enabled
    if gpu:
        import torch
    try:
        outputs = []
        for active in (False, True):
            backend.cpu = native if active else None
            backend.enabled = active
            result = fn()
            outputs.append([v.cpu().numpy() if gpu else v.copy() for v in result])
            del result
            if gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                fn()
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - base
            else:
                tracemalloc.start()
                fn()
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
            times = []
            for _ in range(15):
                start = perf_counter()
                fn()
                if gpu:
                    torch.cuda.synchronize()
                times.append(1000 * (perf_counter() - start))
            print(
                name,
                "native" if active else "reference",
                f"{median(times):.3f} ms {peak / 2**20:.3f} MiB",
            )
        for a, b in zip(*outputs, strict=True):
            np.testing.assert_array_equal(a, b)
    finally:
        backend.cpu = native
        backend.enabled = enabled


def main():
    if backend.cpu is None:
        raise SystemExit("Build the native extension first")
    rng = np.random.default_rng(32)
    shape = (540, 960)
    costs = rng.integers(256, size=(3, *shape), dtype="u1")
    best = np.empty(shape, "f")
    depth = np.empty_like(best)

    def sweep():
        best.fill(125)
        depth.fill(1)
        update_plane(costs, best, depth, 2)
        return best, depth

    measure("depth", sweep)
    n = 100000
    batch = (0, np.empty((n, 0)), rng.random(n) + 1, rng.random((n, 12)), rng.random((n, 12)))
    measure("filter", lambda: (filter_views(batch)[0],))
    pts = rng.uniform([0, 0, 1], [960, 540, 2], (n, 3)).astype("f")
    ids = np.arange(n, dtype="int64")
    mask = rng.random(shape) < 0.01
    scene = SimpleNamespace(
        views=range(3),
        M=np.eye(4)[None, :3],
        K=np.eye(3),
        rgb=np.zeros((3, *shape, 3), "u1"),
        labels=np.zeros((3, *shape), "u1"),
    )
    measure("projection", lambda: project(0, mask, scene, lambda j: (pts, ids)))
    if "--cuda" in sys.argv:
        import torch

        from drone3d.gaussians.cuda_backend import tile_bounds

        torch.manual_seed(32)
        p = torch.rand(50000, 9, device="cuda") * 640 - 40
        r = torch.rand(len(p), device="cuda") * 24
        measure("tiles", lambda: tile_bounds(p, r, 80, 60), True)


if __name__ == "__main__":
    main()
