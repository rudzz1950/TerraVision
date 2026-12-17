# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from drone3d import backend
from drone3d.denoising.geometry import filter_views
from drone3d.multiview.projection import project
from drone3d.reconstruction.photogrammetry import update_plane


@pytest.fixture
def native():
    return pytest.importorskip("drone3d._native")


def test_depth_ties_and_overflow(native, monkeypatch):
    costs = np.array([[[255, 1, 4]], [[255, 3, 3]], [[255, 9, 2]]], dtype="u1")
    for impl in (None, native):
        monkeypatch.setattr(backend, "cpu", impl)
        best = np.array([[np.inf, 2, 3]], dtype="f")
        depth = np.zeros_like(best)
        update_plane(costs, best, depth, 7)
        np.testing.assert_array_equal(best, [[255, 2, 2.5]])
        np.testing.assert_array_equal(depth, [[7, 0, 7]])


def test_filter_boundaries(native, monkeypatch):
    err = np.array([[0.03, np.nan], [np.inf, 0], [0, 0]])
    batch = (
        1,
        np.zeros((3, 7)),
        np.array([2.0, 2.0, 2.0]),
        err,
        np.array([[3.0, 1.0], [2.0, 4.0], [0.0, 0.0]]),
    )
    monkeypatch.setattr(backend, "cpu", None)
    ref = filter_views(batch)
    monkeypatch.setattr(backend, "cpu", native)
    keep, stats = filter_views(batch)
    np.testing.assert_array_equal(keep, ref[0])
    assert stats == ref[1]


def test_projection_collisions(native, monkeypatch):
    scene = SimpleNamespace(
        views=range(3),
        M=np.eye(4)[None, :3],
        K=np.eye(3),
        rgb=np.zeros((3, 3, 4, 3), "u1"),
        labels=np.zeros((3, 3, 4), "u1"),
    )
    points = np.array(
        [[1, 1, 1], [2, 2, 2], [1, 1, 1], [0, 0, -1], [np.nan, 0, 1], [3.8, 2, 1]], "f"
    )

    def run():
        return project(0, np.ones((3, 4), bool), scene, lambda j: (points, np.arange(len(points))))

    monkeypatch.setattr(backend, "cpu", None)
    ref = run()
    monkeypatch.setattr(backend, "cpu", native)
    for actual, expected in zip(run(), ref, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert ref[0][1, 1] == 14


def test_invalid_shape(native):
    with pytest.raises(ValueError):
        native.support(np.zeros((1, 2)), np.zeros((2, 1)), 0.03, 3)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows CUDA backend")
def test_cuda_bounds_and_gradients(monkeypatch):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from drone3d.gaussians.cuda_backend import Draw, tile_bounds

    results = []
    for active in (False, True):
        monkeypatch.setattr(backend, "enabled", active)
        p = torch.tensor(
            [
                [4.1, 4.2, 1.0, 0.0, 1.0, 0.5, 1.0, 0.0, 0.0],
                [8.0, -1.0, 1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0],
            ],
            device="cuda",
            requires_grad=True,
        )
        z = p.new_tensor([1, 2])
        r = p.new_tensor([6, 8])
        bounds = tile_bounds(p, r, 2, 2)
        image = Draw.apply(p, z, r, 12, 12)
        image[4, 4].sum().backward()
        results.append((*bounds, image, p.grad))
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
