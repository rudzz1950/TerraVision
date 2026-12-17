# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Render a registered camera path with 3D/2D antialiasing and optional motion-compensated smoothing."""

import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .temporal import GuidedPair, combine, depth_weights


def render_path(
    model,
    checkpoint,
    output,
    fps=30,
    sample_rate=3,
    smooth=False,
    clean=False,
    guided=False,
    antialias=True,
):
    from .cuda_backend import torch
    from .ellipsoids import compute_filter_3d, parameters, render

    if output.exists():
        raise FileExistsError(output)
    if not 0 < sample_rate <= fps:
        raise ValueError("Choose a positive sample rate no higher than output fps")
    views = sorted(json.loads((model / "poses.json").read_text())["views"], key=lambda v: v["name"])
    if len(views) < 2:
        raise ValueError("At least two registered views are required")
    if guided and any("mask" in v for v in views):
        raise ValueError("Guided playback requires unmasked source frames")
    matrices = np.array([v["world_to_camera"] for v in views])
    intrinsic = np.array([v["K"] for v in views])
    if not np.allclose(intrinsic, intrinsic[0]):
        raise ValueError("A single calibrated lens is required")
    im = cv2.imread(str(model / "scene/images" / views[0]["name"]))
    h, w = im.shape[:2]
    ts = np.arange(len(views))
    rotations = Rotation.from_matrix(matrices[:, :, :3])
    centers = rotations.inv().apply(-matrices[:, :, 3])
    times = np.minimum(np.arange(round(len(views) * fps / sample_rate)) * sample_rate / fps, ts[-1])
    r = Slerp(ts, rotations)(times).as_matrix()
    c = np.stack([np.interp(times, ts, axis) for axis in centers.T], axis=1)
    cameras = torch.tensor(
        np.concatenate((r, -r @ c[:, :, None]), axis=2), device="cuda", dtype=torch.float32
    )
    lens = torch.tensor(intrinsic[0], device="cuda", dtype=torch.float32)
    args = parameters(checkpoint)
    params, unit, base = args
    filter_3d = compute_filter_3d(base, views, [(h, w)] * len(views)) if antialias else None
    if clean:
        weights = depth_weights(model, views, base.cpu().numpy())
        print("Depth conflicts:", int((weights < 1).sum()))
        alpha = params[-1]
        params[-1] = torch.logit(alpha.sigmoid() * alpha.new_tensor(weights[:, None]), eps=1e-6)
    output.parent.mkdir(exist_ok=True, parents=True)
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w - w % 2, h - h % 2)
    )
    if not writer.isOpened():
        raise IOError(f"Could not open {output}")
    previous = None
    pair_index = -1
    try:
        with torch.no_grad():
            for camera, time in zip(cameras, times):
                img = render(*args, camera, lens, h, w, antialias=antialias, filter_3d=filter_3d)
                frame = (img * 255).clamp(0, 255).byte().cpu().numpy()[:, :, ::-1].copy()
                if clean:
                    frame = cv2.bilateralFilter(frame, 7, 28, 2.2)
                if (smooth or clean) and previous is not None:
                    frame = combine(frame, previous)
                previous = frame
                if guided:
                    index = min(int(time), len(views) - 2)
                    if index != pair_index:
                        sources = [
                            cv2.imread(str(model / "scene/images" / v["name"]))
                            for v in views[index : index + 2]
                        ]
                        if any(s is None or s.shape != frame.shape for s in sources):
                            raise ValueError("Expected matching registered images")
                        pair = GuidedPair(*sources)
                        pair_index = index
                    frame = pair.blend(frame, float(time - index))
                writer.write(frame[: h - h % 2, : w - w % 2])
    finally:
        writer.release()
    return len(times)
