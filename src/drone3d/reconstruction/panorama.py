# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Sample one virtual pinhole view per timestamp for streaming pose estimation."""

import json

import cv2
import numpy as np


def project(frame, yaw=0, size=518, fov=90):
    h, w = frame.shape[:2]
    if abs(w / h - 2) > 0.03:
        raise ValueError("Expected a stitched monoscopic equirectangular 2:1 video")
    f = size / (2 * np.tan(np.deg2rad(fov / 2)))
    y, x = (np.mgrid[:size, :size] - (size - 1) / 2) / f
    lon = np.arctan(x) + np.deg2rad(yaw)
    lat = np.arctan2(y, np.sqrt(1 + x * x))
    return cv2.remap(
        frame,
        ((lon / 2 / np.pi + 0.5) * w - 0.5).astype("f"),
        ((lat / np.pi + 0.5) * h - 0.5).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )


def extract(video, out, seconds=0, rate=3, limit=36, yaw=0):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("Unreadable video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < rate <= fps or seconds < 0:
        raise ValueError("Check frame rate and start")
    out.mkdir(parents=True, exist_ok=True)
    start = round(seconds * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    meta = []
    for i in range(round(limit * fps / rate)):
        if not cap.grab():
            break
        if i != round(len(frames) * fps / rate):
            continue
        ok, im = cap.retrieve()
        if not ok:
            break
        f = out / f"{start + i:08d}.png"
        if not cv2.imwrite(str(f), project(im, yaw)):
            raise IOError(f)
        frames.append(f)
        meta.append(dict(frame=start + i, seconds=(start + i) / fps, yaw=yaw, fov=90, file=f.name))
        if len(frames) >= limit:
            break
    cap.release()
    (out / "frames.json").write_text(json.dumps(meta, indent=2))
    if len(frames) < 3:
        raise ValueError("Need at least three frames with translation")
    return frames
