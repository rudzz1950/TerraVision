# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Create a self-contained reconstruction from one continuous, fixed-lens clip."""

import cv2


def extract(video, folder, seconds, rate, width=800):
    if not (seconds > 0 and rate > 0 and seconds * rate >= 3):
        raise ValueError("Choose at least three samples")
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not 0 < rate <= fps or seconds * fps > count + 0.5:
            raise ValueError("Check input video, duration and sampling rate")
        folder.mkdir(parents=True, exist_ok=False)
        current = -1
        for i in range(int(seconds * rate)):
            while current < round(i * fps / rate):
                if not cap.grab():
                    raise IOError("Unexpected end of video")
                current += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise IOError(f"Cannot decode frame {current}")
            h, w = frame.shape[:2]
            if w > width:
                frame = cv2.resize(
                    frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA
                )
            if not cv2.imwrite(str(folder / f"{i:05}.jpg"), frame):
                raise IOError("Cannot save keyframe")
    finally:
        cap.release()
