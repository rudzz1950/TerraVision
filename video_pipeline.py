"""Create a self-contained reconstruction from one continuous, fixed-lens clip."""
import argparse
from pathlib import Path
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
                frame = cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(folder / f"{i:05}.jpg"), frame):
                raise IOError("Cannot save keyframe")
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--fps", type=float, default=2)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    if args.output.exists() or args.steps < 1:
        parser.error("Use a new output directory and a positive training step count")
    from main import reconstruct
    from splat import train
    import json
    import numpy as np
    frames = args.output / "frames"
    model = args.output / "model"
    extract(args.video, frames, args.seconds, args.fps)
    reconstruct(frames, model, None, 384)
    views = json.loads((model / "poses.json").read_text())["views"]
    train(model, args.steps, previews=range(len(views)), enhanced=True)
    with (model / "splats.ply").open("rb") as stream:
        header, binary = stream.read().split(b"end_header\n", 1)
    values = np.frombuffer(binary, "<f4").reshape(-1, 17)
    if not len(values) or not np.isfinite(values).all() or f"element vertex {len(values)}\n".encode() not in header:
        raise ValueError("Invalid splat export")
    print(f"Verified {len(values)} splats from {len(views)} registered views")


if __name__ == "__main__":
    main()
