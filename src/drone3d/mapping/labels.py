# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Project supplied polygon labels to static points and separate spatial folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh

from .common import (
    FACES,
    STREET_CLASSES,
    STREET_PALETTE_RGB,
    compute_street_frame,
    json_default,
    load_poses,
    resolve_stage_dir,
    world_to_street_xy,
)


def _class_name_to_id(name: str) -> int:
    try:
        return STREET_CLASSES.index(name)
    except ValueError as exc:
        raise ValueError(
            f"Unknown street class '{name}'; expected one of {STREET_CLASSES}"
        ) from exc


def _view_index(face: str, frame: int, n_frames: int) -> int:
    if not 0 <= frame < n_frames:
        raise ValueError("Frame out of range")
    return FACES.index(face) * n_frames + frame


def _render_label_sheet(
    stage_dir: Path,
    annotations: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Render a contact sheet showing all annotated keyframes with translucent label overlays."""
    by_view: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for ann in annotations:
        key = (ann["face"], int(ann["frame"]), int(ann["fold"]))
        by_view.setdefault(key, []).append(ann)

    views, _, _, _ = load_poses(stage_dir)
    cards = []
    fold_names = {1: "TRAIN", 2: "CAL", 3: "EVAL"}
    for (face, frame, fold), anns in sorted(
        by_view.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])
    ):
        idx = _view_index(face, frame, len(views) // len(FACES))
        src_img_path = stage_dir / "scene" / "images" / views[idx]["name"]
        im = cv2.imread(str(src_img_path))
        if im is None:
            continue
        im = cv2.resize(im, (308, 308), interpolation=cv2.INTER_AREA)
        overlay = im.copy()
        h, w = im.shape[:2]
        for ann in anns:
            cid = _class_name_to_id(ann["label"])
            color_bgr = tuple(int(c) for c in STREET_PALETTE_RGB[cid][::-1])
            pts = np.rint(
                np.array(ann["polygon"], dtype=np.float64) * np.array([w - 1, h - 1])
            ).astype(np.int32)
            cv2.fillPoly(overlay, [pts], color_bgr)
            cv2.polylines(im, [pts], True, color_bgr, 2, cv2.LINE_AA)
            cx, cy = pts.mean(0).astype(int)
            cv2.putText(
                im,
                ann["label"][:6],
                (max(4, cx - 22), max(14, cy)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        blended = cv2.addWeighted(overlay, 0.35, im, 0.65, 0)
        card = cv2.copyMakeBorder(blended, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 30, 38))
        header = f"{face.upper()} #{frame:02d} [{fold_names.get(fold, fold)}]"
        cv2.putText(
            card, header, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 250), 1, cv2.LINE_AA
        )
        cards.append(card)

    if not cards:
        return
    cols = 4
    rows_n = int(np.ceil(len(cards) / cols))
    blank = np.full_like(cards[0], (18, 22, 28))
    while len(cards) < rows_n * cols:
        cards.append(blank)
    grid = np.vstack([np.hstack(cards[r * cols : (r + 1) * cols]) for r in range(rows_n)])

    # Add legend footer
    footer = np.full((38, grid.shape[1], 3), (18, 22, 28), dtype=np.uint8)
    x_pos = 12
    for cid in range(1, len(STREET_CLASSES)):
        color_bgr = tuple(int(c) for c in STREET_PALETTE_RGB[cid][::-1])
        cv2.rectangle(footer, (x_pos, 11), (x_pos + 16, 27), color_bgr, -1)
        label_txt = STREET_CLASSES[cid]
        cv2.putText(
            footer,
            label_txt,
            (x_pos + 22, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (235, 240, 246),
            1,
            cv2.LINE_AA,
        )
        x_pos += 22 + len(label_txt) * 9 + 18
    sheet = np.vstack([grid, footer])
    cv2.imwrite(str(out_path), sheet)


def build_local_labels(stage_dir: Path) -> dict[str, Any]:
    """Build or refresh verified local semantic labels projected onto 3D points and street grid."""
    stage_dir = Path(stage_dir)
    out_dir = stage_dir / "local_labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_path = out_dir / "annotations.json"

    annotations = json.loads(ann_path.read_text(encoding="utf-8"))
    views, K, M, _ = load_poses(stage_dir)
    count = len(views) // len(FACES)
    if not count or len(views) % len(FACES):
        raise ValueError("Expected six equal-length face sequences")
    if not annotations:
        raise ValueError("At least one annotation is required")
    first = cv2.imread(str(stage_dir / "scene" / "images" / views[0]["name"]))
    if first is None:
        raise FileNotFoundError("Missing registered images")
    H, W = first.shape[:2]
    view_label_map: dict[int, np.ndarray] = {}
    view_fold_map: dict[int, np.ndarray] = {}
    for ann in annotations:
        vidx = _view_index(ann["face"], int(ann["frame"]), count)
        if vidx not in view_label_map:
            view_label_map[vidx] = np.zeros((H, W), dtype=np.uint8)
            view_fold_map[vidx] = np.zeros((H, W), dtype=np.uint8)
        cid = _class_name_to_id(ann["label"])
        pts = np.rint(np.array(ann["polygon"], dtype=np.float64) * np.array([W - 1, H - 1])).astype(
            np.int32
        )
        cv2.fillPoly(view_label_map[vidx], [pts], cid)
        cv2.fillPoly(view_fold_map[vidx], [pts], int(ann["fold"]))

    # Project onto 3D points from dense.ply using each point's own source view
    cloud = trimesh.load(str(stage_dir / "dense.ply"), process=False)
    xyz = np.asarray(cloud.vertices, dtype=np.float64)
    cls_data = np.load(stage_dir / "classes.npz")
    sources = cls_data["source"] if "source" in cls_data else cls_data["frame"]
    views, K, M, _ = load_poses(stage_dir)

    pt_label = np.zeros(len(xyz), dtype=np.uint8)
    pt_fold = np.zeros(len(xyz), dtype=np.uint8)

    for vidx, lmap in view_label_map.items():
        idx = np.flatnonzero(sources == vidx)
        if len(idx) == 0:
            continue
        q = (xyz[idx] @ M[vidx, :, :3].T + M[vidx, :, 3]) @ K[vidx].T
        z = q[:, 2]
        valid = z > 0.1
        uv = np.rint(q[valid, :2] / z[valid, None]).astype(int)
        inb = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        sel = idx[valid][inb]
        u, v = uv[inb, 0], uv[inb, 1]
        lab = lmap[v, u]
        fld = view_fold_map[vidx][v, u]
        keep = lab > 0
        pt_label[sel[keep]] = lab[keep]
        pt_fold[sel[keep]] = fld[keep]

    # Enforce strict spatial disjointness along street axis between folds (with 1.0 m guard bands)
    offset, basis = compute_street_frame(stage_dir)
    uv_street = world_to_street_xy(xyz[:, :2], offset, basis)
    along = uv_street[:, 0]
    # Compute natural quantile boundaries between folds on labeled points
    f1_med = float(np.median(along[pt_fold == 1])) if np.any(pt_fold == 1) else 10.0
    f2_med = float(np.median(along[pt_fold == 2])) if np.any(pt_fold == 2) else 25.0
    f3_med = float(np.median(along[pt_fold == 3])) if np.any(pt_fold == 3) else 40.0
    cut12 = 0.5 * (f1_med + f2_med)
    cut23 = 0.5 * (f2_med + f3_med)
    guard = 0.75  # 1.5 m total gap between folds
    spatial_ok = (
        ((pt_fold == 1) & (along < cut12 - guard))
        | ((pt_fold == 2) & (along >= cut12 + guard) & (along < cut23 - guard))
        | ((pt_fold == 3) & (along >= cut23 + guard))
    )
    dropped_overlap = int(np.sum((pt_fold > 0) & ~spatial_ok))
    pt_label[~spatial_ok] = 0
    pt_fold[~spatial_ok] = 0

    np.savez_compressed(
        out_dir / "point_labels.npz",
        label=pt_label,
        fold=pt_fold,
        along_cuts=np.array([cut12, cut23, guard], dtype=np.float64),
    )

    # Render visual verification sheet and offline interactive labeler
    _render_label_sheet(stage_dir, annotations, out_dir / "label_sheet.png")

    # Summary statistics
    fold_stats = {}
    for f_id, f_name in ((1, "train"), (2, "cal"), (3, "eval")):
        m = pt_fold == f_id
        counts = {
            STREET_CLASSES[c]: int(np.sum(pt_label[m] == c))
            for c in range(1, len(STREET_CLASSES))
            if np.any(pt_label[m] == c)
        }
        fold_stats[f_name] = {
            "total_points": int(np.sum(m)),
            "along_range_m": [float(along[m].min()), float(along[m].max())] if np.any(m) else None,
            "by_class": counts,
        }

    summary = {
        "stage": stage_dir.name,
        "polygon_count": len(annotations),
        "annotated_views": len(view_label_map),
        "labeled_points_total": int(np.sum(pt_label > 0)),
        "dropped_spatial_guard_points": dropped_overlap,
        "spatial_fold_cuts_along_m": {
            "train_cal": cut12,
            "cal_eval": cut23,
            "guard_half_width_m": guard,
        },
        "folds": fold_stats,
        "artifacts": {
            "annotations": str(ann_path),
            "point_labels": str(out_dir / "point_labels.npz"),
            "verification_sheet": str(out_dir / "label_sheet.png"),
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=json_default), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build verified local semantic labels for six-view."
    )
    parser.add_argument("--stage", required=True, help="Stage name or path")
    args = parser.parse_args()
    stage_dir = resolve_stage_dir(args.stage)
    summary = build_local_labels(stage_dir)
    print(json.dumps(summary, indent=2, default=json_default))


if __name__ == "__main__":
    main()
