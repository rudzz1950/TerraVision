"""P2 #18: Verified local semantic label collection, 3D projection, and review tooling.

Maintains visually verified polygon annotations in normalized [0, 1] image coordinates across
Bengaluru six-view keyframes spanning three spatially separated corridor folds:
  - fold 1 (train): early corridor (frames 0..3)
  - fold 2 (cal):   mid corridor   (frames 6..8)
  - fold 3 (eval):  late corridor  (frames 11..12)

Projects verified polygons onto static 3D points (dense.ply) and 20 cm street-frame grid cells,
renders a visual verification contact sheet (label_sheet.png), and generates an offline
interactive HTML polygon review/editing tool (label_review.html).
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh

from bengaluru.common import (
    FACES,
    STREET_CLASSES,
    STREET_PALETTE_RGB,
    compute_street_frame,
    json_default,
    load_poses,
    resolve_stage_dir,
    world_to_street_xy,
)

# Visually verified polygon annotations on Bengaluru Panoramax six-view keyframes.
# Coordinates are normalized (x, y) in [0, 1] relative to each 308x308 / 518x518 face image.
# Each entry specifies: face, frame (0..13), fold (1=train, 2=cal, 3=eval), label (STREET_CLASSES name),
# polygon (list of [x, y] vertices), and note.
DEFAULT_VERIFIED_ANNOTATIONS: list[dict[str, Any]] = [
    # --- FOLD 1: TRAIN (frames 0..3) ---
    {
        "face": "front", "frame": 0, "fold": 1, "label": "road",
        "polygon": [[0.22, 0.62], [0.76, 0.62], [0.72, 0.90], [0.06, 0.90]],
        "note": "Clear asphalt carriageway in foreground of frame 00",
    },
    {
        "face": "front", "frame": 0, "fold": 1, "label": "vegetation",
        "polygon": [[0.26, 0.04], [0.96, 0.04], [0.96, 0.36], [0.34, 0.36]],
        "note": "Overhanging tree canopy above road",
    },
    {
        "face": "front", "frame": 0, "fold": 1, "label": "vegetation",
        "polygon": [[0.02, 0.06], [0.22, 0.06], [0.22, 0.42], [0.02, 0.42]],
        "note": "Left roadside tree foliage",
    },
    {
        "face": "front", "frame": 2, "fold": 1, "label": "road",
        "polygon": [[0.26, 0.60], [0.94, 0.62], [0.94, 0.88], [0.16, 0.88]],
        "note": "Intersection asphalt road surface",
    },
    {
        "face": "front", "frame": 2, "fold": 1, "label": "shoulder_dirt",
        "polygon": [[0.02, 0.60], [0.20, 0.60], [0.14, 0.84], [0.02, 0.84]],
        "note": "Unpaved dirt and debris shoulder on left verge",
    },
    {
        "face": "front", "frame": 2, "fold": 1, "label": "static_obstacle",
        "polygon": [[0.52, 0.04], [0.76, 0.04], [0.76, 0.40], [0.52, 0.40]],
        "note": "White multi-story apartment facade ahead-right",
    },
    {
        "face": "front", "frame": 2, "fold": 1, "label": "vegetation",
        "polygon": [[0.02, 0.04], [0.44, 0.04], [0.40, 0.44], [0.02, 0.44]],
        "note": "Tree canopy left-upper",
    },
    {
        "face": "right", "frame": 3, "fold": 1, "label": "road",
        "polygon": [[0.04, 0.62], [0.70, 0.62], [0.54, 0.86], [0.04, 0.86]],
        "note": "Side street carriageway looking right at intersection",
    },
    {
        "face": "right", "frame": 3, "fold": 1, "label": "sidewalk_curb",
        "polygon": [[0.02, 0.50], [0.20, 0.50], [0.20, 0.54], [0.02, 0.54]],
        "note": "Corner concrete sidewalk apron",
    },
    {
        "face": "right", "frame": 3, "fold": 1, "label": "vegetation",
        "polygon": [[0.38, 0.06], [0.96, 0.06], [0.96, 0.44], [0.38, 0.44]],
        "note": "Dense roadside trees along cross street",
    },
    {
        "face": "right", "frame": 4, "fold": 1, "label": "sidewalk_curb",
        "polygon": [[0.04, 0.55], [0.28, 0.55], [0.24, 0.64], [0.02, 0.64]],
        "note": "Concrete sidewalk and driveway ramp at corner building",
    },
    {
        "face": "right", "frame": 4, "fold": 1, "label": "static_obstacle",
        "polygon": [[0.04, 0.04], [0.24, 0.04], [0.24, 0.36], [0.04, 0.36]],
        "note": "White corner apartment building facade",
    },
    {
        "face": "right", "frame": 4, "fold": 1, "label": "road",
        "polygon": [[0.06, 0.68], [0.66, 0.64], [0.54, 0.88], [0.06, 0.88]],
        "note": "Asphalt carriageway at cross-street corner",
    },
    # --- FOLD 2: CALIBRATION (frames 6..8) ---
    {
        "face": "front", "frame": 6, "fold": 2, "label": "road",
        "polygon": [[0.34, 0.60], [0.68, 0.60], [0.64, 0.90], [0.24, 0.90]],
        "note": "Shaded asphalt carriageway center lane",
    },
    {
        "face": "front", "frame": 6, "fold": 2, "label": "sidewalk_curb",
        "polygon": [[0.56, 0.50], [0.74, 0.52], [0.72, 0.56], [0.55, 0.53]],
        "note": "Bright concrete driveway ramp / pavement on right",
    },
    {
        "face": "front", "frame": 6, "fold": 2, "label": "static_obstacle",
        "polygon": [[0.76, 0.06], [0.98, 0.06], [0.98, 0.34], [0.76, 0.34]],
        "note": "Apartment facade upper-right",
    },
    {
        "face": "front", "frame": 6, "fold": 2, "label": "vegetation",
        "polygon": [[0.14, 0.04], [0.66, 0.04], [0.62, 0.36], [0.16, 0.36]],
        "note": "Tree canopy arching over street",
    },
    {
        "face": "front", "frame": 8, "fold": 2, "label": "road",
        "polygon": [[0.24, 0.62], [0.78, 0.64], [0.70, 0.92], [0.06, 0.92]],
        "note": "Residential asphalt lane with painted white edge line",
    },
    {
        "face": "front", "frame": 8, "fold": 2, "label": "sidewalk_curb",
        "polygon": [[0.72, 0.52], [0.98, 0.54], [0.98, 0.61], [0.70, 0.56]],
        "note": "Bright white concrete sidewalk ramp on right",
    },
    {
        "face": "front", "frame": 8, "fold": 2, "label": "static_obstacle",
        "polygon": [[0.72, 0.06], [0.98, 0.06], [0.98, 0.46], [0.72, 0.46]],
        "note": "Terracotta and white residential building on right",
    },
    {
        "face": "front", "frame": 8, "fold": 2, "label": "static_obstacle",
        "polygon": [[0.02, 0.06], [0.16, 0.06], [0.16, 0.42], [0.02, 0.42]],
        "note": "Residential building wall on left",
    },
    {
        "face": "front", "frame": 8, "fold": 2, "label": "vegetation",
        "polygon": [[0.24, 0.04], [0.64, 0.04], [0.60, 0.36], [0.24, 0.36]],
        "note": "Overhead tree foliage",
    },
    {
        "face": "right", "frame": 8, "fold": 2, "label": "road",
        "polygon": [[0.04, 0.66], [0.84, 0.66], [0.78, 0.88], [0.04, 0.88]],
        "note": "Damp dark asphalt road surface looking right",
    },
    {
        "face": "right", "frame": 8, "fold": 2, "label": "sidewalk_curb",
        "polygon": [[0.04, 0.54], [0.48, 0.54], [0.48, 0.61], [0.04, 0.61]],
        "note": "Bright concrete sidewalk platform along building front",
    },
    {
        "face": "right", "frame": 8, "fold": 2, "label": "static_obstacle",
        "polygon": [[0.04, 0.06], [0.46, 0.06], [0.46, 0.48], [0.04, 0.48]],
        "note": "Apartment wall, windows, and brown metal compound gates",
    },
    {
        "face": "left", "frame": 8, "fold": 2, "label": "sidewalk_curb",
        "polygon": [[0.36, 0.58], [0.60, 0.58], [0.60, 0.68], [0.36, 0.68]],
        "note": "Concrete driveway ramp on left",
    },
    {
        "face": "left", "frame": 8, "fold": 2, "label": "static_obstacle",
        "polygon": [[0.28, 0.06], [0.92, 0.06], [0.92, 0.50], [0.28, 0.50]],
        "note": "Pink/white residential building, staircase, and compound wall",
    },
    # --- FOLD 3: HELD-OUT EVALUATION (frames 11..12) ---
    {
        "face": "front", "frame": 11, "fold": 3, "label": "road",
        "polygon": [[0.42, 0.60], [0.88, 0.66], [0.82, 0.92], [0.28, 0.92]],
        "note": "Asphalt carriageway ahead",
    },
    {
        "face": "front", "frame": 11, "fold": 3, "label": "sidewalk_curb",
        "polygon": [[0.02, 0.60], [0.28, 0.60], [0.20, 0.74], [0.02, 0.74]],
        "note": "Bright concrete pavement / driveway apron on left",
    },
    {
        "face": "front", "frame": 11, "fold": 3, "label": "shoulder_dirt",
        "polygon": [[0.14, 0.74], [0.34, 0.64], [0.28, 0.88], [0.04, 0.88]],
        "note": "Broken dirt/gravel transition between road and concrete apron",
    },
    {
        "face": "front", "frame": 11, "fold": 3, "label": "static_obstacle",
        "polygon": [[0.01, 0.04], [0.12, 0.04], [0.12, 0.52], [0.01, 0.52]],
        "note": "Blue-and-white striped building facade on left",
    },
    {
        "face": "front", "frame": 11, "fold": 3, "label": "static_obstacle",
        "polygon": [[0.86, 0.04], [0.99, 0.04], [0.99, 0.36], [0.86, 0.36]],
        "note": "Blue apartment building upper-right",
    },
    {
        "face": "front", "frame": 11, "fold": 3, "label": "vegetation",
        "polygon": [[0.32, 0.04], [0.80, 0.04], [0.76, 0.40], [0.32, 0.40]],
        "note": "Overhanging tree canopy across street",
    },
    {
        "face": "front", "frame": 12, "fold": 3, "label": "road",
        "polygon": [[0.36, 0.64], [0.94, 0.68], [0.94, 0.94], [0.24, 0.94]],
        "note": "Concrete/asphalt carriageway in frame 12",
    },
    {
        "face": "front", "frame": 12, "fold": 3, "label": "shoulder_dirt",
        "polygon": [[0.02, 0.58], [0.28, 0.58], [0.18, 0.80], [0.02, 0.80]],
        "note": "Unpaved brown earth/debris roadside verge on left",
    },
    {
        "face": "front", "frame": 12, "fold": 3, "label": "static_obstacle",
        "polygon": [[0.01, 0.44], [0.24, 0.46], [0.24, 0.54], [0.01, 0.56]],
        "note": "Grey concrete-block compound wall on left",
    },
    {
        "face": "front", "frame": 12, "fold": 3, "label": "vegetation",
        "polygon": [[0.24, 0.04], [0.96, 0.04], [0.96, 0.38], [0.24, 0.38]],
        "note": "Tree canopy along both sides of road",
    },
    {
        "face": "right", "frame": 12, "fold": 3, "label": "road",
        "polygon": [[0.04, 0.70], [0.96, 0.70], [0.96, 0.94], [0.04, 0.94]],
        "note": "Asphalt carriageway looking right",
    },
    {
        "face": "right", "frame": 12, "fold": 3, "label": "static_obstacle",
        "polygon": [[0.34, 0.04], [0.62, 0.04], [0.62, 0.36], [0.34, 0.36]],
        "note": "Blue residential building balcony facade",
    },
    {
        "face": "left", "frame": 11, "fold": 3, "label": "sidewalk_curb",
        "polygon": [[0.28, 0.56], [0.94, 0.56], [0.94, 0.61], [0.28, 0.61]],
        "note": "Concrete curb/pavement strip in front of gate",
    },
    {
        "face": "left", "frame": 11, "fold": 3, "label": "static_obstacle",
        "polygon": [[0.28, 0.04], [0.94, 0.04], [0.94, 0.52], [0.28, 0.52]],
        "note": "Striped building, metal gate, and compound wall",
    },
]


def _class_name_to_id(name: str) -> int:
    try:
        return STREET_CLASSES.index(name)
    except ValueError as exc:
        raise ValueError(f"Unknown street class '{name}'; expected one of {STREET_CLASSES}") from exc


def _view_index(face: str, frame: int, n_frames: int = 14) -> int:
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

    six_dir = stage_dir.parent / "six"
    cards = []
    fold_names = {1: "TRAIN", 2: "CAL", 3: "EVAL"}
    for (face, frame, fold), anns in sorted(by_view.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])):
        src_img_path = six_dir / face / f"{frame:02d}.png"
        if not src_img_path.exists():
            idx = _view_index(face, frame)
            src_img_path = stage_dir / "scene" / "images" / f"{idx:02d}.png"
        im = cv2.imread(str(src_img_path))
        if im is None:
            continue
        im = cv2.resize(im, (308, 308), interpolation=cv2.INTER_AREA)
        overlay = im.copy()
        h, w = im.shape[:2]
        for ann in anns:
            cid = _class_name_to_id(ann["label"])
            color_bgr = tuple(int(c) for c in STREET_PALETTE_RGB[cid][::-1])
            pts = np.rint(np.array(ann["polygon"], dtype=np.float64) * np.array([w - 1, h - 1])).astype(np.int32)
            cv2.fillPoly(overlay, [pts], color_bgr)
            cv2.polylines(im, [pts], True, color_bgr, 2, cv2.LINE_AA)
            cx, cy = pts.mean(0).astype(int)
            cv2.putText(im, ann["label"][:6], (max(4, cx - 22), max(14, cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        blended = cv2.addWeighted(overlay, 0.35, im, 0.65, 0)
        card = cv2.copyMakeBorder(blended, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 30, 38))
        header = f"{face.upper()} #{frame:02d} [{fold_names.get(fold, fold)}]"
        cv2.putText(card, header, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 250), 1, cv2.LINE_AA)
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
        cv2.putText(footer, label_txt, (x_pos + 22, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 246), 1, cv2.LINE_AA)
        x_pos += 22 + len(label_txt) * 9 + 18
    sheet = np.vstack([grid, footer])
    cv2.imwrite(str(out_path), sheet)


def _write_interactive_labeler(
    stage_dir: Path,
    annotations: list[dict[str, Any]],
    out_html: Path,
) -> None:
    """Write a standalone offline HTML tool to inspect, edit, and export local semantic polygons."""
    six_dir = stage_dir.parent / "six"
    frame_keys = sorted({(a["face"], int(a["frame"]), int(a["fold"])) for a in annotations}, key=lambda t: (t[2], t[1], t[0]))
    frames_payload = []
    for face, frame, fold in frame_keys:
        src_img = six_dir / face / f"{frame:02d}.png"
        if not src_img.exists():
            continue
        im = cv2.imread(str(src_img))
        im = cv2.resize(im, (308, 308), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            continue
        frames_payload.append(
            {
                "face": face,
                "frame": frame,
                "fold": fold,
                "img": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"),
            }
        )

    palette_hex = ["#{:02x}{:02x}{:02x}".format(*c) for c in STREET_PALETTE_RGB.tolist()]
    payload = json.dumps(
        {
            "classes": list(STREET_CLASSES),
            "palette": palette_hex,
            "frames": frames_payload,
            "annotations": annotations,
        }
    )

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bengaluru Local Semantic Label Review</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#0e151d;color:#edf3f7;font:14px system-ui,sans-serif;display:grid;grid-template-columns:280px 1fr 300px;min-height:100vh}}
aside,main{{padding:16px}}aside{{background:#15202b;border-right:1px solid #243444}}aside:last-child{{border-right:0;border-left:1px solid #243444}}
h1{{font-size:18px;margin:0 0 10px}}h2{{font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:#8ea6ba;margin:14px 0 8px}}
button,select{{background:#1e3040;color:#eef4f8;border:1px solid #304558;border-radius:8px;padding:7px 10px;cursor:pointer;font:inherit;margin:2px}}
button.active{{background:#7ae5a8;color:#082014;border-color:#7ae5a8;font-weight:600}}
.frame-btn{{display:flex;justify-content:space-between;width:100%;text-align:left}}
canvas{{background:#080d12;border:1px solid #2a3c4d;border-radius:10px;max-width:100%;cursor:crosshair}}
.swatch{{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:middle}}
.poly-item{{display:flex;justify-content:space-between;align-items:center;padding:6px 8px;background:#1b2a38;border-radius:6px;margin-bottom:6px;font-size:12px}}
.hint{{color:#9bb2c4;font-size:12px;line-height:1.45}}
</style></head><body>
<aside>
<h1>Bengaluru Labels</h1>
<p class="hint">Verified polygon regions across 3 spatially disjoint corridor folds (1=Train, 2=Cal, 3=Eval).</p>
<h2>Keyframes</h2><div id="frameList"></div>
</aside>
<main>
<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:10px">
<strong id="frameTitle"></strong>
<select id="classSel"></select>
<button id="finishPoly">Finish Polygon</button>
<button id="clearDraft">Cancel Draft</button>
<button id="exportJson">Export annotations.json</button>
</div>
<canvas id="cv" width="616" height="616"></canvas>
<p class="hint">Click on canvas to place vertices for a new polygon, then click "Finish Polygon". Export and save to <code>local_labels/annotations.json</code>, then rerun <code>python -m bengaluru.labels</code>.</p>
</main>
<aside>
<h2>Class Legend</h2><div id="legend"></div>
<h2>Polygons on Frame</h2><div id="polyList"></div>
</aside>
<script>
const DATA = {payload};
let cur = 0, draft = [], anns = DATA.annotations.map(a => ({{...a, polygon: a.polygon.map(p => [...p])}}));
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const imgs = DATA.frames.map(f => {{ const i = new Image(); i.src = f.img; i.onload = draw; return i; }});
const sel = document.getElementById('classSel');
DATA.classes.slice(1).forEach((c, idx) => {{ const o = document.createElement('option'); o.value = c; o.textContent = c; sel.appendChild(o); }});
document.getElementById('legend').innerHTML = DATA.classes.slice(1).map((c, i) => `<div><span class="swatch" style="background:${{DATA.palette[i+1]}}"></span>${{c}}</div>`).join('');
function renderFrames() {{
  const folds = {{1:'TRAIN',2:'CAL',3:'EVAL'}};
  document.getElementById('frameList').innerHTML = DATA.frames.map((f, i) =>
    `<button class="frame-btn ${{i===cur?'active':''}}" onclick="pick(${{i}})"><span>${{f.face}} #${{String(f.frame).padStart(2,'0')}}</span><span>${{folds[f.fold]||f.fold}}</span></button>`
  ).join('');
}}
function renderPolys() {{
  const f = DATA.frames[cur];
  const mine = anns.map((a, idx) => [a, idx]).filter(([a]) => a.face === f.face && a.frame === f.frame);
  document.getElementById('polyList').innerHTML = mine.map(([a, idx]) => {{
    const ci = DATA.classes.indexOf(a.label);
    return `<div class="poly-item"><span><span class="swatch" style="background:${{DATA.palette[ci]}}"></span>${{a.label}} (${{a.polygon.length}} pts)</span><button onclick="delPoly(${{idx}})">x</button></div>`;
  }}).join('');
}}
window.pick = i => {{ cur = i; draft = []; renderFrames(); renderPolys(); draw(); }};
window.delPoly = idx => {{ anns.splice(idx, 1); renderPolys(); draw(); }};
function draw() {{
  const f = DATA.frames[cur], im = imgs[cur];
  document.getElementById('frameTitle').textContent = `${{f.face.toUpperCase()}} frame ${{String(f.frame).padStart(2,'0')}} (fold ${{f.fold}})`;
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (im && im.complete) ctx.drawImage(im, 0, 0, cv.width, cv.height);
  anns.filter(a => a.face === f.face && a.frame === f.frame).forEach(a => {{
    const ci = DATA.classes.indexOf(a.label), col = DATA.palette[ci] || '#fff';
    ctx.beginPath();
    a.polygon.forEach(([x, y], k) => k ? ctx.lineTo(x*cv.width, y*cv.height) : ctx.moveTo(x*cv.width, y*cv.height));
    ctx.closePath();
    ctx.fillStyle = col + '55'; ctx.fill();
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke();
  }});
  if (draft.length) {{
    ctx.beginPath();
    draft.forEach(([x, y], k) => k ? ctx.lineTo(x*cv.width, y*cv.height) : ctx.moveTo(x*cv.width, y*cv.height));
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2; ctx.stroke();
    draft.forEach(([x, y]) => {{ ctx.fillStyle='#fff'; ctx.fillRect(x*cv.width-3, y*cv.height-3, 6, 6); }});
  }}
}}
cv.onclick = e => {{
  const r = cv.getBoundingClientRect();
  draft.push([+((e.clientX - r.left)/r.width).toFixed(4), +((e.clientY - r.top)/r.height).toFixed(4)]);
  draw();
}};
document.getElementById('finishPoly').onclick = () => {{
  if (draft.length < 3) return;
  const f = DATA.frames[cur];
  anns.push({{face: f.face, frame: f.frame, fold: f.fold, label: sel.value, polygon: draft, note: 'user verified'}});
  draft = []; renderPolys(); draw();
}};
document.getElementById('clearDraft').onclick = () => {{ draft = []; draw(); }};
document.getElementById('exportJson').onclick = () => {{
  const blob = new Blob([JSON.stringify(anns, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'annotations.json'; a.click();
}};
renderFrames(); renderPolys(); draw();
</script></body></html>"""
    out_html.write_text(html, encoding="utf-8")


def build_local_labels(stage_dir: Path, overwrite: bool = False) -> dict[str, Any]:
    """Build or refresh verified local semantic labels projected onto 3D points and street grid."""
    stage_dir = Path(stage_dir)
    out_dir = stage_dir / "local_labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_path = out_dir / "annotations.json"

    if ann_path.exists() and not overwrite:
        annotations = json.loads(ann_path.read_text(encoding="utf-8"))
    else:
        annotations = DEFAULT_VERIFIED_ANNOTATIONS
        ann_path.write_text(json.dumps(annotations, indent=2), encoding="utf-8")

    # Rasterize per-view polygon masks at 308x308
    H, W = 308, 308
    view_label_map: dict[int, np.ndarray] = {}
    view_fold_map: dict[int, np.ndarray] = {}
    for ann in annotations:
        vidx = _view_index(ann["face"], int(ann["frame"]))
        if vidx not in view_label_map:
            view_label_map[vidx] = np.zeros((H, W), dtype=np.uint8)
            view_fold_map[vidx] = np.zeros((H, W), dtype=np.uint8)
        cid = _class_name_to_id(ann["label"])
        pts = np.rint(np.array(ann["polygon"], dtype=np.float64) * np.array([W - 1, H - 1])).astype(np.int32)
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
    _write_interactive_labeler(stage_dir, annotations, out_dir / "label_review.html")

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
        "spatial_fold_cuts_along_m": {"train_cal": cut12, "cal_eval": cut23, "guard_half_width_m": guard},
        "folds": fold_stats,
        "artifacts": {
            "annotations": str(ann_path),
            "point_labels": str(out_dir / "point_labels.npz"),
            "verification_sheet": str(out_dir / "label_sheet.png"),
            "interactive_tool": str(out_dir / "label_review.html"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=json_default), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified local semantic labels for Bengaluru six-view.")
    parser.add_argument("--stage", default=None, help="Stage name or path")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing annotations.json")
    args = parser.parse_args()
    stage_dir = resolve_stage_dir(args.stage)
    summary = build_local_labels(stage_dir, overwrite=args.overwrite)
    print(json.dumps(summary, indent=2, default=json_default))


if __name__ == "__main__":
    main()
