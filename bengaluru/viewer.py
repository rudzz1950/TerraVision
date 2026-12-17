"""P3 #22: Interactive offline WebGL 3D scene explorer for Bengaluru six-view reconstructions.

Generates a self-contained HTML application (Explore3D.html) with zero external CDNs:
  - Hardware-accelerated WebGL Gaussian splat & 3D point cloud renderer (up to 90k points/splats).
  - Real-time shading modes: RGB, Semantic Classes, Traversability, Elevation, Multi-view Consistency.
  - Toggleable 3D overlays: 6-view camera rig frustums, Panoramax GPS track, planned rover route,
    and animated MuJoCo rover trajectory replay!
  - Controls: orbit/pan/zoom mouse controls, WASD fly-through, preset cameras (Overview, Street-Level,
    Top-Down, Follow Rover), Z-height clipping slider, point/splat size slider, and class isolation.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from bengaluru.common import (
    STREET_CLASSES,
    STREET_PALETTE_RGB,
    json_default,
    load_poses,
    resolve_stage_dir,
    street_to_world_xy,
    wgs84_to_local_enu,
)


def _pack_points_b64(
    xyz: np.ndarray,
    rgb: np.ndarray,
    sem: np.ndarray,
    trav: np.ndarray,
    cons: np.ndarray,
    size_m: np.ndarray,
) -> str:
    """Pack per-point attributes into compact interleaved float32 (x,y,z) + uint8 (r,g,b,sem,trav,cons,sz,pad)."""
    n = len(xyz)
    dt = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
            ("sem", "u1"), ("trav", "u1"), ("cons", "u1"), ("sz", "u1"), ("pad", "u1"),
        ]
    )
    arr = np.empty(n, dtype=dt)
    arr["x"] = xyz[:, 0].astype(np.float32)
    arr["y"] = xyz[:, 1].astype(np.float32)
    arr["z"] = xyz[:, 2].astype(np.float32)
    arr["r"] = rgb[:, 0]
    arr["g"] = rgb[:, 1]
    arr["b"] = rgb[:, 2]
    arr["sem"] = sem
    arr["trav"] = np.clip(np.rint(trav * 255.0), 0, 255).astype(np.uint8)
    arr["cons"] = np.clip(cons, 0, 255).astype(np.uint8)
    arr["sz"] = np.clip(np.rint(size_m * 100.0), 4, 255).astype(np.uint8)  # cm
    arr["pad"] = 255
    return base64.b64encode(arr.tobytes()).decode("ascii")


def build_interactive_viewer(stage_dir: Path, max_points: int = 85000) -> Path:
    """Build self-contained WebGL Explore3D.html for a Bengaluru six-view stage."""
    stage_dir = Path(stage_dir)
    cloud = trimesh.load(str(stage_dir / "dense.ply"), process=False)
    xyz = np.asarray(cloud.vertices, dtype=np.float64)
    rgb = np.asarray(cloud.colors[:, :3], dtype=np.uint8)

    sem_path = stage_dir / "semantics.npz"
    if sem_path.exists():
        sem_npz = np.load(sem_path)
        sem_cls = sem_npz["pred_class"].astype(np.uint8)
        road_p = sem_npz["road_prob"].astype(np.float32)
    else:
        sem_cls = np.zeros(len(xyz), dtype=np.uint8)
        road_p = np.zeros(len(xyz), dtype=np.float32)

    sup_path = stage_dir / "consistency" / "support.npz"
    if sup_path.exists():
        votes = np.load(sup_path)["votes"].astype(np.uint8)
    else:
        votes = np.ones(len(xyz), dtype=np.uint8)

    # Sample traversability score onto each 3D point if available
    pt_trav = road_p.copy()
    trav_path = stage_dir / "traversability.npz"
    if trav_path.exists():
        t = np.load(trav_path)
        origin = t["origin"].astype(np.float64)
        basis = t["basis"].astype(np.float64)
        offset = t["offset"].astype(np.float64)
        cell = float(t["cell"])
        tgrid = t["traversability"].astype(np.float32)
        H, W = tgrid.shape
        uv = (xyz[:, :2] - offset) @ basis
        gx = np.rint((uv[:, 0] - origin[0]) / cell).astype(int)
        gy = np.rint((uv[:, 1] - origin[1]) / cell).astype(int)
        inb = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
        pt_trav = np.zeros(len(xyz), dtype=np.float32)
        pt_trav[inb] = tgrid[gy[inb], gx[inb]]

    # Center coordinates around camera midpoint for crisp float32 WebGL precision
    views, _, M, C_all = load_poses(stage_dir)
    cam_centers = C_all[:14]
    pivot = cam_centers.mean(axis=0)

    # Stratified sampling prioritizing ground/road & static obstacles so the street is crisp
    rng = np.random.default_rng(11)
    n_total = len(xyz)
    if n_total > max_points:
        weights = np.where(sem_cls == 1, 2.5, np.where(np.isin(sem_cls, [2, 3, 5]), 1.6, 0.7))
        probs = weights / weights.sum()
        pick = rng.choice(n_total, size=max_points, replace=False, p=probs)
    else:
        pick = np.arange(n_total)

    xyz_rel = xyz[pick] - pivot
    # Nominal splat size heuristic (m): denser ground gets finer splats
    sz_m = np.where(sem_cls[pick] == 1, 0.08, 0.11).astype(np.float32)
    packed_b64 = _pack_points_b64(xyz_rel, rgb[pick], sem_cls[pick], pt_trav[pick], votes[pick], sz_m)

    # Pack Gaussian splat cloud if splats.ply (or display/splats.ply) exists (up to 50k splats)
    splat_b64 = ""
    splat_count = 0
    splats_path = stage_dir / "splats.ply"
    if not splats_path.exists() and (stage_dir / "display" / "splats.ply").exists():
        splats_path = stage_dir / "display" / "splats.ply"
    if splats_path.exists():
        raw = splats_path.read_bytes().split(b"end_header\n", 1)[1]
        arr = np.frombuffer(raw, "<f4").reshape(-1, 17)
        sp_pick = rng.choice(len(arr), min(50000, len(arr)), replace=False)
        sp = arr[sp_pick]
        sp_xyz = sp[:, :3] - pivot
        sp_rgb = np.clip((sp[:, 6:9] * 0.28209479 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        sp_sz = np.clip(np.exp(sp[:, 10:13].mean(axis=1)) * 1.8, 0.04, 0.40)
        sp_op = 1.0 / (1.0 + np.exp(-np.clip(sp[:, 9], -8, 8)))
        splat_b64 = _pack_points_b64(
            sp_xyz, sp_rgb, np.zeros(len(sp), np.uint8), sp_op.astype(np.float32), np.full(len(sp), 255, np.uint8), sp_sz
        )
        splat_count = len(sp)

    # Camera rig trajectory + forward/side frustum rays
    cam_rel = (cam_centers - pivot).tolist()
    frustums = []
    R_all = M[:, :, :3]
    for i in range(0, 14, 2):  # every 2nd rig pose for clean visual density
        c = cam_centers[i] - pivot
        for face_i in (0, 1, 2, 3):  # front, right, back, left
            R = R_all[face_i * 14 + i]
            fwd = R[2] * 0.9
            right = R[0] * 0.55
            up = -R[1] * 0.45
            corners = [
                (c + fwd - right - up).tolist(),
                (c + fwd + right - up).tolist(),
                (c + fwd + right + up).tolist(),
                (c + fwd - right + up).tolist(),
            ]
            frustums.append({"c": c.tolist(), "corners": corners, "face": face_i})

    # GPS track in world ENU relative to pivot
    reg = np.load(stage_dir / "registration.npz")
    gps_ll = reg["gps"].astype(np.float64)
    gps_enu = wgs84_to_local_enu(gps_ll[:, 0], gps_ll[:, 1], float(gps_ll[0, 0]), float(gps_ll[0, 1]))
    gps_z = cam_centers[:, 2]
    gps_rel = (np.column_stack([gps_enu, gps_z]) - pivot).tolist()

    # Planned route waypoints (if available)
    route_rel: list[list[float]] = []
    wp_path = stage_dir / "route_waypoints.npz"
    if wp_path.exists():
        wp = np.load(wp_path)
        wxyz = wp["world_xyz"].astype(np.float64)
        route_rel = (wxyz + np.array([0.0, 0.0, 0.12]) - pivot).tolist()

    # Simulated MuJoCo rover replay trajectory (fused_semantic_planner on parked_two_wheeler or corridor_clear)
    rover_replay: list[list[float]] = []
    if trav_path.exists():
        t = np.load(trav_path)
        offset = t["offset"].astype(np.float64)
        basis = t["basis"].astype(np.float64)
        for cand_csv in (
            stage_dir / "nav_trials" / "parked_two_wheeler_fused_semantic_planner.csv",
            stage_dir / "nav_trials" / "corridor_clear_fused_semantic_planner.csv",
        ):
            if cand_csv.exists():
                with cand_csv.open("r", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                if rows:
                    uv_r = np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float64)
                    z_r = np.array([float(r["z"]) for r in rows], dtype=np.float64)
                    wxy_r = street_to_world_xy(uv_r, offset, basis)
                    rover_replay = (np.column_stack([wxy_r, z_r]) - pivot).tolist()
                break

    # Load summary KPIs for HUD
    kpis: dict[str, Any] = {"stage": stage_dir.name, "total_points": int(n_total), "display_points": int(len(pick)), "splat_count": splat_count}
    for fname, key in (
        ("scale_gps_validation.json", "geo"),
        ("classification_metrics.json", "cls"),
        ("traversability_summary.json", "trav"),
        ("clearance_report.json", "clr"),
        ("nav_summary.json", "nav"),
        ("export_verification.json", "exp"),
    ):
        fp = stage_dir / fname
        if fp.exists():
            kpis[key] = json.loads(fp.read_text(encoding="utf-8"))

    scene_meta = {
        "stage": stage_dir.name,
        "zMin": float(np.percentile(xyz_rel[:, 2], 1)),
        "zMax": float(np.percentile(xyz_rel[:, 2], 99)),
        "classes": list(STREET_CLASSES),
        "palette": STREET_PALETTE_RGB.tolist(),
        "camTrack": cam_rel,
        "gpsTrack": gps_rel,
        "routeTrack": route_rel,
        "roverReplay": rover_replay,
        "frustums": frustums,
        "kpis": {
            "totalPoints": n_total,
            "displayPoints": len(pick),
            "splatPoints": splat_count,
            "gpsRmseM": kpis.get("geo", {}).get("gps_alignment_rmse_m"),
            "osmRoad": kpis.get("geo", {}).get("osm_alignment", {}).get("matched_way_tags", {}).get("name", "Bengaluru Street"),
            "evalAcc": kpis.get("cls", {}).get("eval_adapted_calibrated_guarded", {}).get("accuracy"),
            "travAreaM2": kpis.get("trav", {}).get("areas_m2", {}).get("continuous_traversable_footprint_safe"),
            "routeLenM": kpis.get("clr", {}).get("corridor_coverage", {}).get("planned_route_length_m"),
            "minLatClrM": kpis.get("clr", {}).get("clearance_metrics", {}).get("min_net_lateral_clearance_m"),
            "navCollisionFree": kpis.get("nav", {}).get("by_policy", {}).get("fused_semantic_planner", {}).get("collision_free_rate"),
            "exportsPassed": f"{kpis.get('exp', {}).get('passed_count', 0)}/{kpis.get('exp', {}).get('total_checks', 0)}" if "exp" in kpis else "n/a",
        },
    }

    html = _build_html(scene_meta, packed_b64, splat_b64)
    out_html = stage_dir / "Explore3D.html"
    out_html.write_text(html, encoding="utf-8")
    return out_html


def _build_html(meta: dict[str, Any], cloud_b64: str, splat_b64: str) -> str:
    meta_json = json.dumps(meta, default=json_default)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Drone3D Bengaluru | WebGL 3D Explorer ({meta['stage']})</title>
<style>
*{{box-sizing:border-box}}html,body{{margin:0;height:100%;overflow:hidden;background:#0a1118;color:#eef4f8;font:13px/1.4 system-ui,-apple-system,sans-serif}}
#app{{display:grid;grid-template-columns:1fr 315px;height:100vh}}
#viewport{{position:relative;overflow:hidden;background:radial-gradient(circle at 50% 35%,#142230,#091017 75%)}}
canvas{{width:100%;height:100%;display:block;cursor:grab}}canvas:active{{cursor:grabbing}}
#hud-top{{position:absolute;top:14px;left:14px;right:14px;display:flex;justify-content:space-between;align-items:flex-start;pointer-events:none;gap:12px}}
.pill-bar{{display:flex;flex-wrap:wrap;gap:6px;pointer-events:auto;background:rgba(13,22,31,.82);backdrop-filter:blur(8px);padding:8px 10px;border:1px solid #26394b;border-radius:12px}}
#hud-bottom{{position:absolute;left:14px;bottom:14px;background:rgba(13,22,31,.82);backdrop-filter:blur(8px);padding:8px 12px;border:1px solid #26394b;border-radius:10px;color:#9bb3c4;font-size:12px}}
aside{{background:#101a24;border-left:1px solid #223344;padding:16px;overflow-y:auto;display:flex;flex-direction:column;gap:14px}}
h1{{font-size:18px;margin:0;letter-spacing:-.02em}}h2{{font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:#829cb0;margin:0 0 8px}}
.sub{{color:#829cb0;font-size:12px;margin-top:2px}}
button{{background:#1b2c3b;color:#e5f0f7;border:1px solid #2e4356;border-radius:8px;padding:6px 10px;font:inherit;cursor:pointer;transition:.12s}}
button:hover{{background:#263c4f}}button.on{{background:#6ee7a8;color:#082014;border-color:#6ee7a8;font-weight:600}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:6px}}
.kpi-grid{{display:grid;grid-template-columns:1fr 1fr;gap:8px}}
.kpi{{background:#162432;border:1px solid #233648;border-radius:9px;padding:8px 10px}}
.kpi b{{display:block;font-size:15px;color:#7ae8b0;font-variant-numeric:tabular-nums}}.kpi span{{font-size:11px;color:#8fa8ba}}
label.slider{{display:block;margin-bottom:8px;font-size:12px;color:#b8cddc}}
label.slider input{{width:100%;accent-color:#6ee7a8;margin-top:4px}}
.chk{{display:flex;align-items:center;gap:8px;margin-bottom:6px;cursor:pointer;font-size:12.5px}}
.chk input{{accent-color:#6ee7a8}}
.cls-btn{{display:flex;align-items:center;gap:8px;width:100%;text-align:left;padding:5px 8px;margin-bottom:4px;font-size:12.5px}}
.swatch{{width:11px;height:11px;border-radius:3px;display:inline-block;flex-shrink:0}}
@media(max-width:900px){{#app{{grid-template-columns:1fr;grid-template-rows:62vh 38vh}}aside{{border-left:0;border-top:1px solid #223344}}}}
</style></head><body>
<div id="app">
  <div id="viewport">
    <canvas id="gl"></canvas>
    <div id="hud-top">
      <div class="pill-bar">
        <button id="srcCloud" class="on" onclick="setSource(0)">Dense Cloud</button>
        <button id="srcSplat" onclick="setSource(1)">Gaussian Splats</button>
        <span style="width:1px;background:#2a3e52;margin:0 3px"></span>
        <button id="m0" class="on" onclick="setMode(0)">RGB</button>
        <button id="m1" onclick="setMode(1)">Semantics</button>
        <button id="m2" onclick="setMode(2)">Traversability</button>
        <button id="m3" onclick="setMode(3)">Height</button>
        <button id="m4" onclick="setMode(4)">Multi-View</button>
      </div>
      <div class="pill-bar">
        <button onclick="preset('overview')">Overview</button>
        <button onclick="preset('street')">Street</button>
        <button onclick="preset('top')">Top</button>
        <button onclick="preset('rover')">Rover</button>
      </div>
    </div>
    <div id="hud-bottom">Drag: Orbit &middot; Right/Shift-Drag: Pan &middot; Scroll: Zoom &middot; WASD: Fly &middot; <span id="fps">-- fps</span></div>
  </div>
  <aside>
    <div>
      <h1>Bengaluru 3D Explorer</h1>
      <div class="sub" id="subtitle"></div>
    </div>
    <div class="kpi-grid" id="kpis"></div>
    <div>
      <h2>3D Overlays</h2>
      <label class="chk"><input type="checkbox" id="ovCam" checked onchange="dirty=true"> 6-View Camera Rig &amp; Frustums</label>
      <label class="chk"><input type="checkbox" id="ovGps" checked onchange="dirty=true"> Panoramax GPS Track</label>
      <label class="chk"><input type="checkbox" id="ovRoute" checked onchange="dirty=true"> Cleared Rover Route</label>
      <label class="chk"><input type="checkbox" id="ovReplay" checked onchange="dirty=true"> MuJoCo Rover Replay</label>
      <div style="display:flex;gap:6px;align-items:center;margin-top:6px">
        <button id="playBtn" onclick="togglePlay()">Play Rover</button>
        <input id="replaySlider" type="range" min="0" max="100" value="0" style="flex:1;accent-color:#6ee7a8" oninput="setReplayFrac(this.value/100)">
      </div>
    </div>
    <div>
      <h2>Display Controls</h2>
      <label class="slider">Point / Splat Size: <span id="szVal">3.2</span> px<input id="szSl" type="range" min="10" max="140" value="32" oninput="ptScale=this.value/10;szVal.textContent=ptScale.toFixed(1);dirty=true"></label>
      <label class="slider">Max Z Clip: <span id="zVal"></span> m<input id="zSl" type="range" min="0" max="100" value="100" oninput="updateZClip()"></label>
    </div>
    <div>
      <h2>Semantic Filter</h2>
      <div id="clsList"></div>
    </div>
  </aside>
</div>
<script>
const META = {meta_json};
const CLOUD_B64 = "{cloud_b64}";
const SPLAT_B64 = "{splat_b64}";

function decodePoints(b64) {{
  if (!b64) return null;
  const bin = atob(b64), buf = new ArrayBuffer(bin.length), u8 = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const n = bin.length / 20, dv = new DataView(buf);
  const pos = new Float32Array(n * 3), col = new Uint8Array(n * 4), attr = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {{
    const o = i * 20;
    pos[i*3] = dv.getFloat32(o, true);
    pos[i*3+1] = dv.getFloat32(o+4, true);
    pos[i*3+2] = dv.getFloat32(o+8, true);
    col[i*4] = u8[o+12]; col[i*4+1] = u8[o+13]; col[i*4+2] = u8[o+14]; col[i*4+3] = 255;
    attr[i*4] = u8[o+15]; attr[i*4+1] = u8[o+16]; attr[i*4+2] = u8[o+17]; attr[i*4+3] = u8[o+18];
  }}
  return {{ n, pos, col, attr }};
}}

const SETS = [decodePoints(CLOUD_B64), decodePoints(SPLAT_B64)];
if (!SETS[1]) document.getElementById('srcSplat').disabled = true;

// Populate HUD & KPIs
const k = META.kpis;
document.getElementById('subtitle').textContent = `${{META.stage}} · ${{k.osmRoad}} · ${{k.displayPoints.toLocaleString()}} / ${{k.totalPoints.toLocaleString()}} pts`;
const fmt = (v, u='', d=2) => (v == null ? 'n/a' : Number(v).toFixed(d) + u);
document.getElementById('kpis').innerHTML = [
  ['GPS RMSE', fmt(k.gpsRmseM, ' m')],
  ['Eval Sem Acc', k.evalAcc != null ? (k.evalAcc*100).toFixed(1)+'%' : 'n/a'],
  ['Safe Trav Area', fmt(k.travAreaM2, ' m²', 1)],
  ['Cleared Route', fmt(k.routeLenM, ' m', 1)],
  ['Min Lat Clr', fmt(k.minLatClrM, ' m')],
  ['MuJoCo Safe', k.navCollisionFree != null ? (k.navCollisionFree*100).toFixed(0)+'%' : 'n/a'],
  ['Exports', k.exportsPassed],
  ['Gaussian Splats', k.splatPoints.toLocaleString()]
].map(([l, v]) => `<div class="kpi"><b>${{v}}</b><span>${{l}}</span></div>`).join('');

let focusCls = -1;
const clsList = document.getElementById('clsList');
function renderClsButtons() {{
  clsList.innerHTML = `<button class="cls-btn ${{focusCls===-1?'on':''}}" onclick="focusCls=-1;renderClsButtons();dirty=true">All Classes</button>` +
    META.classes.map((name, i) => i === 0 ? '' :
      `<button class="cls-btn ${{focusCls===i?'on':''}}" onclick="focusCls=focusCls===${{i}}?-1:${{i}};renderClsButtons();dirty=true"><span class="swatch" style="background:rgb(${{META.palette[i]}})"></span>${{name}}</button>`
    ).join('');
}}
renderClsButtons();

// WebGL setup
const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl', {{ antialias: true, alpha: false }});
if (!gl) {{ alert('WebGL not supported in this browser.'); }}

const VS_PT = `
attribute vec3 aPos;
attribute vec4 aCol;
attribute vec4 aAttr;
uniform mat4 uMVP;
uniform float uPtScale;
uniform float uZMax;
uniform float uZMin;
uniform float uZClip;
uniform int uMode;
uniform int uFocus;
uniform vec3 uPalette[7];
varying vec4 vCol;
varying float vSplat;
vec3 turbo(float t) {{
  t = clamp(t, 0.0, 1.0);
  return vec3(
    clamp(0.1357 + t*(4.615 - t*(42.66 - t*(132.13 - t*(152.94 - t*59.28)))), 0.0, 1.0),
    clamp(0.0914 + t*(2.264 + t*(1.402 - t*(14.42 - t*(18.92 - t*6.98)))), 0.0, 1.0),
    clamp(0.1067 + t*(12.64 - t*(60.58 - t*(110.36 - t*(89.90 - t*27.34)))), 0.0, 1.0)
  );
}}
void main() {{
  int cls = int(aAttr.x * 255.0 + 0.5);
  bool hide = (aPos.z > uZClip) || (uFocus >= 0 && cls != uFocus);
  vec4 clip = uMVP * vec4(aPos, 1.0);
  gl_Position = hide ? vec4(2.0, 2.0, 2.0, 1.0) : clip;
  float sz = max(1.5, uPtScale * (18.0 / max(1.5, clip.w)) * (0.6 + aAttr.w * 1.4));
  gl_PointSize = hide ? 0.0 : clamp(sz, 1.5, 24.0);
  vec3 c = aCol.rgb;
  if (uMode == 1) {{
    c = (cls==1)?uPalette[1]:(cls==2)?uPalette[2]:(cls==3)?uPalette[3]:(cls==4)?uPalette[4]:(cls==5)?uPalette[5]:(cls==6)?uPalette[6]:uPalette[0];
  }} else if (uMode == 2) {{
    c = turbo(aAttr.y);
  }} else if (uMode == 3) {{
    c = turbo((aPos.z - uZMin) / max(0.5, uZMax - uZMin));
  }} else if (uMode == 4) {{
    c = (aAttr.z > 0.002) ? vec3(0.32, 0.92, 0.56) : vec3(0.30, 0.36, 0.44);
  }}
  vCol = vec4(c, 1.0);
  vSplat = uMode == 0 ? 1.0 : 0.0;
}}`;

const FS_PT = `
precision mediump float;
varying vec4 vCol;
varying float vSplat;
void main() {{
  vec2 d = gl_PointCoord - 0.5;
  float r2 = dot(d, d);
  if (r2 > 0.25) discard;
  float alpha = mix(1.0, exp(-r2 * 10.0), vSplat * 0.65);
  gl_FragColor = vec4(vCol.rgb, alpha);
}}`;

const VS_LINE = `attribute vec3 aPos; uniform mat4 uMVP; void main(){{ gl_Position = uMVP * vec4(aPos, 1.0); gl_PointSize = 11.0; }}`;
const FS_LINE = `precision mediump float; uniform vec4 uColor; void main(){{ gl_FragColor = uColor; }}`;

function compile(src, type) {{
  const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}}
function link(vs, fs) {{
  const p = gl.createProgram(); gl.attachShader(p, compile(vs, gl.VERTEX_SHADER)); gl.attachShader(p, compile(fs, gl.FRAGMENT_SHADER));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}}

const progPt = link(VS_PT, FS_PT), progLine = link(VS_LINE, FS_LINE);
const ptBuffers = SETS.map(s => {{
  if (!s) return null;
  const bPos = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bPos); gl.bufferData(gl.ARRAY_BUFFER, s.pos, gl.STATIC_DRAW);
  const bCol = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bCol); gl.bufferData(gl.ARRAY_BUFFER, s.col, gl.STATIC_DRAW);
  const bAtr = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bAtr); gl.bufferData(gl.ARRAY_BUFFER, s.attr, gl.STATIC_DRAW);
  return {{ n: s.n, bPos, bCol, bAtr }};
}});

function makeLineBuf(pts) {{
  const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pts.flat()), gl.STATIC_DRAW);
  return {{ buf: b, n: pts.length }};
}}

const camLine = makeLineBuf(META.camTrack);
const gpsLine = makeLineBuf(META.gpsTrack);
const routeLine = makeLineBuf(META.routeTrack);
const replayLine = makeLineBuf(META.roverReplay);
const frustumSegs = [];
META.frustums.forEach(f => {{
  const c = f.c, k = f.corners;
  for (let i = 0; i < 4; i++) {{ frustumSegs.push(c, k[i], k[i], k[(i+1)%4]); }}
}});
const frustumBuf = makeLineBuf(frustumSegs);
const roverDotBuf = gl.createBuffer();

// Matrix math (column-major WebGL)
function perspective(fovy, aspect, near, far) {{
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}}
function lookAt(eye, target, up) {{
  let zx = eye[0]-target[0], zy = eye[1]-target[1], zz = eye[2]-target[2];
  let zl = Math.hypot(zx, zy, zz) || 1; zx/=zl; zy/=zl; zz/=zl;
  let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
  let xl = Math.hypot(xx, xy, xz) || 1; xx/=xl; xy/=xl; xz/=xl;
  let yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
  return new Float32Array([
    xx,yx,zx,0, xy,yy,zy,0, xz,yz,zz,0,
    -(xx*eye[0]+xy*eye[1]+xz*eye[2]), -(yx*eye[0]+yy*eye[1]+yz*eye[2]), -(zx*eye[0]+zy*eye[1]+zz*eye[2]), 1
  ]);
}}
function mul4(a, b) {{
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  return o;
}}

let srcIdx = 0, modeIdx = 0, ptScale = 3.2, zClip = META.zMax + 2.0;
let target = [0, 0, 0], yaw = 0.65, pitch = 0.45, dist = 34.0;
let dirty = true, playing = false, replayT = 0;

function updateZClip() {{
  const f = document.getElementById('zSl').value / 100;
  zClip = META.zMin + f * (META.zMax - META.zMin + 2.0);
  document.getElementById('zVal').textContent = zClip.toFixed(1);
  dirty = true;
}}
updateZClip();

window.setSource = i => {{
  if (!ptBuffers[i]) return;
  srcIdx = i;
  document.getElementById('srcCloud').classList.toggle('on', i === 0);
  document.getElementById('srcSplat').classList.toggle('on', i === 1);
  dirty = true;
}};
window.setMode = i => {{
  modeIdx = i;
  for (let j = 0; j < 5; j++) document.getElementById('m' + j).classList.toggle('on', j === i);
  dirty = true;
}};
window.preset = p => {{
  if (p === 'overview') {{ target = [0, 0, 0]; yaw = 0.55; pitch = 0.48; dist = 36; }}
  else if (p === 'top') {{ target = [0, 0, 0]; yaw = 0.16; pitch = 1.52; dist = 48; }}
  else if (p === 'street') {{ target = META.camTrack[4] || [0,0,0]; yaw = -0.15; pitch = 0.12; dist = 6.5; }}
  else if (p === 'rover' && META.roverReplay.length) {{
    const idx = Math.floor(replayT * (META.roverReplay.length - 1));
    target = [...META.roverReplay[idx]]; yaw = -0.25; pitch = 0.35; dist = 7.5;
  }}
  dirty = true;
}};
window.togglePlay = () => {{
  playing = !playing;
  document.getElementById('playBtn').textContent = playing ? 'Pause' : 'Play Rover';
  dirty = true;
}};
window.setReplayFrac = f => {{ replayT = Math.max(0, Math.min(1, f)); dirty = true; }};

// Pointer & keyboard controls
let dragging = 0;
canvas.oncontextmenu = e => e.preventDefault();
canvas.onpointerdown = e => {{ canvas.setPointerCapture(e.pointerId); dragging = (e.button === 2 || e.shiftKey) ? 2 : 1; }};
canvas.onpointerup = () => {{ dragging = 0; }};
canvas.onpointermove = e => {{
  if (!dragging) return;
  if (dragging === 1) {{
    yaw -= e.movementX * 0.0065;
    pitch = Math.max(-1.45, Math.min(1.55, pitch + e.movementY * 0.0065));
  }} else {{
    const s = dist * 0.0018;
    const rx = -Math.sin(yaw), ry = Math.cos(yaw);
    const fx = -Math.cos(yaw), fy = -Math.sin(yaw);
    target[0] -= (rx * e.movementX - fx * e.movementY) * s;
    target[1] -= (ry * e.movementX - fy * e.movementY) * s;
  }}
  dirty = true;
}};
canvas.onwheel = e => {{ e.preventDefault(); dist = Math.max(1.5, Math.min(140, dist * Math.exp(e.deltaY * 0.0012))); dirty = true; }};
window.addEventListener('keydown', e => {{
  const step = Math.max(0.4, dist * 0.04);
  const fx = -Math.cos(yaw), fy = -Math.sin(yaw), rx = -Math.sin(yaw), ry = Math.cos(yaw);
  if (e.key === 'w' || e.key === 'W') {{ target[0] += fx*step; target[1] += fy*step; dirty = true; }}
  if (e.key === 's' || e.key === 'S') {{ target[0] -= fx*step; target[1] -= fy*step; dirty = true; }}
  if (e.key === 'a' || e.key === 'A') {{ target[0] -= rx*step; target[1] -= ry*step; dirty = true; }}
  if (e.key === 'd' || e.key === 'D') {{ target[0] += rx*step; target[1] += ry*step; dirty = true; }}
}});

const palFlat = new Float32Array(META.palette.flat().map(v => v / 255));
let lastT = performance.now(), frames = 0;

function drawLine(obj, mode, mvp, color) {{
  if (!obj || obj.n === 0) return;
  gl.useProgram(progLine);
  gl.uniformMatrix4fv(gl.getUniformLocation(progLine, 'uMVP'), false, mvp);
  gl.uniform4fv(gl.getUniformLocation(progLine, 'uColor'), color);
  const loc = gl.getAttribLocation(progLine, 'aPos');
  gl.bindBuffer(gl.ARRAY_BUFFER, obj.buf);
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
  gl.drawArrays(mode, 0, obj.n);
}}

function render(now) {{
  requestAnimationFrame(render);
  if (playing && META.roverReplay.length > 1) {{
    replayT = (replayT + 0.004) % 1.0;
    document.getElementById('replaySlider').value = Math.round(replayT * 100);
    dirty = true;
  }}
  if (!dirty) return;
  dirty = false;
  frames++;
  if (now - lastT > 500) {{
    document.getElementById('fps').textContent = Math.round(frames * 1000 / (now - lastT)) + ' fps';
    frames = 0; lastT = now;
  }}

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.floor(canvas.clientWidth * dpr), h = Math.floor(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
  gl.viewport(0, 0, w, h);
  gl.clearColor(0.055, 0.082, 0.115, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

  const eye = [
    target[0] + dist * Math.cos(pitch) * Math.cos(yaw),
    target[1] + dist * Math.cos(pitch) * Math.sin(yaw),
    target[2] + dist * Math.sin(pitch)
  ];
  const mvp = mul4(perspective(0.9, w / Math.max(1, h), 0.1, 400.0), lookAt(eye, target, [0, 0, 1]));

  const pb = ptBuffers[srcIdx];
  if (pb) {{
    gl.useProgram(progPt);
    gl.uniformMatrix4fv(gl.getUniformLocation(progPt, 'uMVP'), false, mvp);
    gl.uniform1f(gl.getUniformLocation(progPt, 'uPtScale'), ptScale * dpr);
    gl.uniform1f(gl.getUniformLocation(progPt, 'uZMin'), META.zMin);
    gl.uniform1f(gl.getUniformLocation(progPt, 'uZMax'), META.zMax);
    gl.uniform1f(gl.getUniformLocation(progPt, 'uZClip'), zClip);
    gl.uniform1i(gl.getUniformLocation(progPt, 'uMode'), modeIdx);
    gl.uniform1i(gl.getUniformLocation(progPt, 'uFocus'), focusCls);
    gl.uniform3fv(gl.getUniformLocation(progPt, 'uPalette[0]'), palFlat);

    const lPos = gl.getAttribLocation(progPt, 'aPos');
    gl.bindBuffer(gl.ARRAY_BUFFER, pb.bPos); gl.enableVertexAttribArray(lPos); gl.vertexAttribPointer(lPos, 3, gl.FLOAT, false, 0, 0);
    const lCol = gl.getAttribLocation(progPt, 'aCol');
    gl.bindBuffer(gl.ARRAY_BUFFER, pb.bCol); gl.enableVertexAttribArray(lCol); gl.vertexAttribPointer(lCol, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    const lAtr = gl.getAttribLocation(progPt, 'aAttr');
    gl.bindBuffer(gl.ARRAY_BUFFER, pb.bAtr); gl.enableVertexAttribArray(lAtr); gl.vertexAttribPointer(lAtr, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.drawArrays(gl.POINTS, 0, pb.n);
  }}

  if (document.getElementById('ovCam').checked) {{
    drawLine(camLine, gl.LINE_STRIP, mvp, [0.35, 0.90, 1.0, 0.95]);
    drawLine(frustumBuf, gl.LINES, mvp, [0.35, 0.85, 1.0, 0.55]);
  }}
  if (document.getElementById('ovGps').checked) {{
    drawLine(gpsLine, gl.LINE_STRIP, mvp, [0.98, 0.72, 0.24, 0.95]);
  }}
  if (document.getElementById('ovRoute').checked) {{
    drawLine(routeLine, gl.LINE_STRIP, mvp, [0.42, 0.96, 0.55, 0.98]);
  }}
  if (document.getElementById('ovReplay').checked && META.roverReplay.length) {{
    drawLine(replayLine, gl.LINE_STRIP, mvp, [1.0, 0.92, 0.35, 0.92]);
    const idx = Math.min(META.roverReplay.length - 1, Math.floor(replayT * (META.roverReplay.length - 1)));
    const rp = META.roverReplay[idx];
    gl.bindBuffer(gl.ARRAY_BUFFER, roverDotBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([rp[0], rp[1], rp[2] + 0.15]), gl.DYNAMIC_DRAW);
    drawLine({{ buf: roverDotBuf, n: 1 }}, gl.POINTS, mvp, [1.0, 0.25, 0.35, 1.0]);
  }}
}}
window.addEventListener('resize', () => {{ dirty = true; }});
requestAnimationFrame(render);
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interactive offline WebGL 3D explorer for Bengaluru stage.")
    parser.add_argument("--stage", default=None, help="Stage name or path")
    parser.add_argument("--max-points", type=int, default=85000, help="Max dense cloud points embedded in viewer")
    args = parser.parse_args()
    stage_dir = resolve_stage_dir(args.stage)
    out = build_interactive_viewer(stage_dir, max_points=args.max_points)
    print("Built WebGL 3D explorer:", out)


if __name__ == "__main__":
    main()
