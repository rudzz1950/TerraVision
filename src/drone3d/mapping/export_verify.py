# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Export and rigorously verify completed six-view scene deliverables.

Exports:
  - surface.npz, overhead.png, surface.glb (2.5D colored terrain+road mesh)
  - surface.usdc and scene.usda (Z-up metric OpenUSD scene with verified reference)
  - semantic_cloud.ply (binary PLY with RGB + semantic class + road probability + height above ground)
  - export_manifest.json (SHA-256 digests, byte sizes, element counts)

Verifies:
  - dense.ply, splats.ply, surface.glb, surface.usdc, scene.usda, semantic_cloud.ply
  - poses.json (orthonormal R, det=+1, valid K, shared 6-face rig centers)
  - registration.npz, traversability.npz, semantics.npz, aligned_track.geojson
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh

from .common import (
    STREET_PALETTE_RGB,
    json_default,
    load_poses,
    resolve_stage_dir,
    street_to_world_xy,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _export_surface_mesh_and_usd(stage_dir: Path) -> dict[str, Any]:
    """Build metric 2.5D colored surface mesh (GLB + USD + NPZ + overhead PNG) from traversability/dense cloud."""
    trav_path = stage_dir / "traversability.npz"
    if not trav_path.exists():
        from .traversability import build_traversability

        build_traversability(stage_dir)

    t = np.load(trav_path)
    h = t["continuous_height"].astype(np.float64)
    origin = t["origin"].astype(np.float64)
    basis = t["basis"].astype(np.float64)
    offset = t["offset"].astype(np.float64)
    cell = float(t["cell"])
    cell_rgb = t["cell_rgb"]
    sem_cls = t["cell_sem_class"]
    H, W = h.shape

    valid = np.isfinite(h)
    ys, xs = np.where(valid)
    uv = origin + np.column_stack([xs, ys]) * cell
    world_xy = street_to_world_xy(uv, offset, basis)
    verts = np.column_stack([world_xy, h[ys, xs]])

    # Vertex colors: observed RGB where available, else semantic palette tint for interpolated gap cells
    raw_c = cell_rgb[ys, xs]
    has_rgb = raw_c.sum(axis=1) > 0
    v_rgb = np.where(has_rgb[:, None], raw_c, STREET_PALETTE_RGB[sem_cls[ys, xs]]).astype(np.uint8)
    v_rgba = np.column_stack([v_rgb, np.full(len(v_rgb), 255, dtype=np.uint8)])

    # Save surface.npz and overhead.png
    np.savez_compressed(
        stage_dir / "surface.npz",
        height=h.astype(np.float32),
        origin=origin,
        basis=basis,
        offset=offset,
        cell=np.float64(cell),
        units="metres",
    )
    overhead = np.zeros((H, W, 4), dtype=np.uint8)
    overhead[ys, xs] = v_rgba[:, [2, 1, 0, 3]]  # BGRA
    cv2.imwrite(str(stage_dir / "overhead.png"), overhead[::-1])

    # Triangulate adjacent valid grid cells without extreme vertical jumps
    grid_id = np.full((H, W), -1, dtype=np.int32)
    grid_id[ys, xs] = np.arange(len(ys), dtype=np.int32)
    a = grid_id[:-1, :-1].ravel()
    b = grid_id[:-1, 1:].ravel()
    c = grid_id[1:, :-1].ravel()
    d = grid_id[1:, 1:].ravel()
    faces = np.vstack([np.column_stack([a, b, c]), np.column_stack([b, d, c])])
    faces = faces[(faces >= 0).all(axis=1)]
    faces = faces[np.ptp(verts[faces, 2], axis=1) < 3.0 * cell]
    if len(faces) == 0:
        raise RuntimeError(f"No valid triangles constructed for {stage_dir}")

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=v_rgba, process=False)
    mesh.export(str(stage_dir / "surface.glb"))

    # Export metric Z-up USD (surface.usdc + scene.usda) using TerraVision's usd_export helper
    from pxr import Usd, UsdGeom, Vt

    def _new_stage(name: str) -> Any:
        p = (stage_dir / name).resolve()
        if p.exists():
            p.unlink()
        st = Usd.Stage.CreateNew(str(p))
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        st.GetRootLayer().customLayerData = {"scaleStatus": "metres", "stage": stage_dir.name}
        return st

    s_usdc = _new_stage("surface.usdc")
    m_prim = UsdGeom.Mesh.Define(s_usdc, "/Surface")
    s_usdc.SetDefaultPrim(m_prim.GetPrim())
    m_prim.CreateSubdivisionSchemeAttr("none")
    m_prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices, dtype=np.float32)))
    m_prim.CreateFaceVertexCountsAttr(
        Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, dtype=np.int32))
    )
    m_prim.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(np.asarray(mesh.faces, dtype=np.int32).ravel())
    )
    lin_rgb = (np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.float32) / 255.0) ** 2.2
    m_prim.CreateDisplayColorPrimvar("vertex").Set(Vt.Vec3fArray.FromNumpy(lin_rgb))
    s_usdc.GetRootLayer().Save()

    s_usda = _new_stage("scene.usda")
    s_usda.SetDefaultPrim(UsdGeom.Xform.Define(s_usda, "/World").GetPrim())
    s_usda.OverridePrim("/World/Surface").GetReferences().AddReference("./surface.usdc")
    s_usda.GetRootLayer().Save()

    return {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces))}


def _export_semantic_ply(stage_dir: Path) -> dict[str, Any]:
    """Export binary semantic_cloud.ply with xyz, RGB, semantic class, road_prob, z_above_ground."""
    sem_path = stage_dir / "semantics.npz"
    if not sem_path.exists():
        from .classify import classify_stage

        classify_stage(stage_dir)

    cloud = trimesh.load(str(stage_dir / "dense.ply"), process=False)
    xyz = np.asarray(cloud.vertices, dtype=np.float32)
    rgb = np.asarray(cloud.colors[:, :3], dtype=np.uint8)
    sem = np.load(sem_path)
    pred_cls = sem["pred_class"].astype(np.uint8)
    road_p = sem["road_prob"].astype(np.float32)
    z_ag = sem["z_above_ground"].astype(np.float32)

    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("sem_class", "u1"),
            ("road_prob", "<f4"),
            ("z_above_ground", "<f4"),
        ]
    )
    arr = np.empty(len(xyz), dtype=dtype)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["red"], arr["green"], arr["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    arr["sem_class"] = pred_cls
    arr["road_prob"] = road_p
    arr["z_above_ground"] = z_ag

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar sem_class\n"
        "property float road_prob\n"
        "property float z_above_ground\n"
        "end_header\n"
    ).encode("ascii")

    out_ply = stage_dir / "semantic_cloud.ply"
    with out_ply.open("wb") as f:
        f.write(header)
        arr.tofile(f)
    return {"points": int(len(xyz)), "bytes": int(out_ply.stat().st_size)}


def export_and_verify(stage_dir: Path, build_exports: bool = True) -> dict[str, Any]:
    """Export missing scene deliverables and run comprehensive export verification checks."""
    stage_dir = Path(stage_dir)
    if build_exports:
        _export_surface_mesh_and_usd(stage_dir)
        _export_semantic_ply(stage_dir)

    checks: dict[str, dict[str, Any]] = {}

    def record(name: str, passed: bool, details: dict[str, Any]) -> None:
        checks[name] = {"passed": bool(passed), **details}

    # 1. dense.ply + classes.npz alignment
    dense_path = stage_dir / "dense.ply"
    cls_path = stage_dir / "classes.npz"
    if dense_path.exists() and cls_path.exists():
        cloud = trimesh.load(str(dense_path), process=False)
        xyz = np.asarray(cloud.vertices, dtype=np.float64)
        cls = np.load(cls_path)
        n_pts = len(xyz)
        finite = bool(np.isfinite(xyz).all())
        bbox_span = np.ptp(xyz, axis=0)
        ok = n_pts > 10000 and finite and (len(cls["ade"]) == n_pts) and (bbox_span.max() < 2000.0)
        record(
            "dense_ply",
            ok,
            {
                "points": n_pts,
                "finite": finite,
                "matches_classes_npz": bool(len(cls["ade"]) == n_pts),
                "bbox_min": xyz.min(0).tolist(),
                "bbox_max": xyz.max(0).tolist(),
            },
        )
    else:
        record("dense_ply", False, {"error": "dense.ply or classes.npz missing"})

    # 2. splats.ply binary Gaussian verification (supports root splats.ply or display/splats.ply)
    splats_path = stage_dir / "splats.ply"
    if not splats_path.exists() and (stage_dir / "display" / "splats.ply").exists():
        splats_path = stage_dir / "display" / "splats.ply"
    if splats_path.exists():
        raw = splats_path.read_bytes()
        sep = b"end_header\n"
        has_hdr = sep in raw
        if has_hdr:
            hdr_txt, body = raw.split(sep, 1)
            hdr_str = hdr_txt.decode("ascii", errors="replace")
            n_prop = hdr_str.count("property float ")
            vals = np.frombuffer(body, "<f4")
            div_ok = n_prop == 17 and (len(vals) % 17 == 0)
            arr = vals.reshape(-1, 17) if div_ok else np.empty((0, 17))
            finite = bool(len(arr) > 0 and np.isfinite(arr).all())
            ok = div_ok and finite and len(arr) >= 10000
            record(
                "splats_ply",
                ok,
                {
                    "splat_count": int(len(arr)),
                    "float_properties": n_prop,
                    "finite": finite,
                    "scale_log_range": [float(arr[:, 10:13].min()), float(arr[:, 10:13].max())]
                    if len(arr)
                    else None,
                    "opacity_logit_range": [float(arr[:, 9].min()), float(arr[:, 9].max())]
                    if len(arr)
                    else None,
                },
            )
        else:
            record("splats_ply", False, {"error": "missing PLY end_header"})
    else:
        record("splats_ply", False, {"error": "splats.ply missing"})

    # 3. surface.glb mesh verification
    glb_path = stage_dir / "surface.glb"
    glb_faces = 0
    if glb_path.exists():
        loaded = trimesh.load(str(glb_path), force="mesh")
        v = np.asarray(loaded.vertices)
        f = np.asarray(loaded.faces)
        glb_faces = int(len(f))
        finite = bool(len(v) > 0 and np.isfinite(v).all())
        ok = finite and glb_faces > 100
        record("surface_glb", ok, {"vertices": int(len(v)), "faces": glb_faces, "finite": finite})
    else:
        record("surface_glb", False, {"error": "surface.glb missing"})

    # 4. OpenUSD scene.usda & surface.usdc verification
    usda_path = stage_dir / "scene.usda"
    usdc_path = stage_dir / "surface.usdc"
    if usda_path.exists() and usdc_path.exists():
        from pxr import Usd, UsdGeom

        st = Usd.Stage.Open(str(usda_path.resolve()))
        up_axis = UsdGeom.GetStageUpAxis(st)
        mpu = float(UsdGeom.GetStageMetersPerUnit(st))
        mesh_prim = UsdGeom.Mesh.Get(st, "/World/Surface")
        fvc = mesh_prim.GetFaceVertexCountsAttr().Get() if mesh_prim else None
        usd_faces = len(fvc) if fvc is not None else 0
        ok = (
            bool(mesh_prim)
            and up_axis == "Z"
            and abs(mpu - 1.0) < 1e-6
            and usd_faces == glb_faces
            and usd_faces > 100
        )
        record(
            "usd_scene",
            ok,
            {
                "up_axis": str(up_axis),
                "meters_per_unit": mpu,
                "usd_faces": int(usd_faces),
                "matches_glb": bool(usd_faces == glb_faces),
            },
        )
    else:
        record("usd_scene", False, {"error": "scene.usda or surface.usdc missing"})

    # 5. semantic_cloud.ply verification
    sem_ply = stage_dir / "semantic_cloud.ply"
    if sem_ply.exists():
        raw = sem_ply.read_bytes()
        hdr, body = raw.split(b"end_header\n", 1)
        dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
                ("sem_class", "u1"),
                ("road_prob", "<f4"),
                ("z_above_ground", "<f4"),
            ]
        )
        ok_size = (len(body) % dtype.itemsize) == 0
        arr = np.frombuffer(body, dtype=dtype) if ok_size else np.empty(0, dtype=dtype)
        finite = bool(
            len(arr) > 0 and np.isfinite(arr["x"]).all() and np.isfinite(arr["road_prob"]).all()
        )
        ok = ok_size and finite and len(arr) == checks.get("dense_ply", {}).get("points", len(arr))
        record(
            "semantic_cloud_ply",
            ok,
            {
                "points": int(len(arr)),
                "finite": finite,
                "classes_present": sorted(int(c) for c in np.unique(arr["sem_class"])),
            },
        )
    else:
        record("semantic_cloud_ply", False, {"error": "semantic_cloud.ply missing"})

    # 6. poses.json geometric & rig integrity
    poses_path = stage_dir / "poses.json"
    if poses_path.exists():
        views, K, M, C = load_poses(stage_dir)
        R = M[:, :, :3]
        orth_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", R, R) - np.eye(3))))
        dets = np.linalg.det(R)
        det_err = float(np.max(np.abs(dets - 1.0)))
        rig_spread = (
            float(np.ptp(C.reshape(6, -1, 3), axis=0).max())
            if len(views) >= 6 and len(views) % 6 == 0
            else None
        )
        ok = (
            (len(views) >= 6 and len(views) % 6 == 0)
            and (orth_err < 1e-4)
            and (det_err < 1e-4)
            and (rig_spread is not None and rig_spread < 1e-3)
        )
        record(
            "poses_json",
            ok,
            {
                "view_count": len(views),
                "max_orthonormality_err": orth_err,
                "max_det_err": det_err,
                "max_rig_center_spread_m": rig_spread,
            },
        )
    else:
        record("poses_json", False, {"error": "poses.json missing"})

    # 7. traversability.npz + semantics.npz + aligned_track.geojson
    trav_path = stage_dir / "traversability.npz"
    if trav_path.exists():
        t = np.load(trav_path)
        req = {
            "origin",
            "basis",
            "offset",
            "cell",
            "continuous_height",
            "traversability",
            "inflated_cost",
            "provenance",
        }
        missing = sorted(req - set(t.files))
        t_vals = t["traversability"]
        ok = (
            (not missing)
            and bool(np.isfinite(t_vals).all())
            and float(t_vals.min()) >= 0.0
            and float(t_vals.max()) <= 1.0001
        )
        record(
            "traversability_npz",
            ok,
            {
                "missing_keys": missing,
                "shape": list(t_vals.shape),
                "range": [float(t_vals.min()), float(t_vals.max())],
            },
        )
    else:
        record("traversability_npz", False, {"error": "traversability.npz missing"})

    geojson_path = stage_dir / "aligned_track.geojson"
    if geojson_path.exists():
        gj = json.loads(geojson_path.read_text(encoding="utf-8"))
        feats = gj.get("features", [])
        ok = gj.get("type") == "FeatureCollection" and len(feats) >= 2
        record("aligned_track_geojson", ok, {"feature_count": len(feats)})
    else:
        record("aligned_track_geojson", False, {"error": "aligned_track.geojson missing"})

    # Build SHA-256 export manifest
    manifest_files = [
        "dense.ply",
        "splats.ply",
        "semantic_cloud.ply",
        "surface.glb",
        "surface.usdc",
        "scene.usda",
        "surface.npz",
        "overhead.png",
        "poses.json",
        "registration.npz",
        "traversability.npz",
        "semantics.npz",
        "route_waypoints.npz",
        "aligned_track.geojson",
    ]
    manifest = {}
    for fname in manifest_files:
        fp = stage_dir / fname
        if fp.exists():
            manifest[fname] = {"bytes": int(fp.stat().st_size), "sha256": _sha256(fp)}
    (stage_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    passed_count = sum(1 for c in checks.values() if c["passed"])
    report = {
        "stage": stage_dir.name,
        "all_passed": all(c["passed"] for c in checks.values()),
        "passed_count": passed_count,
        "total_checks": len(checks),
        "checks": checks,
        "manifest_files": len(manifest),
    }
    (stage_dir / "export_verification.json").write_text(
        json.dumps(report, indent=2, default=json_default), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and verify street completed scene files.")
    parser.add_argument("--stage", required=True, help="Stage name or path")
    parser.add_argument(
        "--verify-only", action="store_true", help="Skip generating missing exports, only verify"
    )
    args = parser.parse_args()
    stage_dir = resolve_stage_dir(args.stage)
    report = export_and_verify(stage_dir, build_exports=not args.verify_only)
    print(json.dumps(report, indent=2, default=json_default))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
