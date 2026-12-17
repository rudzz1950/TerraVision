# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Validate real-world metric scale and GPS/OSM alignment for six-view stages.

Cross-checks reconstructed camera trajectories and 3D street geometry against:
1. Exact WGS84 ellipsoid ENU projection of Panoramax STAC GPS coordinates & timestamps.
2. Leave-one-out / pairwise step-ratio scale uncertainty and similarity residuals.
3. Panoramax reported compass azimuths (view:azimuth) vs reconstructed camera forward vectors.
4. OpenStreetMap (area.osm) highway centerlines and nearby building footprints.
5. Physical sanity priors (camera mounting height above reconstructed road surface, road width).
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh

from .common import (
    json_default,
    load_poses,
    local_enu_to_wgs84,
    resolve_stage_dir,
    wgs84_to_local_enu,
)


def _point_to_segments_distance(
    pts: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray
) -> np.ndarray:
    """Compute minimum Euclidean distance from each 2D point (N,2) to segments (M,2)->(M,2)."""
    if len(seg_a) == 0:
        return np.full(len(pts), np.nan, dtype=np.float64)
    ab = seg_b - seg_a  # (M, 2)
    ab_len2 = np.sum(ab * ab, axis=1)  # (M,)
    ab_len2_safe = np.maximum(ab_len2, 1e-12)
    out = np.full(len(pts), np.inf, dtype=np.float64)
    # Process in chunks to keep memory small
    chunk = 2048
    for i in range(0, len(pts), chunk):
        p = pts[i : i + chunk]  # (B, 2)
        ap = p[:, None, :] - seg_a[None, :, :]  # (B, M, 2)
        t = np.sum(ap * ab[None, :, :], axis=2) / ab_len2_safe[None, :]
        t = np.clip(t, 0.0, 1.0)
        proj = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d2 = np.sum((p[:, None, :] - proj) ** 2, axis=2)
        out[i : i + chunk] = np.sqrt(np.min(d2, axis=1))
    return out


def _parse_osm(osm_path: Path, lon0: float, lat0: float, radius_m: float = 120.0) -> dict[str, Any]:
    """Parse local OpenStreetMap highways and building footprints in local ENU metres."""
    tree = ET.parse(osm_path)
    root = tree.getroot()
    nodes: dict[str, tuple[float, float]] = {}
    for nd in root.findall("node"):
        nodes[nd.attrib["id"]] = (float(nd.attrib["lon"]), float(nd.attrib["lat"]))

    highways = []
    buildings = []
    for way in root.findall("way"):
        tags = {t.attrib["k"]: t.attrib["v"] for t in way.findall("tag")}
        is_hw = "highway" in tags
        is_bld = "building" in tags
        if not (is_hw or is_bld):
            continue
        refs = [nd.attrib["ref"] for nd in way.findall("nd") if nd.attrib["ref"] in nodes]
        if len(refs) < 2:
            continue
        lonlat = np.array([nodes[r] for r in refs], dtype=np.float64)
        enu = wgs84_to_local_enu(lonlat[:, 0], lonlat[:, 1], lon0, lat0)
        if np.min(np.linalg.norm(enu, axis=1)) > radius_m:
            continue
        entry = {"id": way.attrib["id"], "tags": tags, "enu": enu}
        if is_hw:
            highways.append(entry)
        if is_bld:
            buildings.append(entry)
    return {"highways": highways, "buildings": buildings}


def _parse_rational(val: str | None) -> float | None:
    if not val:
        return None
    if "/" in val:
        num, den = val.split("/", 1)
        return float(num) / float(den)
    return float(val)


def _angle_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed minimal angle difference (a - b) in [-180, 180]."""
    return (a - b + 180.0) % 360.0 - 180.0


def validate_geo(stage_dir: Path, metadata_dir: Path | None = None) -> dict[str, Any]:
    """Run comprehensive metric scale, GPS, compass, and OSM alignment validation."""
    stage_dir = Path(stage_dir)
    reg = np.load(stage_dir / "registration.npz")
    views, K, M, C_all = load_poses(stage_dir)
    metadata_dir = metadata_dir or stage_dir
    n_frames = len(reg["gps"])
    C_front = C_all[:n_frames]
    R_front = M[:n_frames, :, :3]

    # 1. Exact WGS84 ENU projection vs stored linear approximation
    gps_ll = reg["gps"].astype(np.float64)  # (14, 2) lon, lat
    lon0, lat0 = float(gps_ll[0, 0]), float(gps_ll[0, 1])
    enu_exact = wgs84_to_local_enu(gps_ll[:, 0], gps_ll[:, 1], lon0, lat0)
    xy_approx = reg["xy"].astype(np.float64)
    approx_diff_m = np.linalg.norm(enu_exact - xy_approx, axis=1)

    # 2. Trajectory & scale comparison
    gps_steps = np.linalg.norm(np.diff(enu_exact, axis=0), axis=1)
    cam_steps_xy = np.linalg.norm(np.diff(C_front[:, :2], axis=0), axis=1)
    cam_steps_3d = np.linalg.norm(np.diff(C_front, axis=0), axis=1)
    gps_path_m = float(np.sum(gps_steps))
    cam_path_xy_m = float(np.sum(cam_steps_xy))
    cam_path_3d_m = float(np.sum(cam_steps_3d))

    # End-to-end chord length
    gps_chord_m = float(np.linalg.norm(enu_exact[-1] - enu_exact[0]))
    cam_chord_xy_m = float(np.linalg.norm(C_front[-1, :2] - C_front[0, :2]))

    # Residuals between reconstructed camera XY and exact WGS84 GPS ENU
    err_vec = C_front[:, :2] - enu_exact
    err_norm = np.linalg.norm(err_vec, axis=1)
    gps_rmse_m = float(np.sqrt(np.mean(err_norm**2)))
    gps_mae_m = float(np.mean(err_norm))
    gps_max_m = float(np.max(err_norm))

    # Decompose residual into along-track and cross-track components
    travel_dir = enu_exact[-1] - enu_exact[0]
    travel_dir /= np.linalg.norm(travel_dir)
    cross_dir = np.array([-travel_dir[1], travel_dir[0]])
    along_err = err_vec @ travel_dir
    cross_err = err_vec @ cross_dir

    # Optimal 2D similarity (s, R, t) from C_front[:,:2] to enu_exact -> residual scale factor
    Xc = C_front[:, :2] - C_front[:, :2].mean(0)
    Yc = enu_exact - enu_exact.mean(0)
    u, s_sv, vt = np.linalg.svd(Xc.T @ Yc)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
        s_sv[-1] *= -1
    R_sim = u @ vt
    residual_scale_ratio = float(s_sv.sum() / np.sum(Xc * Xc))
    residual_yaw_deg = float(np.rad2deg(np.arctan2(R_sim[1, 0], R_sim[0, 0])))
    sim_fit = residual_scale_ratio * Xc @ R_sim + enu_exact.mean(0)
    sim_rmse_m = float(np.sqrt(np.mean(np.sum((sim_fit - enu_exact) ** 2, axis=1))))

    # Leave-one-out jackknife uncertainty on scale factor
    loo_scales = []
    for k in range(n_frames):
        idx = [i for i in range(n_frames) if i != k]
        Xk = C_front[idx, :2] - C_front[idx, :2].mean(0)
        Yk = enu_exact[idx] - enu_exact[idx].mean(0)
        uk, sk, vtk = np.linalg.svd(Xk.T @ Yk)
        if np.linalg.det(uk @ vtk) < 0:
            uk[:, -1] *= -1
            sk[-1] *= -1
        loo_scales.append(float(sk.sum() / np.sum(Xk * Xk)))
    loo_scales_arr = np.array(loo_scales)
    scale_jackknife_std = float(
        np.sqrt((n_frames - 1) / n_frames * np.sum((loo_scales_arr - loo_scales_arr.mean()) ** 2))
    )

    # Non-zero step ratios (skip near-stationary steps < 0.5 m)
    moving = gps_steps > 0.5
    step_ratios = (cam_steps_xy[moving] / gps_steps[moving]) if moving.any() else np.array([])

    # 3. Panoramax metadata: timestamps, speed, EXIF altitude, compass azimuth
    meta_records = json.loads((metadata_dir / "meta.json").read_bytes().decode("utf-8"))
    # Match each registered GPS point to its metadata record (indices 2..15)
    meta_matched = []
    for lon, lat in gps_ll:
        dists = [np.hypot(m["bbox"][0] - lon, m["bbox"][1] - lat) for m in meta_records]
        meta_matched.append(meta_records[int(np.argmin(dists))])

    timestamps = [
        datetime.fromisoformat(m["properties"]["datetime"].replace("Z", "+00:00")).timestamp()
        for m in meta_matched
    ]
    dt = np.diff(timestamps)
    gps_speeds_mps = gps_steps / np.maximum(dt, 1e-3)
    cam_speeds_mps = cam_steps_xy / np.maximum(dt, 1e-3)

    altitudes = [
        _parse_rational(m["properties"].get("exif", {}).get("Exif.GPSInfo.GPSAltitude"))
        for m in meta_matched
    ]
    valid_alt = [a for a in altitudes if a is not None]
    alt_span_m = float(max(valid_alt) - min(valid_alt)) if valid_alt else None
    cam_z_span_m = float(np.ptp(C_front[:, 2]))

    # Forward camera viewing axis in world ENU: R_front[i, 2, :] is +Z (optical axis) in world coords
    cam_fwd = R_front[:, 2, :]
    # Compass azimuth: 0 deg = North (+Y), 90 deg = East (+X), clockwise
    cam_azimuth_deg = (np.rad2deg(np.arctan2(cam_fwd[:, 0], cam_fwd[:, 1])) + 360.0) % 360.0
    reported_azimuth_deg = np.array(
        [float(m["properties"].get("view:azimuth", np.nan)) for m in meta_matched], dtype=np.float64
    )
    gps_travel_bearing_deg = float(
        (np.rad2deg(np.arctan2(travel_dir[0], travel_dir[1])) + 360.0) % 360.0
    )
    az_diff_deg = _angle_diff_deg(cam_azimuth_deg, reported_azimuth_deg)

    # 4. Physical sanity checks from 3D dense point cloud: camera height above road & road width
    cloud = trimesh.load(str(stage_dir / "dense.ply"), process=False)
    xyz = np.asarray(cloud.vertices, dtype=np.float64)
    cls = np.load(stage_dir / "classes.npz")
    road_pts = xyz[cls["ade"] == 6]

    cam_heights_above_road = []
    for c in C_front:
        d2 = (road_pts[:, 0] - c[0]) ** 2 + (road_pts[:, 1] - c[1]) ** 2
        near = road_pts[d2 < 3.0**2]
        if len(near) >= 20:
            cam_heights_above_road.append(float(c[2] - np.median(near[:, 2])))
    median_cam_height_m = (
        float(np.median(cam_heights_above_road)) if cam_heights_above_road else None
    )

    # Estimate road cross-track width (5th-95th percentile across street axis)
    road_rel = road_pts[:, :2] - enu_exact[0]
    road_along = road_rel @ travel_dir
    road_cross = road_rel @ cross_dir
    in_corridor = (road_along >= -2.0) & (road_along <= gps_chord_m + 2.0)
    road_width_p5_p95_m = (
        float(
            np.percentile(road_cross[in_corridor], 95) - np.percentile(road_cross[in_corridor], 5)
        )
        if np.sum(in_corridor) > 100
        else None
    )

    # 5. OpenStreetMap validation (highways + building footprints)
    osm_path = metadata_dir / "area.osm"
    osm_metrics: dict[str, Any] = {"available": False}
    osm_data = None
    if osm_path.exists():
        osm_data = _parse_osm(osm_path, lon0, lat0, radius_m=120.0)
        # Collect highway segments
        hw_a, hw_b = [], []
        best_hw = None
        best_hw_dist = np.inf
        for hw in osm_data["highways"]:
            pts = hw["enu"]
            sa, sb = pts[:-1], pts[1:]
            d_gps = _point_to_segments_distance(enu_exact, sa, sb)
            mean_d = float(np.mean(d_gps))
            if mean_d < best_hw_dist:
                best_hw_dist = mean_d
                best_hw = hw
            hw_a.append(sa)
            hw_b.append(sb)

        if hw_a:
            all_hw_a = np.vstack(hw_a)
            all_hw_b = np.vstack(hw_b)
            gps_to_osm_hw = _point_to_segments_distance(enu_exact, all_hw_a, all_hw_b)
            cam_to_osm_hw = _point_to_segments_distance(C_front[:, :2], all_hw_a, all_hw_b)
            # Sample up to 20k road points for OSM centerline offset
            rng = np.random.default_rng(42)
            road_sub = road_pts[
                rng.choice(len(road_pts), min(20000, len(road_pts)), replace=False), :2
            ]
            road_to_osm_hw = _point_to_segments_distance(road_sub, all_hw_a, all_hw_b)

            # Check OSM highway bearing alignment
            hw_bearing_deg = None
            hw_heading_err_deg = None
            if best_hw is not None and len(best_hw["enu"]) >= 2:
                # Find segment closest to trajectory midpoint
                mid = enu_exact.mean(0, keepdims=True)
                seg_d = [
                    float(
                        _point_to_segments_distance(
                            mid, best_hw["enu"][k : k + 1], best_hw["enu"][k + 1 : k + 2]
                        )[0]
                    )
                    for k in range(len(best_hw["enu"]) - 1)
                ]
                k_best = int(np.argmin(seg_d))
                seg_v = best_hw["enu"][k_best + 1] - best_hw["enu"][k_best]
                if seg_v @ travel_dir < 0:
                    seg_v = -seg_v
                hw_bearing_deg = float((np.rad2deg(np.arctan2(seg_v[0], seg_v[1])) + 360.0) % 360.0)
                hw_heading_err_deg = float(
                    abs(
                        _angle_diff_deg(
                            np.array([gps_travel_bearing_deg]), np.array([hw_bearing_deg])
                        )[0]
                    )
                )

            # Check building points vs OSM building footprints
            bld_a, bld_b = [], []
            for bld in osm_data["buildings"]:
                pts = bld["enu"]
                if len(pts) >= 2:
                    bld_a.append(pts[:-1])
                    bld_b.append(pts[1:])
            bld_to_osm_median_m = None
            if bld_a:
                all_ba = np.vstack(bld_a)
                all_bb = np.vstack(bld_b)
                bld_pts = xyz[np.isin(cls["ade"], [0, 1])]
                if len(bld_pts) > 50:
                    bld_sub = bld_pts[
                        rng.choice(len(bld_pts), min(10000, len(bld_pts)), replace=False), :2
                    ]
                    bld_d = _point_to_segments_distance(bld_sub, all_ba, all_bb)
                    bld_to_osm_median_m = float(np.median(bld_d))

            osm_metrics = {
                "available": True,
                "local_highways_count": len(osm_data["highways"]),
                "local_buildings_count": len(osm_data["buildings"]),
                "matched_way_id": best_hw["id"] if best_hw else None,
                "matched_way_tags": best_hw["tags"] if best_hw else {},
                "gps_to_osm_centerline_rmse_m": float(np.sqrt(np.mean(gps_to_osm_hw**2))),
                "cam_to_osm_centerline_rmse_m": float(np.sqrt(np.mean(cam_to_osm_hw**2))),
                "cam_to_osm_centerline_max_m": float(np.max(cam_to_osm_hw)),
                "road_pts_to_osm_centerline_median_m": float(np.median(road_to_osm_hw)),
                "osm_highway_bearing_deg": hw_bearing_deg,
                "trajectory_vs_osm_bearing_err_deg": hw_heading_err_deg,
                "building_pts_to_osm_footprint_median_m": bld_to_osm_median_m,
            }

    # 6. Validation gates / checks
    checks = {
        "scale_within_10pct_of_gps": bool(0.90 <= (cam_path_xy_m / max(gps_path_m, 1e-6)) <= 1.10),
        "gps_rmse_below_4m": bool(gps_rmse_m < 4.0),
        "cross_track_rmse_below_2m": bool(float(np.sqrt(np.mean(cross_err**2))) < 2.0),
        "compass_heading_within_20deg": bool(float(np.median(np.abs(az_diff_deg))) < 20.0),
        "camera_height_plausible_0p8_to_2p6m": bool(
            median_cam_height_m is not None and 0.8 <= median_cam_height_m <= 2.6
        ),
        "osm_centerline_within_5m": bool(
            osm_metrics.get("available") and osm_metrics["cam_to_osm_centerline_rmse_m"] < 5.0
        ),
    }

    report: dict[str, Any] = {
        "stage": stage_dir.name,
        "origin_wgs84_lonlat": [lon0, lat0],
        "stored_registration_scale": float(reg["scale"]),
        "linear_vs_wgs84_enu_max_diff_m": float(np.max(approx_diff_m)),
        "path_length_gps_m": gps_path_m,
        "path_length_camera_xy_m": cam_path_xy_m,
        "path_length_camera_3d_m": cam_path_3d_m,
        "chord_length_gps_m": gps_chord_m,
        "chord_length_camera_xy_m": cam_chord_xy_m,
        "path_scale_ratio_cam_over_gps": float(cam_path_xy_m / max(gps_path_m, 1e-6)),
        "chord_scale_ratio_cam_over_gps": float(cam_chord_xy_m / max(gps_chord_m, 1e-6)),
        "residual_similarity_scale": residual_scale_ratio,
        "scale_jackknife_std": scale_jackknife_std,
        "residual_similarity_yaw_deg": residual_yaw_deg,
        "similarity_fit_rmse_m": sim_rmse_m,
        "gps_alignment_rmse_m": gps_rmse_m,
        "gps_alignment_mae_m": gps_mae_m,
        "gps_alignment_max_m": gps_max_m,
        "along_track_rmse_m": float(np.sqrt(np.mean(along_err**2))),
        "cross_track_rmse_m": float(np.sqrt(np.mean(cross_err**2))),
        "step_ratio_median": float(np.median(step_ratios)) if len(step_ratios) else None,
        "step_ratio_iqr": float(np.percentile(step_ratios, 75) - np.percentile(step_ratios, 25))
        if len(step_ratios)
        else None,
        "speed_gps_median_mps": float(np.median(gps_speeds_mps)),
        "speed_cam_median_mps": float(np.median(cam_speeds_mps)),
        "exif_altitude_span_m": alt_span_m,
        "camera_z_span_m": cam_z_span_m,
        "gps_travel_bearing_deg": gps_travel_bearing_deg,
        "camera_azimuth_median_deg": float(np.median(cam_azimuth_deg)),
        "reported_azimuth_median_deg": float(np.nanmedian(reported_azimuth_deg)),
        "azimuth_median_abs_err_deg": float(np.nanmedian(np.abs(az_diff_deg))),
        "camera_height_above_road_median_m": median_cam_height_m,
        "road_width_p5_p95_m": road_width_p5_p95_m,
        "osm_alignment": osm_metrics,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "caveats": [
            "Panoramax GPS is consumer-grade (~2-5 m absolute accuracy); individual step jitter explains most along-track residual.",
            "No RTK/surveyed ground control points are available; OSM centerline + camera height + GPS chord jointly bound metric scale.",
        ],
    }

    (stage_dir / "scale_gps_validation.json").write_text(
        json.dumps(report, indent=2, default=json_default), encoding="utf-8"
    )

    # Export aligned GeoJSON (GPS track + reconstructed camera track in WGS84)
    cam_wgs84 = local_enu_to_wgs84(C_front[:, 0], C_front[:, 1], lon0, lat0)
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "panoramax_gps_track", "source": "Panoramax EXIF"},
                "geometry": {"type": "LineString", "coordinates": gps_ll.tolist()},
            },
            {
                "type": "Feature",
                "properties": {
                    "name": f"reconstructed_camera_track_{stage_dir.name}",
                    "gps_rmse_m": round(gps_rmse_m, 3),
                    "scale_ratio": round(residual_scale_ratio, 4),
                },
                "geometry": {"type": "LineString", "coordinates": cam_wgs84.tolist()},
            },
        ],
    }
    (stage_dir / "aligned_track.geojson").write_text(
        json.dumps(geojson, indent=2), encoding="utf-8"
    )

    # Render diagnostic top-down geo-alignment plot (OSM highways/buildings + road points + GPS + cameras)
    _render_geo_overlay(stage_dir, enu_exact, C_front[:, :2], road_pts[:, :2], osm_data, report)
    return report


def _render_geo_overlay(
    stage_dir: Path,
    gps_enu: np.ndarray,
    cam_enu: np.ndarray,
    road_xy: np.ndarray,
    osm_data: dict[str, Any] | None,
    report: dict[str, Any],
) -> None:
    W, H = 960, 580
    img = np.full((H, W, 3), (24, 29, 36), dtype=np.uint8)
    all_pts = np.vstack([gps_enu, cam_enu])
    lo = all_pts.min(0) - np.array([15.0, 15.0])
    hi = all_pts.max(0) + np.array([15.0, 15.0])
    span = np.maximum(hi - lo, 1.0)
    pad = 48
    scale = min((W - 2 * pad) / span[0], (H - 2 * pad - 60) / span[1])
    cx = (lo[0] + hi[0]) * 0.5
    cy = (lo[1] + hi[1]) * 0.5

    def to_px(xy: np.ndarray) -> np.ndarray:
        u = W * 0.5 + (xy[:, 0] - cx) * scale
        v = H * 0.5 + 24 - (xy[:, 1] - cy) * scale
        return np.rint(np.stack([u, v], axis=-1)).astype(np.int32)

    # Draw OSM buildings & highways
    if osm_data is not None:
        for bld in osm_data["buildings"]:
            pts = to_px(bld["enu"])
            cv2.fillPoly(img, [pts], (48, 56, 68))
            cv2.polylines(img, [pts], True, (86, 98, 114), 1, cv2.LINE_AA)
        for hw in osm_data["highways"]:
            pts = to_px(hw["enu"])
            cv2.polylines(img, [pts], False, (105, 130, 160), 2, cv2.LINE_AA)

    # Draw reconstructed road points (subsampled)
    rng = np.random.default_rng(0)
    sub = road_xy[rng.choice(len(road_xy), min(25000, len(road_xy)), replace=False)]
    rpx = to_px(sub)
    ok = (rpx[:, 0] >= 0) & (rpx[:, 0] < W) & (rpx[:, 1] >= 0) & (rpx[:, 1] < H)
    img[rpx[ok, 1], rpx[ok, 0]] = (96, 195, 128)

    # Draw GPS track (amber) and camera trajectory (cyan) + error lines
    gpx = to_px(gps_enu)
    cpx = to_px(cam_enu)
    for g, c in zip(gpx, cpx):
        cv2.line(img, tuple(g), tuple(c), (90, 90, 220), 1, cv2.LINE_AA)
    cv2.polylines(img, [gpx], False, (62, 186, 244), 2, cv2.LINE_AA)
    cv2.polylines(img, [cpx], False, (240, 224, 92), 2, cv2.LINE_AA)
    for g, c in zip(gpx, cpx):
        cv2.circle(img, tuple(g), 4, (62, 186, 244), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(c), 4, (240, 224, 92), -1, cv2.LINE_AA)

    # Header bar & legend
    cv2.rectangle(img, (0, 0), (W, 54), (16, 20, 26), -1)
    osm_d = report["osm_alignment"].get("cam_to_osm_centerline_rmse_m")
    osm_str = f"OSM CL RMSE: {osm_d:.2f} m" if osm_d is not None else "OSM: n/a"
    title = (
        f"street Scale & GPS Validation ({stage_dir.name}) | "
        f"GPS RMSE: {report['gps_alignment_rmse_m']:.2f} m | "
        f"Scale ratio: {report['residual_similarity_scale']:.3f} +/- {report['scale_jackknife_std']:.3f} | "
        f"{osm_str}"
    )
    cv2.putText(
        img, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (238, 244, 248), 1, cv2.LINE_AA
    )
    legend = "Amber: Panoramax GPS   Cyan: Reconstructed Rig   Green: Road 3D pts   Blue-Grey: OSM Roads/Buildings"
    cv2.putText(
        img, legend, (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 192, 208), 1, cv2.LINE_AA
    )

    # Scale bar (10 m)
    bar_px = int(round(10.0 * scale))
    cv2.line(img, (W - pad - bar_px, H - 24), (W - pad, H - 24), (240, 244, 248), 3)
    cv2.putText(
        img,
        "10 m",
        (W - pad - bar_px, H - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(stage_dir / "geo_alignment.png"), img)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate metric scale and GPS/OSM alignment.")
    parser.add_argument(
        "--stage", required=True, help="Stage name or path (default: latest six-view stage)"
    )
    args = parser.parse_args()
    stage_dir = resolve_stage_dir(args.stage)
    report = validate_geo(stage_dir)
    print(json.dumps(report, indent=2, default=json_default))


if __name__ == "__main__":
    main()
