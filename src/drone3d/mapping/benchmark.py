# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Compare prepared mapping stages in a common workspace."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .common import (
    WORKSPACE,
    json_default,
    list_available_stages,
    load_poses,
)


def _visual_metrics(stage_dir: Path) -> dict[str, Any]:
    """Compute masked MAE, PSNR, and luminance-contrast SSIM on training preview vs masked RGB."""
    rgb_path = stage_dir / "scene" / "images" / "00.png"
    pred_path = stage_dir / "preview.png"
    mask_path = stage_dir / "00.png"
    if not (rgb_path.exists() and pred_path.exists() and mask_path.exists()):
        return {"available": False}
    ref = cv2.imread(str(rgb_path)).astype(np.float64)
    pred = cv2.imread(str(pred_path)).astype(np.float64)
    if ref.shape != pred.shape:
        pred = cv2.resize(pred, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
    keep = cv2.imread(str(mask_path), 0) == 0
    if not np.any(keep):
        return {"available": False}
    diff = np.abs(ref - pred)[keep]
    mae = float(np.mean(diff))
    mse = float(np.mean((ref - pred)[keep] ** 2))
    psnr = float(10.0 * np.log10((255.0**2) / max(mse, 1e-6)))

    # Masked global SSIM approximation on unmasked luma
    ref_g = cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64)[keep]
    pred_g = cv2.cvtColor(pred.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64)[keep]
    mu_x, mu_y = float(ref_g.mean()), float(pred_g.mean())
    vx, vy = float(ref_g.var()), float(pred_g.var())
    cov = float(np.mean((ref_g - mu_x) * (pred_g - mu_y)))
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = float(
        ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x**2 + mu_y**2 + c1) * (vx + vy + c2))
    )
    return {"available": True, "front_mae": mae, "front_psnr_db": psnr, "front_ssim": ssim}


def _longer_pair_agreement(stage_dir: Path) -> dict[str, Any]:
    """Compute cross-frame depth consistency at t+2 and t+3 steps (same-face, <= 15 cm)."""
    seq_path = stage_dir / "sequence.npz"
    reg_path = stage_dir / "registration.npz"
    if not (seq_path.exists() and reg_path.exists()):
        return {"available": False}
    views, K, M, C = load_poses(stage_dir)
    if not views or len(views) % 6:
        return {"available": False}
    count = len(views) // 6
    rig_spread = float(np.ptp(C.reshape(6, count, 3), axis=0).max())
    d = np.load(seq_path)
    D = d["depth"][..., 0] * float(np.load(reg_path)["scale"])
    conf = d["depth_conf"]
    good = (conf > np.percentile(conf, 25, axis=(1, 2))[:, None, None]) & np.stack(
        [cv2.imread(str(stage_dir / v["mask"]), 0) == 0 for v in views]
    )
    tested = matched = 0
    per_face = []
    for f in range(6):
        ft = fm = 0
        for i in range(f * count, (f + 1) * count):
            y, x = np.where(good[i])
            if len(x) == 0:
                continue
            pts = (
                np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(K[i]).T * D[i, y, x, None] - M[i, :, 3]
            ) @ M[i, :, :3]
            for j in (i + 2, i + 3):
                if j // count != f:
                    continue
                q = (pts @ M[j, :, :3].T + M[j, :, 3]) @ K[j].T
                u, w = np.rint(q[:, :2] / np.maximum(q[:, 2:], 0.01)).astype(int).T
                k = np.where(
                    (q[:, 2] > 0.1) & (u >= 0) & (u < D.shape[2]) & (w >= 0) & (w < D.shape[1])
                )[0]
                k = k[good[j, w[k], u[k]]]
                ft += len(k)
                fm += int((np.abs(D[j, w[k], u[k]] - q[k, 2]) <= 0.15).sum())
        tested += ft
        matched += fm
        per_face.append(round(fm / max(ft, 1), 4))
    return {
        "available": True,
        "matched": matched,
        "tested": tested,
        "rate": float(matched / max(tested, 1)),
        "per_face_rate": per_face,
        "rig_center_spread_m": rig_spread,
    }


def benchmark_stage(stage_name: str, ensure_geo: bool = True) -> dict[str, Any]:
    """Collect unified reconstruction, semantic, traversability, clearance, nav, and export metrics."""
    stage_dir = WORKSPACE / stage_name
    row: dict[str, Any] = {"stage": stage_name}

    # Consistency metrics from the consistency report
    cm_path = stage_dir / "consistency" / "metrics.json"
    if cm_path.exists():
        cm = json.loads(cm_path.read_text(encoding="utf-8"))
        row["consistency"] = {
            "points": cm.get("points"),
            "testable": cm.get("testable"),
            "matched": cm.get("matched"),
            "match_rate": float(cm["matched"] / max(cm["testable"], 1))
            if cm.get("testable")
            else None,
            "road_match_rate": float(cm["matched_road"] / max(cm["road"], 1))
            if cm.get("road")
            else None,
            "supported_cells": cm.get("supported_cells"),
            "footprint_cells": cm.get("footprint_cells"),
            "largest_component": cm.get("largest_component"),
        }
    else:
        row["consistency"] = {"available": False}

    row["longer_pairs"] = _longer_pair_agreement(stage_dir)
    row["visual"] = _visual_metrics(stage_dir)

    # Geo validation (compute if missing and requested)
    geo_path = stage_dir / "scale_gps_validation.json"
    if (
        not geo_path.exists()
        and ensure_geo
        and (stage_dir / "meta.json").exists()
        and (stage_dir / "registration.npz").exists()
    ):
        from .geo_validate import validate_geo

        validate_geo(stage_dir)
    if geo_path.exists():
        g = json.loads(geo_path.read_text(encoding="utf-8"))
        row["geo"] = {
            "gps_rmse_m": g.get("gps_alignment_rmse_m"),
            "cross_track_rmse_m": g.get("cross_track_rmse_m"),
            "scale_ratio": g.get("residual_similarity_scale"),
            "scale_std": g.get("scale_jackknife_std"),
            "osm_centerline_rmse_m": g.get("osm_alignment", {}).get("cam_to_osm_centerline_rmse_m"),
            "cam_height_m": g.get("camera_height_above_road_median_m"),
        }

    # Downstream P2/P3 artifacts (when generated for this stage)
    cls_path = stage_dir / "classification_metrics.json"
    if cls_path.exists():
        c = json.loads(cls_path.read_text(encoding="utf-8"))
        ev = c.get("eval_adapted_calibrated_guarded", {})
        row["semantics"] = {
            "eval_accuracy": ev.get("accuracy"),
            "eval_macro_f1": ev.get("macro_f1"),
            "eval_road_f1": ev.get("road_binary", {}).get("f1"),
            "eval_obstacle_f1": ev.get("obstacle_binary", {}).get("f1"),
            "eval_nll": ev.get("nll"),
        }

    trav_path = stage_dir / "traversability_summary.json"
    if trav_path.exists():
        t = json.loads(trav_path.read_text(encoding="utf-8"))
        row["traversability"] = {
            "observed_ground_m2": t.get("areas_m2", {}).get("observed_ground"),
            "footprint_safe_m2": t.get("areas_m2", {}).get("continuous_traversable_footprint_safe"),
            "largest_component_m2": t.get("components", {}).get("continuous_largest_component_m2"),
            "slope_median_deg": t.get("terrain_stats_on_passable", {}).get("slope_median_deg"),
        }

    clr_path = stage_dir / "clearance_report.json"
    if clr_path.exists():
        cl = json.loads(clr_path.read_text(encoding="utf-8"))
        row["clearance"] = {
            "planned_route_length_m": cl.get("corridor_coverage", {}).get("planned_route_length_m"),
            "cleared_pct": cl.get("pass_rates", {}).get("overall_cleared_pct"),
            "min_lateral_clearance_m": cl.get("clearance_metrics", {}).get(
                "min_net_lateral_clearance_m"
            ),
            "min_overhead_clearance_m": cl.get("clearance_metrics", {}).get(
                "min_overhead_clearance_m"
            ),
        }

    nav_path = stage_dir / "nav_summary.json"
    if nav_path.exists():
        nv = json.loads(nav_path.read_text(encoding="utf-8"))
        fp = nv.get("by_policy", {}).get("fused_semantic_planner", {})
        row["navigation"] = {
            "fused_goal_reached": fp.get("goal_reached_collision_free"),
            "fused_safe_veto": fp.get("safe_veto_collision_free"),
            "fused_collision_free_rate": fp.get("collision_free_rate"),
            "fused_total_contacts": fp.get("total_contact_steps"),
        }

    exp_path = stage_dir / "export_verification.json"
    if exp_path.exists():
        ex = json.loads(exp_path.read_text(encoding="utf-8"))
        row["exports"] = {
            "all_passed": ex.get("all_passed"),
            "passed_count": ex.get("passed_count"),
            "total_checks": ex.get("total_checks"),
        }
    return row


def run_benchmarks(stages: list[str] | None = None) -> dict[str, Any]:
    """Run automated multi-stage benchmarks, check regression gates, and write reports."""
    stages = stages or list_available_stages()
    if not stages:
        raise ValueError("No mapping stages supplied")
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    results = [benchmark_stage(s) for s in stages]
    by_name = {r["stage"]: r for r in results}

    # Automated regression gates comparing latest stage against the first supplied stage
    latest_name = stages[-1]
    latest = by_name[latest_name]
    gates: dict[str, bool] = {}
    if len(stages) > 1:
        base = by_name[stages[0]]
        if (
            base["consistency"].get("match_rate") is not None
            and latest["consistency"].get("match_rate") is not None
        ):
            gates["cross_view_match_improved_over_baseline"] = (
                latest["consistency"]["match_rate"] > base["consistency"]["match_rate"]
            )
        if base["longer_pairs"].get("available") and latest["longer_pairs"].get("available"):
            gates["longer_pair_agreement_improved_over_baseline"] = (
                latest["longer_pairs"]["rate"] > base["longer_pairs"]["rate"]
            )
        if base["visual"].get("available") and latest["visual"].get("available"):
            gates["front_mae_improved_over_baseline"] = (
                latest["visual"]["front_mae"] < base["visual"]["front_mae"]
            )
    if "geo" in latest:
        gates["gps_rmse_below_4m"] = latest["geo"]["gps_rmse_m"] < 4.0
        gates["osm_centerline_below_5m"] = (
            latest["geo"].get("osm_centerline_rmse_m") or 99.0
        ) < 5.0
    if "exports" in latest:
        gates["all_scene_exports_verified"] = bool(latest["exports"]["all_passed"])
    if "navigation" in latest:
        gates["fused_nav_zero_collisions"] = latest["navigation"]["fused_total_contacts"] == 0

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stages": results,
        "latest_stage": latest_name,
        "regression_gates": gates,
        "all_gates_passed": all(gates.values()) if gates else True,
    }

    # Save JSON history
    hist_path = WORKSPACE / "benchmark_history.json"
    hist_path.write_text(json.dumps(payload, indent=2, default=json_default), encoding="utf-8")

    # Save flat CSV summary
    csv_path = WORKSPACE / "benchmark_summary.csv"
    csv_fields = [
        "stage",
        "match_rate",
        "road_match_rate",
        "longer_pair_rate",
        "supported_cells",
        "footprint_cells",
        "front_mae",
        "front_psnr_db",
        "front_ssim",
        "gps_rmse_m",
        "osm_centerline_rmse_m",
        "eval_accuracy",
        "eval_macro_f1",
        "trav_safe_m2",
        "route_len_m",
        "nav_collision_free",
        "exports_passed",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in results:
            w.writerow(
                {
                    "stage": r["stage"],
                    "match_rate": _r4(r.get("consistency", {}).get("match_rate")),
                    "road_match_rate": _r4(r.get("consistency", {}).get("road_match_rate")),
                    "longer_pair_rate": _r4(r.get("longer_pairs", {}).get("rate")),
                    "supported_cells": r.get("consistency", {}).get("supported_cells"),
                    "footprint_cells": r.get("consistency", {}).get("footprint_cells"),
                    "front_mae": _r2(r.get("visual", {}).get("front_mae")),
                    "front_psnr_db": _r2(r.get("visual", {}).get("front_psnr_db")),
                    "front_ssim": _r4(r.get("visual", {}).get("front_ssim")),
                    "gps_rmse_m": _r2(r.get("geo", {}).get("gps_rmse_m")),
                    "osm_centerline_rmse_m": _r2(r.get("geo", {}).get("osm_centerline_rmse_m")),
                    "eval_accuracy": _r4(r.get("semantics", {}).get("eval_accuracy")),
                    "eval_macro_f1": _r4(r.get("semantics", {}).get("eval_macro_f1")),
                    "trav_safe_m2": _r2(r.get("traversability", {}).get("footprint_safe_m2")),
                    "route_len_m": _r2(r.get("clearance", {}).get("planned_route_length_m")),
                    "nav_collision_free": _r2(
                        r.get("navigation", {}).get("fused_collision_free_rate")
                    ),
                    "exports_passed": (
                        f"{r['exports']['passed_count']}/{r['exports']['total_checks']}"
                        if "exports" in r
                        else ""
                    ),
                }
            )

    # Save readable Markdown benchmark report
    md_lines = [
        "# Six-View Automated Quality Benchmarks",
        "",
        f"Generated: `{payload['generated_utc']}` | Latest stage: `{latest_name}` | Regression gates: **{'PASS' if payload['all_gates_passed'] else 'FAIL'}**",
        "",
        "| Stage | Cross-View Match | Longer-Pair (t+2/3) | Front MAE | PSNR (dB) | GPS RMSE (m) | OSM CL (m) | Trav Safe (m²) | Cleared Route (m) | Nav Collision-Free | Exports |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        c = r.get("consistency", {})
        lp = r.get("longer_pairs", {})
        v = r.get("visual", {})
        g = r.get("geo", {})
        t = r.get("traversability", {})
        cl = r.get("clearance", {})
        nv = r.get("navigation", {})
        ex = r.get("exports", {})
        ex_str = f"{ex['passed_count']}/{ex['total_checks']}" if ex else "—"
        md_lines.append(
            f"| `{r['stage']}` | {_pct(c.get('match_rate'))} | {_pct(lp.get('rate'))} | "
            f"{_fmt(v.get('front_mae'))} | {_fmt(v.get('front_psnr_db'))} | "
            f"{_fmt(g.get('gps_rmse_m'))} | {_fmt(g.get('osm_centerline_rmse_m'))} | "
            f"{_fmt(t.get('footprint_safe_m2'), 1)} | {_fmt(cl.get('planned_route_length_m'), 1)} | "
            f"{_pct(nv.get('fused_collision_free_rate'))} | {ex_str} |"
        )
    md_lines += ["", "## Regression Gates", ""]
    for gname, ok in gates.items():
        md_lines.append(f"- [{'x' if ok else ' '}] `{gname}`: **{'PASS' if ok else 'FAIL'}**")
    (WORKSPACE / "benchmark_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def _r2(v: Any) -> Any:
    return round(float(v), 2) if v is not None else ""


def _r4(v: Any) -> Any:
    return round(float(v), 4) if v is not None else ""


def _fmt(v: Any, d: int = 2) -> str:
    return f"{float(v):.{d}f}" if v is not None else "—"


def _pct(v: Any) -> str:
    return f"{100.0 * float(v):.1f}%" if v is not None else "—"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run automated street reconstruction quality benchmarks."
    )
    parser.add_argument(
        "--stages", nargs="*", default=None, help="Stages to benchmark (default: all available)"
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit non-zero if any regression gate fails",
    )
    args = parser.parse_args()
    payload = run_benchmarks(args.stages)
    print(json.dumps(payload, indent=2, default=json_default))
    if args.fail_on_regression and not payload["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
