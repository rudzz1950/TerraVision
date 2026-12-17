"""P3 #21: Unified end-to-end pipeline integrating Bengaluru six-view P0/P1, P2, and P3 stages.

Supports full execution, sub-range selection (--from / --to / --stages), caching/resumption
(--resume / --force), dry-run inspection (--dry-run), and P0/P1 enhanced mode (--refine).

Examples:
  # Run all P2 + P3 stages on the latest available reconstruction (six_refined or six_joint):
  python pipeline.py --from geo_validate

  # Run full end-to-end reconstruction + P2 + P3 (reusing cached upstream outputs):
  python pipeline.py --resume

  # Dry-run the entire stage DAG to inspect commands & cache status:
  python pipeline.py --dry-run

  # Run on a specific stage (e.g., six_refined after P0/P1 updates):
  python pipeline.py --stage six_refined --refine --from ba
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from bengaluru.common import INDIA_ROOT, REPO_ROOT, json_default, resolve_stage_dir


@dataclass(frozen=True)
class StepSpec:
    name: str
    group: str  # P0/P1, P2, P3
    description: str
    cmd_builder: Callable[[str, bool], list[str]]
    sentinel_builder: Callable[[Path], Path]


def _stage_steps() -> list[StepSpec]:
    py = sys.executable
    return [
        # --- P0 / P1 Reconstruction & Optimization ---
        StepSpec(
            name="faces",
            group="P0/P1",
            description="Extract 6 cubemap faces and run LingBot depth/pose inference",
            cmd_builder=lambda stage, ref: [py, "-m", "six_view.six_faces"],
            sentinel_builder=lambda sd: sd.parent / "six" / "down" / "sequence.npz",
        ),
        StepSpec(
            name="mask",
            group="P0/P1",
            description="Segment dynamic objects across directional faces",
            cmd_builder=lambda stage, ref: [py, "-m", "six_view.six_labels" if ref else "six_view.six_mask"],
            sentinel_builder=lambda sd: sd.parent / "six" / "down" / ("full_labels.npy" if sd.name == "six_refined" else "labels.npy"),
        ),
        StepSpec(
            name="build",
            group="P0/P1",
            description="Fit multi-face relative scales and fuse initial six-view cloud",
            cmd_builder=lambda stage, ref: [py, "-m", "six_view.six_build"],
            sentinel_builder=lambda sd: sd.parent / "six" / "dense.ply",
        ),
        StepSpec(
            name="ba",
            group="P0/P1",
            description="Rigid panoramic bundle adjustment with GPS prior",
            cmd_builder=lambda stage, ref: [py, "-m", "six_view.six_ba"] + (["--refine"] if ref else []),
            sentinel_builder=lambda sd: (sd.parent / ("six_refined" if sd.name == "six_refined" else "six_ba") / "rig.npz"),
        ),
        StepSpec(
            name="control",
            group="P0/P1",
            description="Export calibrated-intrinsics control stage (six_cal)",
            cmd_builder=lambda stage, ref: [py, "-m", "six_view.six_control"] + (["--refine"] if ref else []),
            sentinel_builder=lambda sd: sd.parent / "six_cal" / "dense.ply",
        ),
        StepSpec(
            name="stage",
            group="P0/P1",
            description="Export bundle-adjusted stage point cloud and poses",
            cmd_builder=lambda stage, ref: [py, "-m", "six_view.six_stage"] + (["--refine"] if ref else []),
            sentinel_builder=lambda sd: (sd.parent / ("six_refined" if sd.name == "six_refined" else "six_ba") / "dense.ply"),
        ),
        StepSpec(
            name="depth",
            group="P0/P1",
            description="Joint multi-view log-depth optimization across time and rig faces",
            cmd_builder=lambda stage, ref: [py, "-m", "six_view.six_depth"] + (["--refine"] if ref else []),
            sentinel_builder=lambda sd: sd / "corrections.npz",
        ),
        StepSpec(
            name="complete",
            group="P0/P1",
            description="Background recovery, depth completion, RGB inpainting & static fusion (six_refined)",
            cmd_builder=lambda stage, ref: [py, "-m", "six_view.six_complete"] if ref else [py, "-m", "street_data.india_grid", "--six", "--stage", stage],
            sentinel_builder=lambda sd: (sd / "completion" / "provenance.npz") if sd.name == "six_refined" else (sd / "grid.npz"),
        ),
        StepSpec(
            name="multiview",
            group="P0/P1",
            description="Project static candidates across the capture sequence",
            cmd_builder=lambda stage, ref: [py, "-m", "six_view.six_multiview"],
            sentinel_builder=lambda sd: sd / "multiview" / "provenance.npz",
        ),
        StepSpec(
            name="static_fusion",
            group="P0/P1",
            description="Wider multi-view static recovery and fusion (six_refined)",
            cmd_builder=lambda stage, ref: [py, "-m", "six_view.six_static_fusion"] if ref else [py, "-m", "street_data.india_consistency", "--six", "--stage", stage],
            sentinel_builder=lambda sd: (sd / "static_fusion" / "static.ply") if sd.name == "six_refined" else (sd / "consistency" / "metrics.json"),
        ),
        StepSpec(
            name="grid",
            group="P0/P1",
            description="Build baseline 20 cm road grid (india_grid.py)",
            cmd_builder=lambda stage, ref: [py, "-m", "street_data.india_grid", "--six", "--stage", stage],
            sentinel_builder=lambda sd: sd / "grid.npz",
        ),
        StepSpec(
            name="consistency",
            group="P0/P1",
            description="Run cross-view depth consistency checks (india_consistency.py)",
            cmd_builder=lambda stage, ref: [py, "-m", "street_data.india_consistency", "--six", "--stage", stage],
            sentinel_builder=lambda sd: sd / "consistency" / "metrics.json",
        ),
        StepSpec(
            name="splat",
            group="P0/P1",
            description="Train Gaussian splats and render directional previews",
            cmd_builder=lambda stage, ref: [py, "-m", "six_view.six_display" if ref else "six_view.six_joint_fit"],
            sentinel_builder=lambda sd: (sd / "display" / "splats.ply") if sd.name == "six_refined" else (sd / "splats.ply"),
        ),
        StepSpec(
            name="evaluate",
            group="P0/P1",
            description="Evaluate multi-stage consistency, withheld views, and visual previews",
            cmd_builder=lambda stage, ref: [py, "-m", "six_view.six_verify" if ref else "six_view.six_evaluate"],
            sentinel_builder=lambda sd: (sd / "depth_metrics.json") if sd.name == "six_refined" else (sd.parent / "six_joint" / "comparison.json"),
        ),
        # --- P2 Semantics, Scale/GPS Validation, Traversability, Clearance & Navigation ---
        StepSpec(
            name="geo_validate",
            group="P2",
            description="Validate real-world metric scale, GPS, compass, and OSM alignment",
            cmd_builder=lambda stage, ref: [py, "-m", "bengaluru.geo_validate", "--stage", stage],
            sentinel_builder=lambda sd: sd / "scale_gps_validation.json",
        ),
        StepSpec(
            name="labels",
            group="P2",
            description="Project verified local semantic polygons onto 3D points & review sheet",
            cmd_builder=lambda stage, ref: [py, "-m", "bengaluru.labels", "--stage", stage],
            sentinel_builder=lambda sd: sd / "local_labels" / "point_labels.npz",
        ),
        StepSpec(
            name="classify",
            group="P2",
            description="Run prior-anchored geo-semantic road & obstacle classification",
            cmd_builder=lambda stage, ref: [py, "-m", "bengaluru.classify", "--stage", stage],
            sentinel_builder=lambda sd: sd / "semantics.npz",
        ),
        StepSpec(
            name="traversability",
            group="P2",
            description="Generate continuous traversability, slope, and footprint-inflated cost maps",
            cmd_builder=lambda stage, ref: [py, "-m", "bengaluru.traversability", "--stage", stage],
            sentinel_builder=lambda sd: sd / "traversability.npz",
        ),
        StepSpec(
            name="clearance",
            group="P2",
            description="Plan A* corridor route and audit 3D swept-volume rover clearance",
            cmd_builder=lambda stage, ref: [py, "-m", "bengaluru.clearance", "--stage", stage],
            sentinel_builder=lambda sd: sd / "clearance_report.json",
        ),
        StepSpec(
            name="navigate",
            group="P2",
            description="Run closed-loop MuJoCo rover navigation trials on reconstructed street",
            cmd_builder=lambda stage, ref: [py, "-m", "bengaluru.simulate_nav", "--stage", stage],
            sentinel_builder=lambda sd: sd / "nav_summary.json",
        ),
        # --- P3 Export Verification, Interactive 3D Visualization & Automated Benchmarks ---
        StepSpec(
            name="export",
            group="P3",
            description="Export GLB/USD/semantic PLY deliverables and run integrity checks",
            cmd_builder=lambda stage, ref: [py, "-m", "bengaluru.export_verify", "--stage", stage],
            sentinel_builder=lambda sd: sd / "export_verification.json",
        ),
        StepSpec(
            name="viewer",
            group="P3",
            description="Build offline hardware-accelerated WebGL 3D scene explorer",
            cmd_builder=lambda stage, ref: [py, "-m", "bengaluru.viewer", "--stage", stage],
            sentinel_builder=lambda sd: sd / "Explore3D.html",
        ),
        StepSpec(
            name="benchmark",
            group="P3",
            description="Run multi-stage automated quality benchmarks & regression gates",
            cmd_builder=lambda stage, ref: [py, "-m", "bengaluru.benchmark"],
            sentinel_builder=lambda sd: INDIA_ROOT / "benchmark_history.json",
        ),
    ]


def select_steps(
    all_steps: list[StepSpec],
    stages_arg: list[str] | None,
    from_step: str | None,
    to_step: str | None,
) -> list[StepSpec]:
    names = [s.name for s in all_steps]
    if stages_arg:
        unknown = [s for s in stages_arg if s not in names]
        if unknown:
            raise ValueError(f"Unknown stage(s): {unknown}. Valid: {names}")
        wanted = set(stages_arg)
        return [s for s in all_steps if s.name in wanted]
    start_i = names.index(from_step) if from_step else 0
    end_i = names.index(to_step) if to_step else (len(all_steps) - 1)
    if start_i > end_i:
        raise ValueError(f"--from ({from_step}) comes after --to ({to_step})")
    return all_steps[start_i : end_i + 1]


def run_pipeline(
    stage_name: str,
    steps: list[StepSpec],
    refine: bool = False,
    resume: bool = False,
    dry_run: bool = False,
) -> dict[str, object]:
    stage_dir = INDIA_ROOT / stage_name
    records = []
    t_total = time.perf_counter()

    for spec in steps:
        if not refine and spec.name in {"multiview", "complete", "static_fusion"}:
            continue
        sentinel = spec.sentinel_builder(stage_dir)
        cached = sentinel.exists()
        cmd = spec.cmd_builder(stage_name, refine)

        if dry_run:
            status = "CACHED_SKIP" if (resume and cached) else "WOULD_RUN"
            print(f"[{spec.group:5s}] {spec.name:15s} | {status:11s} | {' '.join(cmd)}")
            records.append({"step": spec.name, "group": spec.group, "status": status, "command": cmd, "sentinel": str(sentinel)})
            continue

        if resume and cached:
            print(f"[{spec.group:5s}] {spec.name:15s} | SKIP (cached: {sentinel.name})", flush=True)
            records.append({"step": spec.name, "group": spec.group, "status": "skipped_cached", "elapsed_s": 0.0, "sentinel": str(sentinel)})
            continue

        print(f"[{spec.group:5s}] {spec.name:15s} | RUN  {' '.join(cmd)}", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        dt = round(time.perf_counter() - t0, 2)
        if proc.returncode != 0:
            records.append({"step": spec.name, "group": spec.group, "status": "failed", "returncode": proc.returncode, "elapsed_s": dt})
            manifest = {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "stage": stage_name,
                "refine": refine,
                "status": "failed",
                "total_elapsed_s": round(time.perf_counter() - t_total, 2),
                "steps": records,
            }
            stage_dir.mkdir(parents=True, exist_ok=True)
            (stage_dir / "pipeline_manifest.json").write_text(json.dumps(manifest, indent=2, default=json_default), encoding="utf-8")
            raise SystemExit(proc.returncode)
        records.append({"step": spec.name, "group": spec.group, "status": "ok", "elapsed_s": dt, "sentinel": str(sentinel)})
        print(f"[{spec.group:5s}] {spec.name:15s} | OK   ({dt:.2f}s)", flush=True)

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage_name,
        "refine": refine,
        "status": "dry_run" if dry_run else "ok",
        "total_elapsed_s": round(time.perf_counter() - t_total, 2),
        "steps": records,
    }
    if not dry_run:
        stage_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / "pipeline_manifest.json").write_text(json.dumps(manifest, indent=2, default=json_default), encoding="utf-8")
    return manifest


def main() -> None:
    all_steps = _stage_steps()
    names = [s.name for s in all_steps]
    parser = argparse.ArgumentParser(description="Unified Bengaluru six-view reconstruction + P2/P3 pipeline.")
    parser.add_argument("--stage", default=None, help="Target stage name (default: latest available, e.g. six_joint)")
    parser.add_argument("--refine", action="store_true", help="Pass --refine to P0/P1 BA/stage/depth scripts")
    parser.add_argument("--stages", nargs="+", default=None, help=f"Explicit subset of stages to run. Choices: {names}")
    parser.add_argument("--from", dest="from_step", default=None, choices=names, help="Start pipeline at this step")
    parser.add_argument("--to", dest="to_step", default=None, choices=names, help="Stop pipeline after this step")
    parser.add_argument("--resume", action="store_true", help="Skip steps whose sentinel output already exists")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands and cache status without running")
    parser.add_argument("--list", action="store_true", help="List all pipeline steps and exit")
    args = parser.parse_args()

    if args.list:
        for s in all_steps:
            print(f"{s.name:15s} [{s.group:5s}]  {s.description}")
        return

    if args.refine and args.stage and args.stage != "six_refined":
        parser.error("--refine requires --stage six_refined")
    if args.stage == "six_refined":
        args.refine = True
    if args.stage or args.refine:
        stage_name = args.stage or "six_refined"
    else:
        try:
            stage_name = resolve_stage_dir(None).name
        except FileNotFoundError:
            stage_name = "six_joint"
        args.refine = stage_name == "six_refined"
    chosen = select_steps(all_steps, args.stages, args.from_step, args.to_step)
    run_pipeline(stage_name, chosen, refine=args.refine, resume=args.resume, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
