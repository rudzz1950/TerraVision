"""Shared utilities, coordinate frames, and constants for Bengaluru six-view P2/P3 stages."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPS_DIR = REPO_ROOT / ".deps"
INDIA_ROOT = REPO_ROOT / "runs" / "india"
RIDE360_DIR = INDIA_ROOT / "ride360"
SIX_DIR = INDIA_ROOT / "six"

# Rover geometry matching Drone3D/rover_model.py and fusion/maps.py
ROVER_LENGTH_M = 0.60  # chassis box half-length 0.30 m
ROVER_WIDTH_M = 0.62   # wheel track + wheel widths (~2*(0.265 + 0.045))
ROVER_HEIGHT_M = 0.70  # chassis + wheel radius + camera mast
ROVER_WHEEL_RADIUS_M = 0.125
ROVER_CIRCUMSCRIBED_RADIUS_M = float(np.hypot(0.21 + 0.125, 0.265 + 0.045) + 0.05)  # ~0.456 m
ROVER_DEFAULT_MARGIN_M = 0.10  # extra safety buffer for route clearance validation
ROVER_MAX_SLOPE_DEG = 15.0
ROVER_MAX_STEP_M = 0.115
ROVER_MAX_ROUGHNESS_M = 0.045

FACES = ("front", "right", "back", "left", "up", "down")

# Indian street semantic taxonomy (7 classes)
STREET_CLASSES = (
    "unknown",          # 0
    "road",             # 1: asphalt / concrete carriageway
    "shoulder_dirt",    # 2: unpaved earth / gravel / roadside verge
    "sidewalk_curb",    # 3: concrete pavement / driveway ramp / raised curb
    "vegetation",       # 4: trees / plants / overhanging canopy
    "static_obstacle",  # 5: buildings / walls / gates / fences / poles / signs
    "dynamic_residual", # 6: residual vehicles / riders / pedestrians
)

# BGR palette for OpenCV visualizations and RGB palette for HTML/PLY
STREET_PALETTE_RGB = np.array(
    [
        [52, 58, 68],     # 0 unknown
        [72, 202, 132],   # 1 road (emerald green)
        [194, 152, 92],   # 2 shoulder_dirt (sand/ochre)
        [168, 186, 212],  # 3 sidewalk_curb (cool concrete)
        [46, 148, 72],    # 4 vegetation (forest green)
        [232, 98, 78],    # 5 static_obstacle (coral red)
        [244, 186, 62],   # 6 dynamic_residual (amber)
    ],
    dtype=np.uint8,
)

# Mapping from ADE20K (0..149) class IDs to our 7-class Indian street taxonomy.
ADE_TO_STREET = np.zeros(150, dtype=np.uint8)
# Road / carriageway
for _id in (6, 52):  # road, path
    ADE_TO_STREET[_id] = 1
# Unpaved earth / shoulder / grass
for _id in (9, 13, 29, 46, 91, 94):  # grass, earth, field, sand, dirt track, land
    ADE_TO_STREET[_id] = 2
# Sidewalk / pavement / concrete floor apron
for _id in (3, 11, 53, 54, 59):  # floor, sidewalk, stairs, runway, stairway
    ADE_TO_STREET[_id] = 3
# Vegetation
for _id in (4, 17, 72):  # tree, plant, palm
    ADE_TO_STREET[_id] = 4
# Static obstacles: walls, buildings, ceilings, fences, signs, poles, canopies, etc.
for _id in (
    0, 1, 5, 14, 15, 25, 32, 34, 38, 42, 43, 48, 61, 69, 82, 87, 90, 93, 121, 122, 125, 132, 136, 138, 149
):
    ADE_TO_STREET[_id] = 5
# Dynamic / vehicles / people
for _id in (12, 20, 76, 80, 83, 102, 103, 116, 126, 127):
    ADE_TO_STREET[_id] = 6
# Water / puddle (treated cautiously as unknown/obstacle unless geometrically overridden)
for _id in (21, 26, 60, 109, 128):
    ADE_TO_STREET[_id] = 0


def ensure_deps_on_path() -> None:
    """Add Drone3D/.deps and runs/india/geo to sys.path if present."""
    for p in (DEPS_DIR, INDIA_ROOT / "geo"):
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)


def resolve_stage_dir(stage: str | Path | None = None) -> Path:
    """Resolve a Bengaluru reconstruction stage directory.

    If stage is None, prefers 'six_refined' if populated, else 'six_joint', else 'six'.
    """
    if stage is not None:
        p = Path(stage)
        if p.exists():
            return p
        cand = INDIA_ROOT / str(stage)
        if cand.exists():
            return cand
        raise FileNotFoundError(f"Stage directory not found: {stage} (checked {p} and {cand})")
    for name in ("six_refined", "six_joint", "six_ba", "six_cal", "six"):
        cand = INDIA_ROOT / name
        if (cand / "dense.ply").exists() and (cand / "poses.json").exists():
            return cand
    raise FileNotFoundError(f"No Bengaluru six-view stage found under {INDIA_ROOT}")


def list_available_stages() -> list[str]:
    """Return all Bengaluru six-view stages present on disk in chronological order."""
    candidates = ["six", "six_cal", "six_ba", "six_joint", "six_refined"]
    found = []
    for name in candidates:
        cand = INDIA_ROOT / name
        if (cand / "dense.ply").exists() and (cand / "poses.json").exists():
            found.append(name)
    return found


def load_poses(stage_dir: Path) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Load poses.json and return (views, K_arr, M_arr, centers_xyz)."""
    data = json.loads((stage_dir / "poses.json").read_text(encoding="utf-8"))
    views = data["views"]
    K = np.array([v["K"] for v in views], dtype=np.float64)
    M = np.array([v["world_to_camera"] for v in views], dtype=np.float64)
    R = M[:, :, :3]
    t = M[:, :, 3]
    C = -np.einsum("nji,nj->ni", R, t)
    return views, K, M, C


def compute_street_frame(stage_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (offset_xy, basis_2x2) aligned with the street corridor travel axis.

    Matches india_grid.py convention so grid coordinates are directly comparable.
    """
    six_reg_path = stage_dir.parent / "six" / "registration.npz"
    reg_path = six_reg_path if six_reg_path.exists() else (stage_dir / "registration.npz")
    reg = np.load(reg_path)
    fit = reg["fit"].astype(np.float64)
    direction = fit[-1] - fit[0]
    direction /= np.linalg.norm(direction)
    u, v = direction
    basis = np.array([[u, -v], [v, u]], dtype=np.float64)
    return fit[0].copy(), basis


def world_to_street_xy(xy: np.ndarray, offset: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Transform ENU world XY (..., 2) into street-aligned local coordinates."""
    return (np.asarray(xy, dtype=np.float64) - offset) @ basis


def street_to_world_xy(uv: np.ndarray, offset: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Transform street-aligned local coordinates (..., 2) back into ENU world XY."""
    return np.asarray(uv, dtype=np.float64) @ basis.T + offset


def wgs84_to_local_enu(lon: np.ndarray, lat: np.ndarray, lon0: float, lat0: float) -> np.ndarray:
    """Convert WGS84 (lon, lat) in degrees to exact local tangent-plane East/North metres.

    Uses WGS84 ellipsoid radii of curvature at lat0 (sub-millimetre accurate over <1 km).
    """
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    phi0 = np.deg2rad(lat0)
    sin_p = np.sin(phi0)
    cos_p = np.cos(phi0)
    denom = np.sqrt(1.0 - e2 * sin_p * sin_p)
    N = a / denom  # prime vertical radius of curvature
    M = a * (1.0 - e2) / (denom ** 3)  # meridional radius of curvature
    dlat = np.deg2rad(np.asarray(lat, dtype=np.float64) - lat0)
    dlon = np.deg2rad(np.asarray(lon, dtype=np.float64) - lon0)
    east = dlon * N * cos_p
    north = dlat * M
    return np.stack([east, north], axis=-1)


def local_enu_to_wgs84(east: np.ndarray, north: np.ndarray, lon0: float, lat0: float) -> np.ndarray:
    """Inverse of wgs84_to_local_enu: local East/North metres -> WGS84 (lon, lat) degrees."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    phi0 = np.deg2rad(lat0)
    sin_p = np.sin(phi0)
    cos_p = np.cos(phi0)
    denom = np.sqrt(1.0 - e2 * sin_p * sin_p)
    N = a / denom
    M = a * (1.0 - e2) / (denom ** 3)
    lat = lat0 + np.rad2deg(np.asarray(north, dtype=np.float64) / M)
    lon = lon0 + np.rad2deg(np.asarray(east, dtype=np.float64) / (N * cos_p))
    return np.stack([lon, lat], axis=-1)


def json_default(obj: Any) -> Any:
    """JSON serializer helper for NumPy scalar/array types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
