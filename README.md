# TerraVision

**Reconstruct a scene from overlapping photos or video, inspect the geometry, and render it with 3D Gaussian splats.**

TerraVision uses camera motion to estimate depth. When you mask an object, it can also look for the background in other views and record which pixels it recovered. Python coordinates the pipeline, with optional C++20 and CUDA acceleration.

[Example outputs](#example-outputs) · [Quick start](#quick-start) · [Background recovery](#background-recovery) · [Terrain and mapping](#terrain-and-mapping) · [Native acceleration](#native-acceleration) · [Development](#development) · [License](#license)

## Example outputs

### Road sequence reconstruction

In a 10-second road clip sampled at two frames per second (20 views, 0.50 px mean reprojection error), the Gaussian render reproduces the road curvature, roadside palm tree, and building silhouette from the registered camera poses. Fine signage, painted lane markings, and distant moving vehicles remain soft. Because this comparison evaluates training poses, it does not measure novel-view generalization.

| Measurement | Result |
| --- | ---: |
| Registered views | 20 of 20 |
| Mean reprojection error | 0.50 px |
| Depth samples retained across all views (plane sweep) | 78,592 |
| Initial Gaussian centers after 24 fitting steps | 40,000 |
| Gaussian centers after 1,000 refinement steps with `--detail` | 77,494 |
| Rendered frames at 2 fps | 20 |

On a representative mid-sequence frame (`00009.jpg`), only 1,468 of 82,176 pixels pass CPU plane-sweep depth consistency checks—mostly concentrated on textured building facades and roadside structures, while smooth sky and low-texture asphalt remain sparse. Using `--depth-source neural` with multi-view depth fusion increases consistent foreground depth coverage and reduces foreground depth-conflict floaters during Gaussian refinement.

### Background recovery on masked regions

Masking a 44 × 38 pixel patch on the roadside building in frame `00009.jpg` and running `terravision recover` fills 659 pixels (39.4%) via multi-view geometric and color-consistent reprojection from other capture times and fills the remaining 1,013 pixels (60.6%) via image inpainting. Weakly covered wall areas soften or smear where inpainting dominates. The mask is supplied externally; automatic object detection is separate from the recovery stage.

## Quick start

Use Python 3.10 or newer in a virtual environment. Start with a clip from a moving camera with a fixed lens, clear texture and overlapping views. Sideways motion helps the depth estimator. Rotation from a stationary point gives little depth information.

```sh
git clone https://github.com/rudzz1950/TerraVision.git
cd TerraVision
python -m pip install -e .
terravision --help
```

Place your video at `data/clip.mp4`. Use a fresh output directory for each reconstruction. The following commands use the sampling and fitting settings from the example.

```sh
terravision video data/clip.mp4 runs/road --seconds 10 --fps 2 --steps 24
terravision verify runs/road/model/splats.ply
```

Basic fitting uses CUDA when available and falls back to CPU. Open `runs/road/model/preview.png` for a first look. Use `--steps 0` to stop after geometry reconstruction.

To replace sparse CPU plane-sweep depth with streaming neural depth estimation and multi-view geometric/photometric depth fusion (3D voxel collapse + statistical outlier removal) before Gaussian initialization:

```sh
terravision video data/clip.mp4 runs/road --seconds 10 --fps 2 --depth-source neural --steps 24
```

You can also run multi-view depth fusion on an existing reconstructed model before fitting or refinement:

```sh
terravision fuse runs/road/model --neural
```

### Inspect the outputs

| Path under `runs/road/` | What to check |
| --- | --- |
| `frames/` | Sampled video frames and their overlap |
| `model/poses.json` | Registered filenames, camera matrices, scale and reprojection error |
| `model/scene/images/` | Undistorted images used for reconstruction and masks |
| `model/depth/*.npy` | Per-view depth arrays, with zero for rejected estimates |
| `model/sparse.ply` and `model/dense.ply` | Feature points and the cloud retained after depth consistency checks |
| `model/splats.ply` | Initial Gaussian checkpoint |
| `model/preview.png` and `model/view_*.png` | Initial fitting previews |

### Refine and render

These two commands currently require Windows, an NVIDIA GPU and CUDA-enabled PyTorch with `nvrtc64_120_0.dll`. Refinement adjusts Gaussian positions, axes, rotations, colours and opacity using 3D Nyquist smoothing and 2D screen-space antialiasing with opacity compensation, differentiable inverse-depth regularization against per-view fused depth maps (`--depth-weight`), D-SSIM loss, and mid-training floater pruning. Pass `--no-antialias`, `--depth-weight 0`, or `--no-prune` to disable individual terms.

```sh
terravision refine runs/road/model runs/road/refined.ply --steps 1000 --detail
terravision verify runs/road/refined.ply
terravision render runs/road/model runs/road/path.mp4 --checkpoint runs/road/refined.ply --sample-rate 2 --fps 2
```

Use `--detail` for equal-sized, unmasked video frames with camera translation and filenames in capture order. It limits oversized splats, triangulates tracked edges and corners, and seeds a distant layer for background appearance. That layer is part of the render checkpoint only. Use the original depth maps and point cloud for geometry. Omit the flag for unordered photos.

Across the 20 training poses, mean frame PSNR against the undistorted images rose from 23.93 dB (450 steps without detail seeding) to 28.13 dB (1,000 steps with detail seeding). Both renders were decoded from MP4 at 2 fps. The comparison includes the extra optimization time. Fine markings and moving objects remain soft.

Match `--sample-rate` to the sampled camera rate. For smoother playback, try `--fps 30 --smooth`. The example uses 2 fps so each rendered frame corresponds to a sampled pose. The CLI reported the following on the example sequence.

```text
Registered 20 of 20
Consistent samples: 78592
Verified 40000 splats from 20 registered views
Verified 77494 Gaussian centers
Rendered 20 frames
```

### Reduce playback noise

```sh
terravision render runs/road/model runs/road/clean.mp4 --checkpoint runs/road/refined.ply --sample-rate 2 --fps 24 --clean
```

- `--clean` reduces the opacity of foreground splats contradicted by at least three depth maps, then applies edge-aware filtering and motion-compensated smoothing. Missing depth is ignored. The checkpoint is unchanged. Fine textures can soften.
- Add `--guided` to blend the registered images along the recorded path using bidirectional optical flow. This hybrid mode can restore visible detail and can also bring back moving objects. Use unmasked footage only. Occlusions and fast turns can still produce ghosting. Exclude guided playback from novel-view evaluations.

## Background recovery

Supply a Boolean NumPy array shaped `(views, height, width)`. True marks pixels to replace. Use the undistorted dimensions and the view order in `poses.json`. Recovery requires shared camera intrinsics.

This Python example builds the test mask shown above. For your own footage, select a registered filename and replace the rectangle with a mask for each affected frame.

```python
import json
from pathlib import Path

import numpy as np

model = Path("runs/road/model")
views = json.loads((model / "poses.json").read_text())["views"]
names = [view["name"] for view in views]
shape = np.load(model / "depth" / (names[0] + ".npy")).shape
masks = np.zeros((len(names), *shape), dtype=bool)
masks[names.index("00009.jpg"), 135:173, 78:122] = True
np.save("runs/road/masks.npy", masks)
```

```sh
terravision recover runs/road/model runs/road/masks.npy runs/road/recovered
```

The pipeline checks depth and colour agreement between two other capture times before copying a pixel. Optional `--labels classes.npy` adds a class agreement check. For a multi-face rig, group views by face and set `--captures` to the number of distinct timestamps.

Each output PNG has a matching NPZ with `depth`, donor indices (`primary` and `support`) and a `source` array. Values are `0` unknown, `1` observed, `2` reprojected and `3` inpainted. Inpainting provides no measured depth. Recovery writes separate files and does not update previously fitted splats.

## Terrain and mapping

### Build a surface from photos

Use zero-padded filenames in capture order. The example assumes the camera centres for two registered photos were measured 12.5 metres apart. Omit `--baseline` when the distance is unknown. Coordinates then use relative units. The up estimate assumes a downward-looking camera.

```sh
terravision photos data/photos runs/survey --baseline 0001.jpg 0010.jpg 12.5 --steps 0
terravision fit runs/survey/model --steps 200
terravision surface runs/survey/model
```

Inspect `surface.npz` for grid heights and units, `overhead.png` for a top view and `surface.glb` for the mesh. Increase `--cell` if the grid has too few connected cells. Add `--usd` with the mapping dependencies installed for USD export.

### Process a prepared semantic survey

```sh
python -m pip install -e ".[mapping]"
terravision map runs/stage --from labels --to clearance --dry-run
```

Remove `--dry-run` to execute the selected stages. The order is labels → classify → terrain → clearance → simulate → export. Simulation is experimental. Validate registration and scale independently before interpreting clearances.

This workflow requires a six-face dataset grouped by face in front, right, back, left, up, down order. Supply registered images, `poses.json`, `dense.ply`, `classes.npz`, `registration.npz` and `local_labels/annotations.json` with normalized polygons, face, frame, label and fold. The single-camera quick start produces only part of this dataset.

### Clean an RGB-D sequence

```sh
python -m pip install -e ".[denoise]"
terravision denoise data/sequence.npz runs/clean --masks data/valid.npy
```

Supply normalized `images` (NCHW), `depth` (NHW1), `depth_conf` (NHW), `extrinsic`, `intrinsic` and `paths` arrays. For denoising, **True means valid**. This convention is the reverse of the recovery mask.

## Native acceleration

The default install works without compiling C++. For faster depth selection, donor reprojection and point filtering, install a C++20 compiler and build the optional pybind11 extension. The following workflow was tested with MinGW-w64 GCC on Windows.

```sh
python -m pip install -e ".[dev,native]"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix src
python -c "from drone3d.backend import cpu; print(cpu); assert cpu is not None"
python benchmarks/compare.py
```

Rebuild after changing C++ code or Python versions. The CUDA renderer compiles its packaged kernel through NVRTC at runtime. Set `DRONE3D_NATIVE=0` before launching Python to use NumPy and the original PyTorch tile calculation. Rendering still requires CUDA.

### Benchmark snapshot

Local medians over 15 warmed iterations of [the comparison script](benchmarks/compare.py). The script checks output equality. Add `--cuda` to include the GPU operation. Hardware and input size affect timings.

| Operation | Reference | Accelerated |
| --- | ---: | ---: |
| Depth plane selection | 24.077 ms | 3.899 ms |
| Point consistency filter | 6.526 ms | 4.230 ms |
| Donor projection | 44.568 ms | 16.933 ms |
| Gaussian tile bounds | 0.626 ms | 0.087 ms |

These timings cover individual operations. In a separate 20-view recovery test with a synthetic mask, median elapsed time across five warmed runs fell from 0.75 s to 0.57 s.

## Development

The package retains the `drone3d` import path for compatibility. Both `drone3d` and `python -m drone3d` launch the same CLI as `terravision`.

| Source | Responsibility |
| --- | --- |
| [CLI](src/drone3d/cli.py) and [pipeline](src/drone3d/pipeline.py) | Commands and workflow orchestration |
| [Reconstruction](src/drone3d/reconstruction) | Sampling, camera registration and depth estimation |
| [Multiview](src/drone3d/multiview) | Tracking, bundle adjustment and background recovery |
| [Gaussians](src/drone3d/gaussians) | Fitting, CUDA rendering, PLY validation and playback |
| [Denoising](src/drone3d/denoising) | Pose checks and geometry filtering |
| [Semantics](src/drone3d/semantics) | Segmentation and point classification |
| [Mapping](src/drone3d/mapping) | Surfaces, terrain, route clearance, simulation and export |
| [Native kernels](native/kernels.cpp) | C++20 routines exposed through pybind11 |

Keep inputs in `data/`, weights in `models/` and generated outputs in `runs/`. Git ignores these directories.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check src tests benchmarks
ruff format --check src tests benchmarks
```

Native and GPU tests require their respective backends. If fewer than three cameras register, try a longer clip with more overlap and lateral movement. If depth is sparse, inspect the registered views for blur, reflections or large moving objects before increasing fitting steps.

## Data and acknowledgements

The example frame and derived depth, recovery and render images use [Indian traffic sign videos of hump and pedestrian crossing at various speeds](https://doi.org/10.17632/yj5gyjjwrs.1) by Sathvik DN, Mendeley Data, version 1 (2022), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Processing included sampling, undistortion, reconstruction, synthetic masking and colour mapping. The source video is available separately.

Semantic point classification and 2D image segmentation require local model checkpoints under `models/` (install `.[segmentation]` for 2D segmentation support).

## License

Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.

This software is proprietary. No permission is granted to copy, modify, distribute, or use this codebase—commercially or non-commercially—without prior written authorization from the copyright holder. See [LICENSE](LICENSE) for full terms.
