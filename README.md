# TerraVision

TerraVision reconstructs a scene from overlapping photos or a moving camera. It estimates camera poses, checks depth across views, and fits 3D Gaussian splats. You can also recover masked backgrounds, clean RGB-D sequences, and analyse terrain.

## Install

Use Python 3.10 or newer in a virtual environment. For a new checkout, run the following commands.

```sh
git clone https://github.com/rudzz1950/TerraVision.git
cd TerraVision
python -m pip install -e ".[dev]"
terravision --help
```

Use `terravision` after installation. Existing scripts can still use `drone3d` and `python -m drone3d`. Basic fitting uses PyTorch on CUDA when available and falls back to CPU. For USD export and MuJoCo simulation install `.[mapping]`. For SegFormer install `.[segmentation]` and supply a local checkpoint.

## Reconstruct a scene

Use a fixed lens, overlapping views and some sideways camera movement. Give each reconstruction a fresh output directory. For photos, use zero-padded filenames in capture order.

```sh
terravision video data/clip.mp4 runs/example --seconds 10 --fps 2 --steps 160
terravision verify runs/example/model/splats.ply
```

The video command samples frames into `frames/`. Inside `model/`, inspect `poses.json` for registered views and reprojection error, `scene/images/` for undistorted frames, `depth/` for depth maps, and `sparse.ply` and `dense.ply` for geometry. Registration stops if fewer than three cameras register. If this happens, try a longer sequence with more overlap.

For a photo survey, the following example uses a measured 12.5 metre distance between two camera centres. Omit the baseline if unknown. Distances then use relative units. The estimated up direction assumes a downward-looking camera.

```sh
terravision photos data/photos runs/survey --baseline 0001.jpg 0010.jpg 12.5 --steps 0
terravision fit runs/survey/model --steps 200
terravision surface runs/survey/model
```

### Recover hidden backgrounds

Supply a Boolean NumPy mask stack of shape `(views, height, width)` in the order listed in `poses.json`, using the undistorted image dimensions. True marks pixels to replace. Optional class IDs in `--labels` use the same shape. This step requires shared camera intrinsics.

```sh
terravision recover runs/example/model data/masks.npy runs/recovered
```

The recovery step looks for agreement between two other capture times before copying static detail. It inpaints remaining holes in image space. Each PNG has a matching NPZ containing depth, donor indices and a source map. Source values are 0 for unknown, 1 for observed, 2 for reprojected and 3 for inpainted. Inpainting supplies no measured depth. Recovery writes a separate image set and leaves the original splats unchanged.

### Refine and render on CUDA

The optional differentiable renderer currently requires Windows, an NVIDIA GPU and a CUDA-enabled PyTorch build with the CUDA 12 NVRTC DLL. Refinement optimizes Gaussian positions, rotations, scales, colours and opacity. Match the render sample rate to the sampled video frame rate.

```sh
terravision refine runs/example/model runs/example/refined.ply --steps 300
terravision render runs/example/model runs/example/path.mp4 --checkpoint runs/example/refined.ply --sample-rate 2 --fps 30 --smooth
```

## Additional workflows

- `terravision denoise data/sequence.npz runs/clean --masks data/valid.npy` filters an RGB-D sequence. Supply normalized NCHW images, NHW1 depth, NHW depth_conf, extrinsic, intrinsic and paths arrays. Here True means **valid**.
- `terravision map runs/stage --from labels --to clearance --dry-run` lists the selected mapping stages. Remove the dry-run flag to run them. The full order is labels, classify, terrain, clearance, simulate, export.

Mapping requires a separate prepared six-face dataset in front, right, back, left, up, down order, grouped by face. Supply registered images and poses, `dense.ply`, `classes.npz`, `registration.npz` and `local_labels/annotations.json` with normalized polygons, face, frame, label and fold. A single-camera reconstruction alone lacks these inputs. Validate scale and registration independently before interpreting route clearance. Simulation is experimental.

## Repository layout

The package lives in `src/drone3d/`. The CLI parses commands in `cli.py` and coordinates reconstruction and fitting through `pipeline.py`.

| Package | Responsibility |
| --- | --- |
| reconstruction | Frame extraction, panorama projection, camera registration and depth |
| multiview | Tracking, bundle adjustment, reprojection and background recovery |
| denoising | Pose checks, geometry filtering and Gaussian cleanup |
| gaussians | Fitting, PLY validation, CUDA refinement and video rendering |
| semantics | Segmentation and point classification |
| mapping | Terrain, traversability, route clearance, simulation and export |

Keep local inputs in `data/`, checkpoints in `models/` and generated results in `runs/`. These directories are ignored by Git. Tests live in `tests/` and require no saved reconstruction.

```sh
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

LitePT inference adapts work from [MALiBU3D](https://github.com/LouisGeist/MALiBU3D). It requires a compatible checkpoint and the Pointcept serialization utilities on PYTHONPATH. Video validation used footage from [Sathvik DN, Indian traffic sign videos](https://data.mendeley.com/datasets/yj5gyjjwrs/1) (2022, CC BY 4.0). No footage is distributed here.
## Optional C++20 and CUDA acceleration

For local development, install a C++20 compiler (tested with MinGW-w64 GCC on Windows), then build the pybind11 module from the repository root. Use the same Python environment for installation and execution.

```sh
python -m pip install -e ".[dev,native]"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix src
python -c "from drone3d.backend import cpu; print(cpu); assert cpu is not None"
python -m pytest -q
python benchmarks/compare.py
```

The extension in `native/kernels.cpp` selects the best depth plane, rasterizes background donors and counts geometrically consistent views. The CLI uses it automatically when installed. Rebuild after changing C++ code or Python versions. A standard Python wheel uses the NumPy implementation. Install `.[denoise]` for Open3D statistical filtering.

The CUDA source in `src/drone3d/gaussians/raster.cu` ships with the Python package. PyTorch's NVRTC compiles it at runtime on supported Windows systems. It computes screen tile bounds and performs forward and backward alpha compositing. PyTorch handles sorting and optimizer updates.

Use `python benchmarks/compare.py --cuda` to include GPU tile bounds. The benchmark checks exact output equality and reports median time over 15 warmed iterations. Memory figures are peak traced CPU allocations or additional PyTorch CUDA allocations, excluding preallocated inputs. These are individual operations, not full pipeline timings.

To compare with the reference implementation, set the environment variable `DRONE3D_NATIVE=0` before launching Python. This selects NumPy and the original PyTorch tile calculation. The renderer still needs CUDA.
