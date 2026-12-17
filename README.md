# Drone3D

Drone3D reconstructs camera poses, point clouds and Gaussian splats from overlapping video frames or survey photographs. The Bengaluru experiments add semantic mapping, scene completion and simulated rover navigation.

The earlier building detection project is preserved on [legacy/pre-drone3d-afca290](https://github.com/rudzz1950/Remote_sensing-Urban-Planning-and-disaster-management/tree/legacy/pre-drone3d-afca290).

## Start with a short video

Use Python 3.10 from this repository root. Install a CUDA build of PyTorch for GPU training. Supply a short continuous fixed-lens clip with parallax. Use a fresh output folder.

    python -m pip install -r requirements.txt
    python video_pipeline.py my_video.mp4 runs/first --seconds 10 --fps 2 --steps 160
    python -m unittest discover -s tests -v

The video command extracts keyframes, estimates camera poses with COLMAP, checks depth across views, trains the lightweight Gaussian fitter and validates the exported PLY. Look in runs/first/model for poses.json, dense.ply, splats.ply and view previews. No weights or external datasets are needed for this path. Video coordinates are relative. Dynamic objects can leave artifacts.

## Project layout

- [six_view](six_view/) contains the six-direction reconstruction and static recovery stages.
- [street_data](street_data/) contains Indian street data processing and map utilities.
- [motorcycle](motorcycle/) contains the separate 45-view Bengaluru experiment with clip-specific masks and a Windows CUDA renderer. Run its modules from the root, for example python -m motorcycle.street15_scene.
- [bengaluru](bengaluru/) contains classification, ground grids, clearance checks and navigation simulation.
- [pipeline.py](pipeline.py) orchestrates the six-view experiment. Run python pipeline.py --dry-run --refine to see the stages.
- [TASKS.md](TASKS.md) records validation limits and remaining work.

The research pipelines require external data and optional dependencies. The six-view experiment requires the original Panoramax images and a prepared ride360 reconstruction. See [experiment notes](SIX_REFINED.md). Model weights, installed dependencies and run outputs are excluded from Git. A skipped integration test means the corresponding dataset is unavailable. Inferred surfaces cannot establish route clearance or physical scale.

## RGB survey

Use overlapping downward-looking images from one fixed lens.

## Run

Place original JPEG or PNG photos in data/images. Use a fresh output directory for each reconstruction.

    python main.py all --out runs/field01

To establish scale supply the actual 3D distance between two camera centers in metres, using registered filenames. Example only:

    python main.py all --baseline A.JPG B.JPG 12.5 --out runs/scaled

Without a baseline, coordinates are relative. Ignore viewer default units. Up is estimated from camera directions, XY orientation is arbitrary and zero height is local. Validate scale, tilt and height against independent measurements before use. No GPS alignment. Avoid moving foliage and use several overlapping angles. Exhaustive matching and in-memory fusion are intended for small surveys. Start with 10-30 images and --size 640.

## Separate stages and synthetic smoke test

    python demo.py
    python main.py reconstruct --images data/demo --out runs/test --baseline 0.png 2.png 2
    python main.py splat --out runs/test --steps 18
    python main.py geometry --out runs/test

Reconstruct refuses existing directories. Splat and geometry overwrite their own outputs. All builds geometry before splats so geometry survives a training failure.

* scene/images and scene/sparse contain undistorted COLMAP inputs. poses.json uses OpenCV pixel centers and world-to-camera matrices. depth/*.npy holds optical-axis depth, zero for rejected pixels. CPU plane sweep uses nearby views and cross-checks depth. sparse.ply and dense.ply are colored clouds.
* splats.ply contains fixed-center degree-zero isotropic Gaussians with fitted color, opacity and radius. Use a Gaussian PLY viewer. preview.png shows a training view using approximate depth-weighted blending. Standard alpha-compositing viewers can look different. No densification or held-out evaluation.
* surface.npz stores median surface height per cell, NaN for gaps. Index [row,column] maps to origin + cell * [column+.5,row+.5]. overhead.png is a top-down preview with transparent gaps. Adjust --cell in scene units. surface.glb is a colored 2.5D mesh, with one height per cell and steep edges filtered. It cannot represent overhangs, hidden ground or full vertical walls.
* Open scene.usda with surface.usdc beside it. The text scene references the binary mesh. Neither splats nor physics colliders are embedded. This is a visual reconstruction, not a validated navigation or collision map.

The bundled runs/demo uses nine artificial views of two textured planes. The 2 m camera baseline fixes horizontal scale. Parallel cameras leave focal length and vertical scale ambiguous. A nominal focal length of 768 pixels would imply a 1.69 m step, versus about 1.59 m recovered. This is a functional test only.

## LingBot denoising

See [denoising instructions](denoising/README.md) for the Taj benchmark, other masked sequences and rendering.

## RGB-only LitePT-B

See [semantic mapping](semantics/README.md) for the two-scene evaluation and [local atlas](runs/semantics/Explore.html).

## Semantic fusion and MuJoCo trials

See [the experiment](fusion/README.md), [dashboard](runs/fusion/Explore.html) and [checklist](TASKS.md).
