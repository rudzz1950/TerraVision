# Drone3D | Aerial and street layers

Open runs/outdoor/autonomy/Atlas.html offline. Click on the path to select a dash camera frame, then on the camera image to place the corresponding depth sample in the overhead view. The map is local. Coordinates are in metres with Z up. The overhead camera was simulated over the original Gaussian scene at (-37.5, -21.35, 5.5) with a 275 px focal length. Its view predates the test barrier.

## Evidence and limitations

* Outdoor test 1. The mesh supplies depth and a cropped, low-surface 5 cm height field under the canopy. MuJoCo drives a four-wheel rover. RGB uses degree-zero splats from the matching PLY at LOD 0 and the transform from Outdoor.usdc. A stationary orange box with half extents (0.245, 0.21, 0.41) m was added to collision physics, camera depth and color for this test. It is separate from the source scan.
* The controller uses color to find the orange marker, projects its elevated depth samples through the known simulator poses, stores a median position, steers to the opposite side and then toward the starting lane. The emergency stop checks near elevated geometry. This is a marked-obstacle demonstration using simulator ground truth for localization. The rover does not infer a safe route around arbitrary obstacles or estimate its own pose from images.
* Straight control and mirrored trials use the box-only perception fixture and the same physics. Contact counts refer to simulation steps touching the barrier, not distinct crashes.
* dash.csv logs time, body pose, camera center, camera-to-world rotation, wheel targets, detections and barrier contact steps. RGB and depth frame indices correspond to row order, 10 Hz, 512 x 320. Depth is camera-axis millimetres, zero means missing and the upper limit is 65535. For valid depth z in metres, the local point is C + R [(u-256)z/275, (v-160)z/275, z]. street.ply contains subsampled colored observations within the map tile. Some RGB and mesh surfaces do not coincide. Projected locations are estimates.
* [comma2k19](https://huggingface.co/datasets/commaai/comma2k19) by comma.ai, MIT. data/dashcam/source.txt identifies the California road-facing HEVC segment. road.mp4 is an RGB-only viewing copy at 20 fps, sample JPGs are one per second. No claim of matching the simulated map.
* [3DGS_Mesh_Envs](https://huggingface.co/datasets/yu781986168/3DGS_Mesh_Envs) by yu781986168, MIT. The bridge test selects a continuous low-relief patch, drives the rover over a 10 cm height field and samples mesh depth. Driving a flat patch does not prove it is a pedestrian or vehicle route.

## Reproduce from Drone3D with the original assets and local dependencies

    python street.py
    python navigate.py -21.47
    python navigate.py -21.47 --quick --straight
    python navigate.py -21.23 --quick
    python map_base.py
    python fuse.py
    python atlas.py
    node atlas_test.cjs

The quick runs do not modify the recorded camera data. The full run replaces recorded frames and telemetry. world.xml needs ground.npy normalized to [0,1] in the MuJoCo height field, as done by navigate.py.

## Connecting real imagery

Use overlapping aerial and street collections from one place. Keep the aerial map in a known projected coordinate system, record camera calibration, clock offsets, GNSS tracks and headings, and align the street trajectory with static surveyed landmarks. Reserve independent checkpoints for evaluating position and height errors. Store observations with their timestamp, source and uncertainty. Keep temporary objects separate from permanent terrain. For RGB-only drives use multi-view depth where triangulation is reliable and leave unseen space unknown.
