# Vineyard survey

Source: [AIDroneMap, provided by ITALDRONI](https://huggingface.co/datasets/AIDroneMap/aidm-vineyard-small), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project uses images 0001 through 0012 of 73. The files under runs/vines are derived outputs from reduced-resolution RGB photogrammetry, stereo fusion, Gaussian fitting and surface meshing. No simulator imagery.

Open runs/vines/explore.html locally. Drag to orbit, scroll to zoom. View surface.glb in a GLB viewer, or keep scene.usda and surface.usdc together in a USD viewer. The height raster uses a local frame and 0.16 m cells. Camera separation estimated from first and last DJI coordinates sets approximate scale. No independent ground control, global alignment or obstacle validation.

To reproduce in a fresh checkout of Drone3D with vineyard.json, requests and Pillow installed alongside the standard requirements, use these commands. The original run directory must not exist.

    python fetch.py
    python survey.py
    python main.py geometry --out runs/vines --cell .16
    python main.py splat --out runs/vines --steps 240
    python viewer.py
    node render.cjs
    python verify.py

The interactive cloud samples 150,000 points. The Gaussian tab projects the learned radii, colors and opacities using a depth-sorted orthographic renderer. preview.png instead uses the training renderer from one original camera viewpoint. Neither view establishes accuracy at ground level.
