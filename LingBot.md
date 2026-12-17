# LingBot-Map in Drone3D

Run from Drone3D. This adapter uses [Robbyant/lingbot-map](https://github.com/Robbyant/lingbot-map/tree/238d9d73725a60b38de36b305494a8464f73dbb6) with the [streaming model](https://huggingface.co/robbyant/lingbot-map). The verified local checkpoint is models/lingbot-map.pt, SHA-256 ee665103348e07e6b826d529b8e61de8f413d5432a4f2e84970d6c8fd2e1cd72. The loader memory maps the state dictionary, initializes parameters on meta, reconstructs the unregistered rotary cache, loads all keys strictly and uses the built-in SDPA backend. GPU trunk FP16, heads FP32. The 518-pixel setting can spill to system memory on 4 GB GPUs.

## Inputs

    python ling_sequence.py --images ordered_frames --out runs/walk01
    python ling_sequence.py --panorama walk.mp4 --start 15 --fps 3 --limit 24 --yaw 0 --out runs/door01

For a stitched 2:1 monoscopic panorama the adapter samples one 90-degree perspective view at a fixed yaw per timestamp. Choose a continuous moving shot with both sides of the threshold visible. Different yaw runs at a single location provide no translational baseline. Separate jobs produce independent coordinate frames. Do not concatenate them as a trajectory. python test_panorama.py checks the projection with a synthetic clip.

## Taj study

    python ling.py
    python ling_full.py
    python ling_report.py
    python ling_refine.py
    python ling_show.py

The first two commands generate separate relative pose and depth estimates. Inspect runs/ling_hd/results.jpg, matches.csv and validation.json. Every NPZ prediction includes source paths, RGB tensors, relative camera-axis depth, confidence, intrinsics and world-to-camera transforms. Confidence is a model score. It is not a probability. Reprojection tests identify weak geometry, but are not ground-truth measurements.

For the fixed entry batch only, the refinement uses a conservative architectural crop, mutual SIFT matches and robust pose optimization. Every third spatially deduplicated match is withheld. Require at least six held matches and lower median error below 5 pixels to accept an update. A baseline under 5 pixels can remain unchanged. The same validation split selects the model, so this is a diagnostic rather than an independent survey. Depth must agree within 3.5% with another view; the confidence cutoff is 1.05. The exported Exterior.ply contains isotropic splats initialized from retained depth samples. Colors come from photographs. This is not end-to-end Gaussian training. Coordinates are local, in model units. The input-specific cropping is not a general person detector.

No photographs through the passage have been established. The original runs/taj/Taj.ply is an independent approximate architectural model. The two public Commons WebM files in data/taj-video are conventional video, including a parallax animation and an illustrated historical sequence. Neither was accepted as camera geometry. The 360 YouTube tour links in TajMahal.md are references only.

The Wikimedia input records and authors are in Taj/*.json and runs/taj/sources.csv. That CSV's Used field applies to the earlier model only. The new exterior uses South87364361 and South107138776 for retained colors and additional photographs for geometry checks. Derived displays and Gaussian output are shared under CC BY-SA 4.0 with attribution to the source authors.
