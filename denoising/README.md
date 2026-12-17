# Drone3D Gaussian denoising

Run from Drone3D with the LingBot predictions already on disk. The recommended example is in runs/clean_v2. Use a separate result directory for a new experiment. The code writes only the named output files and reuses input camera predictions.

    python -m denoising.pipeline --src runs/ling_hd/entry.npz --out runs/my_clean --steps 80
    python -m denoising.compare runs/my_clean
    python -m unittest denoising.test_pipeline

The comparison uses FFmpeg on PATH, the existing street_camera renderer, Numba, and the Taj-specific camera path. The pipeline uses Open3D 0.19 and PyTorch. For other short LingBot sequences provide --masks masks.npy with boolean N x H x W visibility masks aligned to the preprocessed images. Use independent masks for sky, crowds, vehicles and invalid regions. The built-in masks only support the four original Taj entrance images. The implementation caches optimization samples in memory and is intended for short batches.

## Decisions and checks

* Fit poses with mutual SIFT matches and a robust reprojection objective. Reuse the earlier validation gate on every third deduplicated match. The accepted pose was already used by the baseline.
* Run three presets from strict to permissive. The first reaching 90% of baseline reference-pixel coverage wins, otherwise the last viable one is used. Each requires one or two additional cameras, per-frame confidence percentiles with a 1.05 minimum, relative depth agreement and a round-trip reprojection check. The selected Taj preset uses the second percentile, 3.4% depth error and seven pixels. Depth is in local model units.
* Open3D rejects outliers using 20 neighbors and two standard deviations. Final pruning removes isolated samples and near duplicates. Isolation means the sixth neighbor exceeds four times the estimated local pixel footprint. This proxy is also used for pruning. It cannot establish geometric accuracy.
* With centers fixed, fit log radius, opacity and color through depth-sorted Gaussian alpha blending. Withhold roughly 1/17 of masked pixels from the loss. Keep a fit only when its reserved-pixel error improves. This is a within-view diagnostic, not a novel-view score. The earlier unconstrained trial in runs/denoised produced extra grain. The second trial bounds color and size changes and is the current implementation.
* coverage.csv counts pixels with at least 50% composited opacity across 90 common views. Compare.mp4 and Clean.mp4 are rendered from the exported PLYs. The fa?ade has missing regions, including at the dome base and right edge. The disconnected interior is excluded.

Source attribution and licenses are in runs/taj/sources.csv and Taj/*.json. See LingBot.md. Derived renders and model under CC BY-SA 4.0.
