# Drone3D | LitePT-B land cover

Open runs/semantics/Explore.html offline. Choose either scene, switch layers, click a class or filter by maximum model probability. This is an exploratory prediction, not a navigability map. Each full Semantic.ply has XYZ, RGB palette, zero-based label and maximum softmax confidence. Retained arrays follow the original point ordering. The HTML samples the vineyard for display. Counts use the full scenes and are not area fractions.

## Reproduce from Drone3D

The runtime uses PyTorch, NumPy, SciPy and trimesh, plus the serialization utilities from the sibling malibu3d-main/malibu3d-main checkout. The checkpoint in models/litept-b/model.pth is from [LouisGeist/MALiBU3D-backbones](https://huggingface.co/LouisGeist/MALiBU3D-backbones/tree/main/litept-b), Etalab 2.0. The loader verifies SHA-256 before weights-only loading. Architecture adapted from [MALiBU3D](https://github.com/LouisGeist/Malibu3D) by Geist et al. and LitePT by Yuanwen Yue.

    python -m semantics.data
    python -m semantics.predict
    python -m semantics.density
    python -m semantics.export
    node semantics/preview.cjs
    python -m semantics.panel
    python -m unittest semantics.test_litept

The output folder is reused by these commands. The runner implements single-tile LitePT-B with the checkpoint land-cover head, gather-based submanifold convolution, scatter max pooling, fixed serialization order schedule, point rotary encoding and PyTorch scaled dot-product attention. It does not require spconv or FlashAttention. Sparse convolution and attention are checked against independent dense tests. Exact parity with the full Pointcept runtime was not measured. Other task heads are not run.

## Inputs and limitations

* No LiDAR intensity samples are read. Every point receives the checkpoint's learned strength_mask_value. There is no RGB brightness proxy for intensity.
* Outdoor Test 1 uses original mesh vertices. The mesh lacks RGB, so color is transferred from the nearest aligned level-zero splat with opacity logit above -2. RGB transfer distances are in rgb_distance.npy. Median distance is about 7 cm. Original asset acquisition is unverified. Only XYZ and RGB are used here.
* Vineyard uses runs/vines/dense.ply from 12 RGB images. Source: [AIDroneMap, provided by ITALDRONI](https://huggingface.co/datasets/AIDroneMap/aidm-vineyard-small), CC BY 4.0. Derived by stereo reconstruction and semantic inference.
* 36 m cores with 6 m context, 10 cm voxelization and a representative per occupied voxel. Predictions propagate to all original points in that voxel. Centered coordinates are scaled by 0.01, with a local vertical origin and RGB normalized to [0,1].
* The sensitivity test changes two variables: coarser 20 cm horizontal sampling with 1 m height bins, and whole-scene context. Reported agreement is on common retained points, not measured accuracy. Neither scene has ground-truth labels. No class has been manually corrected. Pay particular attention to road boundaries, vegetation and bare ground. The vineyard class is effectively absent.
