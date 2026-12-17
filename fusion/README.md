# Drone3D | Rover feasibility experiment

Open [the dashboard](../runs/fusion/Explore.html) with both adjacent scene folders. Use either selector to compare raw grouped classes, projected RGB segmentation, conflict masks, normals-derived slope, roughness, support, geometry-only and semantic feasibility. The saved route.ply and fused.ply contain a color, label and support value for each observed cell center. The PLYs represent sampled surfaces. The original point clouds and labels are unchanged.

## Reproduce in the existing Drone3D environment

    python -m fusion.audit
    python -m fusion.rgb
    python -m fusion.maps
    python -m fusion.benchmark
    python -m fusion.export
    python -m unittest fusion.test_fusion

Inputs include the existing runs/semantics outputs, street.npy, the vineyard undistorted views, depths and poses, the outdoor ride RGB-D sequence and poses, and the simulator assets used by navigate.py. Keep the existing local PyTorch, MuJoCo, OpenUSD and Transformers environment. SegFormer uses the local Hugging Face cache of nvidia/segformer-b2-finetuned-ade-512-512. Its safetensors snapshot is 4585665b1bf59b90b831d5145d3e25d6e0743d03 and processor/config snapshot de01bae28967510f9ddd496c60a969357195400c. No retraining. Preserve this model's use terms. All generated outputs go to runs/fusion. Repeating the commands replaces experiment outputs.

Run the existing controller with no map flag for the original policy. To apply a conservative stop condition, use python navigate.py -21.47 --geometry-map or python navigate.py -21.47 --fused-map. These are simulation modes. A veto ends the trial without claiming success.

## Map interpretation

* XY = origin + cell times [column, row]. PNGs are vertically flipped for display. Outdoor uses the existing street layer restricted to low triangles under 1.4 m local Z, subsampled at 10 cm. This excludes most canopy and much of the scene. Missing overhead clearance and mesh gaps remain unknown. Vineyard is a 15 cm grid of median visible stereo heights. Foliage may hide the actual ground.
* LitePT IDs are grouped as 0 unknown, 1 paved or hard surface, 2 soil, 3 low vegetation, 4 structure or object, 5 woody vegetation, 6 water or pool. RGB votes come from 12 vineyard images and 12 simulated drive frames. A pixel projects only if its depth agrees with the local surface within 20 cm or 9 cm respectively. Each camera gets one vote per cell. RGB support outside the original street drive is limited. Adjacent frames are correlated.
* Image evidence requires two views and grouped score >=0.55. LitePT needs 0.52 after RGB-transfer weighting. A 35 cm transfer gap or larger zeroes its weight. Strong conflicts and poor local support produce unknowns. The quality proxy uses nearest vertex distance outdoors and sample count plus height spread in the vineyard. These are heuristics. Water or pool indications remain risk flags, even if RGB disagrees. The original models remain unchanged. No reliable crop-specific classifier or water ground truth was obtained.
* route and geometric labels are 0 missing, 1 candidate, 2 blocked by policy, 3 unknown. Normals derive from smoothed elevation gradients. Hazard tests use 15 degrees, 11.5 cm neighborhood height range, 4.5 cm RMS roughness, or 35 cm local relief. These are experimental thresholds, not physical ratings. Only hard surface and soil can become semantic candidates. Full yaw clearance uses a 0.457 m bounding radius plus 5 cm. Blocked cells take priority over unknown when expanding the footprint. No return means no drive authorization. The map does not estimate traction.
* The trial tests a map veto on current position and a 30 cm lookahead. It is not a route replanner. The RGB-D pilot still uses an orange marker, depth and simulator odometry. Both barrier placements use the same road patch and fixed spawn. Caching identical camera poses only avoids redundant rendering. Reported zero contacts for map veto trials reflect no movement. No physical robot or vineyard navigation was tested.

## Results

The original RGB-D and geometry-only runs both succeeded twice without barrier contact. The semantic check vetoed both starts. All 160 low mesh vertices in the 7 x 3.3 m test area were classified as water. Across the scene the median RGB transfer distance for those labeled water was 3.8 cm versus 7.0 cm overall. Transfer distance alone does not explain the discrepancy. Do not infer a ground-truth error rate from these observations.

Keep semantic gating opt-in. Next collect independently labeled samples of pavement, water and crop rows in these scenes, evaluate calibration on spatially separate tiles, and test new routes before changing defaults.

Derived vineyard imagery from AIDroneMap, provided by ITALDRONI, CC BY 4.0, https://huggingface.co/datasets/AIDroneMap/aidm-vineyard-small. MALiBU3D weights by Louis Geist et al. See ../semantics/README.md.
