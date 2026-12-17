# Drone3D semantic fusion and rover tests

- [x] 1. Audit vineyard labels, outdoor water and pool predictions, sampling stability and RGB transfer distances.
- [x] 2. Segment RGB and fuse with LitePT-B without modifying raw labels.
- [x] 3. Estimate local normals, slope, relative elevation, roughness and observation reliability.
- [x] 4. Generate rover footprint maps and show traversable candidates, blocked and unknown cells.
- [x] 5. Integrate map-based vetoes into an optional controller and compare against RGB-D alone.
- [x] 6. Verify outputs, document limitations and record reproducible results.

[Trial results](runs/fusion/benchmark.csv) | [Methods and limitations](fusion/README.md) | [Map dashboard](runs/fusion/Explore.html)

Remaining research requires verified local labels for vineyard rows, roads, pools and water. The original strict semantic policy failed both test routes. RGB-D remains the default.

## Local adaptation and replanning

- [x] Review RGB regions and separate training, calibration and evaluation samples.
- [x] Adapt the LitePT-B classifier on local examples.
- [x] Calibrate RGB and point predictions.
- [x] Add an opt-in semantic route planner with geometric constraints.
- [x] Compare controllers and test unseen terrain.
- [x] Attach semantic attributes to Gaussian splats and verify results.

See [experiment notes](adaptation/README.md) for weak labels, bridge geometry checks and simulation limits.

## Bengaluru six-view reconstruction

[Run report and reproduction steps](SIX_REFINED.md) | [Front example](runs/india/six_refined/completion/compare_8.jpg)

Checked items cover the experimental implementation on 84 views. Synthetic fills are display-only. Geometry and pose estimates have no survey validation.

### P0
- [x] 1. Improve dynamic object segmentation and masking.
- [x] 2. Recover masked backgrounds from neighboring frames.
- [x] 3. Complete masked depth and geometry for display. Sky remains unknown.
- [x] 4. Inpaint residual RGB holes.
- [ ] 5. Validate rear and downward tracking on fresh panoramas after adding masked bidirectional optical flow. Previous fit results follow. Two rear tracks and zero downward tracks entered the fit. Both use the shared rig.
- [x] 6. Improve multi-view depth consistency.
- [x] 7. Filter floating points and reconstruction artifacts.

### P1
- [x] 8. Refine camera poses and bundle adjustment.
- [x] 9. Improve splat density and optimization.
- [ ] 10. Verify continuous road surfaces after adding bounded multi-view road interpolation. Local synthetic patches exist. Only 3.11% of longer-range road projections agree.
- [x] 11. Improve building, pavement and vegetation geometry.
- [x] 12. Improve texture sharpness and color consistency.
- [x] 13. Validate the splat fit on withheld camera views. Upstream geometry uses the whole sequence.
- [x] 14. Separate observed, reprojected and synthetic regions.

### P2
- [x] 15. Generate continuous traversability maps.
- [x] 16. Improve road and obstacle classification.
- [x] 17. Validate real-world scale and GPS alignment.
- [x] 18. Collect verified local semantic labels.
- [x] 19. Validate rover route clearance.
- [x] 20. Test navigation on reconstructed Indian streets.

### P3
- [x] 21. Integrate reconstruction stages into one pipeline.
- [x] 22. Improve interactive 3D visualization.
- [x] 23. Verify completed scene exports.
- [x] 24. Automate reconstruction quality benchmarks.
- [x] 25. Initialize Git and configure the repository.

[Unified pipeline](pipeline.py) | [Automated benchmarks](runs/india/benchmark_report.md) | [3D WebGL Explorer (six_refined)](runs/india/six_refined/Explore3D.html) | [3D WebGL Explorer (six_joint)](runs/india/six_joint/Explore3D.html) | [Local label review](runs/india/six_refined/local_labels/label_review.html)


## Release checks

- [x] Add a clip-independent video command and verify reconstruction and splat export on a separate 10-second crossing clip. All 20 frames registered, with 80,727 consistent point samples and 40,000 finite splats.
- [x] Organize six-view, street-data and motorcycle scripts into packages. Fix refined pipeline stage order, label caching and camera recovery from the retained COLMAP model.
- [x] Test masked flow on translated images and the retained motorcycle frames. The latter yielded 13,353 candidate correspondences over 44 pairs before pose gating.
- [x] Exercise bounded road interpolation on holes, steep surfaces, obstacles and missing support. Interpolated cells retain synthetic provenance.
- [ ] Repeat the six-view benchmark on the original input sequence. Earlier artifacts and generated report links are unavailable after cleanup.
- [ ] Compare metric geometry against independent surveyed control points and validate navigation in the field.
- [ ] Evaluate the high-resolution Gaussian renderer on independent capture sequences. The generic video smoke test uses the lightweight fitter.
