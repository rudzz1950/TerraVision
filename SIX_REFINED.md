# Bengaluru reconstruction experiment

The [front comparison](runs/india/six_refined/completion/compare_8.jpg) shows the previous masked input, completed image and pixel origin. Gray means observed, green means projected from at least two agreeing capture times, orange means synthesized and black means unknown. Inspect the [downward comparison](runs/india/six_refined/completion/compare_78.jpg) for repeated pavement texture and the [display render](runs/india/six_refined/display/view_08.png) for remaining holes.

Use the display model for visualization only. Of 180,000 centers, 108,219 are synthetic. Its colors are optimized on mixed sources. Do not infer obstacle absence, road clearance or physical dimensions from this model. No synthetic points were added to the original map.

## Results

| Check | six_joint | six_refined |
|---|---:|---:|
| GPS RMS distance in fitted metres | 2.34 | 1.88 |
| Median fitted pair error in pixels | 0.350 | 0.372 |
| Agreement within 0.15 fitted metres | 11.36% | 12.57% |
| Building | 15.45% | 16.42% |
| Road | 2.90% | 3.11% |
| Pavement | 5.19% | 17.65% |
| Tree | 11.83% | 13.77% |
| Withheld splat RGB MAE, 0 to 255 | 83.89 | 81.15 |
| Withheld mean absolute Sobel error | 84.33 | 82.97 |

The stronger GPS prior trades a small increase in fitted reprojection error for closer GPS agreement. The temporal checks use same-face projections two or three times apart. Testable sets vary with pose. Semantic groups come from model predictions. These are internal checks with shared inputs. See depth_metrics.json for counts. No downward temporal matches survived even on full resolution images. More frequent captures with unobstructed road texture would help constrain this face. Rear support is also sparse.

Validation excludes all six views at time 8 from splat optimization and removes their source points. Both fits use 390 steps. The baseline uses 100,000 centers and the refined fit uses 160,000 with depth filtering, sharpening and an image gradient loss. Errors use the same observed pixels. Sobel error averages absolute horizontal and vertical 3 by 3 grayscale derivative differences after eroding the valid mask by one pixel. The upstream reconstruction used all images. This test does not validate synthetic fills or the separate all-view display fit.

## Files and reproduction

Run from Drone3D using the existing six, six_joint and ride360 caches and local SegFormer weights. Outputs go to runs/india/six_refined. The label step also writes full_labels.npy in each six face directory.

    python -m six_view.six_labels
    python -m six_view.six_ba --refine
    python -m six_view.six_depth --refine
    python -m six_view.six_tracks_check
    python -m six_view.six_complete
    python -m six_view.six_validate
    python -m six_view.six_display
    python -m six_view.six_verify

Each completion/NN.npz stores depth and source codes 0 unknown, 1 observed, 2 projected, 3 synthetic. Of 7,968,576 pixels, 3,893,470 were observed, 102,832 reprojected, 3,615,268 synthesized and 357,006 unknown. The masks include rider, vehicle and rig occlusions. Inverse-depth inpainting and local pavement planes provide visual estimates. Repeated textures, smearing and false surfaces remain possible. Median depth, confidence and range filters reject 1,618,622 candidate pixels before projection and sampling. This count includes valid surfaces lost to filtering.

completion/provenance.npz maps appearance.ply vertices to source and view_y_x. display/center_sources.npz does the same for display/splats.ply. The verify script checks finite geometry, pixel codes, sidecar correspondence and center order.

Adapted from uknown-gryphus, Panoramax collection 1d40f507-2e63-47f7-bf32-5a2a756bee5e, 5 October 2025. See runs/india/ride360/meta.json. Derived imagery and scene are CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/ .

## Wider static recovery

Run after six_complete.py with the same inputs.

    python -m six_view.six_multiview
    python -m six_view.six_static_fusion
    python -m six_view.six_static_verify

The first pass searches all other capture times using pose and depth, retaining the closest projected sample per capture. Two distinct times must agree on depth, predicted class and color. The merger preserves earlier local matches and adds only new support before rerunning visual inpainting. Each extended_NN.npz stores flattened target pixel offsets and two source indices into the 84 by 308 by 308 image stack. coverage.json rows give prior count, added count and added primary donors from a different face. Static-only outputs exclude synthetic fill but still depend on estimated depths and imperfect masks.

[Examples](runs/india/six_refined/static_fusion/examples.jpg) highlight one contributing view per row. The combined result has 147,855 projected pixels across 84 views, including 45,023 additions. Of those additions 39,534 came from another face. Use static_fusion/static.ply for the observation-based cloud and static_fusion/appearance.ply for visual completion. The earlier splat fit remains unchanged.

The recovery check hides alternating blocks on eight views at the projection stage only. Cached geometry was fitted to the full sequence. In multiview/test.json the four rows per view are local, wider, local on overlap and wider on overlap. Columns give recovered count, absolute RGB error sum and count within 0.15 fitted metres. Combined coverage is local plus wider minus wider on overlap. Mean channel error is 35.35 versus 35.22 locally. Hidden pixel agreement is not validation against surveyed geometry.
