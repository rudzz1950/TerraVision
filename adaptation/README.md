# Local adaptation experiment

Run from Drone3D after the semantics and fusion pipelines, with the existing outdoor autonomy world, cached image predictions and bridge_geo.npz present.

    python -m adaptation.prepare
    python -m adaptation.train
    python -m adaptation.export
    python -m adaptation.check
    python -m fusion.benchmark --adapt
    python -m adaptation.report

All products go under runs/adapt. The original LitePT weights and default controller remain in place. The head.pt state dict fits Linear(72,15) and requires the same frozen embeddings. Use the temperature values in metrics.json after grouping. Running train regenerates both maps. The comparison plot uses previously recorded RGB-D logs. Its curves show the rover center.

## Interpretation

Review boxes in prepare.py are weak pavement, bare soil and low vegetation labels. Cyan marks training, magenta calibration and yellow test. Repeated nearest vertices count once, and vertices shared by folds are excluded from scoring and fitting. Spatial context and image frames can overlap. No independent ground truth or crop identification. Only the output layer was trained. Metrics give recalls in that order and sample-weighted negative log likelihood (lower is better). Fused metrics evaluate a 50/50 average over reviewed test vertices before domain gating. RGB performance was poor. Temperature fitting hit the lower bound for point predictions. Treat scores as experimental.

The local map applies that mixture inside a street corridor and on field cells originally predicted as soil or low vegetation. Other cells use the original point head. Map label IDs are 0 unknown, 1 hard surface, 2 soil, 3 low vegetation, 4 built, 5 woody, 6 water. False water remains possible. Brown shows soil and green shows low vegetation. Costs are heuristic. Non-candidate geometry has infinite cost. The optional controller plans once on detection of an orange barrier, compares four lateral offsets and retains the geometry veto and depth stop. It assumes a straight road and simulator pose. The goal checks forward progress only. Initial logs used a 0.70 m planned lateral separation threshold. A closer pass motivated 0.82 m on the same cases. Neither threshold describes actual body clearance.

The separate bridge patch tests geometry and planning only. Its barrier and cost intervention are synthetic. No independent semantic or physical rover validation.

## Gaussian attributes

Each *_splats.npz aligns label, score and source to the original PLY row order. Source 0 means unmatched, 1 a mesh vertex within 25 cm, 2 a map cell within 22 cm vertically. Zero labels can also indicate unknown classifications. The crop array indexes the corresponding *_semantic.ply. Vineyard includes all rows. Outdoor includes a street crop in original Gaussian coordinates. The appended float fields semantic_id, semantic_score and semantic_source preserve the original appearance and are not automatically displayed by ordinary splat viewers. Map previews show surface classifications. No Gaussian retraining was performed.
