# DriveVLA-World model card

## Model

- **Type**: camera-only BEV world model + language-conditioned waypoint head (compact "VLA" profile).
- **Inputs**: 3 historical frames x 6 surround cameras (RGB), per-camera intrinsics/extrinsics, ego poses, one driving instruction token from a controlled vocabulary (`go straight`, `turn left`, `turn right`, `slow down`).
- **Outputs**: multi-horizon BEV semantic occupancy logits (`[B, Horizon, Class, H, W]`), categorical per-camera depth (`[B, T, 6, Depth, H, W]`), 6 ego-frame waypoints (`[B, 6, 2]`), optional collision logit.

## Intended use

- Local research and teaching demo of an evidence-gated training/evaluation protocol on a single 6 GB GPU (GTX 1660 Ti profile).
- NOT intended, validated, or licensed for on-road or safety-critical use of any kind.

## Training data

- **Synthetic**: one checked-in analytical scene fixture (`synthetic_scene.json`), seed-addressable. Used for smoke and contract tests only; never presented as benchmark evidence.
- **nuScenes-mini**: loaded read-only from `NUSCENES_ROOT` (user-provided, outside the repository). Scene-isolated splits with seed 17 and ratios 0.8/0.1/0.1; checkpoints bind the manifest hash.

## Labels and provenance

- Occupancy/waypoint/depth supervision is derived from annotations, ego poses, and lidar depth projections.
- Instructions on native data are auto-derived from future motion (`trajectory_heuristic`) and are controlled language inputs only: their adherence targets are neutral with supervision masked out. The model is never trained on a self-confirming instruction-adherence label.
- `instruction_consistency_rate` is an evaluation-time metric comparing the instruction with the behaviour implied by *predicted* waypoints. It is **not** an independent navigation success rate.

## Metrics

- `occupancy_miou` (+ per-class and per-horizon IoU), `dynamic_iou/vehicle|pedestrian`, `ade`, `fde`, `instruction_consistency_rate`, `collision_proxy_rate` (waypoints landing on vehicle/pedestrian cells), latency, and CUDA peak memory.
- Every metric row records numerator, validity denominator, source label, checkpoint hash, and split manifest hash.

## Limitations

- Bounded synthetic runs are integration evidence, not benchmark-quality convergence results.
- The controlled 4-token instruction vocabulary cannot express lane-change, intersection, or interaction semantics.
- Collision proxy is a BEV-cell overlap heuristic, not a physical collision model.
- The GTX 1660 Ti profile trains with batch size 1 + gradient accumulation; documented OOM ladder reduces resolution/BEV on failure.
