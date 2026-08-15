# DriveVLA-World Design

## Outcome

DriveVLA-World is a compact, reproducible autonomous-driving research workbench
that combines camera-only BEV perception, a predictive world-model head, and a
language-conditioned trajectory policy. It targets perception interviews: the
primary technical story is camera geometry, BEV construction, temporal fusion,
occupancy prediction, evaluation, and failure analysis; the VLA policy is a
bounded extension that maps vision, navigation language, and ego state to future
waypoints.

The project uses nuScenes mini for real-data experiments and deterministic
synthetic fixtures for offline tests. It does not claim open-vocabulary language
understanding, production autonomous-driving safety, or full-dataset SOTA.

## Inputs, supervision, and splits

- Inputs are three historical keyframes from all six nuScenes cameras, camera
  intrinsics/extrinsics, ego poses, ego speed/history, and a controlled navigation
  instruction: `go straight`, `turn left`, `turn right`, or `slow down`.
- Static BEV labels come from nuScenes map layers. Dynamic vehicle and pedestrian
  labels are rasterized from annotated 3D boxes at the current and next three
  keyframes.
- Future ego poses provide six waypoint targets. Instructions are generated from
  signed heading change and longitudinal motion using fixed, documented thresholds.
  Generated instructions are supervision metadata, not human-authored language.
- Splits are scene-level. No sample, adjacent keyframe, or derived label from one
  scene may cross train, validation, and test boundaries.
- The default spatial range is 50 m by 50 m centered on the ego vehicle at 0.5 m
  per cell, producing a 100 by 100 BEV grid. Camera images are resized to 256 by
  448 with calibration-aware augmentation.

## Model architecture

1. A pretrained ResNet-18 image backbone extracts per-camera features. Early
   stages may be frozen for the first training phase to fit a 6 GB GPU.
2. A depth head predicts 16 categorical depth bins per image feature location.
   Camera features are lifted through intrinsics/extrinsics and splatted into BEV.
3. Historical BEV features are warped into the current ego frame using ego poses
   and fused by a ConvGRU.
4. A small embedding plus GRU encodes the controlled navigation instruction; an
   MLP encodes ego speed and historical motion. Both condition the shared BEV.
5. The world-model decoder predicts current and three future semantic occupancy
   grids for background, drivable area, vehicle, and pedestrian classes.
6. The VLA decoder pools the conditioned BEV and predicts six future ego-frame
   waypoints. A deterministic pure-pursuit/PID adapter converts waypoints into
   steering, throttle, and brake for visualization only; learned-action metrics
   are computed on waypoints, not controller output.

## Training and experiments

- Current occupancy uses focal plus Dice loss. Future occupancy uses the same
  terms with an explicit horizon-decay weight. Depth uses categorical cross
  entropy where projected depth supervision is valid. Waypoints use Smooth L1.
- Every experiment stores the full loss weights, seed, package versions, git
  commit, split manifest, checkpoint, metrics, and artifact paths.
- The default 6 GB profile uses batch size 1, automatic mixed precision, gradient
  accumulation, checkpointing where useful, and configurable image/BEV resolution.
- Required comparisons are: full model, no temporal fusion, no language input,
  and no auxiliary world-model loss. A geometry-only synthetic smoke run must
  remain runnable without nuScenes.
- Primary metrics are current/future occupancy mIoU, dynamic-class IoU, ADE, FDE,
  collision-proxy rate, instruction-adherence rate, inference latency, and peak
  GPU memory. Reports distinguish synthetic, nuScenes-mini, and expert/controller
  metrics and never merge them into one headline number.

## Workbench and artifacts

- Python/PyTorch CLIs cover dataset indexing, label generation, training,
  evaluation, export, and a bounded smoke run.
- FastAPI exposes health, dataset summary, experiment list/detail, metrics,
  trajectory, BEV overlays, and a progress stream for local runs.
- A Vue 3 workbench shows six-camera input, current/future BEV truth and prediction,
  language instruction, planned waypoints, experiment comparisons, failures, and
  a named pipeline trace.
- Runtime outputs live under an ignored `runtime/` directory. Checked-in evidence
  contains only small synthetic fixtures and explicitly captured experiment
  summaries; nuScenes data and model weights are never committed.
- The repository includes README, architecture, metrics methodology, reproducible
  experiment guide, three-minute demo, limitations, license/third-party notices,
  honest resume bullets, and a Chinese interview handbook modeled after the Code
  Review Agent documentation style.

## Failure handling and trust boundaries

- Dataset commands fail with actionable messages for missing nuScenes tables,
  camera files, maps, corrupt calibration, split leakage, and unsupported version.
- Geometry code validates matrix shape, finite values, invertibility, frame name,
  timestamp ordering, and post-augmentation calibration consistency.
- Training catches CUDA out-of-memory only to record the active shape/profile and
  recommend the documented lower-memory profile; it does not silently change the
  experiment configuration or fabricate metrics.
- Checkpoints carry a schema version and model/data configuration hash. Mismatched
  checkpoints are rejected before inference.
- APIs expose only artifacts beneath the configured runtime root and enforce size
  limits for images, traces, and JSON payloads.

## Verification and acceptance

- Unit tests cover SE(3) transforms, projection/lift/splat behavior, ego-motion
  warping, label rasterization, instruction generation, scene split isolation,
  tensor shapes, losses, metrics, and controller conversion.
- A deterministic synthetic scene must overfit a tiny batch and improve loss; a
  full smoke path must produce dataset, checkpoint, evaluation, and replay files.
- API contract tests cover successful reads and malformed/missing artifacts. Vue
  tests cover replay stepping, horizon selection, metric labeling, and error states.
- Acceptance requires all offline tests passing, frontend production build passing,
  one recorded 6 GB profile smoke run, and at least one real nuScenes-mini training
  and evaluation report before resume metrics are written.

## Compatibility and defaults

- Primary environment: Windows, Python 3.9-compatible PyTorch 2.1.1, CUDA on an
  NVIDIA GTX 1660 Ti 6 GB, Node.js 24, FastAPI, and Vue 3.
- Open-source code may be adapted only from license-compatible repositories. Every
  copied or modified file retains required notices; third-party licenses and exact
  upstream commit IDs are recorded.
- The existing `mini-vla-nav-agent` remains unchanged as an early prototype.
  DriveVLA-World is a separate repository and does not reuse its toy metrics.
