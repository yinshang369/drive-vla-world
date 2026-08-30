# DriveVLA-World

Compact camera-only BEV world model + language-conditioned waypoint policy, built as an **evidence-gated research workbench** that runs on a single GTX 1660 Ti 6 GB. English UI, Chinese interview handbook ([INTERVIEW.md](INTERVIEW.md)).

> **Evidence discipline**: every number this repo reports is traceable to a committed JSON artifact (hash, numerator, validity denominator). When real data is unavailable, the tools record `acceptance_incomplete` instead of inventing metrics.

## What it does

| Capability | Detail |
| --- | --- |
| World model | 6-camera Lift-Splat BEV encoder, ego-motion-warped ConvGRU temporal memory, multi-horizon future occupancy (focal+Dice) |
| VLA head | Controlled 4-token instruction vocabulary (encoded via hash-free learned embedding) fused into a waypoint decoder with Smooth-L1 supervision |
| Depth | Per-camera categorical depth with lidar-projected targets (16 bins on the default profile) |
| Evaluation | `occupancy_miou` (per-class/per-horizon), `dynamic_iou/vehicle|pedestrian`, `ade`, `fde`, `instruction_consistency_rate`, `collision_proxy_rate`, latency, CUDA peak memory |
| Workbench | Read-only FastAPI + Vue replay UI: six cameras, current/future BEV, predicted vs. ground-truth waypoints, failure ranking, pipeline trace, SSE smoke stream |

## Honest-metric guarantees (the point of this repo)

1. **No self-confirming supervision.** Native nuScenes instructions are auto-derived from future motion and marked `trajectory_heuristic`. Their adherence targets are neutral with the supervision mask disabled — an always-1 label can never enter training (`tests/data/test_nuscenes_dataset.py::test_fake_native_samples_never_yield_valid_always_one_adherence_labels`).
2. **`instruction_consistency_rate` is not navigation success.** It re-derives behaviour from *predicted* waypoints at evaluation time and compares against the input instruction; the evaluation report says so verbatim.
3. **Scene-isolated splits.** Seed 17, ratios 0.8/0.1/0.1, scene-level assignment (`SplitManifest`), hash-verified manifest round-trips, checkpoint↔manifest binding, and `evaluate --split val|test` that refuses training scenes. A run with no val scene ends `acceptance_incomplete`, never trains on the eval set.
4. **YAML-controlled profiles.** The native path has no hidden 16×16/CPU default; absent keys fall back to the documented GTX profile (256×448 / BEV 100×100 / 16 depth bins).
5. **OOM ladder.** 256×448/100×100 → 192×320/80×80 → 128×224/64×64, each downgrade persisted in `oom_ladder.json`.
6. **Source labels never mix.** `Synthetic`, `fake-native fixture`, and `nuScenes-mini` are labelled in artifacts, API, and UI.

## Quick start (no data)

```bash
# Backend: bounded synthetic smoke (deterministic, CPU)
python -m drive_vla_world.cli smoke --output runtime/smoke --steps 12

# Frontend + API workbench (single process, http://127.0.0.1:8420)
pwsh scripts/Start-DriveVLAWorld.ps1     # stop: pwsh scripts/Stop-DriveVLAWorld.ps1
```

With real data: fetch nuScenes-mini per [docs/DATA_DOWNLOAD.md](docs/DATA_DOWNLOAD.md), set `NUSCENES_ROOT`, then `train --config configs/gtx1660ti-mini.yaml`.

## Verification gate

```bash
pwsh scripts/Verify-DriveVLAWorld.ps1
```

Runs: Python full suite (backend + API security tests), frontend Vitest, production build, start→health→stop smoke, wheel build + CLI smoke. All green is the merge/publish bar.

## Architecture

```
images [B,T,6,3,H,W] ──> per-camera ResNet-ish backbone ──> categorical depth ──> Lift-Splat ──> BEV [B,T,C,h,w]
                                                                                    │ ego-motion SE(3) warp (t-1..t)
                                                                                    ▼
                                                                       ConvGRU temporal memory
                                                        ┌───────────────────────────────┤
                                                        ▼                               ▼
                                            occupancy head [B,4,cls,h,w]         waypoint head
                                            (focal + Dice per horizon)      instruction embedding ⊕ BEV pool
                                                                            → 6 ego waypoints [B,6,2]
```

Key modules: `models/lift_splat.py`, `models/warp.py`, `models/temporal.py`, `models/network.py`, `data/nuscenes_dataset.py`, `evaluation/metrics.py`, `evaluation/replay.py`, `api.py` + `service.py` + `artifact_reader.py`.

## Experiment artifact protocol

Each run directory stores: `config.json` (hash-bound), `eligible_manifest.json` (+ scene-isolated `split_manifest`), `checkpoint.pt` (manifest hash bound), `metrics.json`, `trace.json`, `evaluation.json` (every metric with numerator/denominator/source/hash), `failure_records.json`, and `replay/` (`index.json` + per-sample BEV renders, camera references, waypoints, local metrics — bounded to 16 samples).

## Limitations

See [MODEL_CARD.md](MODEL_CARD.md): bounded synthetic runs are integration evidence only; the 4-token vocabulary cannot express interaction semantics; `collision_proxy_rate` is a BEV-cell heuristic; no benchmark claims are made without real-data artifacts.

## Resume material

Resume numbers must trace to committed evidence JSON. With no real-data artifacts, describe capabilities only — no percentages. Candidate bullet anchors: honest-label redesign, scene-isolation protocol, 6 GB training profile with OOM ladder, bounded read-only workbench.
