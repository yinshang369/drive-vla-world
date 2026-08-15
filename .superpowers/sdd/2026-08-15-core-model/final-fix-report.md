# Core final fix report

## Status

All Important findings and included Minor cleanup from `final-fix-brief.md` are implemented in one final fix wave. The final fix commit is the commit containing this report, with subject `fix: complete core final review wave`.

## TDD evidence

### RED

Command:

```text
E:\miniconda3\envs\pytorch\python.exe -m pytest tests/models/test_lift_splat.py tests/data/test_synthetic.py tests/evaluation/test_metrics.py tests/training/test_smoke.py -v
```

Observed: `6 failed, 16 passed`.

Expected failures:

- `LiftSplatEncoder` had no feature-scale intrinsic transform or `input_size` contract.
- Synthetic camera evidence did not lift into the object’s current BEV cell.
- No complete-sample content hash function existed.
- Current/future mIoU keys were absent.
- Degraded semantic and behavioral predictions did not worsen the required metrics.
- Smoke metrics had no actual evaluation evidence.

### GREEN

Same focused command after implementation:

```text
============================= 22 passed in 13.43s =============================
```

## Implemented findings

- Scaled both rows of full-resolution K into feature coordinates, covering focal length, skew, and principal point; the model passes its input image size while `ModelBatch` retains full-resolution calibration.
- Replaced unrelated synthetic formulas with two canonical world objects, packaged calibration, projection-derived image/depth evidence, and horizon rasterization from those same objects. Packaged and test JSON fixtures remain byte-identical.
- Added canonical semantic IDs: background 0, drivable 1, vehicle 2, pedestrian 3.
- Added current, future per-horizon, and future aggregate mIoU with numerator/denominator/`None` evidence.
- Derived collision proxies from predicted waypoints intersecting predicted and target dynamic occupancy; derived instruction adherence from predicted waypoint heading/speed behavior.
- Added adversarial metric coverage for dynamic IoU, collision, adherence, ADE/FDE, and current/future mIoU.
- Made smoke run a real `model.eval()` / `torch.no_grad()` evaluation and serialize every metric’s value, numerator, and denominator.
- Expanded replay metadata with source commit, optimizer/loss configuration, fixture/sample identity, package versions, and deterministic settings. Smoke deliberately uses CPU because CUDA grid-sampler backward is nondeterministic on the supported development stack.
- Canonically hashed the complete scene spec and sample: images, calibration, poses, timestamps, depth, occupancy, waypoints, instruction, masks, labels, and auxiliary supervision.
- Removed tracked root `task-3-report.md` and repaired the branch-wide EOF whitespace warnings.

## Verification evidence

Focused regressions:

```text
22 passed in 13.43s
```

Full suite:

```text
E:\miniconda3\envs\pytorch\python.exe -m pytest -v
============================= 70 passed in 15.47s =============================
```

Exact smoke CLI:

```text
E:\miniconda3\envs\pytorch\python.exe -m drive_vla_world.cli smoke --output runtime\final-fix-smoke --steps 12 --seed 7
synthetic smoke: initial_loss=4.119775 final_loss=3.282081
```

Artifact reload/evidence check:

```text
checkpoint_reload=ok metrics=ade,fde,occupancy_miou,occupancy_miou/current,occupancy_miou/future evaluation_stage=37
```

Whitespace:

```text
git diff --check
git diff --check c740b75
```

Both commands emitted no whitespace errors. Windows line-ending notices are informational and not `diff --check` findings.

## Self-review

- The ray regression uses nonzero skew and independently hand-derived corresponding pixels, so omitting any scaled intrinsic row term breaks it.
- The synthetic lift assertion consumes the packaged sample’s real image, K, and camera-to-ego transform, so independently drawn evidence cannot satisfy it.
- Dynamic metric aliases consume canonical IDs 2 and 3; copied collision/adherence targets are no longer read by evaluation.
- Metric aggregation excludes absent-class evidence and retains `None` with denominator zero.
- The smoke evaluation stage is appended exactly when the no-grad evaluation runs, before checkpoint/replay serialization.
- The checkpoint was reloaded into a fresh production model, and required evaluation records were parsed from JSON.

## Concerns

- The deterministic smoke oracle is intentionally CPU-only. CUDA remains covered by focused geometry/loss tests, but exact smoke replay prioritizes repeatability over GPU timing.
- Collision proxy rasterization assumes the centered unit-resolution occupancy convention used by the synthetic evidence when no external geometry context is supplied; production dataset integration should pass or bind its BEV geometry explicitly.
