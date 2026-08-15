# Task 5 report — losses, metrics, and waypoint controller

## Status

Complete.  The package now supplies differentiable multi-task losses, honest
numerator/denominator evaluation metrics for learned heads, and a deterministic
visualization-only pure-pursuit adapter.

## RED/GREEN evidence

- RED: `E:\miniconda3\envs\pytorch\python.exe -m pytest tests\training tests\evaluation tests\control -v` collected the new tests and failed at imports because the three requested packages did not exist.
- GREEN: the same focused command passed 7 tests after implementation.
- Regression: `E:\miniconda3\envs\pytorch\python.exe -m pytest -v` passed 53 tests.

## Self-review

- Occupancy uses multiclass focal plus soft Dice and supports decayed horizons.
- Categorical depth ignores invalid labels; all zero-valid paths retain an
  autograd-safe zero rather than inventing evidence.
- Each emitted metric includes numerator and denominator; absent IoUs use
  `None`, not a misleading zero.  ADE/FDE consume waypoint predictions directly.
- The controller validates finite `[N,2]` inputs and clamps all command axes;
  it is explicitly documented as visualization-only.

## Concerns

`compute_losses` and `compute_metrics` accept either mapping-style batches or
objects.  The existing `ModelBatch` does not yet contain depth or metric-only
targets, so the future nuScenes adapter should pass those labels in a mapping or
extend the batch contract deliberately rather than silently dropping them.

## Fix round 1

- `ModelBatch` now carries depth, occupancy, and waypoint targets with boolean
  masks, plus explicit collision and instruction-adherence targets.  Their
  batch/time/camera shapes and devices are validated at construction.
- `ModelOutput` validates the multi-head prediction contract and exposes an
  optional per-sample collision prediction.  Object-style loss/metric calls
  are covered by tests, including a CUDA-conditional object path.
- Targets and masks are transferred before any tensor indexing.  Occupancy
  labels are bounded before `one_hot`; label `255` is ignored safely.
- Occupancy metric keys make timing explicit: `current` denotes horizon zero;
  `future_N` denotes each subsequent horizon.  Empty waypoint supervision is
  rejected by `ModelBatch`, avoiding an invented FDE.

Verification: focused 19-test suite and full `pytest -v` (56 passed).
