# Task 3 report: lift-splat BEV and ego-motion warping

## Status

Implementation is present and ready for runtime verification. The supplied
Windows environment has no installed Python interpreter, so pytest could not
execute here.

## Commit

Pending the required test execution and commit.

## Files

- `src/drive_vla_world/models/__init__.py`
- `src/drive_vla_world/models/lift_splat.py`
- `src/drive_vla_world/models/warp.py`
- `tests/models/test_lift_splat.py`
- `tests/models/test_warp.py`

## RED / GREEN commands and outputs

RED command: `py -3 -m pytest tests/models/test_lift_splat.py tests/models/test_warp.py -v`

RED output: `Python 3 not found!` (the tests were newly introduced; the
expected missing-module import failure could not be observed because no Python
runtime is installed.)

GREEN command: `py -3 -m pytest tests/models/test_lift_splat.py tests/models/test_warp.py -v`

GREEN output: `Python 3 not found!`

Full-suite command: `py -3 -m pytest -v`

Full-suite output: not run, because the focused command established that the
interpreter is unavailable.

## Self-review

- Uses categorical softmax over the depth axis and caches image-coordinate
  frusta by spatial shape, device, and dtype.
- Unprojects camera rays, maps them with camera-to-ego SE(3), masks invalid
  points before raster indexing, and accumulates with `scatter_add_`.
- Applies inverse previous-to-current ego motion when sampling the prior BEV;
  `grid_sample(..., align_corners=False)` is explicit.
- Focused tests cover location, masking, multi-camera mass accumulation,
  batched finite feature/depth gradients, identity, translation, and rotation.

## Concerns

- Runtime tests and a commit remain blocked by the missing Python interpreter;
  re-run the listed focused and full commands in a configured environment
  before relying on the implementation.
