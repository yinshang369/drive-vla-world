# Task 3 report: lift-splat BEV and ego-motion warping

## Status

Implemented, focused tests and full suite pass with the supplied PyTorch
interpreter.

## Commit

`fb8aed0 feat: implement lift-splat BEV geometry`

Follow-up commits: `4177f9e fix: preserve exact identity BEV warp`; `2acc525
fix: preserve warp gradients and geometry bounds`.

## Files

- `src/drive_vla_world/models/__init__.py`
- `src/drive_vla_world/models/lift_splat.py`
- `src/drive_vla_world/models/warp.py`
- `tests/models/test_lift_splat.py`
- `tests/models/test_warp.py`

## RED / GREEN commands and outputs

Initial RED command: `py -3 -m pytest tests/models/test_lift_splat.py tests/models/test_warp.py -v`

RED output: `Python 3 not found!` (the tests were newly introduced; the
expected missing-module import failure could not be observed because no Python
runtime is installed.)

Initial GREEN command: `py -3 -m pytest tests/models/test_lift_splat.py tests/models/test_warp.py -v`

GREEN output: `Python 3 not found!`

Initial full-suite command: `py -3 -m pytest -v`

Full-suite output: not run, because the focused command established that the
interpreter is unavailable.

Follow-up focused command: `E:\\miniconda3\\envs\\pytorch\\python.exe -m pytest tests/models/test_lift_splat.py tests/models/test_warp.py -v`

Follow-up focused output: `7 passed in 6.15s`.

Follow-up full-suite command: `E:\\miniconda3\\envs\\pytorch\\python.exe -m pytest -v`

Follow-up full-suite output: `34 passed in 6.30s`.

Round-1 focused command: `E:\\miniconda3\\envs\\pytorch\\python.exe -m pytest tests/models/test_warp.py -v`

Round-1 focused output: `5 passed in 6.13s`.

Final focused command: `E:\\miniconda3\\envs\\pytorch\\python.exe -m pytest tests/models/test_lift_splat.py tests/models/test_warp.py -v`

Final focused output: `9 passed in 6.04s`.

Round-1 full-suite command: `E:\\miniconda3\\envs\\pytorch\\python.exe -m pytest -v`

Round-1 full-suite output: `36 passed in 6.32s`.

## Self-review

- Uses categorical softmax over the depth axis and caches image-coordinate
  frusta by spatial shape, device, and dtype.
- Unprojects camera rays, maps them with camera-to-ego SE(3), masks invalid
  points before raster indexing, and accumulates with `scatter_add_`.
- Applies inverse previous-to-current ego motion when sampling the prior BEV;
  `grid_sample(..., align_corners=False)` is explicit.
- Focused tests cover location, masking, multi-camera mass accumulation,
  batched finite feature/depth gradients, identity transform gradients,
  translation (including asymmetric bounds), and rotation.
- Warp coordinates and grid normalization derive from the geometry bounds and
  resolution; no origin-centering assumption remains.

## Concerns

- The original `py` launcher is unconfigured, but the supplied Miniconda
  interpreter is verified and should be used for future local test commands.
