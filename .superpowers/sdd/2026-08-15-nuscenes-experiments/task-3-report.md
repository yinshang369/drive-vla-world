# Task 3 report

Status: partial implementation committed as `1fe8148` (`feat: load temporal nuScenes batches`).

RED/GREEN evidence: contract tests were added first for unbatched temporal
samples and CPU collation. They could not be executed because no project
Python/PyTorch interpreter is registered on this host; the requested guessed
environment path was absent. `py_compile` using the available explicit Nsight
Python interpreter passed for both new modules, and `git diff --check` passed.

Self-review: `TemporalSample` correctly removes the batch axis and the collator
restores it with calibration and supervision geometry validation. The current
adapter seam accepts prevalidated one-item `ModelBatch` records; raw nuScenes
table/image/lidar/map decoding and eligible-anchor filtering still require an
indexed-record adapter, so this does not yet meet the full raw-data loader
brief.

Real data availability: `NUSCENES_ROOT` was unavailable; the real-data test is
explicitly skipped with that reason.

Concerns: Full pytest was not runnable without the explicit PyTorch runtime.
The core `ModelBatch.instruction` annotation is `str`, while the batch contract
needs an instruction list; runtime validation currently permits the list.

Update: The explicit runtime is `E:\miniconda3\envs\pytorch\python.exe`.
Raw-table RED/GREEN evidence: failing tests covered same-scene anchor eligibility
and a typed missing-lidar error, then passed after implementation. The focused
data suite passed (44 passed, 2 skipped) and full pytest passed (107 passed,
2 skipped). The loader now reads image, lidar, calibration, pose, sample,
map-polygon and box records without writes; scene-edge anchors are excluded.

Remaining concern: sparse lidar is opened and structurally validated but depth
labels are currently empty feature-resolution masks rather than lidar-projected
targets. This is intentionally recorded as a known incomplete portion of the
brief rather than represented as complete behavior.

Fix round 1: lidar points are now parsed as float32 xyzi, transformed from
lidar sensor to each camera through calibrated sensor-to-ego transforms, and
projected using `project_lidar_depth` at feature resolution. Native source
image dimensions are retained for `update_intrinsics` before resize. Focused
data tests: 44 passed, 2 skipped; full: 107 passed, 2 skipped. Commit:
`3bf711a`.

Fix round 2 partial: canonical 5-float lidar records now use xyz only and
lidar-to-camera projection composes sensor-to-ego, lidar ego pose to world,
world to camera ego, and ego to camera. Focused dataset test: 3 passed, 1
skipped. Commit: `abdb1cd`.

Fix round 4: complete. The raw acceptance fixture now mirrors native nuScenes
tables: camera channels resolve through `calibrated_sensor.sensor_token` and
`sensor.channel`; dynamic labels resolve through `sample.anns` ->
`sample_annotation` -> `instance` -> `category`; scene location resolves
through `scene.log_token` -> `log.location`; and drivable geometry resolves
through `maps/expansion/<location>.json` node/polygon/drivable_area records.
All world annotations and map vertices are transformed into the anchor's
current ego frame before four-horizon rasterization. The fixture asserts
drivable, vehicle, and pedestrian labels without `sample.boxes` or
`sample.map_polygons`.

Metadata now preserves `scene_tokens`, `sample_tokens`, and `content_hashes`
through `from_model_batches` and both unbatched/batched collation paths. Raw
`TemporalSample` values receive a deterministic SHA-256 hash over canonical
tensors, supervision, instruction, and identity. Missing metadata remains
absent; no `batch` or `unknown` values are fabricated.

RED evidence using `E:\miniconda3\envs\pytorch\python.exe`: the initial focused
run collected 7 tests and produced 5 failed, 1 passed, 1 skipped, exposing the
native sensor-channel and three metadata failures. A separate native async
camera timestamp regression produced 1 failed because the old index confused
camera channel order with capture-time order.

GREEN evidence using the same interpreter: `python -m pytest tests/data -v`
completed with 46 passed, 2 skipped in 8.63s. `python -m pytest -v` completed
with 109 passed, 2 skipped in 13.97s. The real-data test is skipped only because
`NUSCENES_ROOT` is absent; when present it builds the v1.0-mini index and split,
constructs temporal datasets, loads one eligible item, and validates image,
occupancy, and identity/hash contracts.

Self-review: native asynchronous camera timestamps are retained in stable
channel order rather than incorrectly rejected. Runtime assets remain
read-only and external. Concern: real nuScenes data was unavailable on this
host, so the conditional integration branch could not be exercised here.

Fix round 5: complete. `from_model_batches` now expands every row of every
input `ModelBatch` into its own `TemporalSample`, preserving the corresponding
tensor row, instruction, scene token, sample token, and content hash. Batched
collation now validates each metadata tuple/list against that particular
item's batch size before flattening, so malformed adjacent groups cannot
compensate for one another.

RED evidence: the new focused tests initially produced 4 failures: the
two-row adapter exposed length 1, and malformed scene/sample/hash groups were
not rejected at their source batch boundary. GREEN evidence: focused collate
tests passed (7 passed); the data suite passed (50 passed, 2 skipped); full
pytest passed (113 passed, 2 skipped). The real-data integration test remains
skipped because `NUSCENES_ROOT` is not configured.
