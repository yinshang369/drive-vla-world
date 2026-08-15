# DriveVLA-World nuScenes Experiments Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Connect the verified core model to scene-isolated nuScenes-mini data, reproducible training, ablations, and evidence-backed evaluation reports.

**Architecture:** A read-only nuScenes adapter indexes samples into immutable manifests, materializes calibrated labels, and feeds the core contracts. Training and evaluation write schema-versioned artifacts without committing data or weights.

**Tech Stack:** nuScenes devkit, PyTorch, Pillow/OpenCV, Shapely, NumPy, Typer, pytest.

## Global Constraints

- Raw nuScenes data remains outside Git and is accessed through `NUSCENES_ROOT`.
- Split isolation is by scene token; derived frames and labels inherit their scene split.
- Commands fail on missing tables, files, maps, invalid calibration, unsupported version, or leakage.
- Resume metrics may be written only from recorded real nuScenes-mini artifacts.

---

### Task 1: Read-only index, validation, and scene splits

**Files:**
- Create: `src/drive_vla_world/data/nuscenes_index.py`, `data/splits.py`, `data/errors.py`
- Test: `tests/data/test_nuscenes_index.py`, `test_splits.py`

**Interfaces:**
- Produces: `build_index(root,version) -> DatasetIndex`; `split_scenes(index,seed,ratios) -> SplitManifest`; typed errors `MissingTableError`, `CalibrationError`, `SplitLeakageError`.

- [ ] **Step 1: Write failing tests using a minimal fake nuScenes table tree**

```python
def test_split_never_divides_a_scene(fake_index):
    manifest = split_scenes(fake_index, seed=17, ratios=(.7,.15,.15))
    assert set(manifest.train_scenes).isdisjoint(manifest.test_scenes)

def test_missing_camera_file_names_token(tmp_path):
    with pytest.raises(DatasetFileError, match="CAM_FRONT.*sample-1"):
        build_index(tmp_path, "v1.0-mini")
```

- [ ] **Step 2: Run tests and verify missing modules fail**

Run: `pytest tests/data/test_nuscenes_index.py tests/data/test_splits.py -v`
Expected: import failures.

- [ ] **Step 3: Implement table loading, six-camera/timestamp/calibration validation, deterministic split hashing, and manifest JSON**

All paths must resolve beneath the configured root. Reject symlinks or reparse points that escape it.

- [ ] **Step 4: Run adapter tests**

Run: `pytest tests/data/test_nuscenes_index.py tests/data/test_splits.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/drive_vla_world/data tests/data
git commit -m "feat: index nuScenes scenes safely"
```

### Task 2: BEV/depth labels, waypoint targets, and controlled instructions

**Files:**
- Create: `src/drive_vla_world/data/rasterize.py`, `data/depth.py`, `data/targets.py`, `data/instructions.py`
- Test: `tests/data/test_rasterize.py`, `test_depth.py`, `test_targets.py`, `test_instructions.py`

**Interfaces:**
- Produces: `rasterize_map_and_boxes(...) -> Tensor[4,4,100,100]`; `project_lidar_depth(points,intrinsics,lidar_to_camera,image_size,depth_bins) -> DepthTarget`; `future_waypoints(poses,current) -> Tensor[6,2]`; `derive_instruction(waypoints,speeds) -> Instruction`.

- [ ] **Step 1: Write failing geometry-to-label boundary tests**

```python
@pytest.mark.parametrize("yaw,expected", [(0.0,"go straight"),(0.35,"turn left"),(-0.35,"turn right")])
def test_instruction_from_signed_heading(yaw, expected):
    assert derive_instruction(make_waypoints(yaw), constant_speed(5)).text == expected

def test_box_on_boundary_is_clipped_not_wrapped():
    mask = rasterize_boxes([box_at(24.9, 0.0)], GeometryConfig())
    assert mask[..., 0].sum() == 0

def test_nearest_lidar_point_wins_same_pixel():
    target = project_lidar_depth(two_points_same_pixel(depths=(4.0,8.0)), K, T, (256,448), 16)
    assert target.metric_depth[target.valid].item() == 4.0
```

- [ ] **Step 2: Run tests and confirm missing implementations**

Run: `pytest tests/data/test_rasterize.py tests/data/test_depth.py tests/data/test_targets.py tests/data/test_instructions.py -v`
Expected: import failures.

- [ ] **Step 3: Implement ego-frame polygon transforms, class precedence, lidar-to-camera sparse depth projection with nearest-point z-buffering, categorical depth binning, horizon lookup, six-waypoint interpolation, and documented instruction thresholds**

Use `slow down` when terminal speed falls by at least 2 m/s and heading change stays below 0.2 rad; otherwise use left/right at absolute heading change at least 0.2 rad, else straight.

- [ ] **Step 4: Run label tests with golden masks**

Run: `pytest tests/data/test_rasterize.py tests/data/test_depth.py tests/data/test_targets.py tests/data/test_instructions.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/drive_vla_world/data tests/data
git commit -m "feat: generate BEV and VLA supervision"
```

### Task 3: Dataset loading and calibration-consistent augmentation

**Files:**
- Create: `src/drive_vla_world/data/nuscenes_dataset.py`, `data/collate.py`
- Test: `tests/data/test_nuscenes_dataset.py`, `test_collate.py`

**Interfaces:**
- Produces: `NuScenesTemporalDataset(index,manifest,split,config)` yielding `ModelBatch`; `collate_model_batches(items)`.

- [ ] **Step 1: Write failing three-frame/six-camera contract tests**

```python
def test_dataset_returns_three_times_six_cameras(fake_nuscenes):
    item = make_dataset(fake_nuscenes)[0]
    assert item.cameras.images.shape == (3,6,3,256,448)
    assert item.occupancy.shape == (4,100,100)
```

- [ ] **Step 2: Run focused tests and observe missing dataset failure**

Run: `pytest tests/data/test_nuscenes_dataset.py tests/data/test_collate.py -v`
Expected: import failures.

- [ ] **Step 3: Implement historical sample lookup, image loading, deterministic augmentation, target loading, validity masks, and batching**

Samples lacking three ordered historical frames or required future supervision are excluded during indexing and counted by reason in the manifest.

- [ ] **Step 4: Run dataset tests and a real-data one-item inspection when `NUSCENES_ROOT` exists**

Run: `pytest tests/data -v`
Expected: all offline tests pass; real-data test skips with an explicit reason when data is absent.

- [ ] **Step 5: Commit**

```bash
git add src/drive_vla_world/data tests/data
git commit -m "feat: load temporal nuScenes batches"
```

### Task 4: Reproducible trainer and schema-versioned artifacts

**Files:**
- Create: `src/drive_vla_world/training/trainer.py`, `training/artifacts.py`, `training/checkpoints.py`, `configs/gtx1660ti-mini.yaml`
- Test: `tests/training/test_trainer.py`, `test_artifacts.py`, `test_checkpoints.py`

**Interfaces:**
- Produces: `Trainer.fit() -> ExperimentResult`; `ArtifactStore.create(config) -> ExperimentRun`; `save_checkpoint/load_checkpoint` with schema and config hash.

- [ ] **Step 1: Write failing resume, mismatch, and OOM-record tests**

```python
def test_checkpoint_rejects_config_hash_mismatch(tmp_path):
    save_checkpoint(tmp_path/"x.pt", model, config_a)
    with pytest.raises(CheckpointMismatchError):
        load_checkpoint(tmp_path/"x.pt", model, config_b)

def test_oom_report_keeps_requested_shape(fake_cuda_oom, tmp_path):
    result = Trainer(config, store=ArtifactStore(tmp_path)).fit()
    assert result.status == "failed"
    assert result.error_context["image_size"] == [256,448]
```

- [ ] **Step 2: Run trainer tests and verify missing modules fail**

Run: `pytest tests/training/test_trainer.py tests/training/test_artifacts.py tests/training/test_checkpoints.py -v`
Expected: import failures.

- [ ] **Step 3: Implement AMP, accumulation, deterministic seeds, evaluation intervals, atomic artifact writes, environment capture, OOM diagnostics, and exact checkpoint validation**

The GTX profile sets batch size 1, accumulation 4, AMP true, workers 2, 256x448 input, 100x100 BEV, and frozen backbone epoch 0.

- [ ] **Step 4: Run trainer tests and one synthetic two-epoch integration**

Run: `pytest tests/training -v`
Expected: all pass and integration writes config, manifest, checkpoint, metrics, trace, and result.

- [ ] **Step 5: Commit**

```bash
git add src/drive_vla_world/training tests/training configs
git commit -m "feat: add reproducible 6GB trainer"
```

### Task 5: Evaluation, ablations, and evidence report

**Files:**
- Create: `src/drive_vla_world/evaluation/evaluator.py`, `evaluation/ablations.py`, `evaluation/report.py`
- Create: `configs/ablations/{full,no_temporal,no_language,no_world_loss}.yaml`
- Test: `tests/evaluation/test_evaluator.py`, `test_ablations.py`, `test_report.py`

**Interfaces:**
- Produces: CLI `drive-vla-world evaluate`, `drive-vla-world ablate`; `evaluation.json`; `ablation_report.md`.

- [ ] **Step 1: Write failing source-label and aggregation tests**

```python
def test_report_never_merges_synthetic_and_real_metrics():
    report = build_report([synthetic_result(), nuscenes_result()])
    assert "Synthetic" in report and "nuScenes mini" in report
    assert "combined score" not in report.lower()
```

- [ ] **Step 2: Run evaluation tests and confirm missing implementation failures**

Run: `pytest tests/evaluation -v`
Expected: import failures for evaluator/ablation/report modules.

- [ ] **Step 3: Implement per-horizon/class aggregation, latency warmup/timing, CUDA peak memory, four exact ablation configs, failure ranking, and Markdown/JSON output**

Each metric must carry dataset source, split manifest hash, checkpoint hash, sample count, and validity denominator.

- [ ] **Step 4: Run evaluation tests and a synthetic ablation smoke**

Run: `drive-vla-world ablate --source synthetic --max-steps 2 --output runtime/ablation-smoke`
Expected: four distinct experiment records and one labeled report.

- [ ] **Step 5: Run nuScenes-mini experiment when data is present and commit only bounded summaries**

Run: `drive-vla-world train --config configs/gtx1660ti-mini.yaml` then `drive-vla-world evaluate --run runtime/experiments/<run-id>`.
Expected: real-data report includes current/future mIoU, dynamic IoU, ADE/FDE, collision proxy, adherence, latency, and memory. If data is absent, stop this acceptance step rather than creating substitute numbers.

```bash
git add src/drive_vla_world/evaluation tests/evaluation configs eval_results
git commit -m "feat: add DriveVLA-World experiment evidence"
```
