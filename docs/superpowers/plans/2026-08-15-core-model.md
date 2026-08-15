# DriveVLA-World Core Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic synthetic end-to-end path from calibrated multi-camera frames through BEV temporal fusion to future occupancy and language-conditioned waypoints.

**Architecture:** Typed samples feed validated SE(3) geometry, a compact lift-splat encoder, ego-motion-aligned ConvGRU fusion, and shared world/VLA heads. Synthetic fixtures exercise the same interfaces later used by nuScenes.

**Tech Stack:** Python 3.9, PyTorch 2.1.1, NumPy, Pydantic Settings, Typer, pytest.

## Global Constraints

- Default input is 3 historical frames, 6 cameras, 256x448 images, 16 depth bins, and a 100x100 BEV covering 50m x 50m.
- Default runtime profile is GTX 1660 Ti 6 GB, batch size 1, AMP, and gradient accumulation.
- Runtime artifacts live only under ignored `runtime/`; checked-in fixtures remain synthetic and small.
- Learned outputs are future occupancy and six ego-frame waypoints; controller actions are visualization-only.
- Adapted upstream code must retain notices and exact upstream commit IDs in `THIRD_PARTY_NOTICES.md`.

---

### Task 1: Package, configuration, and domain contracts

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/drive_vla_world/__init__.py`
- Create: `src/drive_vla_world/config.py`, `src/drive_vla_world/domain.py`
- Test: `tests/test_config.py`, `tests/test_domain.py`

**Interfaces:**
- Produces: `GeometryConfig`, `ModelConfig`, `RuntimeConfig`, `CameraBatch`, `ModelBatch`, `ModelOutput`.

- [ ] **Step 1: Write failing configuration and tensor-contract tests**

```python
def test_default_geometry_is_100_cells():
    cfg = GeometryConfig()
    assert cfg.bev_shape == (100, 100)

def test_camera_batch_rejects_wrong_camera_count():
    with pytest.raises(ValueError, match="six cameras"):
        CameraBatch(images=torch.zeros(1, 3, 5, 3, 256, 448), intrinsics=None, extrinsics=None)
```

- [ ] **Step 2: Run tests and verify missing imports fail**

Run: `pytest tests/test_config.py tests/test_domain.py -v`
Expected: collection fails because `drive_vla_world.config` and `domain` do not exist.

- [ ] **Step 3: Implement frozen dataclasses with explicit shape validation**

```python
@dataclass(frozen=True)
class GeometryConfig:
    x_bound: tuple[float, float, float] = (-25.0, 25.0, 0.5)
    y_bound: tuple[float, float, float] = (-25.0, 25.0, 0.5)
    depth_bins: int = 16
    @property
    def bev_shape(self) -> tuple[int, int]:
        return (int((self.y_bound[1]-self.y_bound[0])/self.y_bound[2]),
                int((self.x_bound[1]-self.x_bound[0])/self.x_bound[2]))
```

`CameraBatch.validate()` must require `[B,T,6,3,H,W]`, finite `[B,T,6,3,3]` intrinsics, finite/invertible `[B,T,6,4,4]` camera-to-ego transforms, monotonic timestamps, and matching batch/time axes.

`pyproject.toml` must declare exact compatible ranges for `torch>=2.1,<2.2`,
`torchvision>=0.16,<0.17`, `numpy>=1.24,<2`, `pydantic>=2.7,<3`,
`pydantic-settings>=2.3,<3`, `typer>=0.12,<1`, and development dependency
`pytest>=8,<9`. The package script is `drive-vla-world=drive_vla_world.cli:app`.

- [ ] **Step 4: Run contract tests**

Run: `pytest tests/test_config.py tests/test_domain.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .gitignore src tests/test_config.py tests/test_domain.py
git commit -m "feat: define DriveVLA-World contracts"
```

### Task 2: Validated SE(3) geometry and calibration-aware augmentation

**Files:**
- Create: `src/drive_vla_world/geometry/transforms.py`, `geometry/projection.py`, `geometry/augmentation.py`
- Test: `tests/geometry/test_transforms.py`, `test_projection.py`, `test_augmentation.py`

**Interfaces:**
- Consumes: `GeometryConfig`.
- Produces: `invert_se3(T)`, `compose_se3(a,b)`, `project_points(points,K,T)`, `update_intrinsics(K,resize,crop,flip)`.

- [ ] **Step 1: Write failing numerical identity tests**

```python
def test_inverse_round_trip():
    transform = make_test_transform(tx=2.0, yaw_deg=30.0)
    assert torch.allclose(compose_se3(transform, invert_se3(transform)), torch.eye(4), atol=1e-5)

def test_resize_scales_focal_length_and_principal_point():
    changed = update_intrinsics(torch.tensor([[100.,0.,50.],[0.,120.,40.],[0.,0.,1.]]), (0.5,0.5), (0,0), False)
    assert changed[0,0] == 50 and changed[1,1] == 60 and changed[0,2] == 25
```

- [ ] **Step 2: Verify failures occur because functions are absent**

Run: `pytest tests/geometry -v`
Expected: import failures for geometry modules.

- [ ] **Step 3: Implement batched tensor-only SE(3), projection, and augmentation math**

Reject non-finite matrices, bottom rows other than `[0,0,0,1]`, singular rotations, nonpositive depth, and inconsistent flip width. Return a validity mask alongside projected UV coordinates.

- [ ] **Step 4: Run geometry tests including CPU/CUDA parity when CUDA exists**

Run: `pytest tests/geometry -v`
Expected: all pass with CUDA test skipped only when unavailable.

- [ ] **Step 5: Commit**

```bash
git add src/drive_vla_world/geometry tests/geometry
git commit -m "feat: add validated camera geometry"
```

### Task 3: Lift-splat BEV and ego-motion warping

**Files:**
- Create: `src/drive_vla_world/models/lift_splat.py`, `models/warp.py`
- Test: `tests/models/test_lift_splat.py`, `test_warp.py`

**Interfaces:**
- Produces: `LiftSplatEncoder.forward(features, depth_logits, intrinsics, camera_to_ego) -> Tensor[B,C,100,100]`; `warp_bev(bev, previous_to_current, geometry) -> Tensor`.

- [ ] **Step 1: Write failing mass-location and translation tests**

```python
def test_splat_places_single_feature_in_expected_cell():
    bev = encoder.splat(points=torch.tensor([[[0.,0.,1.]]]), features=torch.tensor([[[2.]]]))
    assert bev[0,0,50,50] == 2

def test_warp_one_meter_moves_two_cells():
    moved = warp_bev(single_hot_bev(), translation_x(1.0), GeometryConfig())
    assert moved.argmax().item() == expected_flat_index(x=52, y=50)
```

- [ ] **Step 2: Run focused tests and confirm missing implementation failures**

Run: `pytest tests/models/test_lift_splat.py tests/models/test_warp.py -v`
Expected: import failures.

- [ ] **Step 3: Implement frustum creation, depth softmax, scatter-add splatting, and grid-sample warping**

Depth probabilities must sum to one per pixel; out-of-range voxels must be masked before integer indexing; splatting must use `scatter_add_` so multiple cameras accumulate deterministically.

- [ ] **Step 4: Run focused tests and an autograd check**

Run: `pytest tests/models/test_lift_splat.py tests/models/test_warp.py -v`
Expected: all pass and gradients are finite.

- [ ] **Step 5: Commit**

```bash
git add src/drive_vla_world/models tests/models
git commit -m "feat: implement lift-splat BEV geometry"
```

### Task 4: Temporal, language, world, and VLA model heads

**Files:**
- Create: `src/drive_vla_world/models/backbone.py`, `temporal.py`, `language.py`, `heads.py`, `network.py`
- Test: `tests/models/test_network.py`, `test_temporal.py`, `test_language.py`

**Interfaces:**
- Consumes: `ModelBatch`.
- Produces: `DriveVLAWorld.forward(batch) -> ModelOutput` with `occupancy_logits[B,4,4,100,100]`, `depth_logits[B,T,6,16,h,w]`, `waypoints[B,6,2]`.

- [ ] **Step 1: Write failing output-shape and conditioning tests**

```python
def test_forward_contract(tiny_batch):
    output = DriveVLAWorld(tiny_config()).eval()(tiny_batch)
    assert output.occupancy_logits.shape == (1,4,4,100,100)
    assert output.waypoints.shape == (1,6,2)

def test_language_changes_waypoints(tiny_batch):
    left = model(tiny_batch.with_instruction("turn left")).waypoints
    right = model(tiny_batch.with_instruction("turn right")).waypoints
    assert not torch.equal(left, right)
```

- [ ] **Step 2: Run tests and verify missing network failures**

Run: `pytest tests/models/test_network.py tests/models/test_temporal.py tests/models/test_language.py -v`
Expected: import failures.

- [ ] **Step 3: Implement ResNet-18 feature extraction, ConvGRU, four-token GRU encoder, FiLM conditioning, and two decoders**

The network must accept a `pretrained_backbone` flag so offline tests never download weights. Language token IDs are fixed in `language.py`; unknown text raises `ValueError` rather than mapping silently.

- [ ] **Step 4: Run model tests on CPU and a CUDA low-memory forward smoke**

Run: `pytest tests/models -v`
Expected: all pass; CUDA peak allocation remains below the test profile cap.

- [ ] **Step 5: Commit**

```bash
git add src/drive_vla_world/models tests/models
git commit -m "feat: add temporal world and VLA heads"
```

### Task 5: Losses, metrics, and waypoint controller

**Files:**
- Create: `src/drive_vla_world/training/losses.py`, `evaluation/metrics.py`, `control/pure_pursuit.py`
- Test: `tests/training/test_losses.py`, `tests/evaluation/test_metrics.py`, `tests/control/test_pure_pursuit.py`

**Interfaces:**
- Produces: `compute_losses(output,batch,weights) -> LossReport`; `compute_metrics(...) -> MetricReport`; `waypoints_to_control(...) -> ControlCommand`.

- [ ] **Step 1: Write failing exact-value tests**

```python
def test_perfect_occupancy_has_iou_one():
    report = occupancy_metrics(perfect_logits(), labels())
    assert report.mean_iou == 1.0

def test_left_waypoints_produce_negative_steering():
    command = waypoints_to_control(torch.tensor([[1.,-.2],[2.,-.8]]), speed=5.0)
    assert command.steering < 0
```

- [ ] **Step 2: Run focused tests and confirm missing imports**

Run: `pytest tests/training tests/evaluation tests/control -v`
Expected: import failures.

- [ ] **Step 3: Implement focal+Dice occupancy loss, horizon weighting, masked depth CE, Smooth L1, ADE/FDE, dynamic IoU, collision proxy, instruction adherence, and bounded control**

Metric reports must include numerator/denominator counts and return `None`, not zero, when a class has no valid ground truth.

- [ ] **Step 4: Run focused and full offline tests**

Run: `pytest -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/drive_vla_world/training src/drive_vla_world/evaluation src/drive_vla_world/control tests
git commit -m "feat: add honest multi-task evaluation"
```

### Task 6: Deterministic synthetic dataset and end-to-end smoke CLI

**Files:**
- Create: `src/drive_vla_world/data/synthetic.py`, `training/smoke.py`, `cli.py`
- Create: `tests/fixtures/synthetic_scene.json`
- Test: `tests/data/test_synthetic.py`, `tests/training/test_smoke.py`

**Interfaces:**
- Produces: `SyntheticDataset(seed,count)`, `run_smoke(output_dir,steps,seed) -> SmokeResult`, CLI `drive-vla-world smoke`.

- [ ] **Step 1: Write failing determinism and overfit tests**

```python
def test_synthetic_scene_is_seed_deterministic():
    assert SyntheticDataset(7, 2)[0].content_hash == SyntheticDataset(7, 2)[0].content_hash

def test_smoke_loss_decreases(tmp_path):
    result = run_smoke(tmp_path, steps=12, seed=7)
    assert result.final_loss < result.initial_loss
    assert (tmp_path / "checkpoint.pt").is_file()
    assert (tmp_path / "metrics.json").is_file()
```

- [ ] **Step 2: Verify tests fail because synthetic and smoke modules are absent**

Run: `pytest tests/data/test_synthetic.py tests/training/test_smoke.py -v`
Expected: import failures.

- [ ] **Step 3: Implement analytical camera renders, consistent labels, a 12-step optimizer loop, artifact manifest, and Typer CLI**

The synthetic fixture must exercise all six cameras, two moving objects, one turn instruction, current plus three future occupancies, and six waypoints without external files.

- [ ] **Step 4: Run the full smoke and inspect produced manifest**

Run: `drive-vla-world smoke --output runtime/smoke --steps 12 --seed 7`
Expected: exit 0; manifest records `source=synthetic`, config hash, loss before/after, and file checksums.

- [ ] **Step 5: Run full core verification and commit**

Run: `pytest -v`
Expected: all pass.

```bash
git add src tests pyproject.toml .gitignore
git commit -m "feat: complete synthetic DriveVLA-World smoke path"
```
