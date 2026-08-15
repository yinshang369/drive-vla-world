# nuScenes Final Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close every final-review finding with one coherent, regression-tested nuScenes training and evaluation workflow while preserving honest incomplete acceptance when external data is absent.

**Architecture:** `GeometryConfig` is the single metric-geometry authority; native data loading produces all temporal inputs and labels in the `LIDAR_TOP` keyframe pose and routes every filesystem read through one containment guard. Training persists the exact eligible-sample artifact, checkpoint cursor/RNG state, and aggregate evidence; CLI evaluation reconstructs the dataset/model from the persisted run rather than fabricating output.

**Tech Stack:** Python 3.9+, PyTorch, torchvision, Pillow, NumPy, Typer, bounded PyYAML, pytest.

## Global Constraints

- External `NUSCENES_ROOT` is absent: preserve honest incomplete acceptance and never create real metrics.
- Use `E:\miniconda3\envs\pytorch\python.exe` for every Python verification command.
- Add focused RED/GREEN regressions for every finding and keep all external reads read-only.
- Commit one final fix wave and write `.superpowers/sdd/2026-08-15-nuscenes-experiments/final-fix-report.md`.

---

### Task 1: Shared metric geometry and batched language

**Files:**
- Modify: `src/drive_vla_world/config.py`
- Modify: `src/drive_vla_world/data/depth.py`
- Modify: `src/drive_vla_world/data/instructions.py`
- Modify: `src/drive_vla_world/models/lift_splat.py`
- Modify: `src/drive_vla_world/models/language.py`
- Modify: `src/drive_vla_world/models/network.py`
- Modify: `src/drive_vla_world/domain.py`
- Modify: `src/drive_vla_world/data/collate.py`
- Modify: `src/drive_vla_world/evaluation/metrics.py`
- Test: `tests/config/test_depth_geometry.py`, `tests/data/test_depth.py`, `tests/data/test_instructions.py`, `tests/models/test_language.py`, `tests/evaluation/test_metrics.py`

**Interfaces:**
- `GeometryConfig.depth_edges` and `depth_centres` define metres for both target binning and lifting.
- `instruction_from_motion(waypoints, speeds)` is shared by labels and adherence metrics with positive-y meaning left.
- `ModelBatch.instruction: tuple[str, ...]`; `InstructionEncoder.forward(instructions: Sequence[str]) -> Tensor[B,C]`.

- [ ] Write boundary/centre, signed-turn, asymmetric-BEV, and two-instruction batch regressions using hand-derived expected values.
- [ ] Run the focused tests and confirm failures expose the old implicit 0–80/1–D depths, unit-centred collision raster, duplicated instruction logic, and scalar instruction contract.
- [ ] Implement the shared geometry/helper and vectorized instruction contract with the smallest compatible changes.
- [ ] Re-run the focused tests to GREEN.

### Task 2: Safe native reads and reference-frame supervision

**Files:**
- Create: `src/drive_vla_world/data/paths.py`
- Modify: `src/drive_vla_world/data/nuscenes_index.py`
- Modify: `src/drive_vla_world/data/nuscenes_dataset.py`
- Test: `tests/data/test_nuscenes_index.py`, `tests/data/test_nuscenes_dataset.py`

**Interfaces:**
- `resolve_under_root(root, candidate, label, *, require_file=False) -> Path` rejects traversal and resolved symlink/reparse escape before any read.
- Every keyframe uses the timestamp/ego pose from `sample.data['LIDAR_TOP']`; camera transforms are composed as `reference_from_world @ camera_ego_to_world @ camera_to_ego`.
- Speed and yaw-rate history are finite differences of timestamped lidar ego poses; unsupported collision/adherence labels are omitted and their explicit validity masks are false.

- [ ] Add escape tests for annotations, categories, log/map, image, and lidar plus a fixture with distinct camera/lidar ego poses and changing speed/turn/slow-down motion.
- [ ] Run focused tests to RED and identify each unsafe direct read/frame mismatch/constant semantic label.
- [ ] Centralize reads, compose asynchronous sensors into lidar reference poses, and derive motion/instruction/geometric supervision.
- [ ] Run focused tests to GREEN and assert plausible non-constant labels.

### Task 3: Immutable eligible manifests and exact resume

**Files:**
- Modify: `src/drive_vla_world/training/artifacts.py`
- Modify: `src/drive_vla_world/training/checkpoints.py`
- Modify: `src/drive_vla_world/training/trainer.py`
- Test: `tests/training/test_artifacts.py`, `tests/training/test_checkpoints.py`, `tests/training/test_trainer.py`

**Interfaces:**
- Training config receives `eligible_manifest`; Trainer atomically persists it as `eligible_manifest.json` before the first optimization step and hashes those exact bytes.
- Checkpoints atomically replace the target and contain `epoch`, `global_step`, `batch_in_epoch`, accumulation cursor, RNG, sampler, optimizer, scheduler, scaler, manifest hash, and aggregate loss evidence.
- `Trainer(..., resume_from=...)` validates schema/config/manifest before mutating model state and continues at the exact next batch.

- [ ] Add atomic-save failure, max-step epoch truthfulness, aggregate evidence, and interrupted/resumed equivalence regressions.
- [ ] Run them to RED.
- [ ] Implement atomic checkpointing, immutable manifest persistence/hash, aggregate counters, and exact cursor/RNG restoration.
- [ ] Re-run to GREEN.

### Task 4: Measured evaluation and real CLI workflows

**Files:**
- Modify: `src/drive_vla_world/evaluation/evaluator.py`
- Modify: `src/drive_vla_world/cli.py`
- Modify: `configs/gtx1660ti-mini.yaml`
- Modify: `pyproject.toml`
- Test: `tests/evaluation/test_evaluator.py`, `tests/test_cli.py`, `tests/test_wheel.py`

**Interfaces:**
- CUDA evaluation synchronizes before and after each timed forward; result protocol records device, batch size(s), warmup count, and timer type. CPU uses `perf_counter`.
- `train --config PATH` loads bounded YAML, selects synthetic/native data, persists eligibility, supports resume, and prints the run directory.
- `evaluate --run DIR` validates and loads `config.json`, `eligible_manifest.json`, and `checkpoint.pt`, reconstructs the source dataset/model, calls `Evaluator`, and writes a source-labelled report; missing external native root records incomplete acceptance without metrics.

- [ ] Write CLI integration and timing protocol regressions and run to RED.
- [ ] Implement the workflows and bounded `PyYAML>=6.0,<7` dependency.
- [ ] Re-run focused integrations to GREEN, including synthetic and fake-native train/evaluate.
- [ ] Build/install a clean wheel target, import `yaml`, and run CLI help.

### Task 5: Full acceptance and report

**Files:**
- Modify: `.superpowers/sdd/2026-08-15-nuscenes-experiments/final-fix-report.md`

- [ ] Run `E:\miniconda3\envs\pytorch\python.exe -m pytest -v` and inspect the full exit status/output.
- [ ] Run synthetic `train --config` then `evaluate --run` and validate the checkpoint/report can be reloaded.
- [ ] Run fake-native train/evaluate and absent-external-root incomplete acceptance.
- [ ] Run clean-wheel import/CLI verification and `git diff --check`.
- [ ] Self-review every brief item against code/tests and record commands, output, caveats, and concerns.
- [ ] Commit the complete fix wave.
