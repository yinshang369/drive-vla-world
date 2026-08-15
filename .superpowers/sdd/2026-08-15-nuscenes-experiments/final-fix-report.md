# nuScenes final fix report

## Status

Implemented the complete final fix wave: one shared physical depth contract, lidar-reference native supervision, contained native reads, per-sample instructions, exact resumable training state, config-driven training and evaluation, source-labelled timing evidence, and bounded PyYAML packaging.

External `NUSCENES_ROOT` is absent. Real-data acceptance therefore remains explicitly incomplete and no external nuScenes metrics were generated.

## RED/GREEN evidence

The work followed the task plan's focused regression sequence. New tests first exposed the previous implicit depth scale, duplicated turn convention, unit-centred collision indexing, scalar language contract, unsafe native reads, camera/lidar frame mismatch, constant native labels, non-atomic and incomplete checkpoints, last-batch-only aggregates, placeholder CLI evaluation, and unsynchronized CUDA timing. The corresponding focused suites were rerun after each implementation step and passed.

Final fresh verification:

```text
E:\miniconda3\envs\pytorch\python.exe -m pytest -v
161 passed, 2 skipped, 1 warning in 60.19s
```

The two skips are environmental: the external `NUSCENES_ROOT` contract and Windows symlink creation privilege. The warning is PyTorch's non-failing `TypedStorage` deprecation.

Focused acceptance paths were also rerun:

```text
E:\miniconda3\envs\pytorch\python.exe -m pytest -v tests\evaluation\test_real_ablate.py::test_train_config_then_evaluate_run_executes_fake_native_pipeline tests\test_cli.py::test_evaluate_native_run_without_external_root_is_honestly_incomplete
2 passed, 1 warning in 9.38s
```

## Functional acceptance

- Exact synthetic training command `E:\miniconda3\envs\pytorch\python.exe -m drive_vla_world.cli train --config configs\gtx1660ti-mini.yaml` completed and created `runtime\experiments\20260815T205612Z-be1556bc`.
- `evaluate --run runtime\experiments\20260815T205612Z-be1556bc` reloaded the persisted config, exact eligible manifest, and checkpoint, then wrote source-labelled evaluation JSON and Markdown.
- The fake-native integration test completed native-format `train --config` followed by `evaluate --run` without falling back to synthetic data.
- The absent-root integration test wrote `acceptance_incomplete` without a metric payload.
- CUDA timing tests verify synchronization immediately before and after each timed forward. Evaluation records device, timer, warmup count, and observed batch sizes; CPU uses `perf_counter`.

## Wheel acceptance

Built `runtime\final-fix-wheel\drive_vla_world-0.1.0-py3-none-any.whl`, installed it into the isolated target `runtime\final-fix-wheel-target`, and verified:

- package import resolves from the installed target;
- `yaml 6.0.1` imports;
- wheel metadata contains `Requires-Dist: PyYAML<7,>=6.0`;
- installed CLI help lists `train` and `evaluate`.

## Integrity and self-review

- `GeometryConfig.depth_edges` and `depth_centres` are the single metre-valued source used by lidar targets, synthetic targets, and lift-splat.
- `LIDAR_TOP` pose/timestamp is the reference for historical and future motion; asynchronous camera transforms are composed into that frame.
- Native speed and yaw rate use timestamped finite differences in m/s and rad/s. Instruction, collision, and adherence labels are geometric and carry explicit validity masks.
- All native table, map, image, and lidar reads resolve through the root-containment guard before reading.
- Instructions remain aligned as one string per batch row throughout dataset, collation, encoder, and network.
- The exact eligible manifest is atomically persisted and byte-hashed. Checkpoints bind that hash and include truthful cursor, RNG, optimizer, scheduler, scaler, gradient, sampler, and aggregate state. Interrupted/resumed training matches uninterrupted training in regression coverage.
- Checkpoint saves use temporary files plus atomic replacement; the final worktree contains no `.atomic.pt.*` residue.
- `git diff --check` exited zero. Existing permission warnings for `.task5-*` directories are pre-existing and non-failing.

## Concerns

- External nuScenes acceptance remains incomplete until a real `NUSCENES_ROOT` is supplied; no real metrics are claimed.
- The CLI helpers are intentionally compact and covered by end-to-end tests, though their compressed formatting is less readable than the rest of the codebase.
