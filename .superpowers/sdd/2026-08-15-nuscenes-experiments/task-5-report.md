# Task 5 report

## Status

Implemented source-labelled evaluator, controlled ablation definitions/configs, Markdown evidence renderer, and `evaluate`/`ablate` CLI commands.

## RED/GREEN evidence

- RED: new evaluation tests failed at import because evaluator, ablations, and report modules did not exist.
- GREEN: `C:\Users\Lenovo\AppData\Local\Programs\Python\Python39\python.exe -m pytest tests/evaluation/test_evaluator.py tests/evaluation/test_ablations.py tests/evaluation/test_report.py -q --basetemp .task5-temp\pytest` passed: 5 tests.

## CLI evidence

The requested CLI invocation could not run in the supplied explicit Python 3.9 environment because `typer` is not installed. The command is implemented, but no generated CLI bounded summary is checked in.

## Real-data availability

`NUSCENES_ROOT` was not available. nuScenes-mini is represented as acceptance incomplete and no real metric values are fabricated.

## Full suite

Full pytest collection is blocked before tests run because the explicit Python lacks `torchvision`; existing model tests cannot import `drive_vla_world.models.backbone`.

## Self-review and concerns

- Synthetic and nuScenes-mini results are never combined.
- Failure records contain only scores and scene/sample tokens, never raw data.
- Full-suite and CLI verification remain environment-blocked by missing declared dependencies (`torchvision`, `typer`).

## Resume verification (2026-08-16)

- Re-ran the full suite with the required explicit interpreter. It remains blocked during collection: `torchvision` is absent from `C:\Users\Lenovo\AppData\Local\Programs\Python\Python39\python.exe`.
- Direct interpreter inspection also confirms `typer` is absent, so `python -m drive_vla_world.cli ablate --source synthetic --max-steps 2 --output runtime/ablation-smoke` cannot import the CLI.
- Attempted the declared dependency install into that exact interpreter. The configured package index cannot connect to its proxy and returned no install candidates. No source changes were made in this resume pass.

## Corrected final verification (2026-08-16)

- Confirmed `E:\miniconda3\envs\pytorch\python.exe` imports `torchvision 0.16.1` and `typer 0.23.2`.
- Full suite: `130 passed, 2 skipped` (two non-failing warnings: Torch TypedStorage deprecation and pytest cache permissions).
- Required CLI: `E:\miniconda3\envs\pytorch\Scripts\drive-vla-world.exe ablate --source synthetic --max-steps 2 --output runtime/ablation-smoke` exited `0` and wrote source-labelled `ablation_runs.json` and `ablation_report.md`.
- The run artifact contains exactly four distinct records: `full`, `no_temporal`, `no_language`, and `no_world_loss`; `no_world_loss` preserves waypoint loss while setting occupancy/depth weights to zero. The implemented model controls bypass ConvGRU history and neutralize language conditioning for the other named ablations.
- `NUSCENES_ROOT` remains absent, so nuScenes-mini acceptance is explicitly incomplete with no fabricated real metrics.

## Fix round 1 verification

- Replaced ablation config serialization with four real bounded synthetic runs. Each writes a separate checkpoint, training metrics, manifest, evaluated `evaluation.json`, and token-only failure records.
- Checkpoints are validated with `load_checkpoint`; checkpoint and split-manifest SHA256 values are derived from the actual files. Evaluation runs `eval()` under `no_grad` and reports source-labelled evidence.
- Failure ranking is now computed from each sample's output/target slice, rather than reusing a batch aggregate.
- Focused evaluator/ablation tests passed (including RED/GREEN provenance, supplied-YAML root, and per-sample ranking tests). Full suite: `133 passed, 2 skipped`.
- Exact CLI real-run evidence: `ablate --source synthetic --max-steps 2 --output runtime/ablation-smoke-round1` exited 0 and created four completed runs (`full`, `no_temporal`, `no_language`, `no_world_loss`) with individual checkpoints and evaluated metric artifacts.

## Fix round 2 verification

- The nuScenes-mini CLI path never falls back to synthetic: all four records are source-labelled `nuscenes_mini` and report `pending_real_data` without checkpoints or metrics when `NUSCENES_ROOT` is absent.
- Recursive evaluator device movement/slicing now covers mappings, sequences, and dataclasses including nested camera/model batches; failure ranking consumes individual sample metrics.
- Checkpoint verification uses the independently written immutable run manifest config rather than checkpoint-embedded config. Markdown evidence now displays checkpoint and split hashes.
- Focused tests: `18 passed`; real-source incomplete CLI executed successfully and emitted four pending records.

## Fix round 4 verification

- Wired `ablate --source nuscenes_mini` to the native `v1.0-mini` index, deterministic scene manifest, `NuScenesTemporalDataset`, CPU collation into `ModelBatch`, four behavior-changing models, bounded `Trainer` runs, schema/config-validated checkpoints, and `Evaluator` output with hashes derived from the files actually used.
- Added `Trainer.max_steps` enforcement across epochs. The fake-native-root integration proves each real run records exactly one training step for `--max-steps 1`.
- Native table/index/dataset failures now produce four `failed_real_data` records with typed reasons and no fallback. An absent `NUSCENES_ROOT` remains `pending_real_data` only.
- Added a complete native-format fixture containing the required tables, map graph, six-camera PNGs, temporal links, annotations, and canonical five-field lidar files. It exercises all four real runs through checkpoint validation and evaluation.
- Ablation Markdown now renders all four records independently with source, status, actual config hash, checkpoint hash, split-manifest hash, training/evaluation counts, and caveats. The exact synthetic report contains all four ablations and no `unavailable` placeholder.
- Focused verification: `48 passed, 2 skipped` using `E:\miniconda3\envs\pytorch\python.exe`.
- Full verification: `137 passed, 2 skipped` using the same explicit interpreter. The skips are the existing external `NUSCENES_ROOT` checks; the only warning is PyTorch's non-failing TypedStorage deprecation.
- Exact synthetic CLI: `E:\miniconda3\envs\pytorch\python.exe -m drive_vla_world.cli ablate --source synthetic --max-steps 2 --output runtime/ablation-smoke-fix4` exited 0 and produced four completed, independently hashed records.
- Real external data was not configured in this workspace. Real-branch acceptance is demonstrated by the complete fake-native-root integration rather than fabricated external metrics.
