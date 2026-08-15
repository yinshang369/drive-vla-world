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
