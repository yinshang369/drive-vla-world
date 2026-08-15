# Task 4 report

## Status

Implemented the compact temporal world and VLA model heads, including the
optional-pretrained ResNet-18 backbone, lift-splat integration, ConvGRU,
fixed-vocabulary language GRU, ego-state FiLM conditioning, and occupancy and
waypoint decoders.

## RED / GREEN evidence

- RED: `pytest tests/models/test_network.py tests/models/test_temporal.py tests/models/test_language.py -v` collected the new tests and failed at collection with the expected missing `network`, `temporal`, and `language` modules (3 errors).
- GREEN: the same focused command passed 8/8 after implementation.
- Models: `pytest tests/models -v` passed 17/17.
- Full: `pytest -v` passed 44/44.

## CUDA evidence

On NVIDIA GeForce GTX 1660 Ti, an inference-only forward at B=1, T=3,
Ncam=6, 256x448 produced occupancy `[1,4,4,100,100]`, depth
`[1,3,6,16,8,14]`, and waypoints `[1,6,2]`. Peak allocated CUDA memory was
475,786,752 bytes (453.75 MiB).

## Self-review

- New behavioral tests protect output contracts, recurrent state evolution,
  closed instruction vocabulary, and instruction-conditioned waypoint output.
- `pretrained_backbone=False` supplies no torchvision weights, so tests make no
  network request.
- The model rejects non-finite outputs at its public boundary.

## Concerns

None for the implemented temporal alignment contract.

## Fix round 1: temporal ego-pose alignment

- Root cause: the initial integration created one identity transform per batch,
  then applied it to every historical BEV before ConvGRU fusion.
- `ModelBatch` now requires validated `ego_to_world[B,T,4,4]` poses. The
  integration computes `inverse(final_ego_to_world) @ historical_ego_to_world`
  and warps every timestep into the final ego frame before ConvGRU.
- RED: the new alignment test initially failed at collection because
  `warp_bevs_to_current` did not exist.
- GREEN: focused network/domain tests passed 12/12; `pytest tests/models -v`
  passed 18/18; full `pytest -v` passed 46/46.
- CUDA: non-identity-pose B=1, T=3, six-camera 256x448 inference preserved
  output contracts and peaked at 453.75 MiB allocated on the GTX 1660 Ti.
