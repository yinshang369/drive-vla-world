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

`ModelBatch` does not currently include per-frame ego poses. The integration
therefore invokes the existing BEV warp with the identity previous-to-current
transform; a later trajectory/odometry contract should replace that identity
with real historical ego motion.
