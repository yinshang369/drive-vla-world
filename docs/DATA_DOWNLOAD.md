# Data download & configuration (nuScenes-mini)

This repository never contains nuScenes data.  To run the real-data path:

1. **Obtain nuScenes-mini officially** from https://www.nuscenes.org/nuscenes#download
   (a free nuScenes account is required; agree to the terms of use).
   You need the full `v1.0-mini` package (~4 GB), which includes:
   - `v1.0-mini/*.json` metadata tables (sample, sample_data, calibrated_sensor,
     ego_pose, sample_annotation, instance, category, scene, log, sensor)
   - `samples/<CAMERA>/*.jpg` and `samples/LIDAR_TOP/*.pcd.bin`
   - `maps/expansion/*.json`

2. **Unpack to a directory OUTSIDE this git repository**, e.g.
   `E:/data/nuscenes-mini`, so the layout is:

   ```
   E:/data/nuscenes-mini/
     v1.0-mini/
       sample.json sample_data.json calibrated_sensor.json ego_pose.json
       sample_annotation.json instance.json category.json scene.json log.json sensor.json
     samples/
       CAM_FRONT/ ... CAM_BACK_RIGHT/
       LIDAR_TOP/ ...
     maps/
       expansion/
   ```

3. **Configure the root** (either works):
   - environment variable `NUSCENES_ROOT=E:/data/nuscenes-mini`, or
   - `nuscenes_root: E:/data/nuscenes-mini` inside your training YAML.

4. **Train with the default GTX 1660 Ti profile**:

   ```
   python -m drive_vla_world.cli train --config configs/gtx1660ti-mini.yaml
   ```

   Every model/runtime knob (image size, BEV shape, depth bins, device, AMP,
   steps) is controlled by that YAML.  The split protocol is fixed: seed 17,
   scene-isolated 0.8/0.1/0.1 train/val/test, and the checkpoint binds the
   manifest hash.

5. **Evaluate on the held-out split** (never the training split):

   ```
   python -m drive_vla_world.cli evaluate --run <run_dir> --split val --replay-samples 4
   ```

6. **Four-way ablation** under the same protocol:

   ```
   python -m drive_vla_world.cli ablate --source nuscenes_mini --max-steps <N> --config configs/gtx1660ti-mini.yaml --output eval_results
   ```

If `NUSCENES_ROOT` is not configured, the CLI writes an
`acceptance_incomplete` record with no metrics instead of fabricating numbers.
Camera images and large checkpoints stay outside git and are never uploaded.
