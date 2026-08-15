"""Deterministic scene-level split manifests for a validated nuScenes index."""

from dataclasses import dataclass
import hashlib
import json
import random
from typing import Dict, Tuple

from .errors import SplitLeakageError
from .nuscenes_index import DatasetIndex


@dataclass(frozen=True)
class SplitManifest:
    seed: int
    ratios: Tuple[float, float, float]
    train_scenes: Tuple[str, ...]
    val_scenes: Tuple[str, ...]
    test_scenes: Tuple[str, ...]
    excluded_samples: Tuple[dict, ...]
    source_version: str
    sample_splits: Dict[str, str]
    content_hash: str

    def to_dict(self) -> dict:
        return {"seed": self.seed, "ratios": list(self.ratios), "train_scenes": list(self.train_scenes), "val_scenes": list(self.val_scenes), "test_scenes": list(self.test_scenes), "excluded_samples": list(self.excluded_samples), "source_version": self.source_version, "hash": self.content_hash}

    def to_json(self) -> str:
        """Serialize the manifest with stable ordering for audit artifacts."""
        return _canonical(self.to_dict()).decode("utf-8")


def _canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def split_scenes(index: DatasetIndex, seed: int, ratios: Tuple[float, float, float]) -> SplitManifest:
    """Assign each scene exactly once, deriving every sample's split from its scene."""
    if len(ratios) != 3 or any(not isinstance(value, (int, float)) or value < 0 for value in ratios) or abs(sum(ratios) - 1.0) > 1e-9:
        raise SplitLeakageError("ratios must be three non-negative values summing to one")
    scenes = list(index.scene_tokens)
    random.Random(seed).shuffle(scenes)
    count = len(scenes)
    train_end = int(count * ratios[0])
    val_end = train_end + int(count * ratios[1])
    groups = (tuple(sorted(scenes[:train_end])), tuple(sorted(scenes[train_end:val_end])), tuple(sorted(scenes[val_end:])))
    if set(groups[0]) & set(groups[1]) or set(groups[0]) & set(groups[2]) or set(groups[1]) & set(groups[2]):
        raise SplitLeakageError("scene token appears in multiple splits")
    scene_split = {scene: split for split, group in zip(("train", "val", "test"), groups) for scene in group}
    sample_splits = {sample.token: scene_split[sample.scene_token] for sample in index.samples}
    payload = {"seed": seed, "ratios": list(ratios), "train_scenes": list(groups[0]), "val_scenes": list(groups[1]), "test_scenes": list(groups[2]), "excluded_samples": [], "source_version": index.version}
    return SplitManifest(seed, tuple(float(value) for value in ratios), groups[0], groups[1], groups[2], (), index.version, sample_splits, hashlib.sha256(_canonical(payload)).hexdigest())
