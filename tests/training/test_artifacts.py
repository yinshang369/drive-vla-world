import json
from pathlib import Path

import pytest

from drive_vla_world.training.artifacts import ArtifactStore


def test_artifact_store_writes_json_atomically_under_root(tmp_path) -> None:
    """Direct writes can expose truncated JSON to an artifact reader."""
    run = ArtifactStore(tmp_path / "runs").create({"source": "synthetic"})
    run.write_json("metrics.json", {"loss": 1.25})
    assert json.loads((run.path / "metrics.json").read_text()) == {"loss": 1.25}
    assert not list(run.path.glob("*.tmp"))
    with pytest.raises(ValueError, match="escape"):
        run.write_json("../outside.json", {})
