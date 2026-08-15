import pytest
import torch

from drive_vla_world.models.language import InstructionEncoder


@pytest.mark.parametrize("instruction", ["go straight", "turn left", "turn right", "slow down"])
def test_instruction_encoder_accepts_fixed_instruction_tokens(instruction: str) -> None:
    """Removing a supported driving token must reject a documented instruction."""
    embedding = InstructionEncoder(hidden_channels=8)((instruction,))
    assert embedding.shape == (1, 8)
    assert torch.isfinite(embedding).all()


def test_instruction_encoder_rejects_unknown_instruction() -> None:
    """Replacing the fixed vocabulary check with an arbitrary lookup must fail."""
    with pytest.raises(ValueError, match="unknown instruction"):
        InstructionEncoder(hidden_channels=8)(("make a u turn",))


def test_instruction_encoder_vectorizes_distinct_per_sample_tokens() -> None:
    """Expanding one embedding across B silently gives every sample the first instruction."""
    encoder = InstructionEncoder(hidden_channels=8)
    embedding = encoder(("turn left", "turn right"))
    assert embedding.shape == (2, 8)
    assert not torch.equal(embedding[0], embedding[1])
