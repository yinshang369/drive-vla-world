import torch

from drive_vla_world.models.temporal import ConvGRU


def test_convgru_hidden_state_evolves_over_constant_sequence() -> None:
    """Dropping recurrent-state updates would make both hidden states identical."""
    fusion = ConvGRU(input_channels=2, hidden_channels=3)
    sequence = torch.ones(1, 2, 2, 5, 5)
    states = fusion(sequence, return_sequence=True)
    assert states.shape == (1, 2, 3, 5, 5)
    assert not torch.allclose(states[:, 0], states[:, 1])
    assert torch.isfinite(states).all()
