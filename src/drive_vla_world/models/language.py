"""Closed-vocabulary driving instruction encoder."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from collections.abc import Sequence


class InstructionEncoder(nn.Module):
    """Encode the four supported navigation commands using Embedding plus GRU."""

    vocabulary = {"go straight": 0, "turn left": 1, "turn right": 2, "slow down": 3}

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(len(self.vocabulary), hidden_channels)
        self.gru = nn.GRU(hidden_channels, hidden_channels, batch_first=True)

    def forward(self, instructions: Sequence[str]) -> Tensor:
        if isinstance(instructions, str) or not isinstance(instructions, Sequence) or not instructions:
            raise ValueError("instructions must contain one token per sample")
        try:
            encoded = [self.vocabulary[instruction] for instruction in instructions]
        except KeyError as error:
            raise ValueError(f"unknown instruction: {error.args[0]}") from error
        tokens = torch.tensor(encoded, device=self.embedding.weight.device).unsqueeze(1)
        return self.gru(self.embedding(tokens))[1][-1]
