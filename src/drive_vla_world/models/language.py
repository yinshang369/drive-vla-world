"""Closed-vocabulary driving instruction encoder."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class InstructionEncoder(nn.Module):
    """Encode the four supported navigation commands using Embedding plus GRU."""

    vocabulary = {"go straight": 0, "turn left": 1, "turn right": 2, "slow down": 3}

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(len(self.vocabulary), hidden_channels)
        self.gru = nn.GRU(hidden_channels, hidden_channels, batch_first=True)

    def forward(self, instruction: str) -> Tensor:
        try:
            token = self.vocabulary[instruction]
        except KeyError as error:
            raise ValueError(f"unknown instruction: {instruction}") from error
        tokens = torch.tensor([[token]], device=self.embedding.weight.device)
        return self.gru(self.embedding(tokens))[1][-1]
