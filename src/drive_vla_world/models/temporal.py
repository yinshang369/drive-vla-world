"""Convolutional recurrent fusion for warped BEV features."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ConvGRUCell(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(input_channels + hidden_channels, 2 * hidden_channels, 3, padding=1)
        self.candidate = nn.Conv2d(input_channels + hidden_channels, hidden_channels, 3, padding=1)

    def forward(self, inputs: Tensor, hidden: Tensor | None = None) -> Tensor:
        if hidden is None:
            hidden = inputs.new_zeros((inputs.shape[0], self.hidden_channels, *inputs.shape[-2:]))
        reset, update = self.gates(torch.cat((inputs, hidden), dim=1)).chunk(2, dim=1)
        candidate = torch.tanh(self.candidate(torch.cat((inputs, torch.sigmoid(reset) * hidden), dim=1)))
        return (1 - torch.sigmoid(update)) * hidden + torch.sigmoid(update) * candidate


class ConvGRU(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.cell = ConvGRUCell(input_channels, hidden_channels)

    def forward(self, sequence: Tensor, return_sequence: bool = False) -> Tensor:
        if sequence.ndim != 5:
            raise ValueError("sequence must have shape [B,T,C,H,W]")
        hidden = None
        states = []
        for inputs in sequence.unbind(dim=1):
            hidden = self.cell(inputs, hidden)
            states.append(hidden)
        stacked = torch.stack(states, dim=1)
        return stacked if return_sequence else stacked[:, -1]
