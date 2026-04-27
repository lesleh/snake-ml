"""Dueling CNN that maps a 7×10×15 snake state to Q-values over 4 actions."""

import torch
import torch.nn as nn

from .env import COLS, NUM_ACTIONS, NUM_CHANNELS, ROWS

CONV_CHANNELS = 64


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm = nn.GroupNorm(8, out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class SnakeCNN(nn.Module):
    """Dueling DQN: shared conv trunk → separate value and advantage heads."""

    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            ConvBlock(NUM_CHANNELS, CONV_CHANNELS),
            ConvBlock(CONV_CHANNELS, CONV_CHANNELS),
            ConvBlock(CONV_CHANNELS, CONV_CHANNELS),
        )
        feat_dim = CONV_CHANNELS * ROWS * COLS

        self.value_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )
        self.advantage_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, NUM_ACTIONS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.trunk(x)
        v = self.value_head(feat)  # (B, 1)
        a = self.advantage_head(feat)  # (B, NUM_ACTIONS)
        # Dueling combine: Q = V + (A - mean(A))
        return v + (a - a.mean(dim=1, keepdim=True))
