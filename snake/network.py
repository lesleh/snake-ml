"""AlphaZero-style network with policy + value heads for snake."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import COLS, NUM_ACTIONS, NUM_CHANNELS, ROWS


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return F.relu(x + residual)


class SnakeAZNet(nn.Module):
    """AlphaZero-style. Input: 8×10×15. Output: policy logits (4), value scalar."""

    def __init__(self, num_res_blocks: int = 4, channels: int = 64) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(NUM_CHANNELS, channels, 3, padding=1, bias=False)
        self.norm_in = nn.GroupNorm(8, channels)
        self.res_blocks = nn.Sequential(
            *(ResBlock(channels) for _ in range(num_res_blocks))
        )

        # Policy head
        self.policy_conv = nn.Conv2d(channels, 16, 1, bias=False)
        self.policy_norm = nn.GroupNorm(4, 16)
        self.policy_fc = nn.Linear(16 * ROWS * COLS, NUM_ACTIONS)

        # Value head
        self.value_conv = nn.Conv2d(channels, 8, 1, bias=False)
        self.value_norm = nn.GroupNorm(4, 8)
        self.value_fc1 = nn.Linear(8 * ROWS * COLS, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.norm_in(self.conv_in(x)))
        x = self.res_blocks(x)

        p = F.relu(self.policy_norm(self.policy_conv(x)))
        p = self.policy_fc(p.flatten(1))

        v = F.relu(self.value_norm(self.value_conv(x)))
        v = F.relu(self.value_fc1(v.flatten(1)))
        v = torch.tanh(self.value_fc2(v))
        return p, v

    def predict(self, encoded: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Single-state inference."""
        self.eval()
        with torch.no_grad():
            if encoded.dim() == 3:
                encoded = encoded.unsqueeze(0)
            device = next(self.parameters()).device
            encoded = encoded.to(device)
            p_logits, v = self(encoded)
            policy = F.softmax(p_logits, dim=1).squeeze(0)
            value = v.item()
        return policy, value
