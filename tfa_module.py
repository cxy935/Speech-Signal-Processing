"""
Time-Frequency Attention (TFA) module for neural speech enhancement.

Reference: Li et al., "A Time-Frequency Attention Module for Neural Speech
Enhancement", ICASSP 2022.

Lightweight dual-branch attention:
  - Temporal branch: average-pool along frequency -> 1x1 conv -> Sigmoid
  - Frequency branch: average-pool along time -> 1x1 conv -> Sigmoid
  - Output: input * temporal_map * frequency_map
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TimeFrequencyAttention(nn.Module):
    """
    Lightweight time-frequency attention for feature maps (B, C, T, F).

    Args:
        channels: Number of input channels.
        reduction: Channel reduction ratio for 1x1 conv bottlenecks (4 or 8).
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        if reduction < 1:
            raise ValueError("reduction must be >= 1")
        mid = max(channels // reduction, 1)

        self.time_attention = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.freq_attention = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T, F) feature map from encoder bottleneck.
        Returns:
            (B, C, T, F) attention-refined features.
        """
        # Temporal branch: compress along frequency (F)
        t_map = x.mean(dim=-1, keepdim=True)
        t_att = self.time_attention(t_map)

        # Frequency branch: compress along time (T)
        f_map = x.mean(dim=-2, keepdim=True)
        f_att = self.freq_attention(f_map)

        return x * t_att * f_att


def count_parameters(module: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def estimate_tfa_macs(
    channels: int,
    time_frames: int,
    freq_bins: int,
    reduction: int = 4,
) -> int:
    """
    Rough MAC count for one TFA forward pass (excluding pooling/element-wise ops).

    Two 1x1 conv bottlenecks each run on pooled maps of size (T,1) and (1,F).
    """
    mid = max(channels // reduction, 1)
    time_macs = time_frames * (channels * mid + mid * channels)
    freq_macs = freq_bins * (channels * mid + mid * channels)
    return time_macs + freq_macs


if __name__ == "__main__":
    torch.manual_seed(0)

    batch, channels, time_frames, freq_bins = 2, 16, 63, 33
    x = torch.randn(batch, channels, time_frames, freq_bins, requires_grad=True)

    for reduction in (4, 8):
        tfa = TimeFrequencyAttention(channels, reduction=reduction)
        y = tfa(x)
        loss = y.sum()
        loss.backward()

        params = count_parameters(tfa)
        macs = estimate_tfa_macs(channels, time_frames, freq_bins, reduction)
        print(
            f"[TFA r={reduction}] out={tuple(y.shape)}, "
            f"params={params}, est_macs={macs:,}, grad_ok={x.grad is not None}"
        )
        x.grad = None

    print("TFA module self-test passed.")
