"""1-D Convolutional Neural Network (CNN) signal model over cumulative residual paths."""

from __future__ import annotations

import torch
import torch.nn as nn


class CNNSignalModel(nn.Module):
    """1-D CNN over lookback L extracting local temporal mean-reversion patterns -> signal."""

    def __init__(
        self,
        lookback: int = 30,
        in_channels: int = 1,
        conv_channels: tuple[int, ...] = (16, 32),
        kernel_size: int = 5,
        hidden_dim: int = 32,
        dropout: float = 0.2,
        center_path: bool = True,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.in_channels = in_channels
        self.center_path = center_path

        pad = kernel_size // 2
        conv_layers: list[nn.Module] = []
        c_in = in_channels
        for c_out in conv_channels:
            conv_layers.extend([
                nn.Conv1d(c_in, c_out, kernel_size=kernel_size, padding=pad),
                nn.GroupNorm(num_groups=min(4, c_out), num_channels=c_out),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            c_in = c_out
        self.conv = nn.Sequential(*conv_layers)

        # Combine adaptive pooled features (mean + last time step) -> compact MLP head
        head_in = c_in * 2
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, paths: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Map (B, N, L) or (B, N, C, L) -> unnormalised signals (B, N)."""
        if paths.dim() == 3:
            x = paths.unsqueeze(2)  # (B, N, 1, L)
        elif paths.dim() == 4:
            x = paths
        else:
            raise ValueError(f"Expected 3D or 4D paths, got shape {tuple(paths.shape)}")

        if self.center_path:
            x = x - x.mean(dim=-1, keepdim=True)

        B, N, C, L = x.shape
        if valid_mask is None:
            h = self.conv(x.reshape(B * N, C, L))
            feat = torch.cat([h.mean(dim=-1), h[:, :, -1]], dim=-1)
            return self.head(feat).reshape(B, N)

        flat_m = valid_mask.reshape(-1)
        if not flat_m.any():
            return paths.new_zeros((B, N), dtype=torch.float32)

        x_act = x.reshape(B * N, C, L)[flat_m]
        h = self.conv(x_act)
        feat = torch.cat([h.mean(dim=-1), h[:, :, -1]], dim=-1)
        out_act = self.head(feat).squeeze(-1)
        raw = torch.zeros((B * N,), dtype=out_act.dtype, device=out_act.device).masked_scatter(flat_m, out_act)
        return raw.reshape(B, N)
