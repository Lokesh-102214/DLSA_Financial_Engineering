"""Feed-forward network (FFN / MLP) signal model for statistical arbitrage."""

from __future__ import annotations

import torch
import torch.nn as nn


class FFNSignalModel(nn.Module):
    """MLP mapping per-stock cumulative residual path (L,) -> unnormalised signal w_tilde."""

    def __init__(
        self,
        lookback: int = 30,
        in_channels: int = 1,
        hidden_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
        center_path: bool = True,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.in_channels = in_channels
        self.center_path = center_path

        in_dim = lookback * in_channels
        layers: list[nn.Module] = [nn.LayerNorm(in_dim)]
        prev = in_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev, h),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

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
            return self.net(x.reshape(B * N, C * L)).reshape(B, N)

        flat_m = valid_mask.reshape(-1)
        if not flat_m.any():
            return paths.new_zeros((B, N), dtype=torch.float32)

        x_act = x.reshape(B * N, C * L)[flat_m]
        out_act = self.net(x_act).squeeze(-1)
        raw = torch.zeros((B * N,), dtype=out_act.dtype, device=out_act.device).masked_scatter(flat_m, out_act)
        return raw.reshape(B, N)
