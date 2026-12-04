"""1-D CNN + Transformer Encoder signal model (Guijarro-Ordóñez, Pelger & Zanotti)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CausalConv1d(nn.Module):
    """Left-padded 1-D convolution so day-t features never bleed past the window edge."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.left_pad = max(0, kernel_size - 1)
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class CNNTransformerSignalModel(nn.Module):
    """Hybrid Causal 1-D CNN + Transformer Encoder mapping cumulative residual paths (L,) -> signal."""

    def __init__(
        self,
        lookback: int = 30,
        in_channels: int = 1,
        d_model: int = 32,
        kernel_size: int = 5,
        conv_layers: int = 1,
        nhead: int = 4,
        num_layers: int = 1,
        dim_feedforward: int = 64,
        dropout: float = 0.1,
        center_path: bool = True,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        self.lookback = lookback
        self.in_channels = in_channels
        self.d_model = d_model
        self.center_path = center_path

        # Time-axis LayerNorm stabilises heavy-tailed residual shapes without wiping cross-time variation,
        # while x_last & x_std preserve raw cross-sectional excursion amplitude into the unnormalised head.
        self.time_norm = nn.LayerNorm(lookback)
        convs: list[nn.Module] = []
        c_in = in_channels
        for _ in range(max(1, conv_layers)):
            convs.extend([
                _CausalConv1d(c_in, d_model, kernel_size=kernel_size),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            c_in = d_model
        self.conv = nn.Sequential(*convs)
        self.pos_emb = nn.Parameter(torch.randn(1, lookback, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + in_channels * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def _encode_active(self, x_act: torch.Tensor) -> torch.Tensor:
        """Run time-norm -> Causal Conv1d -> Transformer -> amplitude-preserving MLP head (K, C, L)."""
        L = x_act.shape[-1]
        x_last = x_act[:, :, -1]
        x_std = x_act.std(dim=-1, unbiased=False)
        x_norm = self.time_norm(x_act)
        h = self.conv(x_norm).transpose(1, 2) + self.pos_emb[:, :L, :]
        h = self.encoder(h)
        feat = torch.cat([h.mean(dim=1), h[:, -1, :], x_last * 20.0, x_std * 20.0], dim=-1)
        return self.head(feat).squeeze(-1)

    def _encode_active_chunked(self, x_act: torch.Tensor, chunk_size: int = 32768) -> torch.Tensor:
        """Chunk active-stock batch <= 32768 to stay within CUDA SDPA batch limits."""
        if len(x_act) <= chunk_size:
            return self._encode_active(x_act)
        return torch.cat(
            [self._encode_active(x_act[i : i + chunk_size]) for i in range(0, len(x_act), chunk_size)],
            dim=0,
        )

    def forward_preextracted(
        self,
        x_act: torch.Tensor,
        idx_act: torch.Tensor,
        batch_size: int,
        n_stocks: int,
        chunk_size: int = 32768,
    ) -> torch.Tensor:
        """Fast GPU path on pre-centered, pre-filtered active sequences (K, C, L) -> (B, N)."""
        if len(idx_act) == 0:
            return x_act.new_zeros((batch_size, n_stocks), dtype=torch.float32)
        out_act = self._encode_active_chunked(x_act, chunk_size=chunk_size)
        return (
            torch.zeros((batch_size * n_stocks,), dtype=out_act.dtype, device=out_act.device)
            .index_add(0, idx_act, out_act)
            .reshape(batch_size, n_stocks)
        )

    def forward(self, paths: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Map (B, N, L) or (B, N, C, L) -> unnormalised signals (B, N) with strict masking."""
        if paths.dim() == 3:
            x = paths.unsqueeze(2)
        elif paths.dim() == 4:
            x = paths
        else:
            raise ValueError(f"Expected 3D or 4D paths, got shape {tuple(paths.shape)}")

        if self.center_path:
            x = x - x.mean(dim=-1, keepdim=True)

        B, N, C, L = x.shape
        if valid_mask is None:
            return self._encode_active_chunked(x.reshape(B * N, C, L)).reshape(B, N)

        flat_m = valid_mask.reshape(-1)
        if not flat_m.any():
            return paths.new_zeros((B, N), dtype=torch.float32)

        x_act = x.reshape(B * N, C, L)[flat_m]
        out_act = self._encode_active_chunked(x_act)
        raw = torch.zeros((B * N,), dtype=out_act.dtype, device=out_act.device).masked_scatter(flat_m, out_act)
        return raw.reshape(B, N)
