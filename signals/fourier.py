"""Fourier low-frequency linear signal model (Guijarro-Ordonez, Pelger & Zanotti baseline)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from portfolio.core import (
    compute_portfolio_loss,
    compute_portfolio_returns_torch,
    normalise_weights,
)


class FourierSignalModel(nn.Module):
    """Learned linear map over low-frequency rFFT coefficients of cumulative residual paths."""

    def __init__(
        self,
        lookback: int = 30,
        n_freqs: int = 8,
        center_path: bool = True,
    ) -> None:
        super().__init__()
        max_bins = (lookback // 2) + 1
        if n_freqs < 1 or n_freqs > max_bins:
            raise ValueError(f"n_freqs={n_freqs} must be in [1, {max_bins}] for lookback={lookback}")
        self.lookback = lookback
        self.n_freqs = n_freqs
        self.center_path = center_path
        # DC bin (index 0) is purely real; remaining n_freqs - 1 bins have real + imag parts
        self.in_features = 1 + 2 * (n_freqs - 1)
        self.linear = nn.Linear(self.in_features, 1, bias=True)

    def extract_features(self, paths: torch.Tensor) -> torch.Tensor:
        """Compute low-frequency real Fourier feature vector of shape (..., in_features)."""
        with torch.amp.autocast("cuda", enabled=False):
            x = paths.float()
            if self.center_path:
                x = x - x.mean(dim=-1, keepdim=True)
            # Scale by sqrt(L) for approximate length invariance
            fft = torch.fft.rfft(x, dim=-1) / (float(self.lookback) ** 0.5)
            low = fft[..., : self.n_freqs]
            dc_real = low[..., :1].real
            if self.n_freqs > 1:
                ac = low[..., 1:]
                return torch.cat([dc_real, ac.real, ac.imag], dim=-1)
            return dc_real

    def forward(self, paths: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Map cumulative paths (B, N, L) -> unnormalised signals (B, N)."""
        feats = self.extract_features(paths)
        raw = self.linear(feats).squeeze(-1)
        if valid_mask is not None:
            raw = torch.where(valid_mask, raw, torch.zeros_like(raw))
        return raw


def train_fourier_window(
    paths_train: np.ndarray,
    valid_train: np.ndarray,
    fwd_ret_train: np.ndarray,
    n_freqs: int = 8,
    epochs: int = 60,
    lr: float = 5e-3,
    weight_decay: float = 1e-3,
    cost_bps: float = 0.0,
    loss_type: str = "sharpe",
    turnover_lambda: float = 0.0,
    dollar_neutral: bool = False,
    batch_days: int = 128,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> FourierSignalModel:
    """Train FourierSignalModel on consecutive training-day mini-batches to maximise net Sharpe."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    L = paths_train.shape[2]
    model = FourierSignalModel(lookback=L, n_freqs=n_freqs).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    active_idx = np.flatnonzero(valid_train.any(axis=1))
    T_tr = len(active_idx)
    if T_tr < 5:
        return model

    v_np = valid_train[active_idx].astype(bool)
    r_np = fwd_ret_train[active_idx].astype(np.float32)

    model.train()
    # Precompute fixed rFFT features in small day chunks without copying full paths_train
    with torch.no_grad():
        feat_chunks = []
        for start in range(0, T_tr, batch_days):
            end = min(start + batch_days, T_tr)
            idx_chunk = active_idx[start:end]
            p_b = torch.from_numpy(np.ascontiguousarray(paths_train[idx_chunk], dtype=np.float32)).to(dev)
            feat_chunks.append(model.extract_features(p_b).cpu())
            del p_b
        feats_all = torch.cat(feat_chunks, dim=0)

    for _ in range(epochs):
        prev_w: torch.Tensor | None = None
        for start in range(0, T_tr, batch_days):
            end = min(start + batch_days, T_tr)
            f_b = feats_all[start:end].to(dev)
            v_b = torch.from_numpy(v_np[start:end]).to(dev)
            r_b = torch.from_numpy(r_np[start:end]).to(dev)

            opt.zero_grad()
            raw_sig = model.linear(f_b).squeeze(-1)
            raw_sig = torch.where(v_b, raw_sig, torch.zeros_like(raw_sig))
            w = normalise_weights(raw_sig, v_b, dollar_neutral=dollar_neutral)
            _, net_ret, turn = compute_portfolio_returns_torch(
                w, r_b, cost_bps=cost_bps, prev_weights=prev_w
            )
            loss = compute_portfolio_loss(
                net_ret,
                turn,
                loss_type=loss_type,
                turnover_lambda=turnover_lambda,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            prev_w = w[-1].detach()

    model.eval()
    return model
