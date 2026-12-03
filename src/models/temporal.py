"""Mô hình học sâu theo thời gian: GRU (M1) và TCN causal (M2)."""
from __future__ import annotations

import torch
from torch import nn


class GRUClassifier(nn.Module):
    """input D → Linear(D,64)+LayerNorm+ReLU → GRU(64,128,2 lớp) → Linear(128,1)."""

    def __init__(self, in_dim: int, proj_dim: int = 64, hidden: int = 128, layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, proj_dim), nn.LayerNorm(proj_dim), nn.ReLU())
        self.gru = nn.GRU(proj_dim, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x [B,T,D] → logit [B]
        h, _ = self.gru(self.proj(x))
        return self.head(h[:, -1]).squeeze(-1)


class _CausalBlock(nn.Module):
    def __init__(self, ch: int, k: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv1 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.GroupNorm(1, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(nn.functional.pad(x, (self.pad, 0)))
        y = self.drop(self.act(y))
        y = self.conv2(nn.functional.pad(y, (self.pad, 0)))
        y = self.drop(self.act(y))
        return self.norm(x + y)


class TCNClassifier(nn.Module):
    """Conv1D giãn cách, causal (chỉ nhìn quá khứ) — phù hợp streaming."""

    def __init__(self, in_dim: int, channels: int = 64, kernel: int = 3,
                 dilations: tuple[int, ...] = (1, 2, 4, 8), dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, channels, 1)
        self.blocks = nn.Sequential(*[_CausalBlock(channels, kernel, d, dropout) for d in dilations])
        self.head = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.inp(x.transpose(1, 2)))
        return self.head(h[:, :, -1]).squeeze(-1)


def build_model(name: str, in_dim: int, **kw) -> nn.Module:
    name = name.lower()
    if name == "gru":
        return GRUClassifier(in_dim, **kw)
    if name == "tcn":
        if "dilations" in kw:
            kw["dilations"] = tuple(kw["dilations"])
        return TCNClassifier(in_dim, **kw)
    raise ValueError(f"Mô hình không hỗ trợ: {name}")


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
