"""Baselines without message passing."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn

from .data import Prepared


class NodeRidge:
    """One ridge regression per chip on that chip's own features (closed form)."""

    def fit(self, Xtr, Ytr, Xval, Yval, lambdas: Sequence[float] = (1e-4, 1e-2, 1.0, 100.0)) -> "NodeRidge":
        Xtr, Ytr = Xtr.astype(np.float64), Ytr.astype(np.float64)
        self.mu_x, self.mu_y = Xtr.mean(axis=0), Ytr.mean(axis=0)
        Xc, yc = Xtr - self.mu_x, Ytr - self.mu_y
        gram = np.einsum("tnf,tng->nfg", Xc, Xc)
        xty = np.einsum("tnf,tn->nf", Xc, yc)
        n, f = Xtr.shape[0], Xtr.shape[2]
        best = None
        for lam in lambdas:
            self.W = np.linalg.solve(gram + lam * n * np.eye(f)[None], xty[..., None])[..., 0]
            err = float(np.mean((self.predict(Xval) - Yval) ** 2))
            if best is None or err < best[0]:
                best = (err, lam, self.W)
        _, self.lam, self.W = best
        return self

    def predict(self, X) -> np.ndarray:
        return np.einsum("tnf,nf->tn", X.astype(np.float64) - self.mu_x, self.W) + self.mu_y

    @property
    def n_params(self) -> int:
        return int(self.W.size + self.mu_y.size)


class FlatMLP(nn.Module):
    """The "general MLP": every chip's time-varying features in one long vector
    (plus the global features once), one output per chip.  All the information,
    no structure, and tied to one layout by its input and output size."""

    def __init__(self, prep: Prepared, hidden: int = 256):
        super().__init__()
        self.n, self.dyn, self.glob = prep.n_chips, prep.cols("dynamic"), prep.cols("global")
        self.n_nodes = int(prep.X.shape[1])
        d_in = self.n * self.dyn.numel() + self.glob.numel()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, self.n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.n_nodes:
            raise RuntimeError("FlatMLP is tied to the layout it was built for")
        chips = x[:, : self.n]
        flat = torch.cat([chips[:, :, self.dyn].flatten(1), chips[:, 0, self.glob]], dim=1)
        return self.net(flat)


class AggMLP(nn.Module):
    """Hand-built hierarchy features: one MLP shared by all chips, fed the chip's
    own features plus the averages of the time-varying features over its rack,
    its CDU and the whole hall, and their sum over the chips upstream of it on
    its cold-plate line.  This is what a practitioner who knows the plumbing
    would engineer by hand."""

    def __init__(self, prep: Prepared, hidden: int = 64):
        super().__init__()
        self.n, self.own, self.dyn = prep.n_chips, prep.cols("chip"), prep.cols("dynamic")
        self.agg = prep.aggregators()                                   # (4, N, N); swap to move to another layout
        d_in = self.own.numel() + 4 * self.dyn.numel()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chips = x[:, : self.agg.shape[1]]
        pooled = torch.einsum("kij,bjf->bikf", self.agg, chips[:, :, self.dyn]).flatten(2)   # (B, N, 4 * Fd)
        return self.net(torch.cat([chips[:, :, self.own], pooled], dim=-1)).squeeze(-1)
