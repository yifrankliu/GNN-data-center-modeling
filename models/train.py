"""One training loop and one scoring function for every model."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn

from .baselines import AggMLP, FlatMLP, NodeRidge
from .data import Prepared
from .gnn import TypedGCN, UpDownGNN

MODELS = ("persistence", "ridge", "flat_mlp", "agg_mlp", "typed_gcn", "updown")


@dataclass
class TrainConfig:
    hidden: int = 32            # width of the graph models
    layers: int = 4             # message-passing rounds of typed_gcn
    lr: float = 2e-3
    weight_decay: float = 1e-5
    batch_size: int = 128
    max_epochs: int = 30
    patience: int = 5           # stop after this many epochs without a better validation loss
    seed: int = 0
    schedule: str = "constant"  # "cosine": learning rate decays to 1 % of lr over max_epochs
    epoch_samples: Optional[int] = None   # training samples per epoch (default: the whole training split);
                                          # fix it to give every training-set size the same number of updates


def build_model(name: str, prep: Prepared, cfg: Optional[TrainConfig] = None, *, graph: str = "hierarchy",
                typed: bool = True, down: bool = True, graph_seed: int = 0) -> nn.Module:
    """Make an untrained neural model.

    typed_gcn options: ``graph`` ("hierarchy", "geometric", "true", "random",
    "none"), ``typed`` (False folds the edge types into one).  updown option:
    ``down`` (False = bottom-up only).
    """
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    if name == "flat_mlp":
        return FlatMLP(prep)
    if name == "agg_mlp":
        return AggMLP(prep)
    if name == "typed_gcn":
        return TypedGCN(prep.graph(graph, graph_seed), cfg.hidden, cfg.layers, typed)
    if name == "updown":
        return UpDownGNN(prep.graph("hierarchy"), cfg.hidden, down=down)
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def fit(model: nn.Module, prep: Prepared, cfg: Optional[TrainConfig] = None) -> Dict[str, float]:
    """Adam on the training split, early stopping on validation MSE, best weights restored."""
    cfg = cfg or TrainConfig()
    gen = torch.Generator().manual_seed(cfg.seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.schedule not in ("constant", "cosine"):
        raise ValueError("schedule must be 'constant' or 'cosine'")
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.max_epochs, eta_min=0.01 * cfg.lr)
             if cfg.schedule == "cosine" else None)
    Xtr, Ytr = prep.X[prep.train], prep.Y[prep.train]
    per_epoch = cfg.epoch_samples or Xtr.shape[0]
    pool = torch.empty(0, dtype=torch.long)
    best, best_state, bad, epochs = float("inf"), None, 0, 0
    for epoch in range(cfg.max_epochs):
        model.train()
        while pool.numel() < per_epoch:                 # reshuffle whenever the training split is used up
            pool = torch.cat([pool, torch.randperm(Xtr.shape[0], generator=gen)])
        perm, pool = pool[:per_epoch], pool[per_epoch:]
        for i in range(0, perm.numel(), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            loss = torch.mean((model(Xtr[idx]) - Ytr[idx]) ** 2)
            loss.backward()
            opt.step()
        if sched is not None:
            sched.step()
        val = float(torch.mean((_forward(model, prep.X[prep.val]) - prep.Y[prep.val]) ** 2))
        epochs = epoch + 1
        if val < best - 1e-6:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return dict(val_mse=best, epochs=epochs)


@torch.no_grad()
def _forward(model: nn.Module, X: torch.Tensor, batch: int = 1024) -> torch.Tensor:
    model.eval()
    return torch.cat([model(X[i:i + batch]) for i in range(0, X.shape[0], batch)])


def predict(model: nn.Module, prep: Prepared, split: str = "test") -> np.ndarray:
    """Predictions in deg C for one split of ``prep`` (which may be another layout)."""
    return _forward(model, prep.X[getattr(prep, split)]).numpy() * prep.y_std + prep.y_mean


def score(pred: np.ndarray, prep: Prepared, split: str = "test") -> Dict[str, float]:
    """Errors in deg C.  ``rmse_persistence`` is the error of predicting "no change"."""
    y = prep.Y_raw[getattr(prep, split)].astype(np.float64)
    err = pred - y
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(np.abs(err))),
                rmse_persistence=float(np.sqrt(np.mean(y ** 2))))


def run_model(name: str, prep: Prepared, cfg: Optional[TrainConfig] = None, return_model: bool = False,
              **options: Any) -> Dict[str, Any]:
    """Train ``name`` on the training split and score it on the test split."""
    cfg = cfg or TrainConfig()
    t0 = time.perf_counter()
    info: Dict[str, Any] = dict(model=name, **options)
    model = None
    if name == "persistence":
        pred = np.zeros_like(prep.Y_raw[prep.test], dtype=np.float64)
        info.update(n_params=0, epochs=0, val_rmse=score(np.zeros_like(prep.Y_raw[prep.val]), prep, "val")["rmse"])
    elif name == "ridge":
        n, cols = prep.n_chips, prep.cols("chip").numpy()
        X = prep.X[:, :n][:, :, cols].numpy()
        Y = prep.Y.numpy()
        model = NodeRidge().fit(X[prep.train], Y[prep.train], X[prep.val], Y[prep.val])
        pred = model.predict(X[prep.test]) * prep.y_std + prep.y_mean
        val_pred = model.predict(X[prep.val]) * prep.y_std + prep.y_mean
        info.update(n_params=model.n_params, epochs=0, val_rmse=score(val_pred, prep, "val")["rmse"])
    else:
        model = build_model(name, prep, cfg, **options)
        info.update(fit(model, prep, cfg))
        pred = predict(model, prep)
        info.update(n_params=int(sum(p.numel() for p in model.parameters())),
                    val_rmse=score(predict(model, prep, "val"), prep, "val")["rmse"])
    info.update(score(pred, prep), seconds=round(time.perf_counter() - t0, 1))
    if return_model:
        info["fitted"] = model
    return info
