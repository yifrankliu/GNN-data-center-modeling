"""Three small baselines used to validate the generator (not the project's final models).

* per-node ridge: one linear model per node on that node's own features.
* MLP: one network on the flattened features of all nodes, one output per node.
* GCN: shared-weight message passing on a fixed graph.  Each layer is
  ``h_i' = relu(W_self h_i + W_nbr sum_j a_ij h_j + b)``, the GCN layer with a
  separate root weight (PyG ``GraphConv`` with ``aggr="add"`` and edge
  weights).  It is evaluated with one (N, N) adjacency shared by the whole batch because the graph is the
  same for every sample; ``tests/test_experiments.py`` checks the equivalence
  with PyG.  With an empty graph it is a per-node MLP with shared weights.

All models see features z-scored with training-split statistics and predict
the z-scored target; errors are reported in deg C.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

DYNAMIC = ("temp_obs", "util", "power", "throttle", "t_inlet", "t_outlet", "t_rack", "t_cdu", "util_future_mean")


@dataclass
class TrainConfig:
    hidden_gcn: int = 32
    layers_gcn: int = 2
    hidden_mlp: int = 256
    lr_gcn: float = 2e-3
    lr_mlp: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 128
    max_epochs: int = 30
    patience: int = 5
    ridge_lambdas: Tuple[float, ...] = (1e-4, 1e-2, 1.0, 100.0)


# --------------------------------------------------------------------------- #
# per-node ridge
# --------------------------------------------------------------------------- #

class NodeRidge:
    """Independent ridge regression per node (closed form, intercept unpenalised)."""

    def fit(self, Xtr, Ytr, Xval, Yval, lambdas: Sequence[float]) -> "NodeRidge":
        Xtr, Ytr = Xtr.astype(np.float64), Ytr.astype(np.float64)
        self.mu_x = Xtr.mean(axis=0)                       # (N, F)
        self.mu_y = Ytr.mean(axis=0)                       # (N,)
        Xc = Xtr - self.mu_x
        yc = Ytr - self.mu_y
        gram = np.einsum("tnf,tng->nfg", Xc, Xc)
        xty = np.einsum("tnf,tn->nf", Xc, yc)
        n, f = Xtr.shape[0], Xtr.shape[2]
        best = None
        for lam in lambdas:
            W = np.linalg.solve(gram + lam * n * np.eye(f)[None], xty[..., None])[..., 0]
            self.W = W
            err = float(np.sqrt(np.mean((self.predict(Xval) - Yval) ** 2)))
            if best is None or err < best[0]:
                best = (err, lam, W)
        self.val_rmse, self.lam, self.W = best
        return self

    def predict(self, X) -> np.ndarray:
        return np.einsum("tnf,nf->tn", X.astype(np.float64) - self.mu_x, self.W) + self.mu_y

    @property
    def n_params(self) -> int:
        return int(self.W.size + self.mu_y.size)


# --------------------------------------------------------------------------- #
# neural models
# --------------------------------------------------------------------------- #

def dense_adjacency(edge_index: np.ndarray, edge_weight: np.ndarray, n: int, sparse: bool = True) -> torch.Tensor:
    """A[target, source] = weight, scaled so the mean incoming weight sum over
    nodes that have neighbours is 1 (keeps activations comparable across graphs).
    Returned as a sparse tensor by default: the graphs here have ~12 % density
    and the sparse product is several times faster on CPU."""
    A = torch.zeros(n, n)
    if edge_index.shape[1]:
        A.index_put_((torch.as_tensor(edge_index[1]), torch.as_tensor(edge_index[0])),
                     torch.as_tensor(edge_weight, dtype=torch.float32), accumulate=True)
        row = A.sum(dim=1)
        A = A / row[row > 0].mean()
    return A.to_sparse() if sparse else A


class DenseGraphConv(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin_self = nn.Linear(d_in, d_out)
        self.lin_nbr = nn.Linear(d_in, d_out, bias=False)

    def forward(self, h: torch.Tensor, A: torch.Tensor) -> torch.Tensor:  # h: (B, N, d)
        return self.lin_self(h) + self.lin_nbr(aggregate(A, h))


def aggregate(A: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """sum_j A[i, j] h[b, j, :] for every sample b; A may be dense or sparse (N, N)."""
    if not A.is_sparse:
        return torch.einsum("ij,bjd->bid", A, h)
    b, n, d = h.shape
    flat = h.permute(1, 0, 2).reshape(n, b * d)
    return torch.sparse.mm(A, flat).reshape(n, b, d).permute(1, 0, 2)


class GCN(nn.Module):
    def __init__(self, d_in: int, hidden: int = 32, layers: int = 2):
        super().__init__()
        dims = [d_in] + [hidden] * layers
        self.convs = nn.ModuleList(DenseGraphConv(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:  # x: (B, N, F) -> (B, N)
        h = x
        for conv in self.convs:
            h = torch.relu(conv(h, A))
        return self.head(h).squeeze(-1)


class FlatMLP(nn.Module):
    def __init__(self, d_in: int, n_out: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def flatten_features(X: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """(T, N, F) -> (T, N * F_dynamic + F_global): per-node dynamic features of
    every node, then each global feature once.  Static features are dropped
    (constant inputs carry nothing for a model with per-node outputs)."""
    static = {"slot_frac", "height_frac", "is_row_end"}
    dyn = [i for i, n in enumerate(names) if n.split("_lag")[0] in DYNAMIC]
    glob = [i for i, n in enumerate(names) if n.split("_lag")[0] not in DYNAMIC and n not in static]
    return np.concatenate([X[:, :, dyn].reshape(X.shape[0], -1), X[:, 0, glob]], axis=1)


def train_torch(model: nn.Module, forward, Xtr, Ytr, Xval, Yval, lr: float, tc: TrainConfig,
                seed: int) -> Dict[str, float]:
    """Adam + early stopping on validation MSE; restores the best weights."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=tc.weight_decay)
    Xtr_t, Ytr_t = torch.as_tensor(Xtr), torch.as_tensor(Ytr)
    Xval_t, Yval_t = torch.as_tensor(Xval), torch.as_tensor(Yval)
    best, best_state, bad, epochs = float("inf"), None, 0, 0
    for epoch in range(tc.max_epochs):
        model.train()
        perm = torch.randperm(Xtr_t.shape[0], generator=gen)
        for i in range(0, perm.numel(), tc.batch_size):
            idx = perm[i:i + tc.batch_size]
            opt.zero_grad()
            loss = torch.mean((forward(Xtr_t[idx]) - Ytr_t[idx]) ** 2)
            loss.backward()
            opt.step()
        val = float(torch.mean((predict_torch(model, forward, Xval_t) - Yval_t) ** 2))
        epochs = epoch + 1
        if val < best - 1e-6:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= tc.patience:
                break
    model.load_state_dict(best_state)
    return dict(val_mse=best, epochs=epochs)


@torch.no_grad()
def predict_torch(model: nn.Module, forward, X, batch: int = 1024) -> torch.Tensor:
    model.eval()
    X = torch.as_tensor(X)
    return torch.cat([forward(X[i:i + batch]) for i in range(0, X.shape[0], batch)])


def n_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# --------------------------------------------------------------------------- #
# one entry point per model
# --------------------------------------------------------------------------- #

def standardise(arrays: Dict) -> Dict[str, np.ndarray]:
    X = ((arrays["X"] - arrays["x_mean"]) / arrays["x_std"]).astype(np.float32)
    Y = ((arrays["Y"] - arrays["y_mean"]) / arrays["y_std"]).astype(np.float32)
    out = dict(X=X, Y=Y)
    for split in ("train", "val", "test"):
        idx = arrays[f"{split}_idx"]
        out[f"X_{split}"], out[f"Y_{split}"] = X[idx], Y[idx]
    return out


def fit_predict(model_name: str, arrays: Dict, seed: int = 0, tc: Optional[TrainConfig] = None,
                return_model: bool = False):
    """Train ``model_name`` ("ridge" | "mlp" | "gcn" | "hybrid") on the train
    split, select on validation, and return test predictions in deg C
    (of the raw target) plus bookkeeping."""
    tc = tc or TrainConfig()
    torch.manual_seed(seed)
    z = standardise(arrays)
    scale, shift = float(arrays["y_std"]), float(arrays["y_mean"])
    names = arrays["feature_names"]
    n_nodes = arrays["X"].shape[1]
    t0 = time.perf_counter()
    info: Dict[str, float] = {}
    fitted = None

    if model_name == "ridge":
        ridge = NodeRidge().fit(z["X_train"], z["Y_train"], z["X_val"], z["Y_val"], tc.ridge_lambdas)
        pred = ridge.predict(z["X_test"])
        info.update(n_params=ridge.n_params, ridge_lambda=ridge.lam, epochs=0)
        fitted = ridge
    elif model_name == "mlp":
        flat = {s: flatten_features(z[f"X_{s}"], names) for s in ("train", "val", "test")}
        model = FlatMLP(flat["train"].shape[1], n_nodes, tc.hidden_mlp)
        info.update(train_torch(model, model, flat["train"], z["Y_train"], flat["val"], z["Y_val"], tc.lr_mlp, tc, seed))
        pred = predict_torch(model, model, flat["test"]).numpy()
        info.update(n_params=n_params(model))
        fitted = model
    elif model_name in ("gcn", "hybrid"):
        A = dense_adjacency(arrays["edge_index"], arrays["edge_weight"], n_nodes)
        y_tr, y_val, base_test = z["Y_train"], z["Y_val"], 0.0
        if model_name == "hybrid":  # GCN on the residuals of the per-node ridge
            ridge = NodeRidge().fit(z["X_train"], z["Y_train"], z["X_val"], z["Y_val"], tc.ridge_lambdas)
            y_tr = (z["Y_train"] - ridge.predict(z["X_train"])).astype(np.float32)
            y_val = (z["Y_val"] - ridge.predict(z["X_val"])).astype(np.float32)
            base_test = ridge.predict(z["X_test"])
            info.update(ridge_lambda=ridge.lam)
        model = GCN(z["X"].shape[2], tc.hidden_gcn, tc.layers_gcn)
        fwd = lambda x: model(x, A)
        info.update(train_torch(model, fwd, z["X_train"], y_tr, z["X_val"], y_val, tc.lr_gcn, tc, seed))
        pred = predict_torch(model, fwd, z["X_test"]).numpy() + base_test
        info.update(n_params=n_params(model))
        fitted = model
    else:
        raise ValueError(model_name)

    info["train_seconds"] = round(time.perf_counter() - t0, 2)
    pred = pred * scale + shift
    return (pred, info, fitted) if return_model else (pred, info)


def metrics(pred: np.ndarray, arrays: Dict) -> Dict[str, float]:
    idx = arrays["test_idx"]
    y, y_true = arrays["Y"][idx].astype(np.float64), arrays["Y_true"][idx].astype(np.float64)
    err = pred - y
    return dict(
        rmse=float(np.sqrt(np.mean(err ** 2))),
        mae=float(np.mean(np.abs(err))),
        rmse_vs_true=float(np.sqrt(np.mean((pred - y_true) ** 2))),
        rmse_persistence=float(np.sqrt(np.mean(y ** 2))),
    )
