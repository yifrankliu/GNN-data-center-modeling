"""Turn the loader's output into tensors that every model shares.

One call to :func:`prepare` gives the features of every chip (and of the rack,
CDU and facility nodes of the hierarchy graph), the chip targets, the
chronological split and whatever graph a model asks for.  All models are
trained and scored on exactly the same samples.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import dcsim
from dcsim.loader import build_graph

HORIZON = 5  # minutes ahead; the scheduled load over those minutes is a feature
DYNAMIC = ("temp_obs", "util", "power", "throttle", "util_future_mean", "util_target")   # per-node, change in time
LEVEL_COLS = ("is_chip", "is_rack", "is_cdu", "is_facility")
STATIC_COLS = ("slot_frac", "height_frac", "is_row_end")
Edges = List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]              # per edge type: (source, target, weight)


@dataclass
class Graph:
    """A graph a model passes messages on.

    ``n_nodes`` is ``n_chips`` for chip-only graphs and ``n_chips + n_loops``
    for the hierarchy graph (chips first).  ``cols`` are the feature columns the
    graph's nodes use; ``edges`` holds one (source, target, weight) triple per
    edge type.
    """

    name: str
    n_chips: int
    n_nodes: int
    cols: torch.Tensor
    edges: Edges
    node_level: torch.Tensor
    _stacks: Dict = field(default_factory=dict, repr=False)

    @property
    def n_types(self) -> int:
        return len(self.edges)

    def stacked(self, types: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
        """Sparse stacked adjacency of the given edge types (default: all); see ``layers.stack_adjacency``."""
        key = tuple(range(self.n_types)) if types is None else tuple(types)
        if key not in self._stacks:
            from .layers import stack_adjacency
            self._stacks[key] = stack_adjacency([self.edges[r] for r in key], self.n_nodes)
        return self._stacks[key]

    def select(self, x: torch.Tensor) -> torch.Tensor:
        """(B, all nodes, all features) -> (B, n_nodes, len(cols))."""
        return x[:, : self.n_nodes][:, :, self.cols]

    def merged(self) -> "Graph":
        """The same graph with every edge type folded into one (for the untyped ablation)."""
        if self.n_types <= 1:
            return self
        src, dst, w = (torch.cat([e[k] for e in self.edges]) for k in range(3))
        return Graph(self.name + "/untyped", self.n_chips, self.n_nodes, self.cols, [(src, dst, w)], self.node_level)


@dataclass
class Prepared:
    X: torch.Tensor                 # (T, n_chips + n_loops, F) standardised features
    Y: torch.Tensor                 # (T, n_chips) standardised target
    Y_raw: np.ndarray               # (T, n_chips) target in deg C
    feature_names: List[str]
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    y_mean: float
    y_std: float
    stats: Dict[str, np.ndarray]    # feature mean / std used for standardisation (reuse for another layout)
    n_chips: int
    ds: "dcsim.Dataset"
    arrays: Dict                    # the loader's other output (graph, sample index, ...), without X and Y
    horizon: int
    _graphs: Dict[str, Graph] = field(default_factory=dict)

    # ---- feature column groups ------------------------------------------------
    def cols(self, kind: str) -> torch.Tensor:
        names = self.feature_names
        base = lambda n: n.split("_lag")[0]
        pick = {
            "dynamic": [i for i, n in enumerate(names) if base(n) in DYNAMIC],
            "static": [i for i, n in enumerate(names) if n in STATIC_COLS],
            "level": [i for i, n in enumerate(names) if n in LEVEL_COLS],
            "global": [i for i, n in enumerate(names) if base(n) not in DYNAMIC and n not in STATIC_COLS + LEVEL_COLS],
            "chip": [i for i, n in enumerate(names) if n not in LEVEL_COLS],
            "all": list(range(len(names))),
        }[kind]
        return torch.as_tensor(pick, dtype=torch.long)

    # ---- graphs ---------------------------------------------------------------
    def graph(self, name: str = "hierarchy", seed: int = 0) -> Graph:
        """``hierarchy`` (chips + loop nodes, 4 edge types) or a chip-only graph:
        ``geometric`` (floor plan), ``true`` (strongest true influences),
        ``random`` or ``none``.  Weights are scaled so that the edges of one type
        entering a node sum to 1 (a node receives the mean over its neighbours)."""
        key = f"{name}/{seed}"
        if key not in self._graphs:
            n = self.n_chips
            if name == "hierarchy":
                a = self.arrays
                ei, et, w = a["edge_index"], a["edge_type"], a["edge_weight"]
                edges = [_edge_set(ei[:, et == r], w[et == r]) for r in range(4)]
                g = Graph(name, n, int(self.X.shape[1]), self.cols("all"), edges,
                          torch.as_tensor(a["node_level"], dtype=torch.long))
            else:
                raw = build_graph(self.ds, "chip", name, graph_seed=seed)
                ei, w = raw["edge_index"], raw["edge_weight"].astype(np.float64)
                if ei.shape[1]:
                    w = w / np.bincount(ei[1], weights=w, minlength=n)[ei[1]]
                g = Graph(name, n, n, self.cols("chip"), [_edge_set(ei, w)], torch.zeros(n, dtype=torch.long))
            self._graphs[key] = g
        return self._graphs[key]

    # ---- hand-built hierarchy features (for the agg_mlp baseline) -------------
    def aggregators(self) -> torch.Tensor:
        """(4, N, N): row-normalised "same rack", "same CDU", "whole hall" averaging
        matrices and the "upstream on my cold-plate line" sum matrix."""
        c = self.ds.chips
        rack, cdu = c["rack_id"].to_numpy(), c["cdu_id"].to_numpy()
        server, slot = c["server_id"].to_numpy(), c["slot"].to_numpy()
        same = lambda v: (v[:, None] == v[None, :]).astype(np.float32)
        mats = [same(rack), same(cdu), np.ones((self.n_chips, self.n_chips), np.float32)]
        mats = [m / m.sum(axis=1, keepdims=True) for m in mats]
        mats.append(((server[:, None] == server[None, :]) & (slot[None, :] < slot[:, None])).astype(np.float32))
        return torch.as_tensor(np.stack(mats))


def _edge_set(edge_index: np.ndarray, weight: np.ndarray):
    return (torch.as_tensor(edge_index[0], dtype=torch.long), torch.as_tensor(edge_index[1], dtype=torch.long),
            torch.as_tensor(weight, dtype=torch.float32))


def prepare(dataset="base", *, horizon: int = HORIZON, train_days: Optional[float] = None, history: int = 1,
            loop_features: str = "zero", stats: Optional[Dict[str, np.ndarray]] = None, **loader_kw) -> Prepared:
    """Build the shared learning problem from a preset name, a config dict or a ``Dataset``.

    Task: from the state at minute k (each chip's sensor temperature, load and
    power, ambient temperature, time of day, position) and the load schedule
    for the next ``horizon`` minutes (each chip's mean scheduled load over the
    window and its load in the final minute), predict each chip's temperature
    change ``horizon`` minutes later.  The schedule is an input, as it would be
    for an operator asking "what will this placement do to temperatures?".

    loop_features : what the rack / CDU / facility nodes of the hierarchy graph
        start with.  "zero" (default): nothing but their level flag, so a model
        has to add up the chips itself by passing messages.  "mean": the mean of
        the chips below them, as the loader provides.
    stats : feature mean / std from another ``Prepared`` (to score a model
        trained on one layout on another); default: this dataset's training split.
    """
    ld = dcsim.load_dataset(dataset, level="chip", graph="hierarchy", horizon=horizon, target="delta_temp",
                            train_days=train_days, history=history, known_future_load=horizon > 1, **loader_kw)
    a = dict(ld.arrays)
    names = list(a["feature_names"])
    n = int(a["node_mask"].sum())
    X = np.array(a.pop("X"), dtype=np.float32)     # the only copy kept is the standardised one
    ld.arrays.pop("X")
    if horizon > 1:
        # the load each chip is scheduled to run during the last minute before the target
        # (the loader's util_future_mean is the average over the whole window)
        util = ld.dataset.arrays["util"][a["sample_index"] + horizon - 1].astype(np.float32)
        mem = ld.dataset.arrays["loop_members"].astype(np.float32)
        col = np.concatenate([util, util @ (mem / mem.sum(axis=1, keepdims=True)).T], axis=1)
        X = np.concatenate([X, col[:, :, None]], axis=2)
        names.append("util_target")
    level = [i for i, nm in enumerate(names) if nm in LEVEL_COLS]
    if loop_features == "zero":
        keep = np.zeros(len(names), bool)
        keep[level] = True
        X[:, n:, ~keep] = 0.0
    elif loop_features != "mean":
        raise ValueError("loop_features must be 'zero' or 'mean'")
    if stats is None:
        mean = X[a["train_idx"], :n].mean(axis=(0, 1))
        std = X[a["train_idx"], :n].std(axis=(0, 1))
        std = np.where(std < 1e-8, 1.0, std)
        mean[level], std[level] = 0.0, 1.0
        stats = dict(mean=mean.astype(np.float32), std=std.astype(np.float32),
                     y_mean=np.float32(a["y_mean"]), y_std=np.float32(a["y_std"]))
    X -= stats["mean"]
    X /= stats["std"]
    scaled = X
    if loop_features == "zero":
        scaled[:, n:, ~keep] = 0.0     # "no information" stays exactly zero after scaling
    Y_raw = a.pop("Y")[:, :n].astype(np.float32)
    y_mean, y_std = float(stats["y_mean"]), float(stats["y_std"])
    return Prepared(X=torch.from_numpy(scaled), Y=torch.from_numpy((Y_raw - y_mean) / y_std), Y_raw=Y_raw,
                    feature_names=names, train=a["train_idx"], val=a["val_idx"], test=a["test_idx"],
                    y_mean=y_mean, y_std=y_std, stats=stats, n_chips=n, ds=ld.dataset, arrays=a, horizon=horizon)
