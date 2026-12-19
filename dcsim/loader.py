"""``load_dataset``: turn a dataset into model-ready features, targets and a graph.

Sample ``k`` uses everything known at time ``t_k`` (sensor temperatures, the
load the scheduler has just applied, calendar, supply temperature) to predict
the sensor temperature ``horizon`` steps later.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Union

import numpy as np

from .config import PRESETS, SimConfig, preset_config
from .dataset import Dataset, load_saved, save_dataset
from .generator import generate

LEVELS = ("chip", "server", "rack")
GRAPHS = ("geometric", "true", "random", "none")
TARGETS = ("delta_temp", "temp")

EDGE_TRUE = 4
EDGE_RANDOM = 5
GEO_WEIGHT_LENGTH_M = 0.4   # geometric edge weight = exp(-distance / this)
TRUE_GRAPH_K = {"chip": 16, "server": 8, "rack": 3}  # strongest incoming true edges kept per node


class LoadedDataset(NamedTuple):
    """Result of :func:`load_dataset`; unpacks as ``data, arrays = load_dataset(...)``."""

    data: Any                    # torch_geometric.data.Data (None if PyG is not installed)
    arrays: Dict[str, Any]       # plain numpy arrays, see load_dataset docstring
    dataset: Dataset             # the raw dataset the features were built from


def default_data_dir() -> Path:
    """``$DCSIM_DATA_DIR`` if set, else ``<repo>/data``."""
    env = os.environ.get("DCSIM_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parent.parent / "data"


def get_dataset(name_or_params: Union[str, Path, Dict[str, Any], SimConfig, Dataset],
                data_dir: Optional[Union[str, Path]] = None, cache: bool = True) -> Dataset:
    """Resolve a preset name, folder path, parameter dict, config or Dataset to a Dataset.

    Preset names are looked up in ``data_dir`` first; if missing (or generated
    with a different config) the preset is generated and, with ``cache=True``,
    saved there.
    """
    if isinstance(name_or_params, Dataset):
        return name_or_params
    if isinstance(name_or_params, SimConfig):
        return generate(name_or_params)
    if isinstance(name_or_params, dict):
        return generate(**name_or_params)
    name = str(name_or_params)
    as_path = Path(name)
    if (as_path / "config.yaml").exists():
        return load_saved(as_path)
    if name not in PRESETS:
        raise KeyError(f"{name!r} is neither a dataset folder nor a preset ({sorted(PRESETS)})")
    folder = Path(data_dir) if data_dir is not None else default_data_dir()
    folder = folder / name
    if (folder / "config.yaml").exists():
        ds = load_saved(folder)
        if ds.config == preset_config(name):
            return ds
        warnings.warn(f"{folder} was generated with a different config than preset {name!r}; regenerating")
    ds = generate(preset=name)
    if cache:
        save_dataset(ds, folder)
    return ds


# --------------------------------------------------------------------------- #
# aggregation to server / rack level
# --------------------------------------------------------------------------- #

def _membership(ds: Dataset, level: str) -> np.ndarray:
    """(n_chips, n_nodes) one-hot membership of chips in nodes of ``level``."""
    n = ds.n_chips
    if level == "chip":
        return np.eye(n)
    col = ds.chips["server_id" if level == "server" else "rack_id"].to_numpy()
    M = np.zeros((n, int(col.max()) + 1))
    M[np.arange(n), col] = 1.0
    return M


def _node_table(ds: Dataset, level: str):
    return {"chip": ds.chips, "server": ds.servers, "rack": ds.racks}[level]


def true_influence(ds: Dataset, level: str) -> np.ndarray:
    """True steady-state gain between nodes: mean temperature rise of node i per
    watt spread evenly over the chips of node j (K/W)."""
    M = _membership(ds, level)
    size = M.sum(axis=0)
    return (M.T @ ds.arrays["influence"] @ M) / size[:, None] / size[None, :]


# --------------------------------------------------------------------------- #
# graphs
# --------------------------------------------------------------------------- #

def build_graph(ds: Dataset, level: str = "chip", graph: str = "geometric", graph_seed: int = 0,
                true_k: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Edge list for one graph choice.

    Returns ``edge_index`` (2, E; row 0 source, row 1 target), ``edge_type``,
    ``edge_dist`` (m) and ``edge_weight``.

    * geometric: floor-plan adjacency, weight ``exp(-distance / 0.4 m)``.
    * true: the ``true_k`` strongest incoming entries of the true steady-state
      gain matrix per node (directed), weight = gain / largest kept gain.  Empty
      when all coupling is zero.
    * random: same number of edges and the same in-degree per node as the
      geometric graph, sources drawn at random; geometric weights shuffled.
    * none: no edges.
    """
    xyz = _node_table(ds, level)[["x", "y", "z"]].to_numpy(float)
    n = xyz.shape[0]
    geo_ei = ds.arrays[f"geo_{level}_edge_index"].astype(np.int64)
    geo_type = ds.arrays[f"geo_{level}_edge_type"].astype(np.int64)
    geo_dist = ds.arrays[f"geo_{level}_edge_dist"].astype(np.float32)
    geo_w = np.exp(-geo_dist / GEO_WEIGHT_LENGTH_M).astype(np.float32)

    if graph == "geometric":
        ei, et, w = geo_ei, geo_type, geo_w
    elif graph == "none":
        ei, et, w = np.zeros((2, 0), np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32)
    elif graph == "true":
        S = true_influence(ds, level).copy()
        np.fill_diagonal(S, 0.0)
        k = min(true_k if true_k is not None else TRUE_GRAPH_K[level], n - 1)
        src, dst, val = [], [], []
        for i in range(n):
            order = np.argsort(-S[i], kind="stable")[:k]
            order = order[S[i, order] > 0]
            src.extend(order.tolist())
            dst.extend([i] * order.size)
            val.extend(S[i, order].tolist())
        ei = np.array([src, dst], dtype=np.int64).reshape(2, -1)
        w = np.asarray(val, dtype=np.float32)
        if w.size:
            w = w / w.max()
        et = np.full(ei.shape[1], EDGE_TRUE, dtype=np.int64)
    elif graph == "random":
        rng = np.random.default_rng(np.random.SeedSequence([int(ds.config.seed), 99, int(graph_seed)]))
        dst = geo_ei[1].copy()
        src = np.empty_like(dst)
        for i in np.unique(dst):
            pos = np.flatnonzero(dst == i)
            candidates = np.delete(np.arange(n), i)
            src[pos] = rng.choice(candidates, size=pos.size, replace=pos.size > candidates.size)
        ei = np.stack([src, dst])
        w = rng.permutation(geo_w)
        et = np.full(ei.shape[1], EDGE_RANDOM, dtype=np.int64)
    else:
        raise ValueError(f"graph must be one of {GRAPHS}, got {graph!r}")

    dist = np.linalg.norm(xyz[ei[0]] - xyz[ei[1]], axis=1).astype(np.float32) if ei.shape[1] else np.zeros(0, np.float32)
    return dict(edge_index=ei, edge_type=et, edge_dist=dist, edge_weight=w.astype(np.float32))


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #

def _node_series(ds: Dataset, level: str) -> Dict[str, np.ndarray]:
    """Dynamic per-node series (K, n_nodes) at the requested level."""
    a = ds.arrays
    if level == "chip":
        out = dict(temp_obs=a["temp_obs"], temp_true=a["temp_true"], util=a["util"], power=a["power"],
                   throttle=a["throttle"].astype(np.float32))
        srv = ds.chips["server_id"].to_numpy()
        out["t_inlet"], out["t_outlet"] = a["t_inlet"][:, srv], a["t_outlet"][:, srv]
        return out
    M = _membership(ds, level).astype(np.float32)
    size = M.sum(axis=0)
    mean = lambda x: (x.astype(np.float32) @ M) / size
    out = dict(temp_obs=mean(a["temp_obs"]), temp_true=mean(a["temp_true"]), util=mean(a["util"]),
               power=a["power"] @ M, throttle=mean(a["throttle"]))
    if level == "server":
        out["t_inlet"], out["t_outlet"] = a["t_inlet"], a["t_outlet"]
    else:
        rack_of_server = ds.servers["rack_id"].to_numpy()
        Ms = np.zeros((ds.n_servers, ds.n_racks), np.float32)
        Ms[np.arange(ds.n_servers), rack_of_server] = 1.0
        out["t_inlet"] = (a["t_inlet"] @ Ms) / Ms.sum(axis=0)
        out["t_outlet"] = (a["t_outlet"] @ Ms) / Ms.sum(axis=0)
    return out


def _static_features(ds: Dataset, level: str):
    """Known (non-hidden) geometry, scaled to [0, 1]."""
    t = _node_table(ds, level)
    spec = ds.config.layout_spec
    cols, names = [], []
    if level == "chip":
        cols.append(t["slot"].to_numpy(float) / max(spec.chips_per_server - 1, 1))
        names.append("slot_frac")
    if level in ("chip", "server"):
        cols.append(t["level"].to_numpy(float) / max(spec.servers_per_rack - 1, 1))
        names.append("height_frac")
    cols.append(t["is_row_end"].to_numpy(float))
    names.append("is_row_end")
    return np.stack(cols, axis=1).astype(np.float32), names


def load_dataset(
    name_or_params: Union[str, Path, Dict[str, Any], SimConfig, Dataset] = "base",
    level: str = "chip",
    graph: str = "geometric",
    train_days: Optional[float] = None,
    horizon: int = 1,
    target: str = "delta_temp",
    *,
    history: int = 1,
    include_static: bool = True,
    include_global: bool = True,
    include_server_air: bool = False,
    known_future_load: bool = False,
    normalize: bool = False,
    graph_seed: int = 0,
    true_k: Optional[int] = None,
    data_dir: Optional[Union[str, Path]] = None,
    cache: bool = True,
) -> LoadedDataset:
    """Build a supervised next-step (or ``horizon``-step) prediction problem.

    Parameters
    ----------
    name_or_params : preset name ("base", ...), path of a saved dataset folder,
        dict of generator parameters, ``SimConfig`` or an in-memory ``Dataset``.
    level : "chip" | "server" | "rack".  Node granularity.  Server and rack
        nodes average their chips' temperature and utilization and sum power.
    graph : "geometric" | "true" | "random" | "none"; see :func:`build_graph`.
    train_days : use only the first ``train_days`` days for training (default:
        everything before the validation block).  Validation and test blocks
        never move, so training-size curves share one test set.
    horizon : predict this many steps (minutes at the default 60 s) ahead.
    target : "delta_temp" -> ``temp_obs[k+h] - temp_obs[k]``; "temp" ->
        ``temp_obs[k+h]``.
    history : number of consecutive samples of the dynamic features given per
        node (1 = current sample only; lag features get suffix ``_lag<j>``).
    include_static : append known geometry (slot / height / row-end).
    include_global : append supply temperature and calendar features.
    include_server_air : append the measured server inlet and outlet temperature
        (off by default: the inlet sensor reveals recirculation directly).
    known_future_load : for ``horizon > 1``, append the mean scheduled
        utilization over the prediction window.
    normalize : z-score ``X`` and ``Y`` with train-split statistics (the
        statistics are returned either way).

    Returns
    -------
    LoadedDataset(data, arrays, dataset)

    ``arrays`` (numpy):
        X (T, n_nodes, F) float32, Y (T, n_nodes) float32, Y_true (noise- and
        offset-free version of the target), feature_names, sample_index (tick of
        each sample), train_idx / val_idx / test_idx (indices into the first axis
        of X), edge_index, edge_type, edge_dist, edge_weight, pos (n_nodes, 3),
        x_mean, x_std (F,), y_mean, y_std (scalars), temp_now (T, n_nodes) and
        the global series time_s, hour_of_day, day_of_week, t_supply.

    ``data`` (torch_geometric ``Data``, node-major as PyG expects):
        x (n_nodes, T, F), y (n_nodes, T), edge_index, edge_attr (E, 2) =
        [edge type, distance], edge_weight (E,), pos, train_idx / val_idx /
        test_idx (indices into the time axis) and ``feature_names``.
        ``data.x[:, t]`` is the node-feature matrix of sample ``t``.
    """
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    if graph not in GRAPHS:
        raise ValueError(f"graph must be one of {GRAPHS}")
    horizon, history = int(horizon), int(history)
    if horizon < 1 or history < 1:
        raise ValueError("horizon and history must be >= 1")

    ds = get_dataset(name_or_params, data_dir=data_dir, cache=cache)
    cfg, a = ds.config, ds.arrays
    K = ds.n_steps
    series = _node_series(ds, level)
    n_nodes = series["temp_obs"].shape[1]

    first = history - 1
    ticks = np.arange(first, K - horizon)     # sample k predicts tick k + horizon
    T = ticks.size

    feats: List[np.ndarray] = []
    names: List[str] = []
    dyn = ["temp_obs", "util", "power", "throttle"] + (["t_inlet", "t_outlet"] if include_server_air else [])
    for lag in range(history):
        for name in dyn:
            feats.append(series[name][ticks - lag])
            names.append(name if lag == 0 else f"{name}_lag{lag}")
    if known_future_load and horizon > 1:
        csum = np.vstack([np.zeros((1, n_nodes), np.float64), np.cumsum(series["util"], axis=0, dtype=np.float64)])
        feats.append(((csum[ticks + horizon] - csum[ticks]) / horizon).astype(np.float32))
        names.append("util_future_mean")
    if include_global:
        hod = a["hour_of_day"][ticks].astype(np.float64)
        glob = {
            "t_supply": a["t_supply"][ticks],
            "hour_sin": np.sin(2 * np.pi * hod / 24.0),
            "hour_cos": np.cos(2 * np.pi * hod / 24.0),
            "is_weekday": (a["day_of_week"][ticks] < 5).astype(np.float32),
        }
        for name, v in glob.items():
            feats.append(np.broadcast_to(np.asarray(v, np.float32)[:, None], (T, n_nodes)))
            names.append(name)
    if include_static:
        stat, stat_names = _static_features(ds, level)
        for j, name in enumerate(stat_names):
            feats.append(np.broadcast_to(stat[None, :, j], (T, n_nodes)))
            names.append(name)
    X = np.stack(feats, axis=2).astype(np.float32)

    now, fut = series["temp_obs"][ticks], series["temp_obs"][ticks + horizon]
    now_true, fut_true = series["temp_true"][ticks], series["temp_true"][ticks + horizon]
    if target == "delta_temp":
        Y, Y_true = fut - now, fut_true - now_true
    else:
        Y, Y_true = fut, fut_true
    Y, Y_true = Y.astype(np.float32), Y_true.astype(np.float32)

    # chronological split on samples; a sample belongs to a block only if both
    # its input tick and its target tick fall inside the block
    def block(idx: np.ndarray) -> np.ndarray:
        lo, hi = int(idx[0]), int(idx[-1])
        return np.flatnonzero((ticks - first >= lo) & (ticks + horizon <= hi)).astype(np.int64)

    train_ticks = a["train_idx"]
    if train_days is not None:
        n_train = int(round(float(train_days) * cfg.ticks_per_day))
        if not 0 < n_train <= train_ticks.size:
            raise ValueError(f"train_days must be in (0, {train_ticks.size / cfg.ticks_per_day:g}]")
        train_ticks = train_ticks[:n_train]
    train_idx, val_idx, test_idx = block(train_ticks), block(a["val_idx"]), block(a["test_idx"])

    x_mean = X[train_idx].mean(axis=(0, 1))
    x_std = X[train_idx].std(axis=(0, 1))
    x_std = np.where(x_std < 1e-8, 1.0, x_std).astype(np.float32)
    y_mean = float(Y[train_idx].mean())
    y_std = float(Y[train_idx].std()) or 1.0
    if normalize:
        X = (X - x_mean) / x_std
        Y = (Y - y_mean) / y_std
        Y_true = (Y_true - y_mean) / y_std

    g = build_graph(ds, level=level, graph=graph, graph_seed=graph_seed, true_k=true_k)
    pos = np.array(_node_table(ds, level)[["x", "y", "z"]].to_numpy(np.float32), copy=True)

    arrays: Dict[str, Any] = dict(
        X=X, Y=Y, Y_true=Y_true, feature_names=list(names), sample_index=ticks,
        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
        edge_index=g["edge_index"], edge_type=g["edge_type"], edge_dist=g["edge_dist"],
        edge_weight=g["edge_weight"], pos=pos,
        x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std, normalized=bool(normalize),
        temp_now=now.astype(np.float32),
        time_s=a["time_s"][ticks], hour_of_day=a["hour_of_day"][ticks],
        day_of_week=a["day_of_week"][ticks], t_supply=a["t_supply"][ticks],
        level=level, graph=graph, horizon=horizon, target=target,
    )
    return LoadedDataset(data=_to_pyg(arrays), arrays=arrays, dataset=ds)


def _to_pyg(arrays: Dict[str, Any]):
    try:
        import torch
        from torch_geometric.data import Data
    except Exception:  # pragma: no cover - optional dependency
        warnings.warn("torch_geometric is not installed; LoadedDataset.data is None (numpy arrays are still returned)")
        return None
    X = torch.from_numpy(arrays["X"])            # (T, N, F), shares memory with the numpy array
    Y = torch.from_numpy(arrays["Y"])
    data = Data(
        x=X.permute(1, 0, 2),                    # (N, T, F) view
        y=Y.permute(1, 0),                       # (N, T) view
        edge_index=torch.from_numpy(arrays["edge_index"]).long(),
        edge_attr=torch.stack([torch.from_numpy(arrays["edge_type"]).float(),
                               torch.from_numpy(arrays["edge_dist"]).float()], dim=1),
        edge_weight=torch.from_numpy(arrays["edge_weight"]).float(),
        pos=torch.from_numpy(arrays["pos"]),
        train_idx=torch.from_numpy(arrays["train_idx"]),
        val_idx=torch.from_numpy(arrays["val_idx"]),
        test_idx=torch.from_numpy(arrays["test_idx"]),
    )
    data.num_nodes = arrays["X"].shape[1]
    data.feature_names = list(arrays["feature_names"])
    return data
