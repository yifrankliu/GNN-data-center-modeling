"""``load_dataset``: turn a dataset into model-ready features, targets and a graph.

Sample ``k`` uses everything known at time ``t_k`` (sensor temperatures, the
load the scheduler has just applied, calendar, ambient temperature) to predict
the sensor temperature ``horizon`` steps later.
"""
from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Union

import numpy as np

from .config import PRESETS, SimConfig, preset_config
from .dataset import Dataset, load_saved, save_dataset
from .generator import generate

LEVELS = ("chip", "server", "rack", "cdu")
GRAPHS = ("hierarchy", "geometric", "true", "random", "none")
_LEVEL_COLUMN = {"server": "server_id", "rack": "rack_id", "cdu": "cdu_id"}
TARGETS = ("delta_temp", "temp")

EDGE_TRUE = 4
EDGE_RANDOM = 5
GEO_WEIGHT_LENGTH_M = 0.4   # geometric edge weight = exp(-distance / this)
TRUE_GRAPH_K = {"chip": 16, "server": 8, "rack": 3, "cdu": 1}  # strongest incoming true edges kept per node


class LoadedDataset(NamedTuple):
    """Result of :func:`load_dataset`; unpacks as ``data, arrays = load_dataset(...)``."""

    data: Any                    # torch_geometric.data.Data (None if PyG is not installed)
    arrays: Dict[str, Any]       # plain numpy arrays, see load_dataset docstring
    dataset: Dataset             # the raw dataset the features were built from


def default_data_dir() -> Path:
    """``$DCSIM_DATA_DIR`` if set, else ``<repo>/data``."""
    env = os.environ.get("DCSIM_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parent.parent / "data"


FROZEN_FILE = Path(__file__).with_name("frozen_datasets.json")   # preset name -> content hash


def fingerprint(ds: Dataset) -> str:
    """SHA-256 over every array at single precision.

    ``Dataset.content_hash`` is exact, and the saved ground-truth influence
    matrices (float64, from a matrix inverse) differ in the last bit between
    machines; the time series, graphs and split do not.  Rounding float64 to
    float32 first makes the fingerprint the same on every machine.
    """
    h = hashlib.sha256()
    for key in sorted(ds.arrays):
        a = np.ascontiguousarray(ds.arrays[key])
        if a.dtype == np.float64:
            a = a.astype(np.float32)
        h.update(key.encode() + str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def check_frozen(name: str, ds: Dataset) -> None:
    """Stop if a frozen preset's data differ from the fingerprint recorded in FROZEN_FILE."""
    frozen = json.loads(FROZEN_FILE.read_text()) if FROZEN_FILE.exists() else {}
    if name in frozen and fingerprint(ds) != frozen[name]:
        raise RuntimeError(
            f"dataset {name!r} does not match its frozen fingerprint "
            f"(expected {frozen[name][:12]}, got {fingerprint(ds)[:12]}). "
            f"The generator code or settings changed, or this machine computes it differently. "
            f"Use a shared copy of the data folder, or update {FROZEN_FILE.name} if the change is intended.")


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
            check_frozen(name, ds)
            return ds
        warnings.warn(f"{folder} was generated with a different config than preset {name!r}; regenerating")
    ds = generate(preset=name)
    check_frozen(name, ds)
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
    col = ds.chips[_LEVEL_COLUMN[level]].to_numpy()
    M = np.zeros((n, int(col.max()) + 1))
    M[np.arange(n), col] = 1.0
    return M


def _node_table(ds: Dataset, level: str):
    return {"chip": ds.chips, "server": ds.servers, "rack": ds.racks, "cdu": ds.cdus}[level]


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

    * hierarchy (chip level only): the plumbing.  Nodes are the chips followed
      by one node per rack, CDU and the facility loop; edges join neighbouring
      chips on a cold-plate line and every child to its parent, in both
      directions (types 0 chain_down, 1 chain_up, 2 up, 3 down).  Weight =
      1 / (number of edges of that type entering the target), so a parent
      receives the mean of its children.  Also returns ``pos`` for all nodes.
    * geometric: floor-plan adjacency, weight ``exp(-distance / 0.4 m)``.  In a
      liquid-cooled hall this is a control: proximity carries no heat.
    * true: the ``true_k`` strongest incoming entries of the true steady-state
      gain matrix per node (directed), weight = gain / largest kept gain.  Empty
      when all coupling is zero.
    * random: same number of edges and the same in-degree per node as the
      geometric graph, sources drawn at random; geometric weights shuffled.
    * none: no edges.
    """
    xyz = _node_table(ds, level)[["x", "y", "z"]].to_numpy(float)
    n = xyz.shape[0]
    if graph == "hierarchy":
        if level != "chip":
            raise ValueError('graph="hierarchy" needs level="chip"')
        mem = ds.arrays["loop_members"].astype(float)
        pos = np.vstack([xyz, (mem @ xyz) / mem.sum(axis=1, keepdims=True)])
        ei = ds.arrays["hier_edge_index"].astype(np.int64)
        et = ds.arrays["hier_edge_type"].astype(np.int64)
        key = ei[1] * 4 + et                       # (target, type)
        w = (1.0 / np.bincount(key)[key]).astype(np.float32)
        dist = np.linalg.norm(pos[ei[0]] - pos[ei[1]], axis=1).astype(np.float32)
        return dict(edge_index=ei, edge_type=et, edge_dist=dist, edge_weight=w, pos=pos.astype(np.float32))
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
    """Dynamic per-node series (K, n_nodes) at the requested level.

    ``t_rack`` / ``t_cdu`` are the loop temperatures of the rack and CDU the
    node belongs to (for a CDU node, ``t_rack`` is the mean over its racks).
    """
    a = ds.arrays
    table = _node_table(ds, level)
    if level == "chip":
        out = dict(temp_obs=a["temp_obs"], temp_true=a["temp_true"], util=a["util"], power=a["power"],
                   throttle=a["throttle"].astype(np.float32))
        srv = ds.chips["server_id"].to_numpy()
        out["t_inlet"], out["t_outlet"] = a["t_inlet"][:, srv], a["t_outlet"][:, srv]
    else:
        M = _membership(ds, level).astype(np.float32)
        size = M.sum(axis=0)
        mean = lambda x: (x.astype(np.float32) @ M) / size
        out = dict(temp_obs=mean(a["temp_obs"]), temp_true=mean(a["temp_true"]), util=mean(a["util"]),
                   power=a["power"] @ M, throttle=mean(a["throttle"]))
        if level == "server":
            out["t_inlet"], out["t_outlet"] = a["t_inlet"], a["t_outlet"]
        else:
            group = ds.servers[_LEVEL_COLUMN[level]].to_numpy()
            Ms = np.zeros((ds.n_servers, int(group.max()) + 1), np.float32)
            Ms[np.arange(ds.n_servers), group] = 1.0
            out["t_inlet"] = (a["t_inlet"] @ Ms) / Ms.sum(axis=0)
            out["t_outlet"] = (a["t_outlet"] @ Ms) / Ms.sum(axis=0)
    if level == "cdu":
        cdu_of_rack = ds.racks["cdu_id"].to_numpy()
        Mr = np.zeros((ds.n_racks, ds.n_cdus), np.float32)
        Mr[np.arange(ds.n_racks), cdu_of_rack] = 1.0
        out["t_rack"], out["t_cdu"] = (a["t_rack"] @ Mr) / Mr.sum(axis=0), a["t_cdu"]
    else:
        out["t_rack"] = a["t_rack"][:, table["rack_id"].to_numpy()]
        out["t_cdu"] = a["t_cdu"][:, table["cdu_id"].to_numpy()]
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
    if level != "cdu":
        cols.append(t["is_row_end"].to_numpy(float))
        names.append("is_row_end")
    if not cols:
        return np.zeros((len(t), 0), np.float32), names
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
    include_server_coolant: bool = False,
    include_loop_sensors: bool = False,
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
    level : "chip" | "server" | "rack" | "cdu".  Node granularity.  Server,
        rack and CDU nodes average their chips' temperature and utilization
        and sum power.
    graph : "hierarchy" | "geometric" | "true" | "random" | "none"; see
        :func:`build_graph`.  "hierarchy" (chip level only) appends one node per
        rack, CDU and the facility loop after the chips.  Their features are
        the mean of the chips below them, four one-hot columns ``is_chip`` /
        ``is_rack`` / ``is_cdu`` / ``is_facility`` are added for every node,
        their targets are 0, and ``node_mask`` marks the chip nodes: train and
        score on those only.
    train_days : use only the first ``train_days`` days for training (default:
        everything before the validation block).  Validation and test blocks
        never move, so training-size curves share one test set.
    horizon : predict this many steps (minutes at the default 60 s) ahead.
    target : "delta_temp" -> ``temp_obs[k+h] - temp_obs[k]``; "temp" ->
        ``temp_obs[k+h]``.
    history : number of consecutive samples of the dynamic features given per
        node (1 = current sample only; lag features get suffix ``_lag<j>``).
    include_static : append known geometry (slot / height / row-end).
    include_global : append ambient temperature and calendar features.
    include_server_coolant : append the server's coolant inlet and outlet
        temperature (off by default: they reveal the loop state directly).
    include_loop_sensors : append the rack and CDU loop temperatures of each
        node (``t_rack``, ``t_cdu``) and the facility water temperature
        (``t_facility``, global).  Off by default for the same reason.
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
        x_mean, x_std (F,), y_mean, y_std (scalars), temp_now (T, n_nodes),
        node_mask (n_nodes,) bool and node_level (n_nodes,) (all chips unless
        graph="hierarchy"), and the global series time_s, hour_of_day,
        day_of_week, t_ambient.

    ``data`` (torch_geometric ``Data``, node-major as PyG expects):
        x (n_nodes, T, F), y (n_nodes, T), edge_index, edge_attr (E, 2) =
        [edge type, distance], edge_weight (E,), pos, train_idx / val_idx /
        test_idx (indices into the time axis), node_mask, node_level and
        ``feature_names``.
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
    if graph == "hierarchy" and level != "chip":
        raise ValueError('graph="hierarchy" needs level="chip"')
    dyn = (["temp_obs", "util", "power", "throttle"] + (["t_inlet", "t_outlet"] if include_server_coolant else [])
           + (["t_rack", "t_cdu"] if include_loop_sensors else []))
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
            "t_ambient": a["t_ambient"][ticks],
            "hour_sin": np.sin(2 * np.pi * hod / 24.0),
            "hour_cos": np.cos(2 * np.pi * hod / 24.0),
            "is_weekday": (a["day_of_week"][ticks] < 5).astype(np.float32),
        }
        if include_loop_sensors:
            glob["t_facility"] = a["t_facility"][ticks]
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
    now = now.astype(np.float32)

    node_mask = np.ones(n_nodes, dtype=bool)
    node_level = np.full(n_nodes, LEVELS.index(level), dtype=np.int64)
    if graph == "hierarchy":  # append the loop nodes after the chips
        mem = a["loop_members"].astype(np.float32)
        mem = mem / mem.sum(axis=1, keepdims=True)
        X = np.concatenate([X, np.einsum("ln,tnf->tlf", mem, X)], axis=1)
        node_level = a["hier_node_level"].astype(np.int64)
        node_mask = node_level == 0
        onehot = (node_level[:, None] == np.arange(4)[None, :]).astype(np.float32)
        X = np.concatenate([X, np.broadcast_to(onehot[None], (T,) + onehot.shape)], axis=2)
        names += ["is_chip", "is_rack", "is_cdu", "is_facility"]
        pad = np.zeros((T, mem.shape[0]), np.float32)
        Y, Y_true, now = (np.concatenate([v, pad], axis=1) for v in (Y, Y_true, now))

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
    y_mean = float(Y[train_idx][:, node_mask].mean())
    y_std = float(Y[train_idx][:, node_mask].std()) or 1.0
    if normalize:
        X = (X - x_mean) / x_std
        Y = (Y - y_mean) / y_std
        Y_true = (Y_true - y_mean) / y_std

    g = build_graph(ds, level=level, graph=graph, graph_seed=graph_seed, true_k=true_k)
    pos = g["pos"] if "pos" in g else np.array(_node_table(ds, level)[["x", "y", "z"]].to_numpy(np.float32), copy=True)

    arrays: Dict[str, Any] = dict(
        X=X, Y=Y, Y_true=Y_true, feature_names=list(names), sample_index=ticks,
        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
        edge_index=g["edge_index"], edge_type=g["edge_type"], edge_dist=g["edge_dist"],
        edge_weight=g["edge_weight"], pos=pos,
        x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std, normalized=bool(normalize),
        temp_now=now, node_mask=node_mask, node_level=node_level,
        time_s=a["time_s"][ticks], hour_of_day=a["hour_of_day"][ticks],
        day_of_week=a["day_of_week"][ticks], t_ambient=a["t_ambient"][ticks],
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
    data.node_mask = torch.from_numpy(arrays["node_mask"])
    data.node_level = torch.from_numpy(arrays["node_level"])
    data.num_nodes = arrays["X"].shape[1]
    data.feature_names = list(arrays["feature_names"])
    return data
