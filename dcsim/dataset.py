"""The in-memory dataset and its on-disk folder format.

A saved dataset is a folder::

    <name>/
      data.npz       compressed arrays: time series, graphs, splits
      chips.csv      static chip table incl. hidden ground truth (R, C, sensor offset)
      servers.csv    static server table incl. hidden coolant flow
      racks.csv      static rack table incl. its CDU and hidden loop resistance
      cdus.csv       static CDU table incl. hidden loop resistance
      jobs.csv       job table
      edges.csv      geometric chip adjacency (source, target, type, distance)
      config.yaml    full config, seed, git commit, check results, content hash
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import pandas as pd
import yaml

from .config import SimConfig
from .layout import EDGE_TYPE_NAMES

FORMAT_VERSION = 1

# (name, description) of every array in data.npz
ARRAY_DOC = {
    "time_s": "(K,) seconds since dataset start; sample k is the state at the start of tick k",
    "hour_of_day": "(K,) local hour in [0, 24)",
    "day_of_week": "(K,) 0 = Monday ... 6 = Sunday",
    "t_ambient": "(K,) outdoor wet-bulb temperature seen by the cooling tower, deg C",
    "util": "(K, N) chip utilization in [0, 1] applied during tick k",
    "power": "(K, N) chip power at the start of tick k, W (after throttling)",
    "temp_true": "(K, N) true chip temperature at the start of tick k, deg C",
    "temp_obs": "(K, N) sensor reading = true + fixed offset + noise, deg C",
    "throttle": "(K, N) bool, chip is throttled at the start of tick k",
    "t_rack": "(K, R) rack-loop temperature = coolant inlet of every server in the rack, deg C",
    "t_cdu": "(K, n_cdu) CDU secondary supply temperature, deg C",
    "t_facility": "(K,) facility water temperature leaving the cooling tower, deg C",
    "t_inlet": "(K, S) server coolant inlet temperature (= its rack loop), deg C",
    "t_outlet": "(K, S) server coolant outlet temperature, deg C",
    "G_cond": "(N, N) true effective chip-chip conductance (intra_server_coupling applied), W/K",
    "influence": "(N, N) true steady-state gain dT_i/dP_j, K/W (all coupling paths combined)",
    "loop_level": "(L,) level of each cooling loop: 1 rack, 2 CDU, 3 facility; loops are ordered racks, CDUs, facility",
    "loop_parent": "(L,) index of the parent loop, -1 for the facility loop",
    "loop_members": "(L, N) bool, chip sits below the loop",
    "loop_resistance": "(L,) true effective approach resistance (couplings applied), K/W",
    "loop_tau": "(L,) loop lag, s",
    "loop_influence": "(L, N) true steady-state gain dtheta_n/dP_j, K/W",
    "hier_node_level": "(N + L,) hierarchy-graph node level: 0 chip, 1 rack, 2 CDU, 3 facility (chips first, then loops)",
    "hier_edge_index": "(2, E_h) hierarchy graph, row 0 = source, row 1 = target",
    "hier_edge_type": "(E_h,) 0 chain_down, 1 chain_up, 2 up (child -> parent), 3 down (parent -> child)",
    "geo_cdu_edge_index": "(2, E_c) CDU adjacency (neighbours in id order)",
    "geo_cdu_edge_type": "(E_c,)",
    "geo_cdu_edge_dist": "(E_c,)",
    "geo_chip_edge_index": "(2, E) geometric chip adjacency, row 0 = source, row 1 = target",
    "geo_chip_edge_type": "(E,) 0 same_server, 1 vertical, 2 lateral, 3 cross_aisle",
    "geo_chip_edge_dist": "(E,) Euclidean distance between the two chips, m",
    "geo_server_edge_index": "(2, E_s) geometric server adjacency",
    "geo_server_edge_type": "(E_s,)",
    "geo_server_edge_dist": "(E_s,)",
    "geo_rack_edge_index": "(2, E_r) geometric rack adjacency",
    "geo_rack_edge_type": "(E_r,)",
    "geo_rack_edge_dist": "(E_r,)",
    "train_idx": "(n_train,) chronological sample indices",
    "val_idx": "(n_val,)",
    "test_idx": "(n_test,)",
}

_FLOAT32 = {"util", "power", "temp_true", "temp_obs", "t_inlet", "t_outlet", "t_ambient", "t_rack", "t_cdu",
            "t_facility", "hour_of_day"}


@dataclass
class Dataset:
    config: SimConfig
    arrays: Dict[str, np.ndarray]
    chips: pd.DataFrame
    servers: pd.DataFrame
    racks: pd.DataFrame
    cdus: pd.DataFrame
    jobs: pd.DataFrame
    meta: Dict[str, Any] = field(default_factory=dict)

    def __getattr__(self, name: str) -> np.ndarray:
        arrays = self.__dict__.get("arrays")
        if arrays is not None and name in arrays:
            return arrays[name]
        raise AttributeError(name)

    def __dir__(self):
        return sorted(set(list(super().__dir__()) + list(self.arrays)))

    # sizes ------------------------------------------------------------------
    @property
    def n_steps(self) -> int:
        return int(self.arrays["time_s"].size)

    @property
    def n_chips(self) -> int:
        return len(self.chips)

    @property
    def n_servers(self) -> int:
        return len(self.servers)

    @property
    def n_racks(self) -> int:
        return len(self.racks)

    @property
    def n_cdus(self) -> int:
        return len(self.cdus)

    @property
    def seed(self) -> int:
        return self.config.seed

    @property
    def edges(self) -> pd.DataFrame:
        ei = self.arrays["geo_chip_edge_index"]
        et = self.arrays["geo_chip_edge_type"]
        return pd.DataFrame(
            dict(source=ei[0], target=ei[1], edge_type=et,
                 edge_type_name=[EDGE_TYPE_NAMES[int(t)] for t in et],
                 distance_m=self.arrays["geo_chip_edge_dist"])
        )

    def content_hash(self) -> str:
        """SHA-256 over every array; identical for identical seed + config."""
        h = hashlib.sha256()
        for name in sorted(self.arrays):
            a = np.ascontiguousarray(self.arrays[name])
            h.update(name.encode())
            h.update(str(a.dtype).encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
        return h.hexdigest()

    def summary(self) -> str:
        c = self.config
        t = self.arrays["temp_true"]
        return (
            f"layout {c.layout}: {self.n_cdus} CDUs, {self.n_racks} racks, {self.n_servers} servers, "
            f"{self.n_chips} chips | "
            f"{self.n_steps} samples ({c.days:g} d @ {c.save_every_s:g} s) | seed {c.seed} | "
            f"util mean {self.arrays['util'].mean():.2f} | temp {t.min():.1f}-{t.max():.1f} C "
            f"(mean {t.mean():.1f}) | throttled {100 * self.arrays['throttle'].mean():.2f} % | "
            f"{len(self.jobs)} jobs"
        )

    def save(self, path: Union[str, Path], force: bool = False) -> Path:
        return save_dataset(self, path, force=force)


def cast_for_storage(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    out = {}
    for k, v in arrays.items():
        out[k] = v.astype(np.float32) if k in _FLOAT32 else v
    return out


def save_dataset(ds: Dataset, path: Union[str, Path], force: bool = False) -> Path:
    """Write ``ds`` to folder ``path``.  The physical checks are run first and a
    failing dataset is refused unless ``force=True``."""
    from .checks import run_checks  # local import: checks imports Dataset

    checks = run_checks(ds)
    failed = [c for c in checks if c["status"] == "fail"]
    if failed and not force:
        msgs = "; ".join(f"{c['name']}: {c['detail']}" for c in failed)
        raise ValueError(f"dataset failed checks, not saved (use force=True to override): {msgs}")

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "data.npz", **ds.arrays)
    ds.chips.to_csv(path / "chips.csv", index=False)
    ds.servers.to_csv(path / "servers.csv", index=False)
    ds.racks.to_csv(path / "racks.csv", index=False)
    ds.cdus.to_csv(path / "cdus.csv", index=False)
    ds.jobs.to_csv(path / "jobs.csv", index=False)
    ds.edges.to_csv(path / "edges.csv", index=False)
    meta = dict(ds.meta)
    meta["checks"] = checks
    doc = {
        "format_version": FORMAT_VERSION,
        "seed": int(ds.config.seed),
        "config": ds.config.to_dict(),
        "meta": meta,
        "arrays": {k: ARRAY_DOC.get(k, "") for k in sorted(ds.arrays)},
    }
    with open(path / "config.yaml", "w") as f:
        yaml.safe_dump(_plain(doc), f, sort_keys=False)
    return path


def load_saved(path: Union[str, Path]) -> Dataset:
    """Load a dataset folder written by :func:`save_dataset`."""
    path = Path(path)
    with open(path / "config.yaml") as f:
        doc = yaml.safe_load(f)
    config = SimConfig.from_dict(doc["config"])
    with np.load(path / "data.npz") as z:
        arrays = {k: z[k] for k in z.files}
    jobs = pd.read_csv(path / "jobs.csv", dtype={"chips": str})
    return Dataset(
        config=config,
        arrays=arrays,
        chips=pd.read_csv(path / "chips.csv"),
        servers=pd.read_csv(path / "servers.csv"),
        racks=pd.read_csv(path / "racks.csv"),
        cdus=pd.read_csv(path / "cdus.csv"),
        jobs=jobs,
        meta=doc.get("meta", {}),
    )


def _plain(obj: Any) -> Any:
    """Convert numpy scalars / tuples so yaml.safe_dump accepts the structure."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj
