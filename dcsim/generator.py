"""Top-level ``generate``: workload -> thermal simulation -> sensors -> Dataset."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from .checks import failed, run_checks
from .config import PRESETS, SimConfig, preset_config
from .dataset import Dataset, cast_for_storage
from .layout import LEVEL_CDU, LEVEL_FACILITY, LEVEL_RACK, build_cdu_table, build_tables, geometric_graphs, hierarchy_graph
from .thermal import ambient_temperature, build_hardware, build_state_space, observe, simulate_thermal
from .workload import simulate_workload, tick_clock


def git_commit() -> str:
    """Commit hash of the repository holding this package ("unknown" outside git)."""
    root = Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                             timeout=5, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                               capture_output=True, text=True, timeout=5, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def split_indices(cfg: SimConfig) -> Dict[str, np.ndarray]:
    """Chronological split: test = last ``test_days``, val = the ``val_days``
    before it, train = everything earlier."""
    n, per_day = cfg.n_ticks, cfg.ticks_per_day
    n_test = int(round(cfg.test_days * per_day))
    n_val = int(round(cfg.val_days * per_day))
    if n_test + n_val >= n:  # short runs (e.g. the app at 1-3 days): 70/15/15
        n_test = max(1, int(round(0.15 * n)))
        n_val = max(1, int(round(0.15 * n)))
    n_train = n - n_val - n_test
    return dict(train_idx=np.arange(0, n_train), val_idx=np.arange(n_train, n_train + n_val),
                test_idx=np.arange(n_train + n_val, n))


def resolve_config(config: Union[SimConfig, str, None] = None, **params: Any) -> SimConfig:
    preset = params.pop("preset", None)
    if isinstance(config, str):
        preset, config = config, None
    if config is not None:
        return config.with_(**params) if params else config
    if preset is not None:
        return preset_config(preset, **params)
    return SimConfig.from_dict(params)


def generate(config: Union[SimConfig, str, None] = None, *, strict: bool = True,
             util_override: Optional[np.ndarray] = None, **params: Any) -> Dataset:
    """Generate one dataset.

    ``generate()`` gives the base dataset; ``generate(heterogeneity=0, seed=1)``
    overrides parameters; ``generate(preset="coupling_high")`` (or
    ``generate("coupling_high")``) starts from a named preset.  Any field of
    :class:`dcsim.SimConfig` is accepted.

    strict : raise ``ValueError`` if a physical sanity check fails.  With
        ``strict=False`` the dataset is returned anyway and the results are in
        ``ds.meta["checks"]``.
    util_override : optional (burn_ticks + n_ticks, n_chips) utilization array
        replacing the scheduler output (used by the decoupling test).
    """
    cfg = resolve_config(config, **params)
    t_start = time.perf_counter()
    spec = cfg.layout_spec

    chips, servers, racks = build_tables(spec)
    geo = geometric_graphs(chips, servers, racks, spec)
    util_all, jobs = simulate_workload(cfg)
    if util_override is not None:
        util_override = np.asarray(util_override, dtype=np.float32)
        if util_override.shape != util_all.shape:
            raise ValueError(f"util_override must have shape {util_all.shape}")
        util_all = util_override
    time_all, hod_all, dow_all = tick_clock(cfg)
    ta_all = ambient_temperature(cfg, hod_all)

    hw = build_hardware(cfg, chips, servers, racks)
    ss = build_state_space(cfg, hw)
    sim = simulate_thermal(cfg, hw, ss, util_all, ta_all)
    b = cfg.burn_ticks
    temp_true = sim["temp"][b:]
    temp_obs = observe(cfg, hw, temp_true)
    hier = hierarchy_graph(chips, racks)
    loop = sim["loop"][b:]
    is_rack, is_cdu = hw.loop_level == LEVEL_RACK, hw.loop_level == LEVEL_CDU
    facility = int(np.flatnonzero(hw.loop_level == LEVEL_FACILITY)[0])

    chips = chips.assign(R_k_per_w=hw.R, C_j_per_k=hw.C, sensor_offset_c=hw.sensor_offset,
                         coolant_flow_lpm=hw.flow_lpm[hw.server_of])
    servers = servers.assign(coolant_flow_lpm=hw.flow_lpm)
    racks = racks.assign(n_chips=hw.loop_members[is_rack].sum(axis=1), loop_r_k_per_w=hw.loop_r[is_rack],
                         loop_tau_s=hw.loop_tau[is_rack])
    cdus = build_cdu_table(racks).assign(n_chips=hw.loop_members[is_cdu].sum(axis=1),
                                         loop_r_k_per_w=hw.loop_r[is_cdu], loop_tau_s=hw.loop_tau[is_cdu])

    arrays: Dict[str, np.ndarray] = dict(
        time_s=time_all[b:].astype(np.float64),
        hour_of_day=hod_all[b:],
        day_of_week=dow_all[b:].astype(np.int8),
        t_ambient=ta_all[b:],
        util=util_all[b:],
        power=sim["power"][b:],
        temp_true=temp_true,
        temp_obs=temp_obs,
        throttle=sim["throttle"][b:],
        t_rack=loop[:, is_rack],
        t_cdu=loop[:, is_cdu],
        t_facility=loop[:, facility],
        t_inlet=sim["t_inlet"][b:],
        t_outlet=sim["t_outlet"][b:],
        G_cond=hw.G,
        influence=ss.gain,
        loop_level=hw.loop_level,
        loop_parent=hw.loop_parent,
        loop_members=hw.loop_members,
        loop_resistance=hw.loop_r,
        loop_tau=hw.loop_tau,
        loop_influence=ss.loop_gain,
        hier_node_level=hier["node_level"],
        hier_edge_index=hier["edge_index"],
        hier_edge_type=hier["edge_type"],
    )
    for level, g in geo.items():
        arrays[f"geo_{level}_edge_index"] = g["edge_index"]
        arrays[f"geo_{level}_edge_type"] = g["edge_type"]
        arrays[f"geo_{level}_edge_dist"] = g["edge_dist"]
    arrays.update(split_indices(cfg))
    arrays = cast_for_storage(arrays)

    ds = Dataset(config=cfg, arrays=arrays, chips=chips, servers=servers, racks=racks, cdus=cdus, jobs=jobs)
    from . import __version__

    ds.meta = dict(
        dcsim_version=__version__,
        git_commit=git_commit(),
        seed=int(cfg.seed),
        preset=_matching_preset(cfg),
        generation_seconds=round(time.perf_counter() - t_start, 3),
        util_overridden=util_override is not None,
    )
    ds.meta["content_hash"] = ds.content_hash()
    ds.meta["checks"] = run_checks(ds)
    bad = failed(ds.meta["checks"])
    if strict and bad:
        raise ValueError("generated dataset failed sanity checks: "
                         + "; ".join(f"{c['name']}: {c['detail']}" for c in bad))
    return ds


def _matching_preset(cfg: SimConfig) -> Optional[str]:
    for name in PRESETS:
        if preset_config(name) == cfg:
            return name
    return None
