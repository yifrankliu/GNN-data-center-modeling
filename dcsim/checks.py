"""Sanity checks run on every dataset before it is saved (and again in tests).

Each check returns ``dict(name, status, detail)`` with status "pass", "fail"
or "skip".  ``runtime`` reports "warn" instead of "fail" because it depends on
the machine, not on the physics.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

TEMP_MIN_C = 15.0
TEMP_MAX_C = 105.0
RUNTIME_BUDGET_S = 30.0


def _result(name: str, ok: bool, detail: str, skip: bool = False, warn_only: bool = False) -> Dict[str, Any]:
    status = "skip" if skip else ("pass" if ok else ("warn" if warn_only else "fail"))
    return dict(name=name, status=status, detail=detail)


def run_checks(ds) -> List[Dict[str, Any]]:
    a, cfg = ds.arrays, ds.config
    out = []

    finite = all(np.isfinite(a[k]).all() for k in ("util", "power", "temp_true", "temp_obs", "t_inlet", "t_outlet",
                                                "t_rack", "t_cdu", "t_facility"))
    out.append(_result("finite", finite, "all time series are finite" if finite else "NaN or inf present"))

    lo = float(min(a["temp_true"].min(), a["temp_obs"].min()))
    hi = float(max(a["temp_true"].max(), a["temp_obs"].max()))
    out.append(_result("temperature_range", TEMP_MIN_C <= lo and hi <= TEMP_MAX_C,
                       f"chip temperatures span {lo:.1f} to {hi:.1f} C (allowed {TEMP_MIN_C:g}-{TEMP_MAX_C:g})"))

    u_ok = float(a["util"].min()) >= 0.0 and float(a["util"].max()) <= 1.0
    out.append(_result("utilization_range", u_ok, f"utilization in [{a['util'].min():.2f}, {a['util'].max():.2f}]"))

    # zero coupling -> the dynamics are structurally decoupled: with a diagonal
    # influence matrix (and per-chip throttling) no chip can see another's load
    off = a["influence"] - np.diag(np.diag(a["influence"]))
    max_off = float(np.abs(off).max())
    if cfg.loop_coupling == 0 and cfg.intra_server_coupling == 0:
        ok = (max_off == 0.0 and float(np.abs(a["loop_resistance"]).max()) == 0.0
              and float(np.abs(a["G_cond"]).max()) == 0.0)
        out.append(_result("decoupled_at_zero_coupling", ok,
                           f"max off-diagonal steady-state gain = {max_off:.3g} K/W"))
    else:
        out.append(_result("decoupled_at_zero_coupling", True, "coupling is non-zero", skip=True))

    R, C = ds.chips["R_k_per_w"].to_numpy(), ds.chips["C_j_per_k"].to_numpy()
    if cfg.heterogeneity == 0:
        ok = (np.ptp(R) == 0.0 and np.ptp(C) == 0.0 and np.ptp(ds.servers["coolant_flow_lpm"].to_numpy()) == 0.0
              and float(np.abs(ds.chips["sensor_offset_c"]).max()) == 0.0)
        out.append(_result("identical_chips_at_zero_heterogeneity", ok,
                           f"R range {np.ptp(R):.3g}, C range {np.ptp(C):.3g}"))
    else:
        out.append(_result("identical_chips_at_zero_heterogeneity", True, "heterogeneity is non-zero", skip=True))

    n = a["time_s"].size
    idx = np.concatenate([a["train_idx"], a["val_idx"], a["test_idx"]])
    chrono = (idx.size == np.unique(idx).size and (np.diff(idx) > 0).all() and idx.max() < n
              and a["train_idx"].size > 0 and a["test_idx"].size > 0)
    out.append(_result("chronological_split", bool(chrono),
                       f"train/val/test = {a['train_idx'].size}/{a['val_idx'].size}/{a['test_idx'].size} samples"))

    rt = ds.meta.get("generation_seconds")
    if rt is None or cfg.days > 14:
        out.append(_result("runtime", True, "not timed" if rt is None else f"{rt:.1f} s for {cfg.days:g} days", skip=True))
    else:
        out.append(_result("runtime", rt < RUNTIME_BUDGET_S, f"generated in {rt:.1f} s (budget {RUNTIME_BUDGET_S:g} s)",
                           warn_only=True))
    return out


def failed(checks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [c for c in checks if c["status"] == "fail"]
