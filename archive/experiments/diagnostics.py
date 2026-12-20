"""Why does a GCN with no edges beat per-node ridge when coupling is on?

    python -m experiments.diagnostics

Per-node ridge is refitted with a few extra own-node features, three seeds per
preset.  Results go to experiments/results/diagnostics.json and are quoted in
docs/results.md.

* hinge: piecewise-linear (dead-zone) functions of the ridge's own prediction.
  No neighbour information; tests whether the gap is a nonlinearity.
* calendar: hour-of-day x weekday dummies.
* room load: the room-mean utilization (a crude summary of everyone else).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import dcsim
from experiments.models import NodeRidge, TrainConfig, standardise

OUT = Path(__file__).resolve().parent / "results" / "diagnostics.json"
LAMBDAS = TrainConfig().ridge_lambdas
KNOTS = (0.1, 0.25, 0.5, 1.0)   # in units of the standardised target


def one(preset: str, seed: int) -> dict:
    cfg = dcsim.preset_config(preset)
    a = dcsim.load_dataset(dcsim.generate(cfg.with_(seed=cfg.seed + seed))).arrays
    z = standardise(a)
    tr, va, te = a["train_idx"], a["val_idx"], a["test_idx"]
    T, N, _ = z["X"].shape

    def rmse(X) -> float:
        r = NodeRidge().fit(X[tr], z["Y"][tr], X[va], z["Y"][va], LAMBDAS)
        return float(np.sqrt(np.mean((r.predict(X[te]) * a["y_std"] + a["y_mean"] - a["Y"][te]) ** 2)))

    X = z["X"]
    base = NodeRidge().fit(X[tr], z["Y"][tr], X[va], z["Y"][va], LAMBDAS)
    p = base.predict(X)
    hinge = np.stack([np.maximum(p - k, 0) for k in KNOTS] + [np.maximum(-p - k, 0) for k in KNOTS], axis=2)
    dummies = np.zeros((T, 48), np.float32)
    dummies[np.arange(T), a["hour_of_day"].astype(int) + 24 * (a["day_of_week"] < 5)] = 1.0
    room = a["X"][:, :, a["feature_names"].index("util")].mean(axis=1)
    room = ((room - room[tr].mean()) / room[tr].std()).astype(np.float32)
    wide = lambda g: np.broadcast_to(g[:, None, :], (T, N, g.shape[1]))
    return dict(
        preset=preset, seed=seed,
        ridge=rmse(X),
        ridge_hinge=rmse(np.concatenate([X, hinge.astype(np.float32)], axis=2)),
        ridge_calendar=rmse(np.concatenate([X, wide(dummies)], axis=2)),
        ridge_room_load=rmse(np.concatenate([X, wide(room[:, None])], axis=2)),
    )


def main() -> int:
    rows = [one(p, s) for p in ("coupling_zero", "base", "coupling_high") for s in (0, 1, 2)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1))
    print(f"{'preset':14s} {'ridge':>14s} {'+ hinge':>14s} {'+ calendar':>14s} {'+ room load':>14s}")
    for p in ("coupling_zero", "base", "coupling_high"):
        sub = [r for r in rows if r["preset"] == p]
        cell = lambda k: f"{np.mean([r[k] for r in sub]):.3f} ± {np.std([r[k] for r in sub], ddof=1):.3f}"
        print(f"{p:14s} {cell('ridge'):>14s} {cell('ridge_hinge'):>14s} {cell('ridge_calendar'):>14s} {cell('ridge_room_load'):>14s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
