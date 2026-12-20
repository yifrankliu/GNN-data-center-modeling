"""Run the validation experiments.

    python -m experiments.run --exp coupling            # one experiment
    python -m experiments.run --exp all --workers 4     # everything (about half an hour on 4 cores)
    python -m experiments.report                        # tables + plots -> docs/

Each run (dataset x loader settings x model x seed) is stored as one JSON line
in experiments/results/runs.jsonl, keyed by its specification and the content
hash of the dataset, so finished runs are reused and a change to the generator
invalidates exactly the runs it affects.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "runs.jsonl"
SEEDS = (0, 1, 2)
MODELS = ("ridge", "mlp", "gcn")


# --------------------------------------------------------------------------- #
# specifications
# --------------------------------------------------------------------------- #

def spec(exp: str, label: str, preset: str, seed: int, model: str, *, overrides: Optional[Dict] = None,
         transfer: Optional[List[str]] = None, **loader) -> Dict[str, Any]:
    loader = {"level": "chip", "graph": "geometric", "train_days": None, "history": 1, "horizon": 1, **loader}
    return dict(exp=exp, label=label, preset=preset, overrides=overrides or {}, seed=seed, model=model,
                loader=loader, transfer=transfer or [])


def experiment_specs(exp: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if exp == "coupling":
        for preset in ("coupling_zero", "coupling_low", "base", "coupling_high"):
            for s in SEEDS:
                for m in MODELS:
                    out.append(spec(exp, preset, preset, s, m))
                out.append(spec(exp, preset, preset, s, "gcn", graph="none"))  # same network, no message passing
    elif exp == "hetero":
        for preset in ("hetero_zero", "base", "hetero_high"):
            for s in SEEDS:
                for m in MODELS:
                    out.append(spec(exp, preset, preset, s, m))
                out.append(spec(exp, preset, preset, s, "gcn", graph="none"))
    elif exp == "graph":
        for graph in ("geometric", "true", "random", "none"):
            for s in SEEDS:
                out.append(spec(exp, graph, "base", s, "gcn", graph=graph))
    elif exp == "scheduler":
        for policy in ("random", "pack"):
            for s in SEEDS:
                ov = {"scheduler_policy": policy}
                for m in ("ridge", "mlp"):
                    out.append(spec(exp, policy, "coupling_zero", s, m, overrides=ov))
                for graph in ("geometric", "none"):
                    out.append(spec(exp, policy, "coupling_zero", s, "gcn", overrides=ov, graph=graph))
    elif exp == "scheduler_het0":  # same question without the heterogeneity handicap
        for policy in ("random", "pack"):
            for s in SEEDS:
                ov = {"scheduler_policy": policy, "heterogeneity": 0.0}
                out.append(spec(exp, policy, "coupling_zero", s, "ridge", overrides=ov))
                for graph in ("geometric", "none"):
                    out.append(spec(exp, policy, "coupling_zero", s, "gcn", overrides=ov, graph=graph))
    elif exp == "hybrid":
        for preset in ("coupling_zero", "coupling_low", "base", "coupling_high", "hetero_zero", "hetero_high"):
            for s in SEEDS:
                for m in ("ridge", "gcn", "hybrid"):
                    out.append(spec(exp, preset, preset, s, m))
    elif exp == "train_size":
        for days in (1, 3, 7, 10):
            for s in SEEDS:
                for m in MODELS:
                    out.append(spec(exp, str(days), "base", s, m, train_days=days))
    elif exp == "granularity":
        for level in ("chip", "server", "rack"):
            for s in SEEDS:
                for m in MODELS:
                    out.append(spec(exp, level, "base", s, m, level=level))
    elif exp == "transfer":
        for s in SEEDS:
            for graph in ("geometric", "none"):
                out.append(spec(exp, "base", "base", s, "gcn", graph=graph, transfer=["layout_b", "layout_c"]))
            for target in ("layout_b", "layout_c"):
                for m, graph in (("gcn", "geometric"), ("ridge", "geometric")):
                    out.append(spec(exp, target, target, s, m, graph=graph))
    elif exp == "coupling_split":  # which of the two coupling knobs carries the effect?
        for label, ov in (("recirculation only", {"intra_server_coupling": 0.0}),
                          ("intra-server only", {"recirculation_scale": 0.0})):
            for s in SEEDS:
                out.append(spec(exp, label, "base", s, "ridge", overrides=ov))
                for graph in ("none", "geometric"):
                    out.append(spec(exp, label, "base", s, "gcn", overrides=ov, graph=graph))
        for s in SEEDS:
            out.append(spec(exp, "both (base)", "base", s, "ridge"))
            for graph in ("none", "geometric"):
                out.append(spec(exp, "both (base)", "base", s, "gcn", graph=graph))
    elif exp == "transfer_nostatic":  # is the layout-C failure caused by the position features?
        for s in SEEDS:
            out.append(spec(exp, "base", "base", s, "gcn", transfer=["layout_b", "layout_c"], include_static=False))
    elif exp == "history":
        for preset in ("coupling_zero", "base", "coupling_high"):
            for hist in (1, 2, 3):
                for s in SEEDS:
                    for m in MODELS:
                        out.append(spec(exp, f"{preset}/h{hist}", preset, s, m, history=hist))
    else:
        raise ValueError(exp)
    return out


EXPERIMENTS = ("coupling", "hetero", "graph", "scheduler", "scheduler_het0", "hybrid", "train_size",
               "granularity", "transfer", "transfer_nostatic", "coupling_split", "history")


# --------------------------------------------------------------------------- #
# execution
# --------------------------------------------------------------------------- #

def run_identity(s: Dict[str, Any]) -> str:
    """What defines a run, apart from the dataset contents (exp/label are just tags)."""
    core = {k: s[k] for k in ("preset", "overrides", "seed", "model", "loader", "transfer")}
    return json.dumps(core, sort_keys=True)


@lru_cache(maxsize=3)
def _dataset(preset: str, overrides_json: str, seed: int):
    import dcsim

    cfg = dcsim.preset_config(preset, **json.loads(overrides_json))
    return dcsim.generate(cfg.with_(seed=cfg.seed + seed))


@lru_cache(maxsize=2)
def _loaded(preset: str, overrides_json: str, seed: int, loader_json: str):
    import dcsim

    return dcsim.load_dataset(_dataset(preset, overrides_json, seed), **json.loads(loader_json))


def run_key(s: Dict[str, Any], content_hash: str) -> str:
    return hashlib.sha1((run_identity(s) + content_hash).encode()).hexdigest()[:16]


def run_group(args) -> List[Dict[str, Any]]:
    """Worker: all runs that share one dataset and loader setting."""
    specs, done = args
    import torch

    torch.set_num_threads(1)
    from experiments.models import dense_adjacency, fit_predict, metrics, predict_torch

    rows = []
    s0 = specs[0]
    ov = json.dumps(s0["overrides"], sort_keys=True)
    ld = _loaded(s0["preset"], ov, s0["seed"], json.dumps(s0["loader"], sort_keys=True))
    ds, arrays = ld.dataset, ld.arrays
    chash = ds.meta["content_hash"]
    for s in specs:
        key = run_key(s, chash)
        if key in done:
            continue
        need_model = bool(s["transfer"])
        result = fit_predict(s["model"], arrays, seed=s["seed"], return_model=need_model)
        pred, info = result[0], result[1]
        row = dict(key=key, identity=run_identity(s), content_hash=chash, **{k: s[k] for k in s},
                   test_on=s["preset"], n_nodes=int(arrays["X"].shape[1]), n_train=int(arrays["train_idx"].size),
                   sensor_noise=float(ds.config.sensor_noise), **metrics(pred, arrays), **info)
        rows.append(row)
        for target in s["transfer"]:  # zero-shot: same weights, target layout's graph, source normalisation
            tl = _loaded(target, "{}", s["seed"], json.dumps(s["loader"], sort_keys=True))
            ta = tl.arrays
            Xz = ((ta["X"][ta["test_idx"]] - arrays["x_mean"]) / arrays["x_std"]).astype(np.float32)
            A = dense_adjacency(ta["edge_index"], ta["edge_weight"], ta["X"].shape[1])
            model = result[2]
            tp = predict_torch(model, lambda x: model(x, A), Xz).numpy() * float(arrays["y_std"]) + float(arrays["y_mean"])
            rows.append(dict(row, key=key + "-" + target, test_on=target, n_nodes=int(ta["X"].shape[1]),
                             **metrics(tp, ta)))
    return rows


def load_results() -> List[Dict[str, Any]]:
    if not RESULTS.exists():
        return []
    with open(RESULTS) as f:
        return [json.loads(line) for line in f if line.strip()]


def current_rows(specs: Iterable[Dict[str, Any]], rows: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Stored rows matching ``specs`` (latest dataset version per run), tagged with the spec's exp/label."""
    rows = load_results() if rows is None else rows
    latest: Dict[tuple, Dict[str, Any]] = {}
    for r in rows:
        latest[(r["identity"], r["test_on"])] = r      # later lines win
    out = []
    for s in specs:
        ident = run_identity(s)
        for target in [s["preset"]] + list(s["transfer"]):
            r = latest.get((ident, target))
            if r is not None:
                out.append(dict(r, exp=s["exp"], label=s["label"]))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", default=["all"], choices=EXPERIMENTS + ("all",))
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--force", action="store_true", help="re-run even if a result is stored")
    args = ap.parse_args(argv)
    exps = EXPERIMENTS if "all" in args.exp else args.exp

    specs = [s for e in exps for s in experiment_specs(e)]
    unique: Dict[str, Dict[str, Any]] = {}
    for s in specs:
        unique.setdefault(run_identity(s), s)
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for s in unique.values():
        g = json.dumps([s["preset"], s["overrides"], s["seed"], s["loader"]], sort_keys=True)
        groups.setdefault(g, []).append(s)
    done = set() if args.force else {r["key"] for r in load_results()}
    print(f"{len(unique)} distinct runs in {len(groups)} dataset groups; {len(done)} results already stored")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n_new = 0
    ctx = get_context("spawn")
    with ctx.Pool(args.workers) as pool, open(RESULTS, "a") as f:
        # largest groups first so the pool stays busy
        work = sorted(groups.values(), key=len, reverse=True)
        for i, rows in enumerate(pool.imap_unordered(run_group, [(g, done) for g in work]), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
                n_new += 1
            f.flush()
            if rows:
                r = rows[0]
                print(f"[{i}/{len(work)}] {r['preset']} seed {r['seed']} {r['loader']['graph']}/{r['loader']['level']}: "
                      + ", ".join(f"{x['model']}{'->' + x['test_on'] if x['test_on'] != x['preset'] else ''} {x['rmse']:.3f}"
                                  for x in rows) + f"  ({time.perf_counter() - t0:.0f} s)", flush=True)
    print(f"{n_new} new runs in {time.perf_counter() - t0:.0f} s -> {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
