"""Run the experiments behind the report and save one row per result.

    python experiments/run.py              # everything, 3 seeds, seed by seed
    python experiments/run.py --seeds 2
    python experiments/run.py --only graph # one experiment (graph, size or transfer)
    python experiments/run.py --list       # show the plan and what is already done
    python experiments/run.py --quick      # two-epoch smoke test into results_quick/

Three experiments, all on the frozen datasets (dcsim/frozen_datasets.json):

  graph     the same network on different graphs and depths, and the baselines
            (default hall, 10 training days)
  size      test error against the number of training days (1, 3, 7, 10)
  transfer  models trained on the default hall scored on the two other halls,
            next to the same models trained on those halls

Every finished run is appended to ``<out>/runs.csv`` straight away, and a run
that is already there is skipped, so the script can be stopped and started
again at any point (an interrupted run starts over; none takes more than a few
minutes).  The trained weights of every neural model are saved next to it in
``<out>/weights/``.  Seeds are the outer loop: after the first pass there is a
complete set of results, and later seeds only add error bars.
``experiments/figures.py`` turns the file into figures and tables.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import dcsim  # noqa: E402
from dcsim.loader import FROZEN_FILE, fingerprint  # noqa: E402
from models import HORIZON, TrainConfig, predict, prepare, run_model, score  # noqa: E402

SOURCE = "base"                      # the default hall
TARGETS = ("layout_b", "layout_c")   # halls the transfer experiment moves to
FULL_DAYS = 10
SIZES = (1, 3, 7)                    # training days below the full 10
EPOCH_SAMPLES = 14400                # one "epoch" = as many samples as 10 training days, whatever the training size

# One budget for every neural model: 60 epochs of Adam (batch 128) with a cosine
# learning-rate decay, best validation epoch kept.  Learning rates were picked on
# validation error in preliminary runs; nothing here was tuned on the test days.
COMMON = dict(batch_size=128, max_epochs=60, patience=15, schedule="cosine", epoch_samples=EPOCH_SAMPLES,
              weight_decay=1e-5, hidden=32)
LEARNING_RATE = {"flat_mlp": 3e-3, "agg_mlp": 1e-2, "typed_gcn": 5e-3, "updown": 5e-3}   # experiments/learning_rates.csv
QUICK = dict(max_epochs=2, patience=2, epoch_samples=2880)

FIELDS = ["seed", "experiment", "label", "model", "graph", "layers", "typed", "down", "train_on", "train_days",
          "test_on", "rmse", "mae", "rmse_persistence", "val_rmse", "epochs", "n_params", "seconds", "key"]


@dataclass(frozen=True)
class Job:
    experiment: str                  # which experiment it was planned for (a run can serve several)
    label: str                       # short name used in figures and tables
    model: str
    graph: str = ""                  # typed_gcn only
    layers: int = 0                  # typed_gcn only
    typed: bool = True               # typed_gcn only
    down: bool = True                # updown only
    train_on: str = SOURCE
    train_days: int = FULL_DAYS
    transfer_to: Tuple[str, ...] = field(default=(), compare=False)
    seeded: bool = field(default=True, compare=False)   # False: deterministic, run once

    @property
    def key(self) -> str:
        return "|".join(str(v) for v in (self.model, self.graph, self.layers, int(self.typed), int(self.down),
                                         self.train_on, self.train_days))


def gcn(experiment: str, label: str, graph: str = "hierarchy", layers: int = 4, **kw) -> Job:
    return Job(experiment, label, "typed_gcn", graph=graph, layers=layers, **kw)


# Labels are shared with experiments/figures.py.
MAIN = "GCN, plumbing graph"
GRAPH_JOBS: List[Job] = [
    Job("graph", "No change", "persistence", seeded=False),
    Job("graph", "Per-chip ridge", "ridge", seeded=False),
    gcn("graph", MAIN, transfer_to=TARGETS),
    Job("graph", "Flat MLP", "flat_mlp"),
    Job("graph", "Hand-built MLP", "agg_mlp", transfer_to=TARGETS),
    gcn("graph", "GCN, no edges", graph="none"),
    gcn("graph", "GCN, random graph", graph="random"),
    gcn("graph", "GCN, floor-plan graph", graph="geometric"),
    gcn("graph", "GCN, true-influence graph", graph="true"),
    gcn("graph", "GCN, plumbing, 2 layers", layers=2),
    gcn("graph", "GCN, plumbing, 6 layers", layers=6),
    gcn("graph", "GCN, plumbing, one edge type", typed=False),
    Job("graph", "Up-down sweep", "updown", transfer_to=TARGETS),
    Job("graph", "Upward sweep only", "updown", down=False),
]
SIZE_MODELS = [("Per-chip ridge", "ridge", {}), ("Flat MLP", "flat_mlp", {}), ("Hand-built MLP", "agg_mlp", {}),
               (MAIN, "typed_gcn", dict(graph="hierarchy", layers=4))]
SIZE_JOBS: List[Job] = [Job("size", label, model, train_days=d, seeded=model != "ridge", **opts)
                        for d in SIZES for label, model, opts in SIZE_MODELS]
TRANSFER_JOBS: List[Job] = [job for hall in TARGETS for job in (
    Job("transfer", "No change", "persistence", train_on=hall, seeded=False),
    gcn("transfer", MAIN, train_on=hall),
    Job("transfer", "Hand-built MLP", "agg_mlp", train_on=hall),
)]
EXPERIMENTS = {"graph": GRAPH_JOBS, "size": SIZE_JOBS, "transfer": TRANSFER_JOBS}


def plan(seed: int, only: Optional[List[str]] = None) -> List[Job]:
    jobs = [j for name, group in EXPERIMENTS.items() if not only or name in only for j in group]
    return [j for j in jobs if j.seeded or seed == 0]


def train_config(job: Job, seed: int, quick: bool) -> TrainConfig:
    kw = dict(COMMON, lr=LEARNING_RATE.get(job.model, 1e-3), seed=seed, layers=job.layers or 4)
    if quick:
        kw.update(QUICK)
    return TrainConfig(**kw)


def options(job: Job, seed: int) -> Dict:
    if job.model == "typed_gcn":
        return dict(graph=job.graph, typed=job.typed, graph_seed=seed)
    if job.model == "updown":
        return dict(down=job.down)
    return {}


def moved_prediction(job: Job, model, other) -> np.ndarray:
    """Predictions of a model trained on one hall for another hall (weights untouched)."""
    if job.model in ("typed_gcn", "updown"):
        keep, model.graph = model.graph, other.graph("hierarchy")
        pred = predict(model, other)
        model.graph = keep
    elif job.model == "agg_mlp":
        keep, model.agg = model.agg, other.aggregators()
        pred = predict(model, other)
        model.agg = keep
    else:
        raise ValueError(f"{job.model} cannot be moved to another hall")
    return pred


class Data:
    """Prepared datasets, built when first needed.

    The default hall's full training set stays in memory; any other dataset
    (a training-size variant, another hall) takes one slot that is reused, so
    the script needs about 2 GB of memory whatever the plan.
    """

    def __init__(self):
        self._source = None
        self._slot: Tuple[Optional[tuple], object] = (None, None)

    def _other(self, key: tuple, build):
        if self._slot[0] != key:
            self._slot = (None, None)              # free the previous one before building the next
            gc.collect()
            self._slot = (key, build())
        return self._slot[1]

    def train(self, hall: str, days: int):
        if (hall, days) == (SOURCE, FULL_DAYS):
            if self._source is None:
                self._source = prepare(SOURCE)
            return self._source
        return self._other(("train", hall, days),
                           lambda: prepare(hall, train_days=None if days == FULL_DAYS else days))

    def moved(self, hall: str):
        """``hall`` scaled with the default hall's feature statistics, for a model trained there."""
        stats = self.train(SOURCE, FULL_DAYS).stats
        return self._other(("moved", hall), lambda: prepare(hall, stats=stats))


def weights_path(out: Path, job: Job, seed: int) -> Path:
    """Where a trained model's weights go.  To use them again:
    ``model = models.build_model(job.model, prep, train_config(job, seed, False), **options(job, seed))``
    then ``model.load_state_dict(torch.load(path))``."""
    return out / "weights" / (job.key.replace("||", "|-|").replace("|", "_") + f"_seed{seed}.pt")


def row(job: Job, seed: int, test_on: str, r: Dict) -> Dict:
    out = dict(seed=seed, experiment=job.experiment, label=job.label, model=job.model, graph=job.graph,
               layers=job.layers, typed=int(job.typed), down=int(job.down), train_on=job.train_on,
               train_days=job.train_days, test_on=test_on, key=job.key)
    for k in ("rmse", "mae", "rmse_persistence", "val_rmse", "epochs", "n_params", "seconds"):
        v = r.get(k, "")
        out[k] = round(v, 5) if isinstance(v, float) else v
    return out


def read_done(path: Path) -> set:
    if not path.exists():
        return set()
    with path.open(newline="") as f:
        return {(r["key"], int(r["seed"]), r["test_on"]) for r in csv.DictReader(f)}


def append(path: Path, rows: List[Dict]) -> None:
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def settings(quick: bool) -> Dict:
    training = dict(common=dict(COMMON, **(QUICK if quick else {})), learning_rate=LEARNING_RATE, horizon=HORIZON,
                    full_days=FULL_DAYS, sizes=list(SIZES), source=SOURCE, targets=list(TARGETS))
    return dict(training=training, datasets=json.loads(FROZEN_FILE.read_text()),
                environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                                 platform=platform.platform(), threads=torch.get_num_threads()))


def check_settings(out: Path, quick: bool) -> None:
    """Refuse to mix results trained with different settings in one file."""
    current, path = settings(quick), out / "settings.json"
    if path.exists() and (out / "runs.csv").exists():
        old = json.loads(path.read_text())
        if old.get("training") != current["training"] or old.get("datasets") != current["datasets"]:
            sys.exit(f"{path} records different training settings or datasets than this script.\n"
                     f"Use another --out folder, or move the old results away.")
    path.write_text(json.dumps(current, indent=2) + "\n")


def minutes(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 90 else f"{seconds:.0f} s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=3, help="number of seeds (default 3); seed 0 runs first")
    ap.add_argument("--first-seed", type=int, default=0,
                    help="start at this seed (to run other seeds on a second machine into another --out folder, "
                         "then append that runs.csv, without its header line, to the main one)")
    ap.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), help="run only these experiments")
    ap.add_argument("--out", type=Path, default=None, help="results folder (default experiments/results)")
    ap.add_argument("--quick", action="store_true", help="two-epoch smoke test, one seed, into results_quick/")
    ap.add_argument("--list", action="store_true", help="print the plan and what is done, then exit")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for PyTorch (default: all)")
    args = ap.parse_args()

    out = args.out or ROOT / "experiments" / ("results_quick" if args.quick else "results")
    seeds = range(1) if args.quick else range(args.first_seed, args.first_seed + args.seeds)
    csv_path = out / "runs.csv"
    done = read_done(csv_path)
    wanted = lambda job, seed: [t for t in (job.train_on,) + job.transfer_to if (job.key, seed, t) not in done]

    if args.list:
        for seed in seeds:
            for job in plan(seed, args.only):
                todo = wanted(job, seed)
                print(f"seed {seed}  {'todo' if todo else 'done'}  {job.experiment:8s} {job.label:30s} "
                      f"train {job.train_on} {job.train_days} d" + (f"  -> {', '.join(job.transfer_to)}" if job.transfer_to else ""))
        return

    out.mkdir(parents=True, exist_ok=True)
    check_settings(out, args.quick)
    if args.threads:
        torch.set_num_threads(args.threads)
    for name in (SOURCE,) + TARGETS:                       # stops here if a dataset is not the frozen one
        print(f"dataset {name}: fingerprint {fingerprint(dcsim.loader.get_dataset(name))[:12]} ok", flush=True)

    data, start, spent = Data(), time.perf_counter(), []
    for seed in seeds:
        jobs = [j for j in plan(seed, args.only) if wanted(j, seed)]
        for i, job in enumerate(jobs, 1):
            prep = data.train(job.train_on, job.train_days)
            r = run_model(job.model, prep, train_config(job, seed, args.quick), return_model=True,
                          **options(job, seed))
            rows = [row(job, seed, job.train_on, r)]
            if isinstance(r["fitted"], torch.nn.Module):
                path = weights_path(out, job, seed)
                path.parent.mkdir(exist_ok=True)
                torch.save(r["fitted"].state_dict(), path)
            for hall in job.transfer_to:
                other = data.moved(hall)
                rows.append(row(job, seed, hall, dict(score(moved_prediction(job, r["fitted"], other), other),
                                                      n_params=r["n_params"], epochs=r["epochs"])))
            rows = [x for x in rows if (x["key"], seed, x["test_on"]) not in done]
            append(csv_path, rows)
            done.update((x["key"], seed, x["test_on"]) for x in rows)
            if job.model not in ("persistence", "ridge"):
                spent.append(r["seconds"])
            left = sum(1 for j in jobs[i:] if j.model not in ("persistence", "ridge"))
            eta = f", about {minutes(left * float(np.mean(spent)))} left for this seed" if spent and left else ""
            moved = "".join(f"  {x['test_on']} {x['rmse']:.3f}" for x in rows[1:])
            print(f"[seed {seed}  {i}/{len(jobs)}] {job.label} ({job.train_on}, {job.train_days} d): "
                  f"test {r['rmse']:.3f}  val {r['val_rmse']:.3f}  {r['epochs']} epochs  {minutes(r['seconds'])}"
                  f"{moved} | {minutes(time.perf_counter() - start)} so far{eta}", flush=True)
        if jobs:
            print(f"seed {seed} complete: {csv_path}", flush=True)
    print("all done. Next: python experiments/figures.py" + (" --quick" if args.quick else ""))


if __name__ == "__main__":
    main()
