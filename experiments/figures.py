"""Figures and LaTeX tables from the runs saved by experiments/run.py.

    python experiments/figures.py            # reads experiments/results/runs.csv
    python experiments/figures.py --quick    # reads experiments/results_quick/runs.csv

Writes next to the csv: fig_graph, fig_size, fig_transfer (.pdf and .png),
tab_graph.tex, tab_size.tex, tab_transfer.tex, numbers.tex and summary.md.
It works on a partly finished results file: every number is the mean over the
seeds that are there, with the standard deviation when there are at least two.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.run import FULL_DAYS, MAIN, SIZES, SOURCE, TARGETS  # noqa: E402

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#b5b5b5"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.facecolor": "white"})

HALL = {"base": "Default hall", "layout_b": "Hall B", "layout_c": "Hall C"}
HALL_NOTE = {"base": "4 racks, 2 CDUs, 128 chips", "layout_b": "6 racks, 2 CDUs, 192 chips",
             "layout_c": "6 racks, 3 CDUs, 120 chips"}

# (group heading, [(row name, label in runs.csv)])
GRAPH_ROWS = [
    ("Baselines", [("Per-chip ridge", "Per-chip ridge"), ("Flat MLP", "Flat MLP"),
                   ("MLP with hand-built hierarchy features", "Hand-built MLP")]),
    ("Same 4-layer network, different graph", [
        ("No edges", "GCN, no edges"), ("Random graph", "GCN, random graph"),
        ("Floor-plan graph", "GCN, floor-plan graph"), ("Plumbing graph, one edge type", "GCN, plumbing, one edge type"),
        ("Plumbing graph", MAIN), ("True-influence graph", "GCN, true-influence graph")]),
    ("Depth on the plumbing graph", [("2 layers (reaches the rack)", "GCN, plumbing, 2 layers"),
                                     ("4 layers (reaches the CDU)", MAIN),
                                     ("6 layers (reaches the facility loop)", "GCN, plumbing, 6 layers")]),
    ("One sweep per level", [("Upward sweep only", "Upward sweep only"), ("Up and down sweep", "Up-down sweep")]),
]
SIZE_SERIES = [(MAIN, "GCN, plumbing graph", BLUE), ("Hand-built MLP", "Hand-built MLP", ORANGE),
               ("Flat MLP", "Flat MLP", AQUA), ("Per-chip ridge", "Per-chip ridge", YELLOW)]
TRANSFER_ROWS = [("GCN, plumbing graph", MAIN), ("Up and down sweep", "Up-down sweep"),
                 ("Hand-built MLP", "Hand-built MLP")]


class Results:
    def __init__(self, path: Path):
        self.df = pd.read_csv(path)
        seeded = self.df[~self.df["model"].isin(["persistence", "ridge"])]
        self.n_seeds = int(seeded.groupby("key")["seed"].nunique().min()) if len(seeded) else 0
        self.max_seeds = int(seeded["seed"].nunique()) if len(seeded) else 0

    def stat(self, label: str, train_on: str = SOURCE, days: int = FULL_DAYS, test_on: Optional[str] = None,
             column: str = "rmse") -> Optional[Tuple[float, float, int]]:
        """(mean, standard deviation or nan, number of seeds), or None if there is no such run yet."""
        d = self.df
        v = d[(d["label"] == label) & (d["train_on"] == train_on) & (d["train_days"] == days)
              & (d["test_on"] == (test_on or train_on))][column].astype(float).to_numpy()
        if v.size == 0:
            return None
        return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else float("nan"), int(v.size)


def text(s: Optional[Tuple[float, float, int]], digits: int = 2, tex: bool = False) -> str:
    if s is None:
        return "--" if tex else "n/a"
    mean, sd, n = s
    if n < 2 or not np.isfinite(sd):
        return f"{mean:.{digits}f}"
    return f"${mean:.{digits}f} \\pm {sd:.{digits}f}$" if tex else f"{mean:.{digits}f} ± {sd:.{digits}f}"


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


# --------------------------------------------------------------------------- #
# figure 1: graphs, depth and baselines on the default hall
# --------------------------------------------------------------------------- #
def fig_graph(res: Results, out: Path) -> None:
    rows: List[Tuple[str, Optional[str], Optional[Tuple[float, float, int]]]] = []
    for heading, items in GRAPH_ROWS:
        rows.append((heading, None, None))
        rows += [(name, label, res.stat(label)) for name, label in items]
    have = [s[0] + (s[1] if np.isfinite(s[1]) else 0.0) for _, _, s in rows if s]
    if not have:
        return
    top = max(have)
    fig, ax = plt.subplots(figsize=(7.0, 0.27 * len(rows) + 0.8), constrained_layout=True)
    for y, (name, label, s) in enumerate(rows):
        if label is None:
            ax.text(0, y, name, ha="left", va="center", color=INK, fontsize=9, fontweight="bold",
                    transform=ax.get_yaxis_transform())
            continue
        ax.text(-0.012, y, name, ha="right", va="center", color=INK if label == MAIN else MUTED,
                transform=ax.get_yaxis_transform())
        if s is None:
            ax.text(0.01 * top, y, "not run yet", va="center", color=MUTED, fontsize=8)
            continue
        mean, sd, n = s
        ax.barh(y, mean, height=0.62, color=BLUE if label == MAIN else GREY, linewidth=0)
        end = mean
        if n > 1 and np.isfinite(sd):
            ax.plot([mean - sd, mean + sd], [y, y], color=INK, linewidth=1.0, solid_capstyle="butt")
            end = mean + sd
        ax.text(end + 0.012 * top, y, text(s), va="center", ha="left", color=INK, fontsize=8)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, top * 1.16)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("test RMSE of the 5-minute temperature change, °C (lower is better)")
    no_change = res.stat("No change")
    if no_change:
        ax.text(1.0, -0.6, f"Predicting no change scores {no_change[0]:.2f} °C (off the scale).", ha="right", va="bottom",
                color=MUTED, fontsize=8, transform=ax.get_yaxis_transform())
    save(fig, out, "fig_graph")


# --------------------------------------------------------------------------- #
# figure 2: error against training-set size
# --------------------------------------------------------------------------- #
def fig_size(res: Results, out: Path) -> None:
    days = list(SIZES) + [FULL_DAYS]
    fig, ax = plt.subplots(figsize=(5.2, 3.5), constrained_layout=True)
    ends = []
    for label, name, color in SIZE_SERIES:
        pts = [(d, res.stat(label, days=d)) for d in days]
        pts = [(d, s) for d, s in pts if s]
        if not pts:
            continue
        x = np.array([d for d, _ in pts], float)
        m = np.array([s[0] for _, s in pts])
        sd = np.array([s[1] if np.isfinite(s[1]) else 0.0 for _, s in pts])
        if sd.any():
            ax.fill_between(x, np.maximum(m - sd, 1e-3), m + sd, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, m, color=color, linewidth=2, marker="o", markersize=6.5, markeredgecolor="white", markeredgewidth=1.5)
        ends.append([m[-1], name, x[-1]])
    if not ends:
        plt.close(fig)
        return
    ax.set_xscale("log")
    ax.set_yscale("log")
    ends.sort(key=lambda e: e[0])
    lo, hi = ax.get_ylim()
    gap = (hi / lo) ** 0.075                     # labels at least this far apart (as a ratio, on the log axis)
    placed = []
    for value, name, x_end in ends:
        y = value if not placed else max(value, placed[-1] * gap)
        placed.append(y)
        moved = y > value * 1.01                 # a label pushed off its line gets a thin leader
        ax.annotate(name, xy=(x_end * 1.02, value), xytext=(x_end * (1.16 if moved else 1.07), y), va="center",
                    ha="left", color=INK, fontsize=8.5, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.7, shrinkA=1, shrinkB=0) if moved else None)
    ax.set_xticks(days, [str(d) for d in days])
    ax.set_xticks([], minor=True)
    ax.set_xlim(days[0] * 0.9, days[-1] * 1.08)
    ticks = [t for t in (0.2, 0.3, 0.5, 1, 2, 3, 5, 10) if lo <= t <= hi]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_yticks([], minor=True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("training days")
    ax.set_ylabel("test RMSE, °C (log scale)")
    save(fig, out, "fig_size")


# --------------------------------------------------------------------------- #
# figure 3: moving a trained model to another hall
# --------------------------------------------------------------------------- #
def fig_transfer(res: Results, out: Path) -> None:
    cells = {(hall, label): (res.stat(label, test_on=hall), res.stat(label, train_on=hall))
             for hall in TARGETS for _, label in TRANSFER_ROWS}
    values = [s[0] + (s[1] if np.isfinite(s[1]) else 0) for pair in cells.values() for s in pair if s]
    if not values:
        return
    top = max(values)
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(7.0, 2.6), sharex=True, constrained_layout=True)
    for ax, hall in zip(axes, TARGETS):
        for i, (name, label) in enumerate(TRANSFER_ROWS):
            moved, local = cells[(hall, label)]
            for offset, s, color in ((-0.19, moved, BLUE), (0.19, local, GREY)):
                if s is None:
                    continue
                ax.barh(i + offset, s[0], height=0.34, color=color, linewidth=0)
                end = s[0]
                if s[2] > 1 and np.isfinite(s[1]):
                    ax.plot([s[0] - s[1], s[0] + s[1]], [i + offset] * 2, color=INK, linewidth=1.0, solid_capstyle="butt")
                    end = s[0] + s[1]
                ax.text(end + 0.015 * top, i + offset, text(s), va="center", ha="left", color=INK, fontsize=8)
        ax.set_yticks(range(len(TRANSFER_ROWS)), [n for n, _ in TRANSFER_ROWS] if hall == TARGETS[0] else [])
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.set_ylim(len(TRANSFER_ROWS) - 0.45, -0.55)
        ax.set_xlim(0, top * 1.30)
        ax.spines["left"].set_visible(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_title(f"{HALL[hall]}: {HALL_NOTE[hall]}", loc="left", color=INK, fontsize=9)
        ax.set_xlabel("test RMSE, °C")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=GREY)]
    fig.legend(handles, ["trained on the default hall, moved without retraining", "trained on this hall"],
               loc="outside upper left", ncols=2, frameon=False, fontsize=8.5, labelcolor=INK)
    save(fig, out, "fig_transfer")


# --------------------------------------------------------------------------- #
# tables and the numbers the text quotes
# --------------------------------------------------------------------------- #
def tabular(spec: str, header: List[str], body: List[List[str]]) -> str:
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in body:
        lines.append("\\midrule" if r == ["-"] else " & ".join(r) + " \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}", ""])


def tables(res: Results, out: Path) -> str:
    md = [f"Results from {res.max_seeds} seed(s); every neural model has at least {res.n_seeds}.", ""]

    # graph experiment
    body, md_rows = [], []
    params = lambda label: (lambda s: f"{int(s[0]):,}".replace(",", "\\,") if s else "--")(res.stat(label, column="n_params"))
    body.append(["No change", text(res.stat("No change"), tex=True), "0"])
    md_rows.append(("No change", text(res.stat("No change"))))
    for heading, items in GRAPH_ROWS:
        body.append(["-"])
        body.append([f"\\emph{{{heading}}}", "", ""])
        for name, label in items:
            body.append([f"\\quad {name}", text(res.stat(label), 3, tex=True), params(label)])
            md_rows.append((f"{heading}: {name}", text(res.stat(label), 3)))
    (out / "tab_graph.tex").write_text(tabular("lrr", ["Model", "Test RMSE (\\textdegree{}C)", "Weights"], body))
    md += ["## Default hall, 10 training days (test RMSE, deg C)", ""] + [f"- {a}: {b}" for a, b in md_rows] + [""]

    # training-set size
    days = list(SIZES) + [FULL_DAYS]
    body = [[name] + [text(res.stat(label, days=d), 2, tex=True) for d in days] for label, name, _ in SIZE_SERIES]
    (out / "tab_size.tex").write_text(tabular("l" + "r" * len(days), ["Training days"] + [str(d) for d in days], body))
    md += ["## Test RMSE against training days", ""]
    md += [f"- {name}: " + ", ".join(f"{d} d {text(res.stat(label, days=d))}" for d in days) for label, name, _ in SIZE_SERIES] + [""]

    # transfer
    header = ["Model", HALL[SOURCE]] + [f"{HALL[h]}, {w}" for h in TARGETS for w in ("moved", "trained there")]
    body = [["No change", text(res.stat("No change"), tex=True)]
            + [c for h in TARGETS for c in ("", text(res.stat("No change", train_on=h), tex=True))]]
    for name, label in TRANSFER_ROWS:
        body.append([name, text(res.stat(label), tex=True)] + [text(s, tex=True) for h in TARGETS for s in
                                                               (res.stat(label, test_on=h), res.stat(label, train_on=h))])
    body.append(["Flat MLP", text(res.stat("Flat MLP"), tex=True)] + ["n/a", "--"] * len(TARGETS))
    (out / "tab_transfer.tex").write_text(tabular("l" + "r" * (1 + 2 * len(TARGETS)), header, body))
    md += ["## Moving a model trained on the default hall (test RMSE, deg C)", ""]
    for name, label in TRANSFER_ROWS:
        md.append(f"- {name}: default hall {text(res.stat(label))}; " + "; ".join(
            f"{HALL[h]} moved {text(res.stat(label, test_on=h))}, trained there {text(res.stat(label, train_on=h))}"
            for h in TARGETS))
    md += ["- Flat MLP: cannot be applied to another hall (its input and output sizes are fixed).", ""]

    # macros for the text: \providecommand, so the file can be read by more than one part of the report
    def macro(name, s, digits=2):
        return f"\\providecommand{{\\{name}}}{{{(f'{s[0]:.{digits}f}' if s else '[pending]')}}}"
    G, H = MAIN, "Hand-built MLP"
    values = {
        "rmseNoChange": res.stat("No change"), "rmseRidge": res.stat("Per-chip ridge"), "rmseFlat": res.stat("Flat MLP"),
        "rmseHandBuilt": res.stat(H), "rmseGCN": res.stat(G), "rmseNoEdges": res.stat("GCN, no edges"),
        "rmseRandom": res.stat("GCN, random graph"), "rmseFloorPlan": res.stat("GCN, floor-plan graph"),
        "rmseTrue": res.stat("GCN, true-influence graph"), "rmseOneType": res.stat("GCN, plumbing, one edge type"),
        "rmseTwoLayers": res.stat("GCN, plumbing, 2 layers"), "rmseSixLayers": res.stat("GCN, plumbing, 6 layers"),
        "rmseUpDown": res.stat("Up-down sweep"), "rmseUpOnly": res.stat("Upward sweep only"),
        "rmseGCNoneDay": res.stat(G, days=1), "rmseGCNthreeDays": res.stat(G, days=3),
        "rmseHandOneDay": res.stat(H, days=1), "rmseHandThreeDays": res.stat(H, days=3),
        "rmseFlatOneDay": res.stat("Flat MLP", days=1), "rmseFlatThreeDays": res.stat("Flat MLP", days=3),
        "rmseRidgeOneDay": res.stat("Per-chip ridge", days=1),
    }
    for hall, tag in zip(TARGETS, "BC"):
        values.update({f"rmseGCNmoved{tag}": res.stat(G, test_on=hall), f"rmseGCNlocal{tag}": res.stat(G, train_on=hall),
                       f"rmseHandMoved{tag}": res.stat(H, test_on=hall), f"rmseHandLocal{tag}": res.stat(H, train_on=hall),
                       f"rmseUpDownMoved{tag}": res.stat("Up-down sweep", test_on=hall),
                       f"rmseNoChange{tag}": res.stat("No change", train_on=hall)})
    numbers = [f"\\providecommand{{\\nseeds}}{{{res.n_seeds}}}"] + [macro(k, v) for k, v in values.items()]
    (out / "numbers.tex").write_text("\n".join(numbers) + "\n")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    return "\n".join(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="use experiments/results_quick")
    ap.add_argument("--out", type=Path, default=None, help="results folder (default experiments/results)")
    args = ap.parse_args()
    out = args.out or ROOT / "experiments" / ("results_quick" if args.quick else "results")
    if not (out / "runs.csv").exists():
        sys.exit(f"{out / 'runs.csv'} not found: run experiments/run.py first")
    res = Results(out / "runs.csv")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")       # a console that cannot print a symbol shows "?" instead
    fig_graph(res, out)
    fig_size(res, out)
    fig_transfer(res, out)
    print()
    print(tables(res, out))


if __name__ == "__main__":
    main()
