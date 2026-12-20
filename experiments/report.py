"""Turn experiments/results/runs.jsonl into plots (docs/img/) and tables.

    python -m experiments.report

Tables are written into docs/results.md between ``<!-- table:NAME -->`` and
``<!-- /table:NAME -->`` markers, so the prose in that file is hand-written
and the numbers always come from the stored runs.  All errors are test-split
RMSE of the next-step change in sensor temperature, in deg C; cells show the
mean over seeds and the sample standard deviation.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.run import EXPERIMENTS, current_rows, experiment_specs, load_results  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "docs" / "img"
RESULTS_MD = ROOT / "docs" / "results.md"

INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
# fixed categorical order: colour follows the model, never its rank
COLORS = {"ridge": "#257de0", "mlp": "#f47230", "gcn": "#00b894", "hybrid": "#f2a600",
          "gcn_none": "#6a4ce2", "gcn_geometric": "#00b894"}
MARKERS = {"ridge": "o", "mlp": "s", "gcn": "D", "hybrid": "^", "gcn_none": "v", "gcn_geometric": "D"}
NAMES = {"ridge": "Per-node ridge", "mlp": "MLP (flattened)", "gcn": "GCN (geometric graph)",
         "hybrid": "Hybrid (GCN on ridge residuals)", "gcn_none": "GCN, no edges",
         "gcn_geometric": "GCN (geometric graph)"}


def frame(exp: str, rows=None) -> pd.DataFrame:
    df = pd.DataFrame(current_rows(experiment_specs(exp), rows))
    if df.empty:
        return df
    df["graph"] = df["loader"].map(lambda d: d["graph"])
    df["level"] = df["loader"].map(lambda d: d["level"])
    df["history"] = df["loader"].map(lambda d: d["history"])
    df["skill"] = 1.0 - df["rmse"] / df["rmse_persistence"]
    return df


def _style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2, labelsize=9, length=3)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def _title(ax, text):
    ax.set_title(text, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=8)


def summarise(df: pd.DataFrame, by: Sequence[str], value: str = "rmse") -> pd.DataFrame:
    g = df.groupby(list(by), sort=False)[value]
    return g.agg(mean="mean", sd=lambda v: v.std(ddof=1) if len(v) > 1 else 0.0, n="count",
                 lo="min", hi="max").reset_index()


def lines(ax, df, x_col, x_order, series_col, series_order, value="rmse", x_labels=None, numeric_x=None):
    """Mean line with +-1 sd bars and the individual seeds as small dots."""
    xs = np.arange(len(x_order)) if numeric_x is None else np.asarray(numeric_x, float)
    offsets = np.linspace(-0.06, 0.06, len(series_order)) * (1 if numeric_x is None else 0)
    for off, s in zip(offsets, series_order):
        sub = df[df[series_col] == s]
        if sub.empty:
            continue
        means = [sub[sub[x_col] == x][value].mean() for x in x_order]
        sds = [sub[sub[x_col] == x][value].std(ddof=1) if (sub[x_col] == x).sum() > 1 else 0.0 for x in x_order]
        ax.errorbar(xs + off, means, yerr=sds, color=COLORS[s], marker=MARKERS[s], markersize=6, linewidth=2,
                    capsize=3, elinewidth=1.2, label=NAMES[s], markeredgecolor="white", markeredgewidth=1, zorder=3)
        for x_pos, x in zip(xs + off, x_order):
            v = sub[sub[x_col] == x][value].to_numpy()
            ax.scatter(np.full(v.size, x_pos), v, s=9, color=COLORS[s], alpha=0.45, zorder=2, linewidths=0)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels or [str(x) for x in x_order])
    _style(ax)


def dots(ax, df, cat_col, cat_order, series_col, series_order, value="rmse", cat_labels=None):
    """Grouped dot plot: one group per category, mean +- sd and seed dots per series."""
    width = 0.8 / max(len(series_order), 1)
    for j, s in enumerate(series_order):
        sub = df[df[series_col] == s]
        for i, c in enumerate(cat_order):
            v = sub[sub[cat_col] == c][value].to_numpy()
            if v.size == 0:
                continue
            x = i - 0.4 + width * (j + 0.5)
            ax.errorbar([x], [v.mean()], yerr=[v.std(ddof=1) if v.size > 1 else 0.0], color=COLORS[s],
                        marker=MARKERS[s], markersize=7, capsize=3, elinewidth=1.2, markeredgecolor="white",
                        markeredgewidth=1, label=NAMES[s] if i == 0 else None, zorder=3, linestyle="none")
            ax.scatter(np.full(v.size, x + width * 0.22), v, s=9, color=COLORS[s], alpha=0.45, zorder=2, linewidths=0)
    ax.set_xticks(range(len(cat_order)))
    ax.set_xticklabels(cat_labels or cat_order)
    ax.set_xlim(-0.6, len(cat_order) - 0.4)
    _style(ax)


def table(df, row_col, row_order, col_col, col_order, value="rmse", row_labels=None, col_labels=None,
          fmt="{:.3f}", extra=None) -> str:
    head = "| " + " | ".join(["condition"] + [(col_labels or NAMES).get(c, c) for c in col_order]
                             + ([extra[0]] if extra else [])) + " |"
    sep = "|" + "---|" * (len(col_order) + 1 + (1 if extra else 0))
    out = [head, sep]
    for r in row_order:
        cells = []
        for c in col_order:
            v = df[(df[row_col] == r) & (df[col_col] == c)][value].to_numpy()
            cells.append("n/a" if v.size == 0 else
                         f"{fmt.format(v.mean())} ± {fmt.format(v.std(ddof=1) if v.size > 1 else 0.0)}")
        if extra:
            cells.append(extra[1](df[df[row_col] == r]))
        out.append("| " + " | ".join([(row_labels or {}).get(r, str(r))] + cells) + " |")
    return "\n".join(out)


def paired_gap(sub: pd.DataFrame, a: str = "ridge", b: str = "gcn", col: str = "model") -> np.ndarray:
    """Per-seed difference rmse(a) - rmse(b): positive means b is better."""
    pa = sub[sub[col] == a].set_index("seed")["rmse"]
    pb = sub[sub[col] == b].set_index("seed")["rmse"]
    common = pa.index.intersection(pb.index)
    return (pa[common] - pb[common]).to_numpy()


def gap_cell(a="ridge", b="gcn", col="model"):
    def f(sub):
        g = paired_gap(sub, a, b, col)
        return "n/a" if g.size == 0 else f"{g.mean():+.3f} ± {g.std(ddof=1) if g.size > 1 else 0.0:.3f}"
    return f


def gap_panel(ax, df, x_col, x_order, x_labels, pairs, col="series"):
    """Per-seed RMSE differences a - b for each (a, b, label, colour, marker) in ``pairs``."""
    ax.axhline(0, color="#8a8a8a", linewidth=1)
    for k, (a, b, label, color, marker) in enumerate(pairs):
        off = (k - (len(pairs) - 1) / 2) * 0.1
        means, sds = [], []
        for i, x in enumerate(x_order):
            g = paired_gap(df[df[x_col] == x], a, b, col)
            means.append(g.mean() if g.size else np.nan)
            sds.append(g.std(ddof=1) if g.size > 1 else 0.0)
            ax.scatter(np.full(g.size, i + off + 0.04), g, s=9, color=color, alpha=0.45, zorder=2, linewidths=0)
        ax.errorbar(np.arange(len(x_order)) + off, means, yerr=sds, color=color, marker=marker, markersize=6,
                    linewidth=2, capsize=3, elinewidth=1.2, markeredgecolor="white", markeredgewidth=1, zorder=3,
                    label=label)
    ax.set_xticks(range(len(x_order)))
    ax.set_xticklabels(x_labels)
    _style(ax)


GAP_PAIRS = [("ridge", "gcn_geometric", "Ridge minus GCN (total GCN advantage)", "#257de0", "o"),
             ("gcn_none", "gcn_geometric", "GCN without edges minus GCN (message passing alone)", "#6a4ce2", "v")]
SWEEP_SERIES = ["ridge", "mlp", "gcn_none", "gcn_geometric"]


def _save(fig, name: str) -> str:
    IMG.mkdir(parents=True, exist_ok=True)
    path = IMG / f"{name}.png"
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    return f"img/{name}.png"


def _legend(ax, **kw):
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, **kw)


def _series_with_graph(df: pd.DataFrame) -> pd.DataFrame:
    s = np.where(df["model"] == "gcn", "gcn_" + df["graph"], df["model"])
    return df.assign(series=s)


RMSE_LABEL = "Test RMSE of next-step temperature change, deg C"

# --------------------------------------------------------------------------- #
# one function per experiment: returns {table_name: markdown}
# --------------------------------------------------------------------------- #

def _sweep(exp, rows, order, labels, xlabel, title_left) -> Dict[str, str]:
    df = _series_with_graph(frame(exp, rows))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    lines(a1, df, "label", order, "series", SWEEP_SERIES, x_labels=labels)
    a1.set_ylim(0, None)
    a1.set_xlabel(xlabel)
    a1.set_ylabel(RMSE_LABEL)
    _title(a1, title_left)
    _legend(a1, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.16))   # below: lines fill the panel
    gap_panel(a2, df, "label", order, labels, GAP_PAIRS)
    a2.set_xlabel(xlabel)
    a2.set_ylabel("RMSE difference, deg C (above 0: GCN better)")
    _title(a2, "GCN advantage, split into total and message passing")
    _legend(a2, loc="upper center", ncol=1, bbox_to_anchor=(0.5, -0.16))
    _save(fig, f"exp_{exp}")
    md = table(df, "label", order, "series", SWEEP_SERIES, row_labels=dict(zip(order, labels)))
    gaps = ["| condition | ridge − GCN | GCN no edges − GCN |", "|---|---|---|"]
    for o, lab in zip(order, labels):
        sub = df[df["label"] == o]
        gaps.append(f"| {lab} | {gap_cell('ridge', 'gcn_geometric', 'series')(sub)} | "
                    f"{gap_cell('gcn_none', 'gcn_geometric', 'series')(sub)} |")
    return {exp: md, f"{exp}_gap": "\n".join(gaps)}


def rep_coupling(rows) -> Dict[str, str]:
    return _sweep("coupling", rows, ["coupling_zero", "coupling_low", "base", "coupling_high"],
                  ["zero (0)", "low (0.5)", "base (1)", "high (2)"],
                  "Coupling preset (recirculation_scale = intra_server_coupling)", "Error by model as coupling rises")


def rep_hetero(rows) -> Dict[str, str]:
    return _sweep("hetero", rows, ["hetero_zero", "base", "hetero_high"],
                  ["zero (0)", "base (0.02)", "high (0.10)"],
                  "Heterogeneity preset (relative spread of R and C)", "Error by model as chips become less alike")


def rep_graph(rows) -> Dict[str, str]:
    df = frame("graph", rows)
    order = ["true", "geometric", "random", "none"]
    labels = ["True coupling graph", "Geometric graph", "Random graph", "No message passing"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), constrained_layout=True)
    right = 0.0
    for i, g in enumerate(order):
        v = df[df["graph"] == g]["rmse"].to_numpy()
        if v.size == 0:
            continue
        ax.errorbar([v.mean()], [i], xerr=[v.std(ddof=1) if v.size > 1 else 0], color=COLORS["gcn"], marker="D",
                    markersize=8, capsize=3, markeredgecolor="white", markeredgewidth=1, zorder=3)
        ax.scatter(v, np.full(v.size, i + 0.18), s=10, color=COLORS["gcn"], alpha=0.5, linewidths=0)
        ax.text(v.max() + 0.012, i, f"{v.mean():.3f}", va="center", fontsize=9, color=INK)
        right = max(right, v.max())
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, right * 1.18)
    ax.set_xlabel(RMSE_LABEL)
    _style(ax, grid="x")
    _title(ax, "Same GCN, four graphs (base preset)")
    _save(fig, "exp_graph")
    df = df.assign(model="gcn")
    return {"graph": table(df, "graph", order, "model", ["gcn"], row_labels=dict(zip(order, labels)),
                           col_labels={"gcn": "GCN test RMSE"})}


def rep_scheduler(rows) -> Dict[str, str]:
    out = {}
    for exp, title in (("scheduler", "Zero coupling, base heterogeneity"),
                       ("scheduler_het0", "Zero coupling, zero heterogeneity")):
        df = frame(exp, rows)
        if df.empty:
            continue
        df = _series_with_graph(df)
        series = [s for s in ["ridge", "mlp", "gcn_none", "gcn_geometric"] if (df["series"] == s).any()]
        fig, ax = plt.subplots(figsize=(7.5, 4), constrained_layout=True)
        dots(ax, df, "label", ["random", "pack"], "series", series, cat_labels=["random placement", "pack placement"])
        ax.set_ylim(0, None)
        ax.set_ylabel(RMSE_LABEL)
        _title(ax, f"{title}: does correlated load alone help the GCN?")
        _legend(ax, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.1))
        _save(fig, f"exp_{exp}")
        out[exp] = table(df, "label", ["random", "pack"], "series", series,
                         extra=("GCN no edges − GCN geometric", gap_cell("gcn_none", "gcn_geometric", "series")))
    return out


def rep_hybrid(rows) -> Dict[str, str]:
    df = frame("hybrid", rows)
    order = ["coupling_zero", "coupling_low", "base", "coupling_high", "hetero_zero", "hetero_high"]
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    dots(ax, df, "label", order, "model", ["ridge", "gcn", "hybrid"])
    ax.set_ylim(0, None)
    ax.set_ylabel(RMSE_LABEL)
    _title(ax, "Residual hybrid against its two parts")
    _legend(ax, loc="upper left")
    _save(fig, "exp_hybrid")
    return {"hybrid": table(df, "label", order, "model", ["ridge", "gcn", "hybrid"])}


def rep_train_size(rows) -> Dict[str, str]:
    df = frame("train_size", rows)
    order = ["1", "3", "7", "10"]
    fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    lines(ax, df, "label", order, "model", ["ridge", "mlp", "gcn"], numeric_x=[1, 3, 7, 10])
    ax.set_ylim(0, None)
    ax.set_xlabel("Training days (test block fixed)")
    ax.set_ylabel(RMSE_LABEL)
    _title(ax, "Training-size curve (base preset)")
    _legend(ax, loc="upper right")
    _save(fig, "exp_train_size")
    return {"train_size": table(df, "label", order, "model", ["ridge", "mlp", "gcn"],
                                row_labels={d: f"{d} day{'s' if d != '1' else ''}" for d in order})}


def rep_granularity(rows) -> Dict[str, str]:
    df = frame("granularity", rows)
    order = ["chip", "server", "rack"]
    labels = ["chip (128 nodes)", "server (32 nodes)", "rack (4 nodes)"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    dots(a1, df, "label", order, "model", ["ridge", "mlp", "gcn"], cat_labels=labels)
    a1.set_ylim(0, None)
    a1.set_ylabel(RMSE_LABEL)
    _title(a1, "Error by node granularity (base preset)")
    _legend(a1, loc="upper right")
    dots(a2, df, "label", order, "model", ["ridge", "mlp", "gcn"], value="skill", cat_labels=labels)
    a2.set_ylabel("Skill = 1 − RMSE / persistence RMSE")
    a2.set_ylim(None, 1.0)
    _title(a2, "Same runs as skill over persistence")
    _save(fig, "exp_granularity")
    pers = df.groupby("label")["rmse_persistence"].mean()
    return {"granularity": table(df, "label", order, "model", ["ridge", "mlp", "gcn"], row_labels=dict(zip(order, labels)),
                                 extra=("persistence", lambda sub: f"{sub['rmse_persistence'].mean():.3f}"))}


def rep_transfer(rows) -> Dict[str, str]:
    df = frame("transfer", rows)
    if df.empty:
        return {}
    df = _series_with_graph(df)
    recs = []
    for target in ("layout_b", "layout_c"):
        on = df[df["test_on"] == target]
        for name, mask in (
            ("GCN trained on base, zero-shot", (on["preset"] == "base") & (on["series"] == "gcn_geometric")),
            ("GCN without edges trained on base, zero-shot", (on["preset"] == "base") & (on["series"] == "gcn_none")),
            ("GCN trained on the target layout", (on["preset"] == target) & (on["series"] == "gcn_geometric")),
            ("Per-node ridge trained on the target layout", (on["preset"] == target) & (on["series"] == "ridge")),
        ):
            for _, r in on[mask].iterrows():
                recs.append(dict(target=target, setting=name, seed=r["seed"], rmse=r["rmse"],
                                 rmse_persistence=r["rmse_persistence"]))
    ns = frame("transfer_nostatic", rows)
    if not ns.empty:
        for _, r in ns[ns["test_on"] != "base"].iterrows():
            recs.append(dict(target=r["test_on"], setting="GCN trained on base without position features, zero-shot",
                             seed=r["seed"], rmse=r["rmse"], rmse_persistence=r["rmse_persistence"]))
    src = df[(df["test_on"] == "base") & (df["series"] == "gcn_geometric")]
    t = pd.DataFrame(recs)
    settings = list(dict.fromkeys(t["setting"]))
    colors = ["#00b894", "#6a4ce2", "#257de0", "#f47230", "#f2a600"]
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    width = 0.8 / len(settings)
    for j, (s, c) in enumerate(zip(settings, colors)):
        for i, target in enumerate(("layout_b", "layout_c")):
            v = t[(t["setting"] == s) & (t["target"] == target)]["rmse"].to_numpy()
            if v.size == 0:
                continue
            x = i - 0.4 + width * (j + 0.5)
            ax.errorbar([x], [v.mean()], yerr=[v.std(ddof=1) if v.size > 1 else 0], color=c, marker="D", markersize=7,
                        capsize=3, markeredgecolor="white", markeredgewidth=1, linestyle="none",
                        label=s if i == 0 else None, zorder=3)
            ax.scatter(np.full(v.size, x + width * 0.2), v, s=9, color=c, alpha=0.45, linewidths=0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Test on layout B (192 chips, two rows)", "Test on layout C (120 chips, 2-chip servers)"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, None)
    ax.set_ylabel(RMSE_LABEL)
    _style(ax)
    _title(ax, "Transfer: train on layout A (base), test on another room")
    _legend(ax, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    _save(fig, "exp_transfer")
    md = table(t, "setting", settings, "target", ["layout_b", "layout_c"],
               col_labels={"layout_b": "test on layout B", "layout_c": "test on layout C"})
    md = md.replace("| condition |", "| setting |")
    if not ns.empty:
        own = ns[ns["test_on"] == "base"]["rmse"]
        md += (f"\n\nThe GCN without position features scores {own.mean():.3f} ± {own.std(ddof=1):.3f} on its own "
               f"layout (base).")
    if not src.empty:
        md += (f"\n\nFor reference, the same GCN on its own layout (base test split): "
               f"{src['rmse'].mean():.3f} ± {src['rmse'].std(ddof=1):.3f}. Persistence RMSE: layout B "
               f"{t[t.target == 'layout_b']['rmse_persistence'].mean():.3f}, layout C "
               f"{t[t.target == 'layout_c']['rmse_persistence'].mean():.3f}.")
    return {"transfer": md}


def rep_history(rows) -> Dict[str, str]:
    df = frame("history", rows)
    if df.empty:
        return {}
    df = df.assign(preset_name=df["label"].str.split("/").str[0])
    presets = ["coupling_zero", "base", "coupling_high"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True, sharey=True)
    for ax, p in zip(axes, presets):
        sub = df[df["preset_name"] == p]
        lines(ax, sub, "history", [1, 2, 3], "model", ["ridge", "mlp", "gcn"], x_labels=["1", "2", "3"])
        ax.set_xlabel("Samples of history given to each node")
        _title(ax, p)
    axes[0].set_ylim(0, df["rmse"].max() * 1.06)   # shared axis: set once, after all panels are drawn
    axes[0].set_ylabel(RMSE_LABEL)
    _legend(axes[1], loc="upper right")
    _save(fig, "exp_history")
    order = [f"{p}/h{h}" for p in presets for h in (1, 2, 3)]
    return {"history": table(df, "label", order, "model", ["ridge", "mlp", "gcn"],
                             row_labels={o: o.replace("/h", ", history ") for o in order},
                             extra=("ridge − GCN", gap_cell()))}


def rep_coupling_split(rows) -> Dict[str, str]:
    df = frame("coupling_split", rows)
    if df.empty:
        return {}
    df = _series_with_graph(df)
    order = ["recirculation only", "intra-server only", "both (base)"]
    series = ["ridge", "gcn_none", "gcn_geometric"]
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    dots(ax, df, "label", order, "series", series)
    ax.set_ylim(0, None)
    ax.set_ylabel(RMSE_LABEL)
    _title(ax, "Each coupling path on its own (scale 1, the other set to 0)")
    _legend(ax, loc="upper left")
    _save(fig, "exp_coupling_split")
    return {"coupling_split": table(df, "label", order, "series", series,
                                    extra=("GCN no edges − GCN", gap_cell("gcn_none", "gcn_geometric", "series")))}


REPORTS = dict(coupling_split=rep_coupling_split, coupling=rep_coupling, hetero=rep_hetero, graph=rep_graph, scheduler=rep_scheduler,
               hybrid=rep_hybrid, train_size=rep_train_size, granularity=rep_granularity, transfer=rep_transfer,
               history=rep_history)


def update_markdown(tables: Dict[str, str], path: Path = RESULTS_MD) -> List[str]:
    """Replace the body of each ``<!-- table:NAME -->`` block; returns names not found in the file."""
    if not path.exists():
        return list(tables)
    text = path.read_text()
    missing = []
    for name, md in tables.items():
        pattern = re.compile(rf"(<!-- table:{re.escape(name)} -->\n).*?(<!-- /table:{re.escape(name)} -->)", re.S)
        if pattern.search(text):
            text = pattern.sub(lambda m: m.group(1) + md + "\n" + m.group(2), text)
        else:
            missing.append(name)
    path.write_text(text)
    return missing


def main() -> int:
    rows = load_results()
    tables: Dict[str, str] = {}
    for name, fn in REPORTS.items():
        try:
            if frame(name, rows).empty:
                print(f"{name}: no results yet")
                continue
            tables.update(fn(rows))
        except Exception as e:  # keep going so one missing experiment does not block the rest
            print(f"{name}: failed ({type(e).__name__}: {e})")
    out = ROOT / "experiments" / "results" / "tables.md"
    out.write_text("\n\n".join(f"## {k}\n\n{v}" for k, v in tables.items()) + "\n")
    missing = update_markdown(tables)
    print(f"wrote {len(tables)} tables to {out}" + (f"; no marker in docs/results.md for: {missing}" if missing else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
