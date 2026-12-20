"""Sanity plots (matplotlib).  Used by the CLI, the Streamlit app and docs/."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .dataset import Dataset  # noqa: E402
from .workload import offered_load  # noqa: E402

# palette: fixed categorical order, one-hue sequential ramps, recessive axes
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
SEQ_ORANGE = LinearSegmentedColormap.from_list(
    "seq_orange", ["#fde3d3", "#f9bf9f", "#f69a69", "#f47230", "#cf5415", "#a23f0d", "#6f2a08"])
DIVERGING = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#b72b2c"])


def _style(ax, grid: str = "y") -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2, labelsize=9, length=3)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)


def _title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", color=INK, pad=8)


def plot_daily_load(ds: Dataset) -> plt.Figure:
    """Mean utilization by hour of day (weekday vs weekend) and over the run."""
    a, cfg = ds.arrays, ds.config
    room = a["util"].mean(axis=1)
    hod, weekday = a["hour_of_day"], a["day_of_week"] < 5
    bins = np.arange(0, 24.01, 0.5)
    centres = (bins[:-1] + bins[1:]) / 2
    which = np.digitize(hod, bins) - 1

    def profile(mask):
        return np.array([room[mask & (which == b)].mean() if (mask & (which == b)).any() else np.nan
                         for b in range(len(centres))])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.2), constrained_layout=True)
    ax1.axvspan(cfg.peak_start_hour, cfg.peak_end_hour, color="#f4f4f4", zorder=0)
    series = [("Weekday", weekday, BLUE), ("Weekend", ~weekday, ORANGE)]
    for label, mask, color in series:
        if mask.any():
            y = profile(mask)
            ax1.plot(centres, y, color=color, linewidth=2, label=label)
    grid_h = np.linspace(0, 24, 241)
    target = offered_load(cfg, grid_h, np.zeros_like(grid_h)) * (cfg.job_min_intensity + cfg.job_max_intensity) / 2
    ax1.plot(grid_h, target, color=INK_2, linewidth=1, linestyle=(0, (4, 3)), label="Offered load x mean intensity (weekday)")
    ax1.set_xlim(0, 24)
    ax1.set_xticks(range(0, 25, 3))
    ax1.set_ylim(0, max(0.7, float(np.nanmax(target)) * 1.15))
    ax1.set_xlabel("Hour of day (shaded: weekday peak window)")
    ax1.set_ylabel("Mean chip utilization")
    ax1.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    _title(ax1, "Daily load curve: utilization peaks 9am-5pm on weekdays")
    _style(ax1)

    days = a["time_s"] / 86400.0
    win = max(1, int(round(900 / cfg.save_every_s)))  # 15-minute smoothing
    smooth = np.convolve(room, np.ones(win) / win, mode="same")
    ax2.plot(days, smooth, color=BLUE, linewidth=1.2)
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    n_days = int(np.ceil(cfg.days))
    ax2.set_xticks(np.arange(n_days) + 0.5)
    ax2.set_xticklabels([names[(cfg.start_weekday + d) % 7] for d in range(n_days)])
    for d in range(n_days):
        if (cfg.start_weekday + d) % 7 >= 5:
            ax2.axvspan(d, d + 1, color="#f4f4f4", zorder=0)
    ax2.set_xlim(0, cfg.days)
    ax2.set_ylim(0, None)
    ax2.set_xlabel("Day of run (shaded: weekend)")
    ax2.set_ylabel("Mean chip utilization")
    _title(ax2, f"Room-mean utilization over the {cfg.days:g}-day run (15-min average)")
    _style(ax2)
    return fig


def _peak_mask(ds: Dataset) -> np.ndarray:
    a, cfg = ds.arrays, ds.config
    m = (a["day_of_week"] < 5) & (a["hour_of_day"] >= cfg.peak_start_hour + 1) & (a["hour_of_day"] < cfg.peak_end_hour)
    return m if m.any() else np.ones(a["time_s"].size, bool)


def _server_grid(ds: Dataset, values: np.ndarray) -> np.ndarray:
    """(levels, racks) grid of a per-server vector, top server in row 0."""
    spec = ds.config.layout_spec
    grid = np.full((spec.servers_per_rack, spec.n_racks), np.nan)
    grid[ds.servers["level"].to_numpy(), ds.servers["rack_id"].to_numpy()] = values
    return grid[::-1]


def _heat(ax, grid, cmap, label, fmt="{:.0f}", vmin=None, vmax=None):
    im = ax.imshow(grid, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    n_lvl, n_rack = grid.shape
    lo, hi = im.get_clim()
    for i in range(n_lvl):
        for j in range(n_rack):
            frac = (grid[i, j] - lo) / max(hi - lo, 1e-9)
            ax.text(j, i, fmt.format(grid[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if frac > 0.55 else INK)
    ax.set_xticks(range(n_rack))
    ax.set_xticklabels([f"R{j}" for j in range(n_rack)])
    ax.set_yticks(range(n_lvl))
    ax.set_yticklabels([str(n_lvl - 1 - i) for i in range(n_lvl)])
    ax.set_xlabel("Rack")
    ax.set_ylabel("Server level (0 = bottom)")
    ax.set_xticks(np.arange(-0.5, n_rack), minor=True)
    ax.set_yticks(np.arange(-0.5, n_lvl), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0, colors=INK_2, labelsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(label, color=INK_2, fontsize=9)
    cb.ax.tick_params(colors=INK_2, labelsize=8, length=0)
    cb.outline.set_visible(False)
    return im


def plot_rack_heatmap(ds: Dataset, mask: Optional[np.ndarray] = None, when: str = "weekday peak hours") -> plt.Figure:
    """Per-server mean coolant inlet temperature and mean chip temperature as a rack elevation."""
    a = ds.arrays
    if mask is None:
        mask = _peak_mask(ds)
    srv = ds.chips["server_id"].to_numpy()
    chip_mean = a["temp_true"][mask].mean(axis=0)
    per_server = np.bincount(srv, weights=chip_mean) / np.bincount(srv)
    inlet = a["t_inlet"][mask].mean(axis=0)
    n_racks = ds.config.layout_spec.n_racks
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(9, 2.2 * n_racks + 3), 4.8), constrained_layout=True)
    _heat(ax1, _server_grid(ds, inlet), SEQ_BLUE, "deg C", fmt="{:.1f}")
    _title(ax1, f"Server coolant inlet, mean over {when}")
    _heat(ax2, _server_grid(ds, per_server), SEQ_ORANGE, "deg C", fmt="{:.1f}")
    _title(ax2, f"Chip temperature per server, mean over {when}")
    return fig


def find_coupling_window(ds: Dataset, chip: Optional[int] = None, min_len: int = 45) -> Tuple[int, int, int, int]:
    """Find (chip, neighbour, start, stop): a stretch where ``chip``'s own load
    is constant while its upstream neighbour's load changes the most."""
    u = ds.arrays["util"]
    cps = ds.config.layout_spec.chips_per_server
    slot = ds.chips["slot"].to_numpy()
    candidates = [chip] if chip is not None else list(np.flatnonzero(slot == cps - 1)[:: max(1, ds.n_servers // 16)])
    best = None
    for c in candidates:
        nb = c - 1 if slot[c] > 0 else c + 1
        change = np.flatnonzero(np.diff(u[:, c]) != 0) + 1
        edges = np.concatenate([[0], change, [u.shape[0]]])
        for s, e in zip(edges[:-1], edges[1:]):
            if e - s < min_len:
                continue
            seg = u[s:e, nb]
            jumps = np.abs(np.diff(seg))
            if jumps.size == 0 or jumps.max() == 0:
                continue
            j = int(np.argmax(jumps))
            margin = min(j, len(seg) - 1 - j)
            score = float(jumps[j]) * min(margin, 30) / 30.0
            if best is None or score > best[0]:
                centre = s + j
                best = (score, int(c), int(nb), max(s, centre - 60), min(e, centre + 90))
    if best is None:
        c = int(candidates[0])
        return c, c - 1 if slot[c] > 0 else c + 1, 0, min(u.shape[0], 240)
    return best[1], best[2], best[3], best[4]


def plot_chip_vs_neighbor(ds: Dataset, chip: Optional[int] = None,
                          window: Optional[Tuple[int, int]] = None) -> plt.Figure:
    """One chip and its upstream neighbour in the same server: load on top,
    temperature below (same time axis, separate panels)."""
    a = ds.arrays
    c, nb, s, e = find_coupling_window(ds, chip)
    if window is not None:
        s, e = window
    t = (a["time_s"][s:e] - a["time_s"][s]) / 60.0
    row = ds.chips.iloc[c]
    lab_c = f"Chip {c} (slot {int(row.slot)}, downstream)"
    lab_n = f"Chip {nb} (slot {int(ds.chips.iloc[nb].slot)}, upstream neighbour)"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
    ax1.step(t, a["util"][s:e, c], where="post", color=BLUE, linewidth=2, label=lab_c)
    ax1.step(t, a["util"][s:e, nb], where="post", color=ORANGE, linewidth=2, label=lab_n)
    ax1.set_ylim(-0.05, 1.32)
    ax1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_ylabel("Utilization")
    ax1.legend(frameon=False, fontsize=9, loc="upper left", ncol=2, labelcolor=INK)
    _title(ax1, f"Load: chip {c} holds steady while its neighbour's load changes (server {int(row.server_id)})")
    _style(ax1)
    ax2.plot(t, a["temp_obs"][s:e, c], color=BLUE, linewidth=0.8, alpha=0.45)
    ax2.plot(t, a["temp_true"][s:e, c], color=BLUE, linewidth=2, label=lab_c)
    ax2.plot(t, a["temp_obs"][s:e, nb], color=ORANGE, linewidth=0.8, alpha=0.45)
    ax2.plot(t, a["temp_true"][s:e, nb], color=ORANGE, linewidth=2, label=lab_n)
    ax2.set_ylabel("Temperature, deg C")
    ax2.set_xlabel("Minutes (thick: true temperature, thin: sensor reading)")
    _title(ax2, "Temperature: the downstream chip moves with its neighbour through preheated coolant and conduction")
    _style(ax2)
    return fig


def plot_matrix(M: np.ndarray, title: str, label: str, block: Optional[int] = None) -> plt.Figure:
    """Heatmap of a coupling matrix (D or the influence matrix)."""
    fig, ax = plt.subplots(figsize=(5.6, 4.8), constrained_layout=True)
    im = ax.imshow(M, cmap=SEQ_BLUE, aspect="equal", vmin=0)
    if block:
        for k in range(block, M.shape[0], block):
            ax.axhline(k - 0.5, color="white", linewidth=0.8)
            ax.axvline(k - 0.5, color="white", linewidth=0.8)
    ax.set_xlabel("Source (heat producer)")
    ax.set_ylabel("Receiver")
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(label, color=INK_2, fontsize=9)
    cb.ax.tick_params(colors=INK_2, labelsize=8, length=0)
    cb.outline.set_visible(False)
    _title(ax, title)
    return fig


def save_sanity_plots(ds: Dataset, out_dir: Union[str, Path] = "docs", prefix: str = "") -> Dict[str, Path]:
    """Write the three sanity plots; returns {name: path}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = {
        "daily_load_curve": plot_daily_load(ds),
        "rack_heatmap": plot_rack_heatmap(ds),
        "chip_vs_neighbor": plot_chip_vs_neighbor(ds),
    }
    paths = {}
    for name, fig in figs.items():
        paths[name] = out_dir / f"{prefix}{name}.png"
        fig.savefig(paths[name], dpi=200, facecolor="white")
        plt.close(fig)
    return paths
