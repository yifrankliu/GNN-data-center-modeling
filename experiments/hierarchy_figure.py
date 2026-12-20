"""Figure: the generator's coupling is nested by the cooling hierarchy."""
import sys
sys.path.insert(0, ".")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

import dcsim
from dcsim.layout import build_tables
from dcsim.thermal import build_hardware, build_state_space, simulate_thermal

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

cfg = dcsim.SimConfig(heterogeneity=0.0)
spec = cfg.layout_spec
chips, servers, racks = build_tables(spec)
hw = build_hardware(cfg, chips, servers, racks)
ss = build_state_space(cfg, hw)
N = len(chips)
per_rack = spec.servers_per_rack * spec.chips_per_server

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw=dict(width_ratios=[1.0, 1.15]), constrained_layout=True)

# ---- left: true influence matrix
G = ss.gain * 1000.0                       # K per kW
np.fill_diagonal(G, np.nan)
im = ax1.imshow(G, cmap=SEQ, norm=LogNorm(vmin=0.02, vmax=5.0), interpolation="nearest")
for b in range(per_rack, N, per_rack):
    ax1.axhline(b - 0.5, color="white", lw=2 if b % (per_rack * spec.racks_per_cdu) == 0 else 0.8)
    ax1.axvline(b - 0.5, color="white", lw=2 if b % (per_rack * spec.racks_per_cdu) == 0 else 0.8)
centres = [per_rack * (r + 0.5) - 0.5 for r in range(spec.n_racks)]
labels = [f"rack {r}\nCDU {r // spec.racks_per_cdu}" for r in range(spec.n_racks)]
ax1.set_xticks(centres, labels)
ax1.set_yticks(centres, labels)
ax1.tick_params(length=0)
ax1.set_xlabel("chip that is heated")
ax1.set_ylabel("chip that warms up")
ax1.set_title("True influence between chips (hidden ground truth).\nDark cells: chips downstream on the same "
              "line (about 2.5)", loc="left", color=INK, fontsize=11)
cb = fig.colorbar(im, ax=ax1, shrink=0.8, pad=0.02)
cb.set_label("warming per kW of heating, deg C (log scale)")
cb.outline.set_visible(False)
vals = dict(other=G[100, 0], cdu=G[40, 0], rack=G[5, 0])
ax1.text(centres[3], centres[0], f"other CDU\n{vals['other']:.3f}", ha="center", va="center", color=INK, fontsize=9)
ax1.text(centres[1], centres[0], f"same CDU\n{vals['cdu']:.3f}", ha="center", va="center", color=INK, fontsize=9)
ax1.text(per_rack * 0.24, per_rack * 0.74, f"same\nrack\n{vals['rack']:.3f}", ha="center", va="center", color=INK, fontsize=8.5)

# ---- right: step response
minutes = 150
util = np.zeros((minutes + 30, N), np.float32)
loaded = (chips["rack_id"].to_numpy() == 0) & (chips["server_id"].to_numpy() != 0)
util[30:, loaded] = 1.0
ta = np.full(util.shape[0], cfg.t_ambient_mean_c)
sim = simulate_thermal(cfg, hw, ss, util, ta)
t = np.arange(util.shape[0]) - 30
series = [(0, "idle chip in the same rack", BLUE), (per_rack, "chip in the other rack on the same CDU", ORANGE),
          (2 * per_rack, "chip on the other CDU", AQUA)]
for chip, name, color in series:
    rise = sim["temp"][:, chip] - sim["temp"][29, chip]
    ax2.plot(t, rise, color=color, lw=2)
    ax2.text(t[-1] + 2, rise[-1], f"{name}\n+{rise[-1]:.2f} C", color=INK, va="center", fontsize=9)
    ax2.plot([t[-1]], [rise[-1]], "o", color=color, ms=6, mec="white", mew=1.5)
ax2.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 3)))
ax2.text(55, 2.75, f"At minute 0, {int(loaded.sum())} chips in rack 0\ngo from idle to full load", color=MUTED, va="center", fontsize=9)
ax2.set_xlim(-30, minutes + 62)
ax2.set_ylim(top=3.7)
ax2.set_xticks(range(-30, minutes + 1, 30))
ax2.grid(axis="y", color=GRID, lw=0.8)
ax2.set_axisbelow(True)
ax2.spines["left"].set_visible(False)
ax2.tick_params(axis="y", length=0)
ax2.set_xlabel("minutes after the load step")
ax2.set_ylabel("temperature rise, deg C")
ax2.set_title("Three chips whose own load did not change: the step is felt less,\nand later, the higher the loop they share with rack 0", loc="left", color=INK, fontsize=11, pad=10)
fig.savefig("experiments/hierarchy.png", dpi=150, facecolor="white")
print({k: round(float(v), 4) for k, v in vals.items()}, [round(float(sim["temp"][-1, c] - sim["temp"][29, c]), 3) for c, _, _ in series])
