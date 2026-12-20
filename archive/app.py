"""Streamlit explorer for the dcsim generator.

    streamlit run app.py

Move the sliders, look at the plots, press Export to write the dataset
(data.npz + CSV tables + config.yaml with the seed) to ./exports/<name>/.
"""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import dcsim
from dcsim import plots
from dcsim.config import LAYOUTS, PRESETS, SCHEDULER_POLICIES, SimConfig

st.set_page_config(page_title="dcsim: data-center thermal generator", layout="wide")

EXPORT_ROOT = Path(os.environ.get("DCSIM_EXPORT_DIR", Path(__file__).resolve().parent / "exports"))
DEFAULTS = SimConfig()
SLIDER_KEYS = ("loop_coupling", "intra_server_coupling", "heterogeneity", "scheduler_policy",
               "sensor_noise", "layout", "days", "seed")


@st.cache_resource(max_entries=6, show_spinner="Simulating...")
def simulate(params: tuple) -> dcsim.Dataset:
    return dcsim.generate(strict=False, **dict(params))


def apply_preset() -> None:
    cfg = dcsim.preset_config(st.session_state["preset"])
    for key in SLIDER_KEYS:
        st.session_state[key] = getattr(cfg, key)
    st.session_state["days"] = int(cfg.days)


for key in SLIDER_KEYS:
    st.session_state.setdefault(key, int(DEFAULTS.days) if key == "days" else getattr(DEFAULTS, key))

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Parameters")
    st.selectbox("Start from preset", list(PRESETS), key="preset", on_change=apply_preset,
                 help="Loads the preset's values into the controls below.")
    st.slider("loop_coupling", 0.0, 3.0, step=0.05, key="loop_coupling",
              help="Multiplier on the temperature rise of the rack, CDU and facility cooling loops.")
    st.slider("intra_server_coupling", 0.0, 3.0, step=0.05, key="intra_server_coupling",
              help="Multiplier on coolant preheating by upstream chips and chip-to-chip conduction.")
    st.slider("heterogeneity", 0.0, 0.2, step=0.005, format="%.3f", key="heterogeneity",
              help="Relative spread of per-chip R and C (coolant flow x0.5, loop resistance x1, sensor offset x10 C). 0 = identical chips.")
    st.slider("sensor_noise (deg C)", 0.0, 1.0, step=0.01, key="sensor_noise")
    st.selectbox("scheduler_policy", list(SCHEDULER_POLICIES), key="scheduler_policy")
    st.selectbox("layout", list(LAYOUTS), key="layout",
                 format_func=lambda k: f"{k}: {LAYOUTS[k].n_racks} racks x {LAYOUTS[k].servers_per_rack} servers x "
                                       f"{LAYOUTS[k].chips_per_server} chips = {LAYOUTS[k].n_chips}")
    st.slider("days", 1, 14, key="days")
    st.number_input("seed", min_value=0, max_value=2**31 - 1, step=1, key="seed")

params = {k: st.session_state[k] for k in SLIDER_KEYS}
params["days"] = float(params["days"])
params["seed"] = int(params["seed"])
ds = simulate(tuple(sorted(params.items())))
a, cfg = ds.arrays, ds.config

# ------------------------------------------------------------------ header
st.title("Data-center thermal data generator")
st.caption(ds.summary())

checks = ds.meta["checks"]
failed = [c for c in checks if c["status"] == "fail"]
cols = st.columns(5)
cols[0].metric("Chips", ds.n_chips)
cols[1].metric("Mean utilization", f"{a['util'].mean():.2f}")
cols[2].metric("Chip temperature range", f"{a['temp_true'].min():.0f}-{a['temp_true'].max():.0f} C")
cols[3].metric("Time throttled", f"{100 * a['throttle'].mean():.2f} %")
cols[4].metric("Generation time", f"{ds.meta['generation_seconds']:.1f} s")
if failed:
    st.error("Sanity checks failed (export is disabled): " + "; ".join(f"{c['name']}: {c['detail']}" for c in failed))
with st.expander("Sanity checks", expanded=bool(failed)):
    st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")


def show(fig) -> None:
    st.pyplot(fig, width="stretch")
    plt.close(fig)


tab_load, tab_heat, tab_chip, tab_graph, tab_tables = st.tabs(
    ["Load", "Rack heat map", "Chip vs neighbour", "Cooling loops", "Tables"])

with tab_load:
    show(plots.plot_daily_load(ds))

with tab_heat:
    n_days = int(np.ceil(cfg.days))
    c1, c2 = st.columns(2)
    choice = c1.radio("Average over", ["Weekday peak hours", "Whole run", "One hour"], horizontal=True)
    if choice == "One hour":
        hour = c2.slider("Hour of run", 0, int(cfg.days * 24) - 1, min(13, int(cfg.days * 24) - 1))
        mask = (a["time_s"] >= hour * 3600) & (a["time_s"] < (hour + 1) * 3600)
        when = f"hour {hour} of the run"
    elif choice == "Whole run":
        mask, when = np.ones(ds.n_steps, bool), "the whole run"
    else:
        mask, when = None, "weekday peak hours"
    show(plots.plot_rack_heatmap(ds, mask=mask, when=when))

with tab_chip:
    auto_chip, _, _, _ = plots.find_coupling_window(ds)
    c1, c2 = st.columns([1, 3])
    chip = c1.number_input("Chip id", 0, ds.n_chips - 1, int(auto_chip),
                           help="The neighbour is the chip one slot upstream in the same server.")
    show(plots.plot_chip_vs_neighbor(ds, chip=int(chip)))

with tab_graph:
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4.2), constrained_layout=True)
        days = a["time_s"] / 86400.0
        ax.plot(days, a["t_ambient"], lw=0.8, label="ambient (wet-bulb)")
        ax.plot(days, a["t_facility"], lw=0.8, label="facility water")
        for k in range(a["t_cdu"].shape[1]):
            ax.plot(days, a["t_cdu"][:, k], lw=0.8, label=f"CDU {k} supply")
        ax.set_xlabel("day")
        ax.set_ylabel("deg C")
        ax.set_title("Cooling-loop temperatures")
        ax.legend(fontsize=8)
        show(fig)
    with c2:
        off = a["influence"].copy()
        np.fill_diagonal(off, 0.0)
        show(plots.plot_matrix(off * 1000, "True chip-to-chip influence (diagonal removed)", "K per kW",
                               block=cfg.layout_spec.chips_per_server * cfg.layout_spec.servers_per_rack))
    st.caption("Loop temperatures are `t_ambient`, `t_facility`, `t_cdu` (and `t_rack`) in data.npz; the influence "
               "matrix is hidden ground truth, saved as `influence`. Blocks are racks.")

with tab_tables:
    st.subheader("Static chip table (with hidden ground truth)")
    st.dataframe(ds.chips, hide_index=True, width="stretch", height=260)
    st.subheader("Job table")
    st.dataframe(ds.jobs.head(500), hide_index=True, width="stretch", height=260)
    st.subheader("Full config")
    st.json(cfg.to_dict(), expanded=False)

# ------------------------------------------------------------------ export
st.divider()
st.subheader("Export")
default_name = f"{ds.meta.get('preset') or 'custom'}_seed{cfg.seed}"
c1, c2 = st.columns([2, 1])
name = c1.text_input("Dataset name", default_name, help=f"Written to {EXPORT_ROOT}/<name>/")
safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name).strip(".") or default_name
c2.write("")
c2.write("")
if c2.button("Export data + config + seed", type="primary", disabled=bool(failed), key="export"):
    target = dcsim.save_dataset(ds, EXPORT_ROOT / safe)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(target.iterdir()):
            if f.is_file():
                z.write(f, arcname=f"{safe}/{f.name}")
    st.session_state["export_zip"] = (safe, buf.getvalue(), str(target))
if "export_zip" in st.session_state:
    saved_name, payload, where = st.session_state["export_zip"]
    st.success(f"Saved {saved_name} to {where} (data.npz, CSV tables, config.yaml with seed {cfg.seed}).")
    st.download_button("Download as zip", payload, file_name=f"{saved_name}.zip", mime="application/zip")
    st.code(f'import dcsim\ndata, arrays, ds = dcsim.load_dataset("{where}")', language="python")
