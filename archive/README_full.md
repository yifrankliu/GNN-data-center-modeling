# dcsim: synthetic data-center thermal data

S&DS 3650 final project. `dcsim` simulates a small liquid-cooled data hall (chips on cold
plates, racks, CDUs, a facility water loop and a cooling tower) and writes per-chip
temperature time series together with the hidden physics that produced them.
The data exist so that a GNN, an MLP and per-node ridge regression can be compared on
per-chip temperature prediction while the amount of thermal coupling and chip-to-chip
heterogeneity is under our control.

- Returning from the build? Read [HANDOFF.md](HANDOFF.md) first.
- Building models on this data? Read [docs/for_teammates.md](docs/for_teammates.md).
- Validation experiments and their results: [docs/results.md](docs/results.md).

**Note (19 Dec 2026).** The generator was converted from an air-cooled room to this
liquid-cooled, hierarchical model. `HANDOFF.md`, `docs/results.md`, `docs/for_teammates.md`
and the stored runs in `experiments/results/` were written for the air-cooled version and
have not been redone; this file describes the current code.

## Install and regenerate

```bash
pip install -r requirements.txt
pip install -e .
```

Generated data are **not** in git (`data/` and `exports/` are ignored). Regenerate all eight
presets (about 25 s and 200 MB in total) with:

```bash
python -m dcsim generate --all
```

Output is deterministic: the same seed and config give bit-identical arrays, so everyone
who runs that command gets the same datasets.

```bash
python -m dcsim generate --preset base                 # one preset -> data/base/
python -m dcsim generate --preset base --seed 7 --name base_seed7
python -m dcsim generate --preset base --set heterogeneity=0.05 --set days=3 --name small
python -m dcsim plots --preset base --out docs         # the sanity plots below
python -m dcsim list                                   # presets and every default
streamlit run app.py                                   # interactive explorer + export
pytest                                                 # 64 tests, about 50 s
```

## Validation experiments

`experiments/` holds three small untuned baselines (per-node ridge, flattened MLP, GCN) and the
sweeps that check the generator's knobs do what they should. Results, with a table and a plot
per experiment, are in [docs/results.md](docs/results.md).

```bash
python -m experiments.run --exp coupling --workers 4   # one experiment (about 3 min)
python -m experiments.run --exp all --workers 4        # everything (about 45 min on 4 cores)
python -m experiments.diagnostics                      # ridge with nonlinear features
python -m experiments.report                           # rebuild docs/img and the tables in docs/results.md
```

Finished runs are cached in `experiments/results/runs.jsonl` (in git) and skipped on a rerun.
The baselines use plain `torch` on the numpy arrays; `torch_geometric` is only needed for the PyG `Data` object.

## Loading data

```python
import dcsim

data, arrays, ds = dcsim.load_dataset(
    "base",                # preset name, saved folder, dict of parameters, SimConfig or Dataset
    level="chip",          # "chip" | "server" | "rack" | "cdu"
    graph="geometric",     # "hierarchy" | "geometric" | "true" | "random" | "none"
    train_days=None,       # first N days for training; None = everything before validation
    horizon=1,             # steps ahead (1 step = 60 s)
    target="delta_temp",   # "delta_temp" -> T[k+h] - T[k];  "temp" -> T[k+h]
)
```

A preset name is loaded from `data/<name>/` if it is there, otherwise it is generated and
saved there first.

`arrays` (numpy):

| key | shape | meaning |
|---|---|---|
| `X` | (T, n_nodes, F) | features of sample k, known at time t_k |
| `Y` | (T, n_nodes) | target from sensor temperatures |
| `Y_true` | (T, n_nodes) | the same target from true temperatures (no sensor offset or noise) |
| `feature_names` | F | default: `temp_obs, util, power, throttle, t_ambient, hour_sin, hour_cos, is_weekday, slot_frac, height_frac, is_row_end` |
| `train_idx`, `val_idx`, `test_idx` | | chronological indices into the first axis of `X` |
| `edge_index`, `edge_type`, `edge_dist`, `edge_weight` | (2, E), (E,) ... | the chosen graph; row 0 = source, row 1 = target |
| `pos` | (n_nodes, 3) | x, y, z in metres |
| `x_mean`, `x_std`, `y_mean`, `y_std` | | train-split statistics (applied if `normalize=True`) |
| `node_mask`, `node_level` | (n_nodes,) | which nodes are chips, and each node's level (only differs from "all chips" with `graph="hierarchy"`) |
| `sample_index`, `time_s`, `hour_of_day`, `day_of_week`, `t_ambient`, `temp_now` | (T, ...) | bookkeeping |

`data` is a `torch_geometric.data.Data` holding the same thing node-major, as PyG expects:
`x` (n_nodes, T, F), `y` (n_nodes, T), `edge_index`, `edge_attr` = [type, distance],
`edge_weight`, `pos`, `train_idx`, `val_idx`, `test_idx`, `feature_names`. `data.x[:, t]`
is the node-feature matrix of sample `t`. `ds` is the raw `Dataset` (every saved array,
the static tables and the config).

Optional keyword arguments: `history` (lagged copies of the dynamic features), `include_static`,
`include_global`, `include_server_coolant` (server coolant inlet/outlet temperature as features),
`include_loop_sensors` (rack, CDU and facility loop temperatures as features),
`known_future_load` (mean scheduled load over the horizon), `normalize`, `graph_seed`, `true_k`,
`data_dir`, `cache`.

**Timing convention.** Sample k is the state at the start of minute k: `temp[k]` is the
temperature then, and `util[k]`, `power[k]`, `throttle[k]` are the values applied from that
moment (jobs start and stop on the 60 s scheduler tick). So `temp[k+1]` is the response to
`(temp[k], util[k])`, and a one-step model needs no future information.

**Split.** Chronological: test = the last 2 days, validation = the 2 days before, train = the
first 10 days (or the first `train_days`). The run starts on a Tuesday, so validation
(Fri, Sat) and test (Sun, Mon) each contain one working day and one weekend day.

**Graphs.**

- `hierarchy` (chip level only): the plumbing. The node list is the chips followed by one node
  per rack, per CDU and one for the facility loop. Edges join neighbouring chips on a
  cold-plate line and every child to its parent, in both directions, with a type each
  (0 chain_down, 1 chain_up, 2 up, 3 down). The added nodes get the mean of the features of
  the chips below them plus four one-hot level columns; their targets are 0, so train and
  score on `node_mask` only.
- `geometric`: what a floor plan shows. Chips in the same server, plus all chip pairs between
  physically adjacent servers (above/below, neighbouring rack, across the aisle). Edge weight
  `exp(-distance / 0.4 m)`. In a liquid-cooled hall proximity carries no heat, so this graph
  is a control.
- `true`: the 16 strongest incoming entries per node of the true steady-state gain matrix
  `influence[i, j] = dT_i / dP_j` (directed; weight = gain / largest gain). Empty when both
  coupling knobs are 0.
- `random`: same edge count and in-degree as the geometric graph, random sources.
- `none`: no edges.

Low-level access:

```python
ds = dcsim.generate(preset="base")              # or dcsim.generate(heterogeneity=0, seed=1, days=3)
ds.temp_obs, ds.util, ds.chips, ds.jobs         # arrays and tables
ds.save("data/my_run")                          # runs the checks, then writes the folder
ds = dcsim.load_saved("data/my_run")
```

## What a saved dataset contains

```
data/base/
  data.npz      compressed arrays (below)
  chips.csv     static chip table with hidden ground truth
  servers.csv   static server table (position, hidden coolant flow)
  racks.csv     static rack table (its CDU, hidden loop resistance)
  cdus.csv      static CDU table (hidden loop resistance)
  jobs.csv      job table
  edges.csv     geometric chip adjacency (source, target, type, distance)
  config.yaml   full config, seed, git commit, check results, content hash, array glossary
```

`data.npz` (K = 20160 samples, N = 128 chips, S = 32 servers, R = 4 racks, 2 CDUs, L = 7 loops
for the base preset):

| array | shape | |
|---|---|---|
| `util` | (K, N) | chip utilization in [0, 1] |
| `power` | (K, N) | chip power after throttling, W |
| `temp_true` | (K, N) | true chip temperature, deg C |
| `temp_obs` | (K, N) | sensor reading, deg C |
| `throttle` | (K, N) | bool |
| `t_rack` | (K, R) | rack-loop temperature = coolant inlet of the rack's servers, deg C |
| `t_cdu` | (K, n_cdu) | CDU secondary supply temperature, deg C |
| `t_facility` | (K,) | facility water temperature leaving the cooling tower, deg C |
| `t_inlet`, `t_outlet` | (K, S) | server coolant inlet / outlet, deg C |
| `t_ambient`, `hour_of_day`, `day_of_week`, `time_s` | (K,) | global series (0 = Monday) |
| `loop_level`, `loop_parent`, `loop_members` | (L,), (L,), (L, N) | the loop tree: loops are ordered racks, CDUs, facility |
| `loop_resistance`, `loop_tau` | (L,) | true approach resistance actually used (K/W) and lag (s) of each loop |
| `G_cond` | (N, N) | true chip-chip conduction matrix actually used, W/K |
| `influence` | (N, N) | true steady-state gain dT_i/dP_j over all coupling paths, K/W |
| `loop_influence` | (L, N) | true steady-state gain of each loop temperature per watt in each chip, K/W |
| `hier_node_level`, `hier_edge_index`, `hier_edge_type` | (N + L,), (2, E), (E,) | the hierarchy graph (chips, then loops) |
| `geo_{chip,server,rack,cdu}_edge_{index,type,dist}` | | floor-plan adjacency at four levels |
| `train_idx`, `val_idx`, `test_idx` | | chronological split |

`chips.csv`: `chip_id, rack_id, cdu_id, server_id, slot, row, col, level, x, y, z, is_row_end`
and the hidden `R_k_per_w, C_j_per_k, sensor_offset_c, coolant_flow_lpm`. `jobs.csv`: `job_id,
arrival_tick, start_tick, end_tick, arrival_time_s, start_time_s, end_time_s, wait_s,
duration_s, n_chips, intensity, chips` (space-separated chip ids; ticks are relative to dataset
start, so jobs that began in the burn-in have negative ticks).

## The model

Layout A is 2 CDUs x 2 racks x 8 servers x 4 chips = 128 chips in one row. The chips of a
server sit in series on one cold-plate line; slot 0 gets the coolant first and slot 3 last.
Consecutive racks share a CDU, and every CDU hangs off one facility water loop that rejects
heat through a cooling tower. The hall is simulated for 14 days with a 5 s step and saved
every 60 s.

**Workload.** Jobs arrive as a non-homogeneous Poisson process with rate

```
lambda(t) = load(t) * n_chips / (E[size] * E[duration])
load(t)   = offpeak_load + (peak_load - offpeak_load) * window(hour) * [weekday]
```

where `window` is 1 between 9:00 and 17:00 with half-hour logistic ramps. Durations are
lognormal (median 20 min, sigma 0.8, clipped to 1 min - 12 h, rounded up to whole minutes).
Each job takes a uniform 1-8 chips at one uniform intensity in [0.3, 1.0]. A chip runs one job
at a time; jobs wait in a strict FIFO queue when too few chips are free. The scheduler places
a job on free chips by policy: `random` (uniform), `pack` (fill the fullest servers first) or
`spread` (one chip at a time from the emptiest servers).

**Power.** `P_i = (P_idle + (P_max - P_idle) * u_i) * (0.7 if throttled else 1)`, with
`P_idle = 150 W`, `P_max = 1000 W`.

**Chip temperature.** One RC node per chip, cooled by a cold plate:

```
C_i dT_i/dt = P_i - q_i + sum_j G_ij (T_j - T_i)
q_i         = (T_i - T_cool_i) / R_i
T_cool_i    = theta_rack(i) + intra_server_coupling * sum_{j upstream of i} q_j / (rho * c_p * V)
```

`q_i` is the heat chip i hands to the coolant, so a downstream chip sees coolant preheated by
everything upstream of it on the same line. `rho * c_p * V` is the heat-capacity rate of the
server's coolant stream (water at 6 L/min: 417 W/K, so a fully loaded 4 kW server heats its
coolant by 9.6 C). `G_ij = intra_server_coupling * 0.6 W/K` between adjacent slots of a server
and 0 otherwise. Nominal `R = 0.05 K/W`, `C = 800 J/K` (time constant 40 s).

**Cooling loops.** The coolant is a tree of loops, and each loop is one temperature state:
one per rack (the rack manifold, which is the coolant inlet of every server in the rack), one
per CDU (its secondary supply) and one for the facility water:

```
tau_n dtheta_n/dt = theta_parent(n) + loop_coupling * r_n * Q_n - theta_n
Q_n               = sum of q_i over every chip below loop n
r_n               = approach_level / (number of chips below n * P_max)
```

The parent of a rack is its CDU, the parent of a CDU is the facility loop, and the parent of
the facility loop is the outdoor wet-bulb temperature. So in steady state each loop sits
above its parent by its *approach* times its load fraction: 1.5 C for a rack, 4 C for a CDU
and 4 C for the cooling tower at full load, with lags of 1, 5 and 30 minutes. The rack term
is a stand-in for what a rack shares (manifold and the air-cooled remainder); the CDU and
tower terms are the usual heat-exchanger approach temperatures. Each level can be switched
off on its own with `rack_coupling`, `cdu_coupling` and `facility_coupling`.

Because of this tree the true influence of one chip on another is nested: at identical chips
`influence[i, j]` is the sum of `r_n` over the loops that contain both, so it depends only on
the lowest loop they share (same rack > same CDU > same hall), plus the preheat term for a
chip downstream on the same line.

**Throttle.** A chip throttles (power x 0.7) when it exceeds 90 C and releases below 88 C.

**Ambient.** Outdoor wet-bulb temperature: 20 C mean, a 3 C diurnal sinusoid peaking at 15:00,
and an Ornstein-Uhlenbeck term (std 0.5 C, 2 h correlation time). It is the only outside
input besides chip power.

**Sensors.** `temp_obs = temp_true + offset_i + noise`, with a fixed per-chip offset and white
noise of std `sensor_noise`.

**Heterogeneity.** With `h = heterogeneity` and independent standard normal draws `z` clipped
to +-2: `R_i = R * exp(h z)`, `C_i = C * exp(h z)`, server coolant flow `V_s = V * exp(0.5 h z)`,
loop resistance `r_n * exp(h z)`, sensor offset `= 10 C * h * z`. The draws depend only on the
seed, so changing `h` rescales the same pattern, and `h = 0` gives identical chips.

**Integration.** Everything except the throttle is linear, so with the state
`x = [T_chips, theta_loops]` the model is assembled once as `dx/dt = A x + B P + c T_ambient`
and stepped with the exact zero-order-hold discretisation (matrix exponential) at 5 s; the
throttle state is re-evaluated every 5 s. A test re-integrates the equations above with a
0.25 s explicit Euler loop and matches to within 0.05 C. The run starts from the steady state
of the first tick and discards a 6-hour burn-in.

**Randomness.** Five independent streams derived from the seed: job trace, placement, hardware,
sensors, ambient. Presets that differ only in physics therefore share the job trace and
placement exactly.

![The coupling is nested by the cooling hierarchy](docs/hierarchy.png)

Left: the true influence matrix for identical chips. Right: 28 chips in rack 0 step from idle
to full load; an idle chip in the same rack, a chip in the other rack on the same CDU and a
chip on the other CDU warm by 3.3, 2.2 and 0.7 C, with lags of about 1, 5 and 30 minutes.

## Parameters

Exposed (also the sliders in `app.py`):

| parameter | default | meaning |
|---|---|---|
| `loop_coupling` | 1.0 | multiplier on every loop's approach resistance `r_n` (rack, CDU, facility) |
| `intra_server_coupling` | 1.0 | multiplier on coolant preheat and chip-chip conduction |
| `heterogeneity` | 0.02 | relative spread (std) of per-chip R and C; also scales coolant-flow spread (x0.5), loop-resistance spread (x1) and sensor offset (x10 C). 0 = identical chips |
| `scheduler_policy` | random | `random`, `pack` or `spread` |
| `sensor_noise` | 0.1 | sensor white-noise std, deg C |
| `layout` | A | `A` 2 CDUs x 2 racks x 8 x 4 = 128 chips; `B` two rows, one CDU per row of 3 racks, 6x8x4 = 192; `C` 3 CDUs x 2 racks x 10 servers x 2 chips = 120 |
| `days` | 14.0 | simulated length |
| `seed` | 3650 |  |

Everything else (`dcsim.SimConfig`, all overridable through `generate(**params)` or `--set`):

| parameter | default | meaning |
|---|---|---|
| `dt_s` | 5.0 | thermal integration step, s |
| `save_every_s` | 60.0 | saved sample period and scheduler tick, s |
| `start_weekday` | 1 | weekday of day 0 (0 = Monday) |
| `burn_in_hours` | 6.0 | simulated before t = 0 and discarded |
| `offpeak_load` | 0.25 | offered load (fraction of chips busy) nights and weekends |
| `peak_load` | 0.8 | offered load 9am-5pm on weekdays |
| `peak_start_hour` | 9.0 |  |
| `peak_end_hour` | 17.0 |  |
| `ramp_hours` | 0.5 | width of the logistic ramps |
| `job_duration_median_min` | 20.0 | lognormal median |
| `job_duration_sigma` | 0.8 | lognormal shape |
| `job_duration_max_hours` | 12.0 | clip |
| `job_min_chips` | 1 |  |
| `job_max_chips` | 8 |  |
| `job_min_intensity` | 0.3 |  |
| `job_max_intensity` | 1.0 |  |
| `p_idle_w` | 150.0 | idle chip power, W |
| `p_max_w` | 1000.0 | full-load chip power, W |
| `rho_coolant` | 997.0 | kg/m^3 (water) |
| `cp_coolant` | 4180.0 | J/(kg K) |
| `coolant_flow_lpm` | 6.0 | per-server coolant flow, L/min |
| `t_ambient_mean_c` | 20.0 | outdoor wet-bulb temperature seen by the cooling tower |
| `t_ambient_diurnal_amp_c` | 3.0 |  |
| `t_ambient_noise_c` | 0.5 | OU std |
| `t_ambient_noise_tau_h` | 2.0 | OU correlation time |
| `rack_approach_c` | 1.5 | rack coolant inlet above CDU supply at full rack load |
| `cdu_approach_c` | 4.0 | CDU supply above facility water at full CDU load |
| `tower_approach_c` | 4.0 | facility water above ambient at full hall load |
| `rack_tau_s` | 60.0 | lag of the rack loop, s |
| `cdu_tau_s` | 300.0 | lag of the CDU loop, s |
| `facility_tau_s` | 1800.0 | lag of the facility loop, s |
| `rack_coupling` | 1.0 | per-level multiplier on the rack loops' `r_n` |
| `cdu_coupling` | 1.0 | per-level multiplier on the CDU loops' `r_n` |
| `facility_coupling` | 1.0 | per-level multiplier on the facility loop's `r_n` |
| `r_chip_k_per_w` | 0.05 | chip-to-coolant resistance |
| `c_chip_j_per_k` | 800.0 | chip heat capacity |
| `g_cond_w_per_k` | 0.6 | adjacent-slot conductance at coupling 1 |
| `throttle_temp_c` | 90.0 |  |
| `throttle_factor` | 0.7 | power multiplier while throttled |
| `throttle_hysteresis_c` | 2.0 | release at `throttle_temp_c` minus this |
| `hetero_r_coef` | 1.0 | std(log R) = heterogeneity x this |
| `hetero_c_coef` | 1.0 | std(log C) = heterogeneity x this |
| `hetero_flow_coef` | 0.5 | std(log coolant flow) = heterogeneity x this |
| `hetero_loop_coef` | 1.0 | std(log loop resistance) = heterogeneity x this |
| `hetero_offset_c` | 10.0 | std(sensor offset) = heterogeneity x this, deg C |
| `hetero_clip_sigma` | 2.0 | draws are clipped to +- this many sigma |
| `val_days` | 2.0 |  |
| `test_days` | 2.0 |  |

## Presets

| preset | changes from base | seed |
|---|---|---|
| `base` | none | 3650 |
| `coupling_zero` | `loop_coupling = 0`, `intra_server_coupling = 0` | 3650 |
| `coupling_low` | both 0.5 | 3650 |
| `coupling_high` | both 2.0 | 3650 |
| `hetero_zero` | `heterogeneity = 0` | 3650 |
| `hetero_high` | `heterogeneity = 0.10` | 3650 |
| `layout_b` | `layout = B` | 3651 |
| `layout_c` | `layout = C` | 3652 |

The six layout-A presets share the seed, hence the same jobs on the same chips and the same
underlying hardware draws.

## Checks

Run on every dataset before it is saved (`generate` raises unless `strict=False`; `save`
refuses unless `force=True`) and repeated as tests:

| check | how |
|---|---|
| temperatures stay within 15-105 C | min/max of `temp_true` and `temp_obs`; tested on all eight presets |
| zero coupling means no cross-talk | before saving: every off-diagonal steady-state gain is exactly 0. Test: regenerate with other chips' load replaced by noise and require a bit-identical trajectory for the chip |
| `heterogeneity = 0` gives identical chips | R, C, coolant-flow ranges are exactly 0 and offsets are 0 |
| same seed, same output | content hash over all arrays (stored in `config.yaml`); test compares two runs array by array |
| 14 days in under 30 s | timed on every run (about 2 s on a laptop-class CPU) and tested |

Extreme slider combinations (for example both couplings at 3 with heterogeneity 0.15) can
push a chip past 105 C because a fixed 30 % power cut cannot always hold it; those datasets
fail the range check and are not saved.

## Sanity plots

Base preset, written by `python -m dcsim plots --preset base --out docs`.

![Daily load curve](docs/daily_load_curve.png)

![Rack heat map](docs/rack_heatmap.png)

Coolant inlet is the same for every server in a rack (they share the rack loop) and differs
only slightly between racks; chip temperatures vary with each server's load.

![One chip and its neighbour](docs/chip_vs_neighbor.png)

Chip 35 keeps a constant load; its temperature still follows the load of the chip just
upstream of it.

## Design choices

- **Loops as lumped states.** Each rack, CDU and the facility loop is one temperature with an
  approach resistance and a lag. There is no pipe-flow or pump model; flows are fixed.
- **Approach scales with load.** A loop sits above its parent by `approach * load fraction`,
  which is how heat-exchanger approach temperatures behave to first order.
- **The facility loop sees the chips' heat directly**, not the heat the CDUs have passed on,
  so the CDU lag does not delay the tower. Energy balances in steady state.
- **Chips in series on the cold-plate line** (slot 0 to slot 3), so "upstream" is unambiguous.
- **Preheat uses the heat a chip gives the coolant** (`q_j`), not its electrical power.
- **1000 W / 150 W chips and `r_chip = 0.05 K/W`**, so the base preset peaks just under the
  90 C throttle limit and `coupling_high` crosses it.
- **Saved `loop_resistance` and `G_cond` are the effective values** (knobs applied), so they
  are the truth for the dataset they are saved with.
- **The floor-plan graph is kept as a control.** Nothing in the physics depends on distance.
