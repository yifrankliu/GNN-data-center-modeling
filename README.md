# dcsim: synthetic liquid-cooled data-center thermal data

S&DS 3650 final project. `dcsim` simulates a small liquid-cooled data hall and writes per-chip
temperature time series, together with the hidden physics that produced them, so that graph
neural networks can be compared with an MLP on per-chip temperature prediction.

## What is in this repository

```
dcsim/                 the data generator (a Python package)
  config.py            every setting, the three layouts, the eight presets
  layout.py            chip / server / rack / CDU tables, the cooling-loop tree, the graphs
  workload.py          job arrivals and the scheduler -> chip utilization per minute
  thermal.py           the physics: chips, cold plates, rack / CDU / facility loops
  generator.py         generate(): runs the four steps below and returns a Dataset
  dataset.py           the Dataset object and its save / load folder format
  checks.py            sanity checks run on every generated dataset
  loader.py            load_dataset(): turns a Dataset into features, targets and a graph
experiments/
  models.py            baseline models: per-chip ridge, flat MLP, GCN
  run.py               runs named experiments over presets, models and seeds
  hierarchy_figure.py  makes docs/hierarchy.png
tests/                 tests of the physics, the checks, the loader and the baselines
docs/hierarchy.png     figure: the coupling is nested by the cooling hierarchy
report/                LaTeX template for the write-up
archive/               everything that is not needed for the project (see archive/README.md)
```

## The pipeline

1. **Workload** (`workload.py`). Jobs arrive at random, more of them on weekdays 9 to 5. Each
   takes 1 to 8 chips for a median of 20 minutes. A scheduler places them. Output: utilization
   of every chip for every minute.
2. **Physics** (`thermal.py`). Utilization sets chip power. Chip and coolant-loop temperatures
   are integrated at 5 s and saved every 60 s.
3. **Sensors** (`thermal.py`). Each chip reading is the true temperature plus a fixed offset
   and white noise.
4. **Dataset** (`generator.py`, `dataset.py`, `checks.py`). Arrays, tables, the hidden truth
   and a chronological train / validation / test split, checked for sanity.
5. **Loader** (`loader.py`). Builds the supervised problem: features of minute k, target =
   temperature change `horizon` minutes later, and the chosen graph.
6. **Models and experiments** (`experiments/`). Train baselines on the loader's output and
   report test error.

```python
import dcsim
ds = dcsim.generate(preset="base")                       # steps 1-4, about 2 s
data, arrays, ds = dcsim.load_dataset("base", graph="hierarchy")   # step 5 (caches under data/)
```

```bash
pip install -r requirements.txt && pip install -e .
pytest                                           # about 80 s
python -m experiments.run --exp coupling         # step 6; appends to experiments/results/runs.jsonl
python experiments/hierarchy_figure.py
```

## The model

Layout A is 2 CDUs x 2 racks x 8 servers x 4 chips = 128 chips. The chips of a server sit in
series on one cold-plate line. Racks share a CDU; all CDUs share the facility water loop,
which rejects heat through a cooling tower.

```
P_i         = P_idle + (P_max - P_idle) * u_i                        chip power (150 to 1000 W)
C_i dT_i/dt = P_i - q_i + sum_j G_ij (T_j - T_i)                     chip temperature
q_i         = (T_i - T_cool_i) / R_i                                 heat into the coolant
T_cool_i    = theta_rack(i) + sum_{j upstream of i} q_j / (rho c_p V)    preheat by upstream chips

tau_n dtheta_n/dt = theta_parent(n) + r_n * Q_n - theta_n            one per rack, CDU, facility loop
```

`Q_n` is the heat from every chip below loop n. The parent of a rack is its CDU, of a CDU the
facility loop, and of the facility loop the outdoor wet-bulb temperature. At full load a rack
sits 1.5 C above its CDU, a CDU 4 C above the facility water and the facility water 4 C above
ambient, with lags of 1, 5 and 30 minutes. A chip throttles to 70 % power above 90 C.

The result is nested coupling: how much one chip warms another depends on the lowest loop
they share (same rack > same CDU > same hall), plus preheat for a chip downstream on the same
line. `docs/hierarchy.png` shows it.

![The coupling is nested by the cooling hierarchy](docs/hierarchy.png)

Simplifications: loops are lumped (no pipe-flow or pump model, fixed flows); the rack term is
a stand-in for what a rack shares; the facility loop sees the chips' heat without the CDU lag.

## Settings that matter

All settings are fields of `dcsim.SimConfig` (see `config.py` for the rest) and can be passed
to `generate(...)` or `load_dataset({...})`.

| setting | default | meaning |
|---|---|---|
| `loop_coupling` | 1.0 | multiplier on the rack, CDU and facility loop temperature rises |
| `rack_coupling`, `cdu_coupling`, `facility_coupling` | 1.0 | the same, one level at a time |
| `intra_server_coupling` | 1.0 | multiplier on coolant preheat and chip-chip conduction |
| `heterogeneity` | 0.02 | spread of per-chip and per-loop hardware constants |
| `sensor_noise` | 0.1 | sensor noise, deg C |
| `layout` | A | `A` 2 CDUs x 2 racks, 128 chips; `B` 2 CDUs x 3 racks, 192 chips; `C` 3 CDUs x 2 racks, 120 chips |
| `days` | 14 | simulated length |
| `seed` | 3650 | |

Presets: `base`, `coupling_zero`, `coupling_low`, `coupling_high` (both coupling knobs at 0,
0.5, 2), `hetero_zero`, `hetero_high`, `layout_b`, `layout_c`.

## Loader options

`load_dataset(name_or_params, level, graph, train_days, horizon, target, ...)`

- `level`: `chip`, `server`, `rack` or `cdu` (coarser levels average their chips).
- `graph`:
  - `hierarchy`: the plumbing. Chips, then one node per rack, CDU and the facility loop, with
    typed edges (0 chain_down, 1 chain_up, 2 up, 3 down). Train and score on `node_mask`.
  - `geometric`: floor-plan adjacency. A control: proximity carries no heat here.
  - `true`: the strongest entries of the true influence matrix. An upper reference.
  - `random`, `none`: controls.
- Split: chronological. Test = last 2 days, validation = the 2 before, train = the first 10
  (or the first `train_days`).
- `horizon`: minutes ahead. `target`: `delta_temp` or `temp`.
- `include_loop_sensors`, `include_server_coolant`: add loop or coolant temperatures as features.

## Baseline models (`experiments/models.py`)

| model | what it sees | why it is there |
|---|---|---|
| per-chip ridge | one chip's own features, linear | floor: what a chip can do alone |
| flat MLP | all chips' features in one vector | the "general MLP" comparison: all the information, no structure |
| GCN | each chip's features plus messages along a graph, weights shared across chips | the model under test |
| GCN with no edges | the same network without messages | separates the effect of the graph from the effect of the network |
| hybrid | ridge, then a GCN on its residuals | optional extra |

The GCN here uses one weighted adjacency and ignores edge types, and it does not yet train on
chip nodes only, so it cannot use the `hierarchy` graph as is.

## Note on AI use

The code in this repository was written with Claude. The course guideline requires the first
three pages of the report to be written without AI.
