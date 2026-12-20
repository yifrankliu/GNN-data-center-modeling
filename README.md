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
models/                the models and their training
  data.py              prepare(): the loader's output as tensors every model shares
  layers.py            typed message passing (one weight matrix per edge type)
  gnn.py               TypedGCN and UpDownGNN, the two graph models
  baselines.py         per-chip ridge, flat MLP, MLP with hand-built hierarchy features
  train.py             one training loop, scoring, run_model()
experiments/
  run.py               trains every model for the three experiments, seed by seed -> results/runs.csv
  figures.py           turns results/runs.csv into the figures and LaTeX tables of the report
  results/             runs.csv, settings.json, fig_*.pdf, tab_*.tex, summary.md (written by the two scripts)
  hierarchy_figure.py  draws hierarchy.png
  hierarchy.png        figure: the coupling is nested by the cooling hierarchy
data/                  the three frozen datasets (base, layout_b, layout_c)
tests/                 tests of the physics, the checks, the loader, the models and the experiment scripts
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
6. **Models** (`models/`). `prepare()` fixes the task for every model; `run_model()` trains
   one on the training days, picks the best epoch on the validation days and reports test
   error in deg C.

```python
import dcsim
ds = dcsim.generate(preset="base")                       # steps 1-4, about 2 s
data, arrays, ds = dcsim.load_dataset("base", graph="hierarchy")   # step 5 (caches under data/)

from models import prepare, run_model
prep = prepare("base")                                   # steps 1-5 for the fixed task
print(run_model("typed_gcn", prep)["rmse"])              # step 6
```

```bash
pip install -r requirements.txt && pip install -e .
pytest                                           # about 90 s
python experiments/hierarchy_figure.py
```

The three datasets the experiments use (`base`, `layout_b`, `layout_c`) are frozen: their
fingerprints are in `dcsim/frozen_datasets.json`, and loading one by name stops with an error
if the data do not match. To check your copy:

```bash
python -c "import dcsim; [dcsim.load_dataset(n) for n in ('base','layout_b','layout_c')]; print('ok')"
```

## The experiments

```bash
python experiments/run.py            # all three experiments, 3 seeds; safe to stop and restart
python experiments/run.py --list     # the plan and what is already done
python experiments/figures.py        # figures, tables and summary.md from what has finished
```

| Experiment | What is trained | Question |
|---|---|---|
| `graph` | every model on the default hall, 10 training days: the baselines, the same 4-layer GCN on no / random / floor-plan / plumbing / true-influence graphs, 2 and 6 layers, one edge type, the two sweep models | does the plumbing graph help, and is it the graph or the architecture? |
| `size` | ridge, flat MLP, hand-built MLP and the GCN on 1, 3 and 7 training days | does the graph model need less data? |
| `transfer` | models trained on the default hall scored on halls B and C, next to the same models trained there | does a trained model move to another hall? |

Every neural model gets the same budget (Adam, batch 128, 60 epochs of 14 400 samples, cosine
learning-rate decay, best validation epoch). Seeds are the outer loop, so the first pass gives a
complete set of results and later seeds add error bars. Each finished run is appended to
`experiments/results/runs.csv`; a run that is already there is skipped.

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
line. `experiments/hierarchy.png` shows it.

![The coupling is nested by the cooling hierarchy](experiments/hierarchy.png)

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

## The task and the models (`models/`)

**Task.** From the state at minute k (each chip's sensor temperature, load and power, ambient
temperature, time of day, position) and the load schedule for the next 5 minutes, predict
each chip's temperature change 5 minutes later. Every model gets the same features, the same
samples and the same split. Error is test RMSE in deg C.

| name | what it is | why it is there |
|---|---|---|
| `persistence` | predicts no change | trivial reference |
| `ridge` | one linear model per chip on its own features | what a chip can do alone |
| `flat_mlp` | every chip's features in one vector, one output per chip | the "general MLP": all the information, no structure, tied to one layout |
| `agg_mlp` | one MLP shared by all chips, fed rack / CDU / hall averages and the upstream sum | hand-built hierarchy features: the strong baseline |
| `typed_gcn` | message passing on a graph, one weight matrix per edge type, 4 layers | the main model |
| `updown` | one sweep up the hierarchy, one sweep down | the level-by-level variant |

Options of `run_model`:

- `typed_gcn`: `graph="hierarchy" | "geometric" | "true" | "random" | "none"` (the last is
  the same network without messages); `typed=False` folds the edge types into one;
  `TrainConfig(layers=...)` sets the depth.
- `updown`: `down=False` keeps only the upward sweep.

On the hierarchy graph the rack, CDU and facility nodes start with no information except
their level, so a graph model has to add up the chips below a node by passing messages.
Information moves one hop per layer: 2 layers reach the rack, 4 the CDU, 6 the facility loop
(`tests/test_models.py` checks this exactly). The graph models and `agg_mlp` have no weights
that depend on the number of chips and can be moved to another layout; `flat_mlp` cannot.

## Note on AI use

The code in this repository was written with Claude. The course guideline requires the first
three pages of the report to be written without AI.
