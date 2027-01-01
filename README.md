# Modeling Liquid Data Center Heat Flow with Graph Neural Nets

**Frank Liu, Maneet Mehta, Michael Liu** · Yale University

**[Read the full paper (PDF, 10 pages)](Modeling%20Liquid%20Data%20Center%20Heat%20Flow%20with%20Graph%20Neural%20Nets.pdf)**

## Summary

A liquid-cooled data hall is a tree. Chips sit in series on a server's cold-plate line, servers
share a rack loop, racks share a coolant distribution unit (CDU), and all CDUs reject heat to one
facility water loop. We ask whether a graph neural network that is given this plumbing as its
graph predicts each chip's temperature 5 minutes ahead better than MLPs that are not.

On a simulated 128-chip hall, a 4-layer graph convolutional network (GCN) on the plumbing graph
reaches a test RMSE of **0.31 °C**. A flat MLP with 16 times as many weights gets 1.14 °C, and
an MLP fed hand-built rack, CDU and hall averages gets 0.37 °C. The same network on a floor-plan
graph (0.51 °C) or a random graph (0.71 °C) does clearly worse, so the gain comes from the
plumbing graph and not from the architecture. A trained GCN moves without retraining to a larger
hall with the same servers (0.36 °C) but fails on a hall with a different server design
(1.52 °C).

## Results

All numbers are test RMSE of the 5-minute temperature change in °C, as mean ± standard deviation
over 3 seeds. The target has a standard deviation of 9.0 °C, always predicting "no change" scores
8.55 °C, and sensor noise puts a floor of about 0.14 °C under any model.

![Test RMSE on the default hall for every model](experiments/results/fig_graph.png)

### 1. Does the plumbing graph help? Yes.

Default hall, 10 training days.

| Model | Test RMSE (°C) | Weights |
|---|---|---|
| No change | 8.55 | 0 |
| Per-chip ridge | 1.63 | 1,792 |
| Flat MLP | 1.14 ± 0.01 | 296,576 |
| MLP with hand-built hierarchy features | 0.37 ± 0.00 | 6,657 |
| GCN, no edges | 0.83 ± 0.00 | 7,137 |
| GCN, random graph | 0.71 ± 0.00 | 7,137 |
| GCN, floor-plan graph | 0.51 ± 0.02 | 7,137 |
| GCN, plumbing graph, one edge type | 0.36 ± 0.03 | 7,393 |
| **GCN, plumbing graph** | **0.31 ± 0.01** | 18,241 |
| GCN, true-influence graph | 0.32 ± 0.00 | 7,137 |
| Up-and-down sweep | 0.30 ± 0.00 | 19,297 |

- The network is held fixed in the six GCN rows and only the graph changes. The floor-plan and
  random graphs are 1.6 and 2.3 times worse than the plumbing graph.
- The plumbing graph matches the true-influence graph, which is built from the simulator's
  hidden physics and which no real operator would have.
- The hand-built MLP is the strongest baseline and the fairest comparison: it is handed the
  averages a person who knows the plumbing would engineer. The GCN beats it by a small margin
  (0.31 against 0.37).
- Depth matters up to the CDU: 2 layers (reaching the rack) score 0.42, 4 layers (the CDU) 0.31
  and 6 layers (the whole hall) 0.31.

### 2. Does the GCN need less data? Less than a flat MLP, not less than hand-built features.

| Training days | 1 | 3 | 7 | 10 |
|---|---|---|---|---|
| GCN, plumbing graph | 0.47 ± 0.02 | 0.39 ± 0.01 | 0.32 ± 0.00 | 0.31 ± 0.01 |
| Hand-built MLP | 0.42 ± 0.01 | 0.39 ± 0.00 | 0.37 ± 0.00 | 0.37 ± 0.00 |
| Flat MLP | 8.53 ± 0.07 | 2.99 ± 0.04 | 1.47 ± 0.01 | 1.14 ± 0.01 |
| Per-chip ridge | 1.96 | 1.92 | 1.62 | 1.63 |

With one day of data the hand-built MLP is better than the GCN. They tie at three days, and the
GCN pulls ahead only at seven, while the hand-built MLP stops improving.

### 3. Does a trained model transfer to another hall? Only partly.

Models trained on the default hall were scored on two other halls without retraining.

![Test RMSE on halls B and C, moved against trained there](experiments/results/fig_transfer.png)

| Model | Default hall | Hall B, moved | Hall B, trained there | Hall C, moved | Hall C, trained there |
|---|---|---|---|---|---|
| GCN, plumbing graph | 0.31 ± 0.01 | 0.36 ± 0.00 | 0.31 ± 0.00 | **1.52 ± 0.44** | 0.31 ± 0.00 |
| Up-and-down sweep | 0.30 ± 0.00 | 0.33 ± 0.01 | not run | 0.43 ± 0.03 | not run |
| Hand-built MLP | 0.37 ± 0.00 | 0.39 ± 0.00 | 0.38 ± 0.00 | 0.79 ± 0.03 | 0.33 ± 0.00 |
| Flat MLP | 1.14 ± 0.01 | cannot be moved | not run | cannot be moved | not run |

- **Hall B** (192 chips, 3 racks per CDU, same 4-chip servers): transfer works. The moved GCN
  scores 0.36 against 0.31 when trained there.
- **Hall C** (120 chips, 3 CDUs, 2-chip servers): transfer fails for the GCN. It scores 1.52,
  about five times worse than a GCN trained on hall C, with a large spread between seeds. The
  up-and-down sweep holds up best (0.43).
- Our suspected cause is the position feature, which scales a chip's slot on its cooling line to
  between 0 and 1. The last chip of a 2-chip server gets the same value as the last chip of a
  4-chip server but has one chip heating its coolant instead of three. We have not tested this
  directly.

## Limitations

- The data are synthetic, and the physics runs along the graph the model is given. The control
  graphs test whether the graph is what helps, but they cannot show that a real hall behaves
  this way.
- The thermal constants are plausible engineering values, not calibrated to a real machine.
  Loops are lumped into one temperature each and flows are fixed.
- The halls are small (2 or 3 CDUs) and each is one 14-day run, so the test set is 2 days of
  one random workload.
- With 1 or 3 training days the training set contains no weekend, so the training-size
  experiment mixes sample size with a shift in load pattern.
- Seeds change the model, not the data. The reported spread does not include variation between
  simulated halls.
- Models were tuned lightly: two or three learning rates each, on one seed, with fixed widths.

## How it works

**Task.** From the state of the hall at minute k, predict the change in every chip's sensor
temperature 5 minutes later. Each chip's inputs are its sensor temperature, utilization, power
and throttle flag, the load it is scheduled to run over the next 5 minutes, the outdoor
temperature, time of day, a weekday flag, and its position on its cooling line and in its rack.
Every model gets the same features, samples and split. The split is chronological: the first 10
of 14 days train, the next 2 validate, the last 2 test.

**Graph.** One node per chip and one per coolant loop (rack, CDU, facility): 135 nodes for the
default hall. Neighbouring chips on a cold-plate line are joined, and every child is joined to
its parent, in both directions. That gives four edge types: downstream, upstream,
child-to-parent and parent-to-child. Loop nodes start with no features except their level, so a
model learns what a loop is doing only by adding up the chips below it.

**Model.** A graph convolutional network (Kipf and Welling, 2017) with one weight matrix per
edge type (Schlichtkrull et al., 2018), hidden width 32, 4 layers:

```math
h'_v = \mathrm{ReLU}\Big(W_0 h_v + \sum_{r} W_r \sum_{u \to v \text{ of type } r} a_{uv}\, h_u\Big)
```

where $a_{uv}$ averages over the neighbours of each type. Information moves one hop per layer:
2 layers reach a chip's rack, 4 its CDU and 6 the whole hall. A second model, the up-and-down
sweep, passes information once up the tree and once back down with separate weights per level.

**Training.** Every neural model gets the same budget: Adam, batch size 128, weight decay 1e-5,
60 epochs of 14,400 samples, cosine learning-rate decay, and the weights of the best validation
epoch. Learning rates were chosen by validation error on one seed
(`experiments/learning_rates.csv`). No setting was chosen on the test days.

## Reproduce

Python 3.10 or later. The results here were produced with Python 3.13 and PyTorch 2.16 on CPU.

```bash
pip install -r requirements.txt
pip install -e .
pytest                           # tests of the physics, loader, models and experiment scripts

python experiments/run.py        # trains every model for all three experiments, 3 seeds
python experiments/figures.py    # figures, tables and summary.md from runs.csv
```

- `python experiments/run.py --list` prints the plan and what is already done, `--only graph`
  runs one experiment (`graph`, `size` or `transfer`), and `--quick` is a two-epoch smoke test.
- The full run took about 13 hours of training time on a 10-thread CPU. It is safe to stop and restart:
  each finished run is appended to `experiments/results/runs.csv` and skipped next time.
- The results behind the paper are already in the repository: `experiments/results/runs.csv`,
  the trained weights in `experiments/results/weights/`, and the settings and software versions
  in `experiments/results/settings.json`. `figures.py` redraws everything from them without
  retraining.
- The three datasets (`base`, `layout_b`, `layout_c`) are frozen in `data/`. Their SHA-256
  fingerprints are in `dcsim/frozen_datasets.json`, and loading one by name stops with an error
  if the data do not match. To check your copy:

```bash
python -c "import dcsim; [dcsim.load_dataset(n) for n in ('base','layout_b','layout_c')]; print('ok')"
```

To use the pieces directly:

```python
import dcsim
ds = dcsim.generate(preset="base")                                  # simulate a hall, a few seconds
data, arrays, ds = dcsim.load_dataset("base", graph="hierarchy")    # features, targets and a graph

from models import prepare, run_model
prep = prepare("base")                                   # the fixed task every model shares
print(run_model("typed_gcn", prep)["rmse"])              # train, select on validation, score on test
```

## Repository layout

```
dcsim/                 the data generator (a Python package)
  config.py            every setting, the three layouts, the eight presets
  layout.py            chip / server / rack / CDU tables, the cooling-loop tree, the graphs
  workload.py          job arrivals and the scheduler -> chip utilization per minute
  thermal.py           the physics: chips, cold plates, rack / CDU / facility loops
  generator.py         generate(): runs the simulation and returns a Dataset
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
  figures.py           turns results/runs.csv into the figures and LaTeX tables of the paper
  results/             runs.csv, settings.json, weights/, fig_*, tab_*.tex, numbers.tex, summary.md
  learning_rates.csv   the learning-rate candidates and their validation errors
  hierarchy_figure.py  draws hierarchy.png
data/                  the three frozen datasets (base, layout_b, layout_c)
tests/                 tests of the physics, the checks, the loader, the models and the experiment scripts
```

## The simulator

One dataset is one liquid-cooled hall simulated for 14 days at one sample per minute.

1. **Workload** (`workload.py`). Jobs arrive at random, more of them on weekdays 9 to 5. Each
   takes 1 to 8 chips for a median of 20 minutes. A scheduler places them. Output: utilization
   of every chip for every minute.
2. **Physics** (`thermal.py`). Utilization sets chip power. Chip and coolant-loop temperatures
   are integrated at 5 s and saved every 60 s.
3. **Sensors** (`thermal.py`). Each chip reading is the true temperature plus a fixed offset
   and white noise.
4. **Dataset** (`generator.py`, `dataset.py`, `checks.py`). Arrays, tables, the hidden truth
   and a chronological train / validation / test split, checked for sanity.

The default hall (layout A) is 2 CDUs x 2 racks x 8 servers x 4 chips = 128 chips. The chips of
a server sit in series on one cold-plate line. Racks share a CDU, and all CDUs share the
facility water loop, which rejects heat through a cooling tower.

```
P_i         = P_idle + (P_max - P_idle) * u_i                        chip power (150 to 1000 W)
C_i dT_i/dt = P_i - q_i + sum_j G_ij (T_j - T_i)                     chip temperature
q_i         = (T_i - T_cool_i) / R_i                                 heat into the coolant
T_cool_i    = theta_rack(i) + sum_{j upstream of i} q_j / (rho c_p V)    preheat by upstream chips

tau_n dtheta_n/dt = theta_parent(n) + r_n * Q_n - theta_n            one per rack, CDU, facility loop
```

`Q_n` is the heat from every chip below loop n. The parent of a rack is its CDU, of a CDU the
facility loop, and of the facility loop the outdoor temperature. At full load a rack sits 1.5 °C
above its CDU, a CDU 4 °C above the facility water and the facility water 4 °C above ambient,
with lags of 1, 5 and 30 minutes. A chip throttles to 70 % power above 90 °C, which never
happens in the three frozen datasets (the hottest chip reaches 87.8 °C).

The result is nested coupling: how much one chip warms another depends on the lowest loop they
share (same rack > same CDU > same hall), plus preheat for a chip downstream on the same line.
Per kW dissipated in one chip, a chip after it on the same line warms by 2.5 to 3.8 °C, a chip
elsewhere in its rack by 0.14 °C, one on the same CDU by 0.09 °C and any other chip by 0.03 °C.
About a quarter of a chip's temperature rise above outdoors is caused by other chips.

![The coupling is nested by the cooling hierarchy](experiments/hierarchy.png)

Simplifications: loops are lumped (no pipe-flow or pump model, fixed flows), the rack term is a
stand-in for what a rack shares, and the facility loop sees the chips' heat without the CDU lag.

### Settings that matter

All settings are fields of `dcsim.SimConfig` (see `config.py` for the rest) and can be passed
to `generate(...)` or `load_dataset({...})`.

| setting | default | meaning |
|---|---|---|
| `loop_coupling` | 1.0 | multiplier on the rack, CDU and facility loop temperature rises |
| `rack_coupling`, `cdu_coupling`, `facility_coupling` | 1.0 | the same, one level at a time |
| `intra_server_coupling` | 1.0 | multiplier on coolant preheat and chip-chip conduction |
| `heterogeneity` | 0.02 | spread of per-chip and per-loop hardware constants |
| `sensor_noise` | 0.1 | sensor noise, °C |
| `layout` | A | `A` 2 CDUs x 2 racks, 128 chips; `B` 2 CDUs x 3 racks, 192 chips; `C` 3 CDUs x 2 racks, 120 chips |
| `days` | 14 | simulated length |
| `seed` | 3650 | |

Presets: `base`, `coupling_zero`, `coupling_low`, `coupling_high` (both coupling knobs at 0,
0.5, 2), `hetero_zero`, `hetero_high`, `layout_b`, `layout_c`.

### Loader options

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

### Model names in the code

| name | what it is | name in the results above |
|---|---|---|
| `persistence` | predicts no change | No change |
| `ridge` | one linear model per chip on its own features | Per-chip ridge |
| `flat_mlp` | every chip's features in one vector, one output per chip; tied to one layout | Flat MLP |
| `agg_mlp` | one MLP shared by all chips, fed rack / CDU / hall averages and the upstream sum | MLP with hand-built hierarchy features |
| `typed_gcn` | message passing on a graph, one weight matrix per edge type, 4 layers | GCN |
| `updown` | one sweep up the hierarchy, one sweep down | Up-and-down sweep |

Options of `run_model`:

- `typed_gcn`: `graph="hierarchy" | "geometric" | "true" | "random" | "none"` (the last is
  the same network without messages); `typed=False` folds the edge types into one;
  `TrainConfig(layers=...)` sets the depth.
- `updown`: `down=False` keeps only the upward sweep.

The graph models and `agg_mlp` have no weights that depend on the number of chips and can be
moved to another layout; `flat_mlp` cannot. `tests/test_models.py` checks the reach of an
L-layer network exactly: perturbing a chip beyond its reach changes the output by exactly zero.

## References

1. J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals and G. E. Dahl. Neural Message Passing
   for Quantum Chemistry. ICML 2017.
2. T. N. Kipf and M. Welling. Semi-Supervised Classification with Graph Convolutional Networks.
   ICLR 2017.
3. M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov and M. Welling. Modeling
   Relational Data with Graph Convolutional Networks. ESWC 2018.

## Statement on AI use

As stated in Section 5 of the paper, Anthropic's Claude was used in this project. The authors
decided the idea and scope, narrowed the architecture in discussion with it, and sketched the
skeleton of the code (the data generator, the physics model, the graph network and the
baselines). Claude was then used to implement the details and fix bugs. Experiments were run on
the authors' machines and interpreted by the authors with explanations from AI.
