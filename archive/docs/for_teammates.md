# Guide for building models on dcsim data

> **Note (19 Dec 2026).** Written for the earlier air-cooled version of the generator. The code is now a liquid-cooled, hierarchical model (see README): `recirculation_scale` is now `loop_coupling`, `include_server_air` is `include_server_coolant`, `t_supply` is `t_ambient`, the `D` matrix is gone, and the numbers below have not been redone.

For the two of you building the real GNN, MLP and ridge models. Ten minutes to read.
Equations and the full parameter list are in the [README](../README.md); what the quick
baselines already found is in [results.md](results.md).

## 1. Get the data

```bash
pip install -r requirements.txt && pip install -e .
python -m dcsim generate --all        # 8 presets into data/, about 25 s, about 200 MB
```

Data are not in git. Generation is deterministic, so we all get identical files.

```python
import dcsim

data, arrays, ds = dcsim.load_dataset("base")        # PyG Data, numpy dict, raw Dataset

X, Y = arrays["X"], arrays["Y"]                      # (T, 128, F), (T, 128)
tr, va, te = arrays["train_idx"], arrays["val_idx"], arrays["test_idx"]
arrays["feature_names"]
# ['temp_obs', 'util', 'power', 'throttle', 't_supply', 'hour_sin', 'hour_cos',
#  'is_weekday', 'slot_frac', 'height_frac', 'is_row_end']

data.x[:, t]            # (128, F) node features of sample t, ready for a PyG layer
data.edge_index, data.edge_weight, data.edge_attr    # graph; edge_attr = [type, distance]
```

Per-node ridge is then `X[tr][:, i, :]` against `Y[tr][:, i]`; the flattened MLP input is
`X[tr].reshape(len(tr), -1)` (drop the three static columns, they are constant per node).

Other things `load_dataset` takes:

| argument | values | use |
|---|---|---|
| `level` | `chip`, `server`, `rack` | node granularity (128 / 32 / 4 nodes in layout A) |
| `graph` | `geometric`, `true`, `random`, `none` | which edges you get |
| `train_days` | 1 to 10 | shorter training set; validation and test never move |
| `horizon` | 1, 5, 15, ... | minutes ahead |
| `target` | `delta_temp`, `temp` | change from now, or absolute temperature |
| `history` | 1, 2, 3, ... | lagged copies of the dynamic features |
| `known_future_load=True` | | for `horizon > 1`: mean scheduled load over the window |
| `include_server_air=True` | | adds measured inlet / outlet temperature |
| `normalize=True` | | z-score with train statistics (`x_mean`, `x_std`, `y_mean`, `y_std` are always returned) |

More seeds of the same condition: `dcsim.load_dataset(dict(preset="coupling_high", seed=3651))`.
Any other variation: pass a dict of parameters, e.g.
`dcsim.load_dataset(dict(recirculation_scale=1.5, heterogeneity=0.05, seed=1))`.

## 2. What you are predicting

Sample k is the room at the start of minute k. `temp_obs[k]` is the sensor reading then;
`util[k]` and `power[k]` are the load the scheduler has just applied and holds for that minute.
The default target is `temp_obs[k+1] - temp_obs[k]`. Nothing from the future is in `X`.

- **Noise floor.** Sensor noise is 0.1 C, and the target is a difference of two noisy readings.
  The best possible RMSE on the default task is about **0.116 C**; per-node ridge reaches it
  when coupling is zero. `arrays["Y_true"]` is the same target computed from true temperatures
  if you want to score against the noise-free truth.
- **Persistence** (predict no change) scores about 1.4 C.
- **Test = last 2 days (Sun, Mon), validation = the 2 days before (Fri, Sat), train = first 10
  days.** Do not shuffle across time.

## 3. What is hidden, and what you may use

Fair to use as inputs: everything in `X`, the geometric graph, positions (`pos`), the job
table if you want scheduled load.

Ground truth, for evaluation and analysis only: `ds.chips[["R_k_per_w", "C_j_per_k",
"sensor_offset_c", "airflow_m3s"]]`, `ds.D`, `ds.G_cond`, `ds.influence`, `ds.temp_true`, and
`graph="true"`. `ds.influence[i, j]` is the true steady-state temperature rise of chip i per
watt in chip j, over every coupling path. It is the natural thing to compare a learned graph or
attention map against.

## 4. What each parameter does to the learning problem

| parameter | physical effect | effect on models (from the baselines) |
|---|---|---|
| `recirculation_scale` | exhaust of one server warms the inlet of others, mostly upward and toward row ends | shifts temperature levels by several degrees but is slow and spread over many servers, so it adds little to one-minute error at scale 1. Use 2 to 3 (with `intra_server_coupling=0`), or a longer horizon, to study it |
| `intra_server_coupling` | downstream chips breathe air preheated by upstream chips; neighbours conduct | the stronger of the two couplings for next-step error; directional (upstream to downstream) |
| `heterogeneity` | each chip gets its own R, C, sensor offset; each server its own airflow | hurts any model that shares weights across chips; per-node models do not care |
| `scheduler_policy` | `pack` loads whole servers, `spread` scatters, `random` is in between | changes how correlated neighbouring loads are, not the physics |
| `sensor_noise` | white noise on readings | sets the noise floor (about 1.16 x this value for the default target) |
| `layout` | A: 4x8x4; B: two rows, 6x8x4; C: 6x10x2 | different node counts and neighbourhoods, for transfer tests |
| `days`, `seed` | length and randomness | |

## 5. What the quick baselines showed

Details, plots and caveats are in [results.md](results.md). In short, on next-step delta
temperature with one snapshot of features per node:

- Per-node ridge sits at the noise floor with zero coupling and degrades steadily as coupling
  rises, because it cannot see its neighbours.
- A small shared-weight GCN on the geometric graph overtakes ridge between `coupling_low` and
  `base`, and its lead grows with coupling. It loses to ridge at zero coupling because shared
  weights cannot represent per-chip differences.
- Raising heterogeneity erodes the GCN's lead; ridge is unaffected.
- The flattened MLP is the strongest baseline at 10 training days and the weakest at 1 day.
- A GCN trained on the ridge residuals is never worse than either part.
- Giving each node two or three samples of its own history shrinks every gap: a chip can infer
  much of its neighbours' effect from its own recent trajectory.

Four results that should change how you design the real comparison:

- **Compare the GNN with the same network without edges, not only with ridge.** At base
  coupling the GCN beats ridge by 0.28 C, but a GCN with no edges already gets 0.21 of that.
  Ridge loses mainly because it is linear, not because it lacks a graph: a chip at equilibrium
  under warmer air looks to a linear model like a chip about to cool, and a nonlinear model
  learns to ignore small imbalances (results.md, Diagnostics). Message passing itself is worth 0.07 C at base and
  0.14 C at `coupling_high`, and 0.01 C at zero coupling.
- **The flattened MLP is the bar to beat** (0.18 C at base against 0.26 for the GCN) once it has
  a week of data. With one day it is by far the worst model (1.35 C), at three days it is
  level with ridge, and the GCN is the best at both.
- **At server and rack level the three models tie.** Chip level is where model class matters.
- **Zero-shot transfer works to layout B and fails to layout C** (1.40 C, worse than
  persistence). The cause is the position features: `slot_frac` means something else when a
  server has two chips instead of four. Without position features, transfer to C works
  (0.48 C). For transfer experiments pass `include_static=False` or build layout-free features.

## 6. Suggested experiments for the real models

1. **Main comparison.** GNN vs MLP vs ridge across `coupling_zero / low / base / high` and
   `hetero_zero / base / hetero_high`, at least 3 seeds each. The baseline table is the bar.
2. **Close the heterogeneity gap in the GNN.** Learnable node embeddings, per-node bias, or
   the residual hybrid. The baseline GCN has none of these on purpose.
3. **Use the edge structure.** The geometric graph has edge types (same server, vertical,
   lateral) and the physics is directional (upstream to downstream, low to high). Try
   relational or attention layers, directed edges, or edge features. The baseline GCN treats
   all edges alike apart from a distance weight, and the true graph beats the geometric one,
   so there is headroom.
4. **Learn the graph.** Learn an adjacency (or read attention weights) and compare with
   `ds.influence`. Rank correlation per row or top-k recall are easy metrics.
5. **Longer horizons.** `horizon=5, 15, 30` with and without `known_future_load`. One-step
   prediction is nearly linear; multi-step is where model class should matter more.
6. **Data efficiency.** `train_days=1, 3, 7, 10`.
7. **Transfer.** Train on `base`, test on `layout_b` and `layout_c` without retraining. Only
   shared-weight models can do this at all.
8. **Throttling.** `coupling_high` throttles about 0.4 % of the time. Throttle events are the
   one strongly nonlinear part of the dynamics; a linear model will be worst exactly there.
9. **Granularity.** `level="server"` and `"rack"`.

## 7. Things that will bite

- `util[k]` applies *from* minute k. If you shift it by one you leak or lose a step.
- The static features are constant per node. Harmless for shared-weight models, redundant for
  per-node models.
- `graph="true"` is empty for `coupling_zero`; handle zero edges.
- torch 2.16 breaks `import torch_geometric` (2.8.x). `requirements.txt` pins `torch<2.16`.
- The `random` graph is seeded; pass `graph_seed` for a different draw.
- Jobs that started before t = 0 have negative ticks in `jobs.csv`.
- Extreme parameter combinations can fail the 105 C check and will not save. That is the
  check working, not a bug.

## 8. Explore visually

```bash
streamlit run app.py
```

Sliders for the eight exposed parameters, live plots, and an export button that writes the
dataset with its config and seed to `exports/<name>/` (loadable with
`dcsim.load_dataset("exports/<name>")`).
