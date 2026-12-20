# Handoff

> **Note (19 Dec 2026).** Written for the earlier air-cooled version of the generator. The code is now a liquid-cooled, hierarchical model (see README): `recirculation_scale` is now `loop_coupling`, `include_server_air` is `include_server_coolant`, `t_supply` is `t_ambient`, the `D` matrix is gone, and the numbers below have not been redone.

Written at the end of the autonomous build, 19 December 2026. Read this first; it takes about
five minutes. Deeper detail: [README.md](README.md) (model, every parameter),
[docs/results.md](docs/results.md) (experiments), [docs/for_teammates.md](docs/for_teammates.md)
(how to use the data), [docs/message_draft.md](docs/message_draft.md) (unsent draft to the team).

## Status in five lines

1. The generator works. `python -m dcsim generate --all` writes all eight presets in about
   25 s; every preset passes every check; 64 tests pass.
2. All of phase 2 ran, including the four optional experiments. Roughly 300 model runs, three
   seeds per condition.
3. **All five expected patterns appeared.** No generator default was changed after seeing a
   sweep result. Three defaults were changed before the sweeps; they are listed below.
4. Three results are not what the project plan probably assumes (next section). They affect
   how the team's real experiments should be designed.
5. **The branch is on your fork only, and nothing was sent.** On 20 December you asked for a
   push, so `claude/dreamy-meitner-wot64u` is on `mmaneet/S-DS3650_Final_Project`. The cloud
   session could not reach the parent repo, so getting it there is a pull request from the
   fork, opened by you. `main` is untouched everywhere and no pull request exists yet.

## Headline numbers

Test RMSE of the next-minute temperature change, deg C, mean over 3 seeds. Predicting "no
change" scores 1.38. Sensor noise puts the floor at 0.116.

| preset | per-node ridge | flattened MLP | GCN, no edges | GCN, geometric graph |
|---|---|---|---|---|
| `coupling_zero` | **0.116** | 0.227 | 0.189 | 0.180 |
| `coupling_low` | 0.322 | **0.207** | 0.243 | 0.210 |
| `base` | 0.547 | **0.178** | 0.336 | 0.262 |
| `coupling_high` | 0.825 | **0.297** | 0.520 | 0.377 |
| `hetero_zero` | 0.547 | **0.178** | 0.313 | 0.237 |
| `hetero_high` | 0.549 | **0.204** | 0.533 | 0.455 |

| expected pattern | appeared? |
|---|---|
| No GNN advantage at zero coupling, growing with coupling | Yes. Ridge minus GCN: −0.06, +0.11, +0.28, +0.45 |
| Ridge gains on the GCN as heterogeneity rises | Yes. GCN lead: 0.31, 0.28, 0.09. Ridge does not overtake |
| True graph > geometric > random or none | Yes: 0.191, 0.262, 0.308, 0.336. A random graph still beats none |
| Correlated load alone gives no GNN advantage | Confirmed. At zero coupling `pack` placement gains message passing nothing |
| Optional four | Hybrid never worse than ridge or GCN. MLP needs a week of data. Models tie at server and rack level. Transfer works to layout B (0.29) and fails to layout C (1.40) |

## Three things you should know before the team builds on this

1. **Most of "GCN beats ridge" is nonlinearity, not the graph.** At base, a GCN with no edges
   gets 0.21 C of the 0.28 C lead. Message passing itself is worth 0.07 C at base, 0.14 C at
   high coupling, 0.01 C at zero. The clean test of the hypothesis is GNN against the same
   network without edges, not GNN against ridge.
2. **The flattened MLP beats the GCN at base coupling and above** (they tie at low coupling)
   once it has 7 to 10 days of data. With 1 to 3 days the GCN wins clearly (0.43 vs 1.35 at
   one day). The baseline GCN is
   deliberately plain (1.5k parameters, undirected graph, no node embeddings), so this is a
   floor for a GNN, but the MLP is the number to beat.
3. **Two samples of a chip's own history close most gaps.** With `history=2` ridge goes from
   0.547 to 0.207 at base and the three models land within 0.02 C of each other. A chip can
   read its neighbours' effect off its own recent trajectory.

Also: at scale 1, recirculation alone adds little to one-minute error (it shifts temperature
levels by several degrees but slowly); intra-server coupling carries the short-term effect.

## What works

- `dcsim.generate(**params)`, save and load, eight presets, CLI, deterministic output
  (same seed and config give bit-identical arrays; content hash stored in `config.yaml`).
- `dcsim.load_dataset(name_or_params, level, graph, train_days, horizon, target)` returns a
  PyG `Data` object and numpy arrays with a chronological split. Levels chip, server, rack.
  Graphs geometric, true, random, none.
- The five checks run before every save and again as tests.
- Streamlit app: sliders for the eight parameters, live plots, export. Covered by an
  automated test and checked by hand in a headless browser.
- Experiment runner, report script and diagnostics, all rerunnable.

## What does not work, or is weaker than it looks

- **Zero-shot transfer to layout C fails** (worse than predicting no change). Cause found:
  the `slot_frac` position feature means something different in a 2-chip server. Without
  position features transfer works (0.48 C) but the model is much worse at home.
- **Throttling is rare**: 7 samples in `base`, 0.4 % in `coupling_high`. The data say little
  about behaviour at the thermal limit.
- **Extreme slider combinations fail the 105 C check** (for example both couplings at 3 with
  heterogeneity 0.15) and are refused on save. This is the check working.
- **torch 2.16 cannot import torch_geometric 2.8.** `requirements.txt` pins `torch<2.16`.
- **Baselines are untuned** and one-step only. Three seeds; differences under about 0.01 C
  are ties. Longer horizons were not run.
- **The physics is a linear RC network**, not CFD. Airflow is fixed, there are no fans
  speeding up, no humidity, and the only nonlinearity is the throttle.
- Nothing was blocked or skipped.

## How to run everything

```bash
pip install -r requirements.txt && pip install -e .
python -m dcsim generate --all                      # 8 presets into data/ (25 s, about 190 MB, not in git)
python -m dcsim generate --preset base              # one preset
python -m dcsim plots --preset base --out docs      # sanity plots
python -m dcsim list                                # presets and defaults
streamlit run app.py                                # explorer with export
pytest                                              # 64 tests, about 50 s
python -m experiments.run --exp all --workers 4     # all experiments, about 45 min on 4 cores
python -m experiments.diagnostics                   # about 1 min
python -m experiments.report                        # rebuild docs/img and the tables in docs/results.md
```

```python
import dcsim
ld = dcsim.load_dataset("base")                     # ld.data (PyG), ld.arrays (numpy), ld.dataset (raw + truth)
```

## Decisions and defaults

The README has the full parameter tables (a test keeps them equal to the code). The choices
that were mine to make:

**Exposed parameters and their defaults.** `recirculation_scale` 1.0, `intra_server_coupling`
1.0, `heterogeneity` 0.02, `scheduler_policy` random, `sensor_noise` 0.1 C, `layout` A,
`days` 14, `seed` 3650.

**Presets.** `coupling_zero` (0, 0), `coupling_low` (0.5, 0.5), `coupling_high` (2, 2),
`hetero_zero` (0), `hetero_high` (0.10), `layout_b` (two rows, 192 chips, seed 3651),
`layout_c` (2-chip servers, 120 chips, seed 3652). The six layout-A presets share seed and
job trace.

**Defaults changed during the work, and why.** All three before any sweep was run.

| default | was | now | why |
|---|---|---|---|
| base `heterogeneity` | 0.05 | 0.02 | At 5 % per-chip constants swamped every shared-weight model (pooled linear 0.65 C vs per-node 0.11 at zero coupling), so coupling could not show up in a GCN-vs-ridge comparison |
| `hetero_high` | 0.15 | 0.10 | Stays 5x base and keeps the hottest chip under 105 C |
| `r_chip_k_per_w` | 0.12 | 0.14 | At 0.12 base peaked at 86 C and never throttled; now it just reaches the 90 C limit |

One baseline setting was changed for runtime, also before the sweeps: GCN width 64 to 32,
at most 30 epochs instead of 40.

**Physics.**
- Linear RC network solved exactly (matrix exponential) at 5 s, saved every 60 s.
- Chips 200 W idle, 400 W at full load; thermal resistance 0.14 K/W; heat capacity 800 J/K.
- Chips sit in series along the airflow, so slot 0 preheats slot 3. Preheat uses the heat a
  chip gives the air, not its electrical power.
- Recirculation matrix is asymmetric: decays with distance (0.6 m), stronger upward, stronger
  at rack tops and row ends.
- Supply air 18 C with a 0.5 C daily swing and slow noise.
- Throttle at 90 C cuts power by 30 %, with 2 C hysteresis.
- Heterogeneity draws are clipped at 2 sigma. Airflow spread is per server, not per chip.

**Workload.**
- Run starts on a Tuesday, after 6 hours of burn-in.
- Load is 25 % off-peak and 80 % from 9 to 17 on weekdays.
- Jobs use 1 to 8 chips, median 20 minutes, intensity 0.3 to 1.0, one job per chip, FIFO queue.
- Jobs start and stop on the minute, so nothing unknowable happens inside a saved interval.

**Data and loading.**
- Sample k is the state at the start of minute k; `util[k]` applies from k.
- Split by time: train first 10 days, validation next 2 (Fri, Sat), test last 2 (Sun, Mon).
- Default target is the next-step change in sensor temperature.
- Five independent random streams (workload, placement, hardware, sensor, supply), so changing
  one knob does not reshuffle the others.
- Saved per dataset: `data.npz`, five CSV tables, `config.yaml` with seed, git commit, content
  hash and check results.
- "True" graph is the top incoming steady-state gains per node (16 per chip, 8 per server,
  3 per rack).

**Experiments.**
- A seed changes both the dataset and the network initialisation.
- GCN layer is PyG's `GraphConv` form (separate self weight, weighted sum over neighbours).
  The no-edge GCN is the control for message passing.
- Two experiments were added beyond the brief because the results called for them: history
  length, and each coupling path on its own. A diagnostics script explains the ridge gap.

## Two things for the report

- The course guideline says the first three pages must be written **without AI**; the
  supplement may use it. Everything in this repo, prose included, was written by Claude. Use
  it for the supplement and as notes, and write the first three pages yourselves.
- The guideline gives the deadline as December 21 at 5:30 pm.
