# Validation experiments

> **Note (19 Dec 2026).** Written for the earlier air-cooled version of the generator. The code is now a liquid-cooled, hierarchical model (see README): `recirculation_scale` is now `loop_coupling`, `include_server_air` is `include_server_coolant`, `t_supply` is `t_ambient`, the `D` matrix is gone, and the numbers below have not been redone.

These experiments test the *generator*: do its knobs change what simple models can learn, in
the direction the physics says they should? The three models are deliberately small and
untuned. They are not the project's final models.

Reproduce everything with

```bash
python -m experiments.run --exp all --workers 4    # about 45 min on 4 CPU cores
python -m experiments.diagnostics                  # about 1 min
python -m experiments.report                       # rewrites the tables below and docs/img/
```

Every run is stored in `experiments/results/runs.jsonl` (in git). The tables in this file are
written by `experiments.report` from that file; the prose is by hand.

## Setup

- **Task.** Predict the next-minute change in each chip's sensor temperature,
  `temp_obs[k+1] - temp_obs[k]`, from one snapshot of features at minute k: the chip's sensor
  temperature, utilization, power, throttle flag; supply temperature and calendar; and the
  chip's known position (slot, height, row end). `dcsim.load_dataset(...)` defaults throughout.
- **Split.** Train on the first 10 days, select on the next 2, report on the last 2.
- **Models.**
  - *Per-node ridge*: one linear model per chip on that chip's own 11 features; penalty chosen
    on validation from four values.
  - *MLP*: all chips' dynamic features flattened (516 inputs), two hidden layers of 256, one
    output per chip. 231k parameters.
  - *GCN*: two message-passing layers of width 32 with weights shared across chips, on the
    geometric graph. Each layer is `relu(W_self h_i + W_nbr sum_j a_ij h_j)`, which is PyG's
    `GraphConv` (a GCN layer with a separate weight for the node itself). 1.5k parameters.
  - *GCN, no edges*: the same network with an empty graph. Used as the control for message passing.
  - Neural models: Adam, at most 30 epochs, early stopping on validation, no tuning.
- **Seeds.** Three per condition. A seed changes both the dataset (job trace, hardware draws,
  sensor noise) and the network initialisation. Cells are mean ± sample standard deviation
  over the three seeds, in deg C. With three seeds, differences under about 0.01 C should be
  read as ties.
- **Reference points.** Predicting "no change" scores about 1.38 C. Sensor noise (0.1 C) puts
  the best achievable RMSE at about 0.116 C.

## Summary

| # | Expected pattern | Appeared? |
|---|---|---|
| 2 | No GNN advantage at zero coupling, growing advantage as coupling rises | **Yes.** Ridge minus GCN goes from −0.06 to +0.45 C. Message passing alone accounts for about a third of that; see the caveat below |
| 3 | Per-node ridge gains on the GCN as heterogeneity rises | **Yes.** The GCN's lead falls from 0.31 to 0.09 C. Ridge does not overtake it within the tested range |
| 4 | True graph better than geometric, better than random or none | **Yes,** with one surprise: a random graph still beats no graph |
| 5 | No GCN advantage from correlated load alone | **Confirmed.** At zero coupling, `pack` placement gives message passing no measurable gain |
| 6 | Hybrid, training size, granularity, transfer | Hybrid is never worse than its parts. The MLP needs a week of data. Differences vanish at server and rack level. Transfer works to layout B and **fails** to layout C |

Three things came out differently from what a naive reading would predict. They matter for
how the real experiments are designed:

1. **"GCN beats ridge" is mostly not about the graph.** A GCN with no edges already beats
   per-node ridge whenever coupling is on, because it is nonlinear. See Diagnostics.
2. **The flattened MLP is the best model on this problem at 10 training days**, ahead of the
   GCN at base and high coupling and at every heterogeneity level, and tied with it at low
   coupling (0.207 vs 0.210). With 128 chips the full state fits in one input vector, and
   a week of data is enough to fit it.
3. **Giving each chip two samples of its own history removes most of every gap.** A chip can
   infer its neighbours' effect from its own recent trajectory.

## 2. Coupling sweep

`coupling_zero`, `coupling_low`, `base`, `coupling_high`: both coupling knobs at 0, 0.5, 1, 2.

![Coupling sweep](img/exp_coupling.png)

<!-- table:coupling -->
| condition | Per-node ridge | MLP (flattened) | GCN, no edges | GCN (geometric graph) |
|---|---|---|---|---|
| zero (0) | 0.116 ± 0.000 | 0.227 ± 0.003 | 0.189 ± 0.009 | 0.180 ± 0.006 |
| low (0.5) | 0.322 ± 0.003 | 0.207 ± 0.006 | 0.243 ± 0.004 | 0.210 ± 0.008 |
| base (1) | 0.547 ± 0.006 | 0.178 ± 0.004 | 0.336 ± 0.006 | 0.262 ± 0.005 |
| high (2) | 0.825 ± 0.014 | 0.297 ± 0.032 | 0.520 ± 0.017 | 0.377 ± 0.016 |
<!-- /table:coupling -->

Paired differences per seed (positive: the GCN on the geometric graph is better):

<!-- table:coupling_gap -->
| condition | ridge − GCN | GCN no edges − GCN |
|---|---|---|
| zero (0) | -0.064 ± 0.007 | +0.008 ± 0.005 |
| low (0.5) | +0.111 ± 0.006 | +0.033 ± 0.004 |
| base (1) | +0.284 ± 0.005 | +0.074 ± 0.002 |
| high (2) | +0.448 ± 0.015 | +0.144 ± 0.016 |
<!-- /table:coupling_gap -->

**Expected pattern: appeared.** At zero coupling ridge sits on the noise floor (0.116) and the
GCN is worse (0.180), because shared weights cannot represent the 2 % chip-to-chip differences
that per-node models absorb for free. The GCN overtakes ridge between `coupling_low` and
`base`, and its lead grows monotonically with coupling.

**Caveat.** The second column is the fairer measure of what the graph contributes. Message
passing alone is worth nothing at zero coupling (+0.008 ± 0.005, a tie at three seeds), then
0.03, 0.07 and 0.14 C. It grows with coupling as expected, but it is about a third of the
total lead over ridge. The rest comes from nonlinearity (Diagnostics).

The MLP is the best model at `base` and `coupling_high` and second-worst at zero coupling,
where it has 231k parameters to learn 128 independent one-chip problems.

Which knob matters? Each coupling path on its own, at scale 1 with the other at 0:

![Each coupling path alone](img/exp_coupling_split.png)

<!-- table:coupling_split -->
| condition | Per-node ridge | GCN, no edges | GCN (geometric graph) | GCN no edges − GCN |
|---|---|---|---|---|
| recirculation only | 0.157 ± 0.001 | 0.196 ± 0.010 | 0.182 ± 0.007 | +0.013 ± 0.004 |
| intra-server only | 0.501 ± 0.007 | 0.319 ± 0.008 | 0.264 ± 0.004 | +0.055 ± 0.004 |
| both (base) | 0.547 ± 0.006 | 0.336 ± 0.006 | 0.262 ± 0.005 | +0.074 ± 0.002 |
<!-- /table:coupling_split -->

Intra-server coupling carries almost all of the one-minute effect. Recirculation at scale 1
moves ridge only from 0.116 to 0.157, and message passing gains 0.013. That is physically
reasonable rather than a defect: a server's inlet temperature is an average over the power of
many servers, so it shifts temperature *levels* by several degrees (the rack heat map in the
README shows a 5 C inlet gradient) but changes little from one minute to the next, whereas a
job starting on the chip just upstream changes the air a chip breathes at once. To study
rack-scale coupling specifically, use `recirculation_scale` of 2 to 3 with
`intra_server_coupling = 0`, a longer horizon, or the absolute-temperature target.

## 3. Heterogeneity sweep

`hetero_zero`, `base`, `hetero_high`: relative spread of per-chip R and C of 0, 2 % and 10 %
(sensor offsets of 0, 0.2 and 1.0 C standard deviation), at base coupling.

![Heterogeneity sweep](img/exp_hetero.png)

<!-- table:hetero -->
| condition | Per-node ridge | MLP (flattened) | GCN, no edges | GCN (geometric graph) |
|---|---|---|---|---|
| zero (0) | 0.547 ± 0.006 | 0.178 ± 0.005 | 0.313 ± 0.009 | 0.237 ± 0.010 |
| base (0.02) | 0.547 ± 0.006 | 0.178 ± 0.004 | 0.336 ± 0.006 | 0.262 ± 0.005 |
| high (0.10) | 0.549 ± 0.005 | 0.204 ± 0.018 | 0.533 ± 0.024 | 0.455 ± 0.025 |
<!-- /table:hetero -->

<!-- table:hetero_gap -->
| condition | ridge − GCN | GCN no edges − GCN |
|---|---|---|
| zero (0) | +0.310 ± 0.006 | +0.076 ± 0.003 |
| base (0.02) | +0.284 ± 0.005 | +0.074 ± 0.002 |
| high (0.10) | +0.094 ± 0.022 | +0.078 ± 0.016 |
<!-- /table:hetero_gap -->

**Expected pattern: appeared.** Ridge is indifferent to heterogeneity (0.547 to 0.549). The GCN
degrades from 0.237 to 0.455, so its lead over ridge shrinks from 0.31 to 0.09 C. Ridge does
not overtake the GCN at 10 % because base coupling still costs ridge more than heterogeneity
costs the GCN; at zero coupling it already wins (previous section).

The message-passing gain is the same at every heterogeneity level (0.074 to 0.078). The
damage is to the shared weights, not to the use of neighbours. The MLP, which has per-chip
output weights, barely notices.

## 4. Graph controls

The same GCN on the base preset with four graphs.

![Graph controls](img/exp_graph.png)

<!-- table:graph -->
| condition | GCN test RMSE |
|---|---|
| True coupling graph | 0.191 ± 0.008 |
| Geometric graph | 0.262 ± 0.005 |
| Random graph | 0.308 ± 0.001 |
| No message passing | 0.336 ± 0.006 |
<!-- /table:graph -->

**Expected ordering: appeared.** The true coupling graph (the 16 strongest true influences
per chip, directed and weighted) is clearly best, the floor-plan graph is in between, and no
graph is worst. The gap between true and geometric (0.07 C) is as large as the gap between
geometric and none, so a better graph is worth as much as having one at all. The geometric
graph is undirected and weights edges only by distance, while the physics is directed
(upstream to downstream, low to high).

**Surprise.** A random graph beats no graph (0.308 vs 0.336). Random neighbours still tell a
chip roughly how busy the room is, and the room's load drives recirculation everywhere.
Adding just the room-mean utilization to per-node ridge takes it from 0.547 to 0.453
(Diagnostics). So "random graph" is not a null control for this kind of data; "no edges" is.

## 5. Scheduler confound

With `pack` placement, neighbouring chips run the same jobs, so a chip's neighbours' load is
correlated with its own even when there is no thermal coupling. Could a GCN profit from that
correlation alone? Zero coupling, `random` vs `pack`:

![Scheduler confound](img/exp_scheduler.png)

<!-- table:scheduler -->
| condition | Per-node ridge | MLP (flattened) | GCN, no edges | GCN (geometric graph) | GCN no edges − GCN geometric |
|---|---|---|---|---|---|
| random | 0.116 ± 0.000 | 0.227 ± 0.003 | 0.189 ± 0.009 | 0.180 ± 0.006 | +0.008 ± 0.005 |
| pack | 0.116 ± 0.000 | 0.283 ± 0.010 | 0.181 ± 0.013 | 0.176 ± 0.002 | +0.005 ± 0.011 |
<!-- /table:scheduler -->

The same with heterogeneity also set to zero, which removes the GCN's shared-weight handicap:

<!-- table:scheduler_het0 -->
| condition | Per-node ridge | GCN, no edges | GCN (geometric graph) | GCN no edges − GCN geometric |
|---|---|---|---|---|
| random | 0.116 ± 0.000 | 0.116 ± 0.001 | 0.118 ± 0.001 | -0.002 ± 0.002 |
| pack | 0.116 ± 0.000 | 0.113 ± 0.003 | 0.117 ± 0.001 | -0.004 ± 0.003 |
<!-- /table:scheduler_het0 -->

**Result: no advantage from correlated load.** Under both placements the GCN with edges and
the GCN without edges are within seed noise of each other, and with identical chips both sit
on the noise floor next to ridge. This is as it should be: a chip's own load is in its
features, so a correlated copy adds nothing when there is no physical path.

One side effect: the MLP gets worse under `pack` (0.283 vs 0.227).

## 6a. Residual hybrid

Per-node ridge first, then the GCN trained on the ridge residuals.

![Residual hybrid](img/exp_hybrid.png)

<!-- table:hybrid -->
| condition | Per-node ridge | GCN (geometric graph) | Hybrid (GCN on ridge residuals) |
|---|---|---|---|
| coupling_zero | 0.116 ± 0.000 | 0.180 ± 0.006 | 0.116 ± 0.000 |
| coupling_low | 0.322 ± 0.003 | 0.210 ± 0.008 | 0.184 ± 0.004 |
| base | 0.547 ± 0.006 | 0.262 ± 0.005 | 0.249 ± 0.004 |
| coupling_high | 0.825 ± 0.014 | 0.377 ± 0.016 | 0.354 ± 0.004 |
| hetero_zero | 0.547 ± 0.006 | 0.237 ± 0.010 | 0.225 ± 0.002 |
| hetero_high | 0.549 ± 0.005 | 0.455 ± 0.025 | 0.313 ± 0.005 |
<!-- /table:hybrid -->

The hybrid equals ridge where ridge is already optimal (zero coupling) and beats both parts
everywhere else. The gain is largest at high heterogeneity (0.313 vs 0.455 for the GCN alone),
where ridge takes care of per-chip differences and the GCN only has to add neighbours. It
still does not reach the MLP at `base` (0.178) or `hetero_high` (0.204).

## 6b. Training-size curve

Base preset; the test block is the same for every training length.

![Training-size curve](img/exp_train_size.png)

<!-- table:train_size -->
| condition | Per-node ridge | MLP (flattened) | GCN (geometric graph) |
|---|---|---|---|
| 1 day | 0.594 ± 0.016 | 1.352 ± 0.034 | 0.426 ± 0.013 |
| 3 days | 0.584 ± 0.013 | 0.589 ± 0.065 | 0.292 ± 0.018 |
| 7 days | 0.546 ± 0.004 | 0.190 ± 0.006 | 0.265 ± 0.008 |
| 10 days | 0.547 ± 0.006 | 0.178 ± 0.004 | 0.262 ± 0.005 |
<!-- /table:train_size -->

With one day of data the MLP is no better than predicting no change (1.35 vs 1.38), while the
GCN, with 150 times fewer parameters, is already at 0.43. The MLP overtakes the GCN between 3
and 7 days. Ridge barely moves. The first training day is a Tuesday, so the one-day models
have never seen a weekend.

## 6c. Granularity

![Granularity](img/exp_granularity.png)

<!-- table:granularity -->
| condition | Per-node ridge | MLP (flattened) | GCN (geometric graph) | persistence |
|---|---|---|---|---|
| chip (128 nodes) | 0.547 ± 0.006 | 0.178 ± 0.004 | 0.262 ± 0.005 | 1.379 |
| server (32 nodes) | 0.139 ± 0.001 | 0.146 ± 0.003 | 0.134 ± 0.009 | 0.809 |
| rack (4 nodes) | 0.047 ± 0.001 | 0.054 ± 0.003 | 0.050 ± 0.002 | 0.419 |
<!-- /table:granularity -->

At server and rack level all three models are within about 0.01 C of each other. Averaging
over a server hides intra-server coupling inside the node, and averaging sensors lowers the
noise floor. The interesting differences between model classes are at chip level.

## 6d. Transfer to other layouts

Train on layout A (`base`), test without retraining on layout B (two rows, 192 chips) and
layout C (2-chip servers, 120 chips), using each layout's own geometric graph. Only
shared-weight models can do this; ridge and the MLP are tied to one set of chips.

![Transfer](img/exp_transfer.png)

<!-- table:transfer -->
| setting | test on layout B | test on layout C |
|---|---|---|
| GCN trained on base, zero-shot | 0.288 ± 0.008 | 1.397 ± 0.160 |
| GCN without edges trained on base, zero-shot | 0.335 ± 0.009 | 1.168 ± 0.092 |
| GCN trained on the target layout | 0.265 ± 0.011 | 0.233 ± 0.011 |
| Per-node ridge trained on the target layout | 0.533 ± 0.004 | 0.398 ± 0.012 |
| GCN trained on base without position features, zero-shot | 0.453 ± 0.014 | 0.483 ± 0.006 |

The GCN without position features scores 0.466 ± 0.009 on its own layout (base).

For reference, the same GCN on its own layout (base test split): 0.262 ± 0.005. Persistence RMSE: layout B 1.359, layout C 1.376.
<!-- /table:transfer -->

**Layout B: transfers.** 0.288 zero-shot against 0.265 when trained on B itself, and far ahead
of a ridge trained on B.

**Layout C: fails.** 1.40, no better than predicting no change. The GCN without edges fails
too (1.17), so the graph is not the cause. The cause is the position features: `slot_frac = 1`
means "three chips upstream" in a 4-chip server and "one chip upstream" in a 2-chip server, so
the model assumes far more preheated air than layout C has. Retraining the GCN on base without
the position features confirms it: that model transfers to layout C at 0.48, the same as its
score at home, but it is a much worse model at home (0.47 vs 0.26). For transfer across server
types the position encoding has to mean the same thing everywhere (for example the number of
chips upstream instead of a fraction).

## Extra: history

All of the above gives each chip one snapshot. The same three models with 2 and 3 consecutive
samples of each chip's dynamic features:

![History](img/exp_history.png)

<!-- table:history -->
| condition | Per-node ridge | MLP (flattened) | GCN (geometric graph) | ridge − GCN |
|---|---|---|---|---|
| coupling_zero, history 1 | 0.116 ± 0.000 | 0.227 ± 0.003 | 0.180 ± 0.006 | -0.064 ± 0.007 |
| coupling_zero, history 2 | 0.112 ± 0.000 | 0.251 ± 0.003 | 0.159 ± 0.004 | -0.047 ± 0.004 |
| coupling_zero, history 3 | 0.111 ± 0.000 | 0.258 ± 0.003 | 0.146 ± 0.002 | -0.035 ± 0.002 |
| base, history 1 | 0.547 ± 0.006 | 0.178 ± 0.004 | 0.262 ± 0.005 | +0.284 ± 0.005 |
| base, history 2 | 0.207 ± 0.001 | 0.204 ± 0.002 | 0.188 ± 0.005 | +0.019 ± 0.005 |
| base, history 3 | 0.188 ± 0.002 | 0.214 ± 0.006 | 0.179 ± 0.007 | +0.010 ± 0.008 |
| coupling_high, history 1 | 0.825 ± 0.014 | 0.297 ± 0.032 | 0.377 ± 0.016 | +0.448 ± 0.015 |
| coupling_high, history 2 | 0.281 ± 0.011 | 0.269 ± 0.021 | 0.242 ± 0.010 | +0.040 ± 0.003 |
| coupling_high, history 3 | 0.272 ± 0.010 | 0.274 ± 0.016 | 0.232 ± 0.009 | +0.040 ± 0.001 |
<!-- /table:history -->

One extra sample takes ridge at `base` from 0.547 to 0.207 and cuts the GCN's lead from 0.28 to
0.02 C. From two readings a chip can estimate its own rate of change and, from that, the air
temperature it is sitting in, which is exactly what its neighbours determine. The GCN keeps a
small, consistent lead under coupling (0.04 C at `coupling_high`). The MLP gets slightly worse
with more history. The choice of input window decides how much room a graph model has, and it
should be a stated part of the project's experimental design.

## Diagnostics: why a GCN without edges beats ridge

Per-node ridge refitted with extra features of the chip's own, three seeds
(`python -m experiments.diagnostics`):

| preset | ridge | + hinge features | + calendar dummies | + room-mean load |
|---|---|---|---|---|
| coupling_zero | 0.116 ± 0.000 | 0.117 ± 0.000 | 0.116 ± 0.000 | 0.116 ± 0.000 |
| base | 0.547 ± 0.006 | 0.342 ± 0.007 | 0.528 ± 0.007 | 0.453 ± 0.011 |
| coupling_high | 0.825 ± 0.014 | 0.550 ± 0.014 | 0.802 ± 0.012 | 0.722 ± 0.017 |

"Hinge features" are eight piecewise-linear functions of the ridge's own prediction. They
contain no neighbour information, and they bring ridge to 0.342 at `base`, the score of the
GCN without edges (0.336).

The mechanism: jobs last tens of minutes and a chip settles in about two, so most of the time
a chip is at equilibrium and the true change is zero. A linear model predicts a change
proportional to the distance between the chip's temperature and where it expects equilibrium
to be. When neighbours shift the air temperature by a few degrees, the linear model keeps
predicting a drift that never happens. A nonlinear model learns a dead zone: small apparent
imbalances mean "equilibrium at a different air temperature", large ones mean "a job just
started". None of this needs a graph.

So the comparison "GNN vs per-node ridge" confounds two things, nonlinearity and neighbour
information. The no-edge GCN (or a per-node nonlinear model) is the control that separates
them.

## Generator defaults changed during this work

All three changes were made after a quick linear probe and before any of the sweeps above
were run. Nothing was changed after seeing sweep results, and no model settings or seeds were
selected on test error.

| default | first value | final | why |
|---|---|---|---|
| `heterogeneity` (base) | 0.05 | 0.02 | At 5 % a pooled linear model at zero coupling scored 0.65 C against 0.11 for per-node models. Per-chip constants (R times power, sensor offset) swamped everything else for any shared-weight model, so the coupling knob could not show up in a GCN-vs-ridge comparison at base. 2 % is a realistic spread for chips of one model |
| `hetero_high` | 0.15 | 0.10 | Keeps the high preset at 5x base, and keeps the hottest chip inside the 105 C limit |
| `r_chip_k_per_w` | 0.12 | 0.14 | At 0.12 the base preset peaked at 86 C and never throttled. At 0.14 the hottest chips just reach 90 C in base and `coupling_high` throttles 0.4 % of the time, so the throttle path is exercised |

One model setting was also changed for runtime before the sweeps: GCN width 64 to 32 and at
most 30 instead of 40 epochs. On the single seed tried at width 64 the GCN scored 0.181 at
zero coupling against 0.187 at width 32.

No further tuning of coupling magnitudes, noise or time constants was needed: with the
defaults above, each knob has a visible effect in the expected direction.

## Limits of these experiments

- Three seeds, one architecture per model class, no hyperparameter search. Orderings that
  differ by more than about 0.03 C are stable across seeds; finer ones are not established.
- Both coupling knobs move together in the presets. The split table shows them separately at
  scale 1 only.
- One-step horizon only. The dynamics over one minute are close to linear given the full
  state, which is why the flattened MLP does so well. Longer horizons were not tested.
- The GCN is the plainest version: undirected geometric graph, one weight for all edge types,
  no node embeddings. Its results are a floor for what a GNN can do here.
- Throttling is rare (0 % of samples in `base`, 0.4 % in `coupling_high`), so these numbers say
  little about behaviour near the thermal limit.
