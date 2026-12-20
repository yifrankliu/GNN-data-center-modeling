# Draft message to teammates

**Not sent.** Before sending: push or merge the branch and replace `<branch>` below; check the
greeting and the deadline line; and keep the last paragraph only in a form that is true for
you. The numbers are from `docs/results.md`.

---

Hi all, the thermal data generator is ready to use. It is on `<branch>` of the project repo.

**Get the data (about two minutes):**

```bash
pip install -r requirements.txt && pip install -e .
python -m dcsim generate --all
```

That writes eight datasets into `data/` (about 190 MB, not in git, identical on every machine).
Then:

```python
import dcsim
ld = dcsim.load_dataset("base")    # ld.data is a PyG Data object, ld.arrays is numpy
```

Start with `docs/for_teammates.md`. It covers the features, the target, the train/val/test
split, which arrays are hidden ground truth, and the things that will bite. `streamlit run
app.py` lets you move the sliders and watch the room change.

**What is in it.** A simulated room of 128 chips in 4 racks, 14 days at one sample per minute.
Presets vary the thermal coupling between chips (`coupling_zero`, `coupling_low`, `base`,
`coupling_high`), how much chips differ from each other (`hetero_zero`, `hetero_high`), and the
room layout (`layout_b`, `layout_c`). The true coupling matrix is saved with every dataset, so
we can check a learned graph against it.

**I ran quick baselines to check that the knobs work.** They do. Test RMSE of the next-minute
temperature change, deg C, 3 seeds (predicting "no change" scores 1.38; the noise floor is 0.116):

| | ridge per chip | MLP | GCN without edges | GCN |
|---|---|---|---|---|
| zero coupling | 0.116 | 0.227 | 0.189 | 0.180 |
| base | 0.547 | 0.178 | 0.336 | 0.262 |
| high coupling | 0.825 | 0.297 | 0.520 | 0.377 |

The GNN has no advantage without coupling and a growing one with it, as we hoped. Higher
heterogeneity shrinks its lead over ridge. The true graph beats the geometric graph, which
beats a random graph.

**Three findings change how we should run the real experiments:**

1. Most of the GCN's lead over ridge comes from being nonlinear, not from the graph. The fair
   control is the same network with the edges removed. Message passing itself is worth about
   0.07 C at base and 0.14 C at high coupling.
2. The flattened MLP beats my plain GCN once it has a week of training data. With 1 to 3 days
   the GCN wins by a wide margin. Our GNN needs to beat the MLP, and data efficiency may be the
   strongest argument for it.
3. Giving each chip two past samples of its own temperature closes most of the gaps. Longer
   prediction horizons (5 to 30 minutes) are probably where model class matters; I did not run
   those.

One failure to know about: a GCN trained on the base room transfers to the two-row room but
not to the room with 2-chip servers, because the position features mean something different
there. Details and plots are in `docs/results.md`.

**What I need from you:**

- Run the two commands above and tell me if anything breaks on your machine. Use
  `torch<2.16`; newer versions cannot import PyG.
- Tell me as soon as you can if you want a parameter, feature, or preset that is missing; the
  report is due on the 21st. Regenerating everything takes 25 seconds, so changes are cheap
  now and expensive after we have results.
- Read section 6 of `docs/for_teammates.md` (suggested experiments) and say which you want.

For our AI-use statement: the generator, baselines, and docs were built with Claude Code. The
guideline says the first three pages of the report must be written without AI, so the repo docs
are material for the supplement only.
