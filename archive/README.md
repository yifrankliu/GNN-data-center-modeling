# Archive

Moved here on 19 Dec 2026 to keep the project lean. Nothing in this folder is used by the
generator, the loader, the models or the tests, and nothing here is maintained.

| item | what it is |
|---|---|
| `README_full.md` | the long README (full parameter tables, dataset array list) |
| `HANDOFF.md`, `docs/for_teammates.md`, `docs/message_draft.md` | notes from the first build session. They describe the earlier air-cooled model |
| `docs/results.md`, `docs/img/`, `experiments/results/` | results of the validation experiments on the earlier air-cooled model. Not valid for the current liquid-cooled model |
| `experiments/report.py`, `experiments/diagnostics.py` | scripts that turned those results into tables and plots |
| `experiments/models.py`, `experiments/run.py`, `tests/test_experiments.py` | the first set of baselines (ridge, flat MLP, untyped GCN) and their experiment runner, replaced by `models/` |
| `app.py` | Streamlit GUI for generating and exporting datasets |
| `dcsim/cli.py`, `dcsim/__main__.py` | command-line tool (`python -m dcsim ...`) |
| `dcsim/plots.py`, `docs/*.png` | sanity plots (load curve, rack heat map, chip vs neighbour) |
| `tests/` | tests of the GUI, the plots, the command-line tool and the long README |

To use the GUI or the command-line tool again, move `app.py` back to the repository root and
the three `dcsim/` files back into `dcsim/`, and `pip install streamlit`.
