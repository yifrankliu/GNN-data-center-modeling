"""The experiment plan, the results file and the figure script (no training beyond a tiny run)."""
import csv

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from experiments import figures, run  # noqa: E402


def test_plan_is_consistent():
    first, later = run.plan(0), run.plan(1)
    keys = [j.key for j in first]
    assert len(keys) == len(set(keys))                               # no run is planned twice
    assert {j.model for j in first} - {j.model for j in later} == {"persistence", "ridge"}
    assert all(j.seeded for j in later)
    assert [j.label for j in first if j.transfer_to] == [run.MAIN, "Hand-built MLP", "Up-down sweep"]
    assert {j.train_days for j in run.plan(0, ["size"])} == set(run.SIZES)
    labels = {j.label for j in first}
    used = {label for _, items in figures.GRAPH_ROWS for _, label in items}
    used |= {s[0] for s in figures.SIZE_SERIES} | {label for _, label in figures.TRANSFER_ROWS}
    assert used <= labels                                            # every figure row has a run behind it
    cfg = run.train_config(first[2], seed=1, quick=False)
    assert cfg.seed == 1 and cfg.schedule == "cosine" and cfg.epoch_samples == run.EPOCH_SAMPLES


def test_results_file_resume_and_figures(tmp_path):
    job = run.GRAPH_JOBS[2]
    rows = [run.row(j, seed, j.train_on, dict(rmse=v + 0.01 * seed, mae=0.1, rmse_persistence=8.0, val_rmse=v,
                                              epochs=3, n_params=10, seconds=1.0))
            for seed in (0, 1) for j, v in ((job, 0.4), (run.GRAPH_JOBS[3], 1.2), (run.SIZE_JOBS[1], 2.0))]
    rows.append(run.row(job, 0, "layout_b", dict(rmse=0.5, mae=0.2, rmse_persistence=8.0)))
    run.append(tmp_path / "runs.csv", rows[:3])
    run.append(tmp_path / "runs.csv", rows[3:])                      # appending keeps one header
    with (tmp_path / "runs.csv").open() as f:
        assert len(list(csv.DictReader(f))) == len(rows)
    done = run.read_done(tmp_path / "runs.csv")
    assert (job.key, 1, "base") in done and (job.key, 0, "layout_b") in done and (job.key, 2, "base") not in done

    res = figures.Results(tmp_path / "runs.csv")
    mean, sd, n = res.stat(run.MAIN)
    assert n == 2 and mean == pytest.approx(0.405) and sd == pytest.approx(np.std([0.40, 0.41], ddof=1))
    assert res.stat(run.MAIN, test_on="layout_b")[2] == 1 and res.stat("Up-down sweep") is None
    assert res.stat("Flat MLP", days=run.SIZES[0])[0] == pytest.approx(2.005)
    figures.fig_graph(res, tmp_path)
    figures.fig_size(res, tmp_path)
    figures.fig_transfer(res, tmp_path)
    summary = figures.tables(res, tmp_path)
    for name in ("fig_graph.pdf", "fig_size.png", "fig_transfer.pdf", "tab_graph.tex", "tab_size.tex",
                 "tab_transfer.tex", "numbers.tex", "summary.md"):
        assert (tmp_path / name).exists(), name
    assert "0.405 ± 0.007" in summary and "\\rmseGCN}{0.4" in (tmp_path / "numbers.tex").read_text()
    numbers = (tmp_path / "numbers.tex").read_text()
    assert "\\nseeds}{2}" in numbers and "\\rmseGCNmovedB}{0.50}" in numbers and "\\rmseUpDown}{[pending]}" in numbers
