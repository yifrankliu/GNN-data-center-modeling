import os

import pytest

import dcsim
from dcsim import plots


def test_sanity_plots_written(small, tmp_path):
    paths = plots.save_sanity_plots(small, tmp_path)
    assert set(paths) == {"daily_load_curve", "rack_heatmap", "chip_vs_neighbor"}
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 10_000


def test_streamlit_app_runs_and_exports(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("DCSIM_EXPORT_DIR", str(tmp_path))
    app_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
    at = testing.AppTest.from_file(app_path, default_timeout=120)
    at.session_state["days"] = 1
    at.run()
    assert not at.exception, at.exception
    assert len(at.metric) == 5 and at.metric[0].value == "128"
    # move a slider, pick another scheduler, then export
    at.slider(key="recirculation_scale").set_value(2.0)
    at.selectbox(key="scheduler_policy").set_value("pack")
    at.run()
    assert not at.exception, at.exception
    at.button(key="export").click().run()
    assert not at.exception, at.exception
    folders = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(folders) == 1
    ds = dcsim.load_saved(folders[0])
    assert ds.config.recirculation_scale == 2.0 and ds.config.scheduler_policy == "pack" and ds.config.days == 1
    assert (folders[0] / "config.yaml").exists()
