"""The five checks from the project brief, as tests."""
import time

import numpy as np
import pytest

import dcsim
from dcsim.checks import run_checks
from dcsim.config import PRESETS


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_temperatures_within_15_to_105(preset):
    ds = dcsim.generate(preset=preset)
    for key in ("temp_true", "temp_obs"):
        assert ds.arrays[key].min() >= 15.0, (preset, key)
        assert ds.arrays[key].max() <= 105.0, (preset, key)
    assert not [c for c in ds.meta["checks"] if c["status"] == "fail"]


def test_zero_coupling_chip_unaffected_by_other_chips_load():
    cfg = dcsim.preset_config("coupling_zero", days=2)
    from dcsim.workload import simulate_workload  # full trace incl. the burn-in ticks

    util, _ = simulate_workload(cfg)
    ref = dcsim.generate(cfg, util_override=util)
    rng = np.random.default_rng(0)
    for chip in (0, 37, 127):
        other = util.copy()
        mask = np.ones(ref.n_chips, bool)
        mask[chip] = False
        other[:, mask] = rng.uniform(0, 1, size=(util.shape[0], mask.sum())).astype(np.float32)
        alt = dcsim.generate(cfg, util_override=other)
        assert np.array_equal(alt.arrays["temp_true"][:, chip], ref.arrays["temp_true"][:, chip])
        assert np.array_equal(alt.arrays["temp_obs"][:, chip], ref.arrays["temp_obs"][:, chip])
        assert not np.array_equal(alt.arrays["temp_true"][:, mask], ref.arrays["temp_true"][:, mask])


@pytest.mark.parametrize("knob", ["recirculation_scale", "intra_server_coupling"])
def test_nonzero_coupling_does_propagate_other_chips_load(knob):
    """Contrast for the test above: either coupling path alone makes a chip feel the others."""
    params = {"recirculation_scale": 0.0, "intra_server_coupling": 0.0, knob: 1.0}
    cfg = dcsim.SimConfig(days=1, **params)
    from dcsim.workload import simulate_workload

    util, _ = simulate_workload(cfg)
    ref = dcsim.generate(cfg, util_override=util)
    chip = 7  # last slot of server 1
    other = util.copy()
    other[:, np.arange(ref.n_chips) != chip] = 1.0
    alt = dcsim.generate(cfg, util_override=other, strict=False)
    diff = alt.arrays["temp_true"][:, chip] - ref.arrays["temp_true"][:, chip]
    assert diff.max() > 0.5


def test_zero_heterogeneity_gives_identical_chips():
    ds = dcsim.generate(preset="hetero_zero", days=1)
    assert np.ptp(ds.chips["R_k_per_w"]) == 0
    assert np.ptp(ds.chips["C_j_per_k"]) == 0
    assert np.ptp(ds.chips["airflow_m3s"]) == 0
    assert np.ptp(ds.servers["airflow_m3s"]) == 0
    assert (ds.chips["sensor_offset_c"] == 0).all()
    het = dcsim.generate(preset="hetero_high", days=1)
    assert np.ptp(het.chips["R_k_per_w"]) > 0 and np.ptp(het.chips["C_j_per_k"]) > 0


def test_same_seed_identical_output(small):
    again = dcsim.generate(preset="base", days=2)
    assert again.content_hash() == small.content_hash()
    for k, v in small.arrays.items():
        assert np.array_equal(v, again.arrays[k]), k
    assert small.jobs.equals(again.jobs)
    assert small.chips.equals(again.chips)
    other = dcsim.generate(preset="base", days=2, seed=small.seed + 1)
    assert other.content_hash() != small.content_hash()


def test_14_day_dataset_generates_in_under_30_s():
    t0 = time.perf_counter()
    ds = dcsim.generate(preset="base")
    elapsed = time.perf_counter() - t0
    assert ds.config.days == 14 and ds.n_steps == 14 * 1440
    assert elapsed < 30.0, f"took {elapsed:.1f} s"


def test_checks_run_and_recorded(base):
    names = {c["name"] for c in base.meta["checks"]}
    assert {"finite", "temperature_range", "decoupled_at_zero_coupling",
            "identical_chips_at_zero_heterogeneity", "chronological_split", "runtime"} <= names
    assert {c["name"]: c["status"] for c in run_checks(base)}["temperature_range"] == "pass"


def test_failing_dataset_is_rejected(tmp_path):
    hot = dict(preset="base", days=1, t_supply_mean_c=70.0)
    with pytest.raises(ValueError, match="temperature_range"):
        dcsim.generate(**hot)
    ds = dcsim.generate(strict=False, **hot)
    assert any(c["status"] == "fail" for c in ds.meta["checks"])
    with pytest.raises(ValueError, match="failed checks"):
        dcsim.save_dataset(ds, tmp_path / "hot")
    assert not (tmp_path / "hot" / "data.npz").exists()
    dcsim.save_dataset(ds, tmp_path / "hot", force=True)
    assert (tmp_path / "hot" / "data.npz").exists()
