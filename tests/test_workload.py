import numpy as np
import pytest

import dcsim
from dcsim.config import PRESETS, preset_config


def test_job_table_consistent_with_utilization(small):
    u, jobs, cfg = small.arrays["util"], small.jobs, small.config
    rebuilt = np.zeros_like(u)
    busy = np.zeros(u.shape, dtype=np.int32)
    for job in jobs.itertuples():
        chips = np.array(job.chips.split(), dtype=int)
        assert len(chips) == job.n_chips and 1 <= job.n_chips <= 8
        assert cfg.job_min_intensity <= job.intensity <= cfg.job_max_intensity
        s, e = max(job.start_tick, 0), min(job.end_tick, u.shape[0])
        if e > s:
            rebuilt[s:e, chips] = job.intensity
            busy[s:e, chips] += 1
    assert busy.max() == 1, "a chip runs at most one job at a time"
    assert np.allclose(rebuilt, u)
    assert (jobs["start_tick"] >= jobs["arrival_tick"]).all()
    assert (jobs["wait_s"] >= 0).all()


def test_load_peaks_on_weekday_working_hours(base):
    a = base.arrays
    room = a["util"].mean(axis=1)
    weekday = a["day_of_week"] < 5
    peak = (a["hour_of_day"] >= 10) & (a["hour_of_day"] < 17)
    assert room[weekday & peak].mean() > 2 * room[weekday & ~peak & ((a["hour_of_day"] < 8) | (a["hour_of_day"] > 19))].mean()
    assert room[weekday & peak].mean() > 2 * room[~weekday & peak].mean()


def test_job_durations_lognormal(base):
    cfg = base.config
    d = base.jobs["duration_s"].to_numpy() / 60.0
    assert np.median(d) == pytest.approx(cfg.job_duration_median_min, rel=0.1)
    assert np.std(np.log(d)) == pytest.approx(cfg.job_duration_sigma, rel=0.1)


def test_layout_a_presets_share_seed_and_job_trace():
    names = [n for n in PRESETS if preset_config(n).layout == "A"]
    assert len(names) == 6
    ref = dcsim.generate(preset="base", days=2)
    for name in names:
        ds = dcsim.generate(preset=name, days=2)
        assert ds.seed == ref.seed
        assert ds.jobs.equals(ref.jobs), name
        assert np.array_equal(ds.arrays["util"], ref.arrays["util"]), name
    assert preset_config("layout_b").seed != ref.seed


@pytest.mark.parametrize("policy", ["random", "pack", "spread"])
def test_scheduler_policies_run(policy):
    ds = dcsim.generate(days=1, scheduler_policy=policy)
    assert ds.config.scheduler_policy == policy and len(ds.jobs) > 100


def test_pack_concentrates_and_spread_disperses():
    def partial_fraction(policy):
        ds = dcsim.generate(days=2, scheduler_policy=policy)
        busy = (ds.arrays["util"] > 0).reshape(ds.n_steps, ds.n_servers, 4).sum(axis=2)
        active = busy > 0
        return float(busy[active].mean())  # busy chips per active server

    pack, rand, spread = partial_fraction("pack"), partial_fraction("random"), partial_fraction("spread")
    assert pack > rand > spread


def test_policy_does_not_change_the_job_trace():
    a = dcsim.generate(days=1, scheduler_policy="random").jobs
    b = dcsim.generate(days=1, scheduler_policy="pack").jobs
    cols = ["job_id", "arrival_tick", "duration_s", "n_chips", "intensity"]
    merged = a[cols].merge(b[cols], on="job_id", suffixes=("_a", "_b"))
    assert len(merged) > 100
    for c in cols[1:]:
        assert np.array_equal(merged[f"{c}_a"], merged[f"{c}_b"]), c


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        dcsim.generate(scheduler_policy="fifo")
    with pytest.raises(ValueError):
        dcsim.generate(layout="Z")
    with pytest.raises(TypeError):
        dcsim.generate(not_a_parameter=1)
    with pytest.raises(KeyError):
        dcsim.generate(preset="nope")
