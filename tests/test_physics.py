"""The saved series obey the model equations in the README."""
import numpy as np
import pytest

import dcsim
from dcsim.layout import build_tables, recirculation_matrix
from dcsim.thermal import build_hardware, build_state_space, simulate_thermal, supply_temperature
from dcsim.workload import simulate_workload, tick_clock


def test_shapes_and_grid(base):
    a, cfg = base.arrays, base.config
    K, N, S = 14 * 1440, 128, 32
    assert (base.n_chips, base.n_servers, base.n_racks) == (N, S, 4)
    for key in ("util", "power", "temp_true", "temp_obs", "throttle"):
        assert a[key].shape == (K, N), key
    for key in ("t_inlet", "t_outlet"):
        assert a[key].shape == (K, S), key
    for key in ("t_supply", "hour_of_day", "day_of_week", "time_s"):
        assert a[key].shape == (K,), key
    assert np.allclose(np.diff(a["time_s"]), 60.0)
    assert cfg.dt_s == 5.0 and cfg.save_every_s == 60.0
    assert a["D"].shape == (S, S) and a["G_cond"].shape == (N, N) and a["influence"].shape == (N, N)
    assert a["day_of_week"][0] == cfg.start_weekday and a["hour_of_day"][0] == 0
    assert set(np.unique(a["day_of_week"])) == set(range(7))


def test_power_model_and_throttle(high):
    a, cfg = high.arrays, high.config
    nominal = cfg.p_idle_w + (cfg.p_max_w - cfg.p_idle_w) * a["util"].astype(np.float64)
    thr = a["throttle"]
    assert thr.any(), "coupling_high should throttle sometimes"
    assert np.allclose(a["power"][~thr], nominal[~thr], rtol=1e-5)
    assert np.allclose(a["power"][thr], 0.7 * nominal[thr], rtol=1e-5)
    assert cfg.p_idle_w == pytest.approx(0.5 * cfg.p_max_w)
    # throttled chips sit in the hysteresis band or above; nothing far above the limit is unthrottled
    assert a["temp_true"][thr].min() > cfg.throttle_temp_c - cfg.throttle_hysteresis_c - 1e-3
    assert a["temp_true"][~thr].max() <= cfg.throttle_temp_c + 1e-3


def test_air_equations(base):
    a, cfg = base.arrays, base.config
    srv = base.chips["server_id"].to_numpy()
    E = np.zeros((base.n_chips, base.n_servers))
    E[np.arange(base.n_chips), srv] = 1
    p_srv = a["power"].astype(np.float64) @ E
    t_in = a["t_supply"][:, None] + p_srv @ a["D"].T
    assert np.allclose(a["t_inlet"], t_in, atol=2e-3)
    flow = base.servers["airflow_m3s"].to_numpy()
    t_out = a["t_inlet"] + p_srv / (cfg.rho_air * cfg.cp_air * flow)
    assert np.allclose(a["t_outlet"], t_out, atol=2e-3)
    assert (cfg.rho_air, cfg.cp_air, cfg.airflow_m3s) == (1.168, 1004.0, 0.1)


def test_recirculation_matrix_structure():
    cfg = dcsim.SimConfig()
    _, servers, _ = build_tables(cfg.layout_spec)
    D = recirculation_matrix(cfg, servers)
    assert (D > 0).all()
    assert not np.allclose(D, D.T), "D must be asymmetric"
    spr = cfg.layout_spec.servers_per_rack
    # decays with distance: within rack 0, influence of server 0 on servers above it falls with height
    col = D[1:spr, 0] / (1.0 + cfg.recirc_top_boost * (np.arange(1, spr) / (spr - 1)) ** 2)
    assert (np.diff(col) < 0).all()
    # heat rises: lower -> upper coupling exceeds upper -> lower for the same pair
    assert D[5, 2] > D[2, 5]
    # receivers at the rack top and at row ends ingest more
    rows = D.sum(axis=1).reshape(cfg.layout_spec.n_racks, spr)
    assert (np.diff(rows, axis=1) > 0).all()
    assert rows[0].sum() > rows[1].sum() and rows[-1].sum() > rows[-2].sum()
    assert D.sum(axis=1).mean() == pytest.approx(cfg.recirc_mean_gain_k_per_w)


def test_recirculation_scale_multiplies_D():
    one = dcsim.generate(days=0.25, recirculation_scale=1.0)
    two = dcsim.generate(days=0.25, recirculation_scale=2.0)
    assert np.allclose(two.arrays["D"], 2.0 * one.arrays["D"])
    assert np.array_equal(one.arrays["G_cond"], two.arrays["G_cond"])


def test_rc_network_matches_direct_ode_integration():
    """Re-integrate the README equations with a small explicit Euler step,
    computing the preheat chain slot by slot, and compare with the simulator."""
    cfg = dcsim.SimConfig(days=0.25, burn_in_hours=0.0, heterogeneity=0.05)
    chips, servers, _ = build_tables(cfg.layout_spec)
    hw = build_hardware(cfg, chips, servers)
    ss = build_state_space(cfg, hw)
    util, _ = simulate_workload(cfg)
    _, hod, _ = tick_clock(cfg)
    ts = supply_temperature(cfg, hod)
    n_ticks = 90
    sim = simulate_thermal(cfg, hw, ss, util[:n_ticks], ts[:n_ticks])

    N, cps = len(chips), cfg.layout_spec.chips_per_server
    srv = hw.server_of
    cap = cfg.rho_air * cfg.cp_air * hw.airflow
    T = sim["temp"][0].copy()
    h = 0.25
    out = [T.copy()]
    for k in range(n_ticks - 1):
        P = cfg.p_idle_w + (cfg.p_max_w - cfg.p_idle_w) * util[k].astype(float)
        assert not sim["throttle"][k].any()
        p_srv = np.bincount(srv, weights=P, minlength=len(servers))
        t_in = ts[k] + hw.D @ p_srv
        for _ in range(int(round(cfg.save_every_s / h))):
            t_air = np.empty(N)
            for s in range(len(servers)):
                heat = 0.0
                for slot in range(cps):
                    i = s * cps + slot
                    t_air[i] = t_in[s] + cfg.intra_server_coupling * heat / cap[s]
                    heat += (T[i] - t_air[i]) / hw.R[i]
            cond = hw.G @ T - hw.G.sum(axis=1) * T
            T = T + h * (P - (T - t_air) / hw.R + cond) / hw.C
        out.append(T.copy())
    ref = np.array(out)
    assert np.abs(ref - sim["temp"]).max() < 0.05


def test_steady_state_gain_matches_long_run():
    cfg = dcsim.SimConfig(days=0.25, burn_in_hours=0.0)
    chips, servers, _ = build_tables(cfg.layout_spec)
    hw = build_hardware(cfg, chips, servers)
    ss = build_state_space(cfg, hw)
    util = np.zeros((240, len(chips)), np.float32)
    util[:, 5] = 0.5  # stays below the throttle point
    ts = np.full(240, 18.0)
    sim = simulate_thermal(cfg, hw, ss, util, ts, T0=np.full(len(chips), 40.0))
    P = cfg.p_idle_w + (cfg.p_max_w - cfg.p_idle_w) * util[0].astype(float)
    expect = ss.gain @ P + ss.gain_supply * 18.0
    assert np.abs(sim["temp"][-1] - expect).max() < 1e-3
    # downstream chips in the same server are warmer than the upstream ones for equal load
    idle = np.zeros((240, len(chips)), np.float32)
    sim0 = simulate_thermal(cfg.with_(heterogeneity=0.0), build_hardware(cfg.with_(heterogeneity=0.0), chips, servers),
                            build_state_space(cfg.with_(heterogeneity=0.0),
                                              build_hardware(cfg.with_(heterogeneity=0.0), chips, servers)), idle, ts)
    server0 = sim0["temp"][-1][:4]
    assert (np.diff(server0) > 0).all()


def test_sensor_model(base):
    a, cfg = base.arrays, base.config
    err = a["temp_obs"].astype(np.float64) - a["temp_true"]
    offset = base.chips["sensor_offset_c"].to_numpy()
    assert np.abs(err.mean(axis=0) - offset).max() < 0.01
    resid = err - offset
    assert resid.std() == pytest.approx(cfg.sensor_noise, rel=0.02)
    assert abs(np.corrcoef(resid[:-1, 0], resid[1:, 0])[0, 1]) < 0.05  # white in time
    quiet = dcsim.generate(days=0.5, sensor_noise=0.0, heterogeneity=0.0)
    assert np.array_equal(quiet.arrays["temp_obs"], quiet.arrays["temp_true"])


def test_conduction_matrix(base):
    G, cfg = base.arrays["G_cond"], base.config
    assert np.array_equal(G, G.T)
    srv, slot = base.chips["server_id"].to_numpy(), base.chips["slot"].to_numpy()
    i, j = np.nonzero(G)
    assert (srv[i] == srv[j]).all() and (np.abs(slot[i] - slot[j]) == 1).all()
    assert np.allclose(G[i, j], cfg.intra_server_coupling * cfg.g_cond_w_per_k)
