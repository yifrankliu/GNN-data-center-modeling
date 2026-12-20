"""The saved series obey the model equations in the README."""
import numpy as np
import pytest

import dcsim
from dcsim.layout import LEVEL_CDU, LEVEL_FACILITY, LEVEL_RACK, build_tables, hierarchy_graph, loop_tree
from dcsim.thermal import (ambient_temperature, build_hardware, build_state_space, flow_capacity, simulate_thermal,
                           steady_state)
from dcsim.workload import simulate_workload, tick_clock


def test_shapes_and_grid(base):
    a, cfg = base.arrays, base.config
    K, N, S, R, C = 14 * 1440, 128, 32, 4, 2
    L = R + C + 1
    assert (base.n_chips, base.n_servers, base.n_racks, base.n_cdus) == (N, S, R, C)
    for key in ("util", "power", "temp_true", "temp_obs", "throttle"):
        assert a[key].shape == (K, N), key
    for key in ("t_inlet", "t_outlet"):
        assert a[key].shape == (K, S), key
    assert a["t_rack"].shape == (K, R) and a["t_cdu"].shape == (K, C)
    for key in ("t_ambient", "t_facility", "hour_of_day", "day_of_week", "time_s"):
        assert a[key].shape == (K,), key
    assert np.allclose(np.diff(a["time_s"]), 60.0)
    assert cfg.dt_s == 5.0 and cfg.save_every_s == 60.0
    assert a["G_cond"].shape == (N, N) and a["influence"].shape == (N, N)
    assert a["loop_members"].shape == (L, N) and a["loop_influence"].shape == (L, N)
    assert a["day_of_week"][0] == cfg.start_weekday and a["hour_of_day"][0] == 0
    assert set(np.unique(a["day_of_week"])) == set(range(7))


def test_power_model_and_throttle(high):
    a, cfg = high.arrays, high.config
    nominal = cfg.p_idle_w + (cfg.p_max_w - cfg.p_idle_w) * a["util"].astype(np.float64)
    thr = a["throttle"]
    assert thr.any(), "coupling_high should throttle sometimes"
    assert np.allclose(a["power"][~thr], nominal[~thr], rtol=1e-5)
    assert np.allclose(a["power"][thr], 0.7 * nominal[thr], rtol=1e-5)
    # throttled chips sit in the hysteresis band or above; nothing far above the limit is unthrottled
    assert a["temp_true"][thr].min() > cfg.throttle_temp_c - cfg.throttle_hysteresis_c - 1e-3
    assert a["temp_true"][~thr].max() <= cfg.throttle_temp_c + 1e-3


def test_loop_tree_and_hierarchy_graph():
    for name, (n_racks, n_cdus) in {"A": (4, 2), "B": (6, 2), "C": (6, 3)}.items():
        spec = dcsim.LAYOUTS[name]
        chips, _, racks = build_tables(spec)
        tree = loop_tree(chips, racks)
        N, L = spec.n_chips, n_racks + n_cdus + 1
        assert tree["level"].tolist() == [LEVEL_RACK] * n_racks + [LEVEL_CDU] * n_cdus + [LEVEL_FACILITY]
        assert tree["parent"][-1] == -1 and (tree["parent"][:n_racks] == n_racks + racks["cdu_id"]).all()
        assert (tree["parent"][n_racks:-1] == L - 1).all()
        mem = tree["members"]
        assert (mem[:n_racks].sum(axis=0) == 1).all() and (mem[n_racks:-1].sum(axis=0) == 1).all() and mem[-1].all()
        # a rack's chips are a subset of its CDU's chips
        for r in range(n_racks):
            assert not (mem[r] & ~mem[tree["parent"][r]]).any()
        g = hierarchy_graph(chips, racks)
        ei, et = g["edge_index"], g["edge_type"]
        assert g["node_level"].tolist() == [0] * N + tree["level"].tolist()
        chain = spec.n_servers * (spec.chips_per_server - 1)
        assert np.bincount(et).tolist() == [chain, chain, N + L - 1, N + L - 1]
        # every edge has its reverse; "up" edges climb exactly one level
        pairs = set(zip(ei[0].tolist(), ei[1].tolist()))
        assert all((b, a) in pairs for a, b in pairs)
        up = et == 2
        assert (g["node_level"][ei[1][up]] - g["node_level"][ei[0][up]] == 1).all()


def test_coolant_and_loop_equations(base):
    """Server inlet = its rack loop; outlet - inlet matches the heat picked up;
    in a long quiet stretch every loop sits r_n * (heat below it) above its parent."""
    a, cfg = base.arrays, base.config
    rack_of_server = base.servers["rack_id"].to_numpy()
    assert np.array_equal(a["t_inlet"], a["t_rack"][:, rack_of_server])
    cap = flow_capacity(cfg, base.servers["coolant_flow_lpm"].to_numpy())
    srv = base.chips["server_id"].to_numpy()
    E = np.zeros((base.n_chips, base.n_servers))
    E[np.arange(base.n_chips), srv] = 1
    # heat picked up by the coolant, averaged over the run, equals the electrical power
    heat = (a["t_outlet"].astype(np.float64) - a["t_inlet"]) * cap
    p_srv = a["power"].astype(np.float64) @ E
    assert heat.mean() == pytest.approx(p_srv.mean(), rel=2e-3)
    assert (a["t_outlet"] > a["t_inlet"]).all()
    assert (cfg.rho_coolant, cfg.cp_coolant, cfg.coolant_flow_lpm) == (997.0, 4180.0, 6.0)
    # loop ordering, on average: ambient < facility < CDU < rack
    assert a["t_ambient"].mean() < a["t_facility"].mean() < a["t_cdu"].mean() < a["t_rack"].mean()


def test_loop_resistance_and_coupling_knobs():
    cfg = dcsim.SimConfig(heterogeneity=0.0)
    chips, servers, racks = build_tables(cfg.layout_spec)
    hw = build_hardware(cfg, chips, servers, racks)
    below = hw.loop_members.sum(axis=1)
    approach = hw.loop_r * below * cfg.p_max_w
    assert np.allclose(approach, [1.5] * 4 + [4.0] * 2 + [4.0])
    assert hw.loop_tau.tolist() == [60.0] * 4 + [300.0] * 2 + [1800.0]
    two = build_hardware(cfg.with_(loop_coupling=2.0), chips, servers, racks)
    assert np.allclose(two.loop_r, 2.0 * hw.loop_r) and np.array_equal(two.G, hw.G)
    only_cdu = build_hardware(cfg.with_(rack_coupling=0.0, facility_coupling=0.0), chips, servers, racks)
    assert (only_cdu.loop_r[hw.loop_level != LEVEL_CDU] == 0).all()
    assert np.array_equal(only_cdu.loop_r[hw.loop_level == LEVEL_CDU], hw.loop_r[hw.loop_level == LEVEL_CDU])
    # full load everywhere: every loop sits exactly its approach above its parent
    ss = build_state_space(cfg, hw)
    x = steady_state(ss, np.full(len(chips), cfg.p_max_w), 20.0)
    theta = x[len(chips):]
    assert np.allclose(theta, [20 + 4 + 4 + 1.5] * 4 + [20 + 4 + 4] * 2 + [20 + 4], atol=1e-6)


def test_influence_is_nested_by_hierarchy():
    """With identical chips the steady-state gain between two chips depends only
    on the lowest loop they share: same rack > same CDU > same hall > 0."""
    cfg = dcsim.SimConfig(heterogeneity=0.0)
    chips, servers, racks = build_tables(cfg.layout_spec)
    ss = build_state_space(cfg, build_hardware(cfg, chips, servers, racks))
    g = ss.gain
    src = 0                                   # chip 0: rack 0, CDU 0
    same_rack, same_cdu, other_cdu = 40 // 4 * 0 + 5, 40, 100   # chip 5 (rack 0), chip 40 (rack 1), chip 100 (rack 3)
    assert chips.loc[[same_rack, same_cdu, other_cdu], "rack_id"].tolist() == [0, 1, 3]
    assert g[same_rack, src] > g[same_cdu, src] > g[other_cdu, src] > 0
    p = cfg.p_max_w
    assert g[other_cdu, src] == pytest.approx(4.0 / (128 * p), rel=1e-6)
    assert g[same_cdu, src] == pytest.approx(4.0 / (128 * p) + 4.0 / (64 * p), rel=1e-6)
    assert g[same_rack, src] == pytest.approx(4.0 / (128 * p) + 4.0 / (64 * p) + 1.5 / (32 * p), rel=1e-6)
    # downstream chip on the same cold-plate line also gets the preheated coolant
    assert g[1, src] > g[same_rack, src] + 1e-3


def test_model_matches_direct_ode_integration():
    """Re-integrate the README equations with a small explicit Euler step,
    computing the preheat chain slot by slot and the loops one by one, and
    compare with the simulator."""
    cfg = dcsim.SimConfig(days=0.25, burn_in_hours=0.0, heterogeneity=0.05)
    chips, servers, racks = build_tables(cfg.layout_spec)
    hw = build_hardware(cfg, chips, servers, racks)
    ss = build_state_space(cfg, hw)
    util, _ = simulate_workload(cfg)
    _, hod, _ = tick_clock(cfg)
    ta = ambient_temperature(cfg, hod)
    n_ticks = 90
    sim = simulate_thermal(cfg, hw, ss, util[:n_ticks], ta[:n_ticks])

    N, cps = len(chips), cfg.layout_spec.chips_per_server
    L = hw.loop_r.size
    cap = flow_capacity(cfg, hw.flow_lpm)
    T, theta = sim["temp"][0].copy(), sim["loop"][0].copy()
    h = 0.25
    out_T, out_theta = [T.copy()], [theta.copy()]
    for k in range(n_ticks - 1):
        P = cfg.p_idle_w + (cfg.p_max_w - cfg.p_idle_w) * util[k].astype(float)
        assert not sim["throttle"][k].any()
        for _ in range(int(round(cfg.save_every_s / h))):
            t_cool, q = np.empty(N), np.empty(N)
            for s in range(len(servers)):
                heat = 0.0
                for slot in range(cps):
                    i = s * cps + slot
                    t_cool[i] = theta[hw.rack_of[i]] + cfg.intra_server_coupling * heat / cap[s]
                    q[i] = (T[i] - t_cool[i]) / hw.R[i]
                    heat += q[i]
            cond = hw.G @ T - hw.G.sum(axis=1) * T
            d_theta = np.empty(L)
            for n in range(L):
                parent = theta[hw.loop_parent[n]] if hw.loop_parent[n] >= 0 else ta[k]
                d_theta[n] = (parent + hw.loop_r[n] * q[hw.loop_members[n]].sum() - theta[n]) / hw.loop_tau[n]
            T = T + h * (P - q + cond) / hw.C
            theta = theta + h * d_theta
        out_T.append(T.copy())
        out_theta.append(theta.copy())
    assert np.abs(np.array(out_T) - sim["temp"]).max() < 0.05
    assert np.abs(np.array(out_theta) - sim["loop"]).max() < 0.01


def test_steady_state_gain_matches_long_run():
    cfg = dcsim.SimConfig(days=0.25, burn_in_hours=0.0)
    chips, servers, racks = build_tables(cfg.layout_spec)
    hw = build_hardware(cfg, chips, servers, racks)
    ss = build_state_space(cfg, hw)
    n_ticks = 600                                  # 10 hours: many facility-loop time constants
    util = np.zeros((n_ticks, len(chips)), np.float32)
    util[:, 5] = 0.5  # stays below the throttle point
    ta = np.full(n_ticks, 20.0)
    sim = simulate_thermal(cfg, hw, ss, util, ta, T0=np.full(len(chips), 40.0))
    P = cfg.p_idle_w + (cfg.p_max_w - cfg.p_idle_w) * util[0].astype(float)
    expect = ss.gain @ P + ss.gain_ambient * 20.0
    assert np.abs(sim["temp"][-1] - expect).max() < 1e-3
    assert np.abs(sim["loop"][-1] - (ss.loop_gain @ P + ss.loop_gain_ambient * 20.0)).max() < 1e-3
    # downstream chips in the same server are warmer than the upstream ones for equal load
    cfg0 = cfg.with_(heterogeneity=0.0)
    hw0 = build_hardware(cfg0, chips, servers, racks)
    idle = np.zeros((240, len(chips)), np.float32)
    sim0 = simulate_thermal(cfg0, hw0, build_state_space(cfg0, hw0), idle, ta[:240])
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
