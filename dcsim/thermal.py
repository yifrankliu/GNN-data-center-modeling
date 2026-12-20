"""Thermal model of a liquid-cooled hall: hidden hardware parameters, the
linear state-space form, and the time integration with throttling.

Heat leaves each chip through a cold plate into the coolant.  The coolant is
organised as a tree of loops, and each loop is one extra temperature state::

    chip --(cold-plate line, chips in series)--> rack manifold --> CDU --> facility water --> cooling tower

Model (chip i in server s(i), slots ordered along the coolant flow)::

    P_i        = (P_idle + (P_max - P_idle) u_i) * (0.7 if throttled_i else 1)
    q_i        = (T_i - T_cool_i) / R_i                          (heat chip i gives the coolant)
    T_cool_i   = theta_rack(i) + kappa * sum_{j upstream of i} q_j / (rho c_p V_s)
    C_i dT_i/dt        = P_i - q_i + sum_j G_ij (T_j - T_i)
    tau_n dtheta_n/dt  = theta_parent(n) + r_n * Q_n - theta_n   (one per rack, CDU and the facility loop)

``Q_n`` is the heat picked up from every chip below loop n, ``r_n`` is the
loop's approach resistance (K/W) and ``tau_n`` its lag.  The facility loop's
parent is the outdoor wet-bulb temperature, which is the only outside input
besides chip power.  ``kappa = intra_server_coupling`` (it also scales the
conduction matrix G) and ``loop_coupling`` scales every ``r_n``.

Everything except the throttle is linear, so with the state
``x = [T_chips, theta_loops]`` the model is assembled once as
``dx/dt = A x + B P + c T_ambient`` and stepped with the exact
zero-order-hold discretisation at ``dt_s``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.linalg import expm

from .config import SimConfig
from .layout import LEVEL_CDU, LEVEL_FACILITY, LEVEL_RACK, loop_tree
from .workload import STREAM_HARDWARE, STREAM_SENSOR, STREAM_SUPPLY, rng_for


@dataclass
class Hardware:
    """Hidden ground-truth parameters of one simulated hall."""

    R: np.ndarray              # (N,) chip-to-coolant resistance, K/W
    C: np.ndarray              # (N,) heat capacity, J/K
    flow_lpm: np.ndarray       # (S,) server coolant flow, L/min
    sensor_offset: np.ndarray  # (N,) fixed sensor bias, deg C
    G: np.ndarray              # (N, N) effective chip-chip conductance (coupling applied), W/K
    server_of: np.ndarray      # (N,) server index of each chip
    slot_of: np.ndarray        # (N,) slot index of each chip
    rack_of: np.ndarray        # (N,) rack index of each chip (= index of its rack loop)
    loop_level: np.ndarray     # (L,) LEVEL_RACK / LEVEL_CDU / LEVEL_FACILITY
    loop_parent: np.ndarray    # (L,) parent loop index, -1 for the facility loop
    loop_members: np.ndarray   # (L, N) bool, chip sits below the loop
    loop_r: np.ndarray         # (L,) effective approach resistance (couplings applied), K/W
    loop_tau: np.ndarray       # (L,) lag, s


@dataclass
class StateSpace:
    n: int              # number of chips; the state is [T (n), theta (L)]
    A: np.ndarray       # (M, M) 1/s, M = n + L
    B: np.ndarray       # (M, n) K/(W s)
    c: np.ndarray       # (M,)   1/s
    Phi: np.ndarray     # exp(A dt)
    Gam: np.ndarray     # (M, n) discrete input matrix for power
    gam: np.ndarray     # (M,) discrete input vector for ambient temperature
    Qt: np.ndarray      # (n, n)  q = Qt T + Qth theta  (heat each chip gives the coolant, W)
    Qth: np.ndarray     # (n, L)
    E: np.ndarray       # (n, S) chip -> server membership
    gain: np.ndarray    # (n, n) steady-state dT_i/dP_j, K/W
    gain_ambient: np.ndarray       # (n,) steady-state dT_i/dT_ambient
    loop_gain: np.ndarray          # (L, n) steady-state dtheta_n/dP_j, K/W
    loop_gain_ambient: np.ndarray  # (L,)


def flow_capacity(cfg: SimConfig, flow_lpm: np.ndarray) -> np.ndarray:
    """Heat-capacity rate of a coolant stream, W/K."""
    return cfg.rho_coolant * cfg.cp_coolant * flow_lpm / 60000.0


def build_hardware(cfg: SimConfig, chips: pd.DataFrame, servers: pd.DataFrame,
                   racks: Optional[pd.DataFrame] = None) -> Hardware:
    """Draw per-chip R, C, sensor offset, per-server coolant flow and per-loop
    approach resistance.

    The standard-normal draws depend only on the seed, so two configs that
    differ only in ``heterogeneity`` get the same pattern at different
    amplitude.  Draws are clipped to +-``hetero_clip_sigma`` and applied
    log-normally (R, C, flow, loop resistance) or additively (sensor offset).

    Loop resistance: a loop sits ``approach`` degrees above its parent when
    every chip below it runs at ``p_max_w``, so ``r_n = approach /
    (n_chips_below * p_max_w)``, times ``loop_coupling`` and the per-level
    multiplier.
    """
    if racks is None:
        racks = chips[["rack_id", "cdu_id"]].drop_duplicates().sort_values("rack_id").reset_index(drop=True)
    n, s = len(chips), len(servers)
    tree = loop_tree(chips, racks)
    L = tree["level"].size
    rng = rng_for(cfg.seed, STREAM_HARDWARE)
    clip = cfg.hetero_clip_sigma
    z_r = np.clip(rng.standard_normal(n), -clip, clip)
    z_c = np.clip(rng.standard_normal(n), -clip, clip)
    z_off = np.clip(rng.standard_normal(n), -clip, clip)
    z_flow = np.clip(rng.standard_normal(s), -clip, clip)
    z_loop = np.clip(rng.standard_normal(L), -clip, clip)
    h = cfg.heterogeneity
    R = cfg.r_chip_k_per_w * np.exp(h * cfg.hetero_r_coef * z_r)
    C = cfg.c_chip_j_per_k * np.exp(h * cfg.hetero_c_coef * z_c)
    flow = cfg.coolant_flow_lpm * np.exp(h * cfg.hetero_flow_coef * z_flow)
    offset = h * cfg.hetero_offset_c * z_off

    server_of = chips["server_id"].to_numpy()
    slot_of = chips["slot"].to_numpy()
    same_server = server_of[:, None] == server_of[None, :]
    adjacent = np.abs(slot_of[:, None] - slot_of[None, :]) == 1
    G = cfg.intra_server_coupling * cfg.g_cond_w_per_k * (same_server & adjacent).astype(float)

    level = tree["level"]
    approach = np.select([level == LEVEL_RACK, level == LEVEL_CDU, level == LEVEL_FACILITY],
                         [cfg.rack_approach_c * cfg.rack_coupling, cfg.cdu_approach_c * cfg.cdu_coupling,
                          cfg.tower_approach_c * cfg.facility_coupling])
    tau = np.select([level == LEVEL_RACK, level == LEVEL_CDU, level == LEVEL_FACILITY],
                    [cfg.rack_tau_s, cfg.cdu_tau_s, cfg.facility_tau_s]).astype(float)
    design_heat = tree["members"].sum(axis=1) * cfg.p_max_w
    loop_r = cfg.loop_coupling * approach / design_heat * np.exp(h * cfg.hetero_loop_coef * z_loop)
    return Hardware(R=R, C=C, flow_lpm=flow, sensor_offset=offset, G=G, server_of=server_of, slot_of=slot_of,
                    rack_of=chips["rack_id"].to_numpy(), loop_level=level, loop_parent=tree["parent"],
                    loop_members=tree["members"], loop_r=loop_r, loop_tau=tau)


def _reachable(pattern: np.ndarray) -> np.ndarray:
    """Transitive closure of a boolean square matrix (with the diagonal)."""
    reach = pattern | np.eye(pattern.shape[0], dtype=bool)
    while True:
        nxt = (reach.astype(np.int64) @ reach.astype(np.int64)) > 0
        if np.array_equal(nxt, reach):
            return reach
        reach = nxt


def build_state_space(cfg: SimConfig, hw: Hardware) -> StateSpace:
    n, s, L = hw.R.size, hw.flow_lpm.size, hw.loop_r.size
    M = n + L
    E = np.zeros((n, s))
    E[np.arange(n), hw.server_of] = 1.0
    Gc = np.diag(1.0 / hw.R)
    cap = flow_capacity(cfg, hw.flow_lpm)                   # (S,) W/K
    same_server = hw.server_of[:, None] == hw.server_of[None, :]
    upstream = same_server & (hw.slot_of[None, :] < hw.slot_of[:, None])  # [i, j]: j upstream of i
    Mpre = upstream / cap[hw.server_of][:, None]
    Kp = cfg.intra_server_coupling * Mpre @ Gc
    W = np.linalg.inv(np.eye(n) + Kp)                       # T_cool = W (Er theta + Kp T)
    Er = np.zeros((n, L))
    Er[np.arange(n), hw.rack_of] = 1.0                      # a chip's coolant comes from its rack loop
    Qt = Gc @ (np.eye(n) - W @ Kp)                          # q = Qt T + Qth theta
    Qth = -Gc @ W @ Er
    Lg = np.diag(hw.G.sum(axis=1)) - hw.G
    Cinv = 1.0 / hw.C
    Tinv = 1.0 / hw.loop_tau
    Pa = np.zeros((L, L))
    has_parent = hw.loop_parent >= 0
    Pa[np.flatnonzero(has_parent), hw.loop_parent[has_parent]] = 1.0
    RM = hw.loop_r[:, None] * hw.loop_members               # (L, n): r_n on the chips below loop n

    A = np.zeros((M, M))
    A[:n, :n] = Cinv[:, None] * (-Qt - Lg)
    A[:n, n:] = Cinv[:, None] * (-Qth)
    A[n:, :n] = Tinv[:, None] * (RM @ Qt)
    A[n:, n:] = Tinv[:, None] * (Pa - np.eye(L) + RM @ Qth)
    B = np.zeros((M, n))
    B[:n] = np.diag(Cinv)
    c = np.zeros(M)
    c[n:] = Tinv * (~has_parent)

    # exact zero-order-hold discretisation via one augmented matrix exponential
    Z = np.zeros((M + n + 1, M + n + 1))
    Z[:M, :M] = A
    Z[:M, M:M + n] = B
    Z[:M, M + n] = c
    EZ = expm(Z * cfg.dt_s)
    Phi, Gam, gam = EZ[:M, :M], EZ[:M, M:M + n], EZ[:M, M + n]
    gain_full = -np.linalg.solve(A, B)
    gain_amb = -np.linalg.solve(A, c)
    # exact zeros wherever the continuous system has no path (guards against round-off,
    # so that with all coupling off a chip is bit-for-bit independent of the others)
    reach = _reachable(A != 0)
    reach_p = (reach.astype(np.int64) @ (B != 0).astype(np.int64)) > 0
    Phi = np.where(reach, Phi, 0.0)
    Gam = np.where(reach_p, Gam, 0.0)
    gain_full = np.where(reach_p, gain_full, 0.0)
    return StateSpace(n=n, A=A, B=B, c=c, Phi=Phi, Gam=Gam, gam=gam, Qt=Qt, Qth=Qth, E=E,
                      gain=gain_full[:n], gain_ambient=gain_amb[:n],
                      loop_gain=gain_full[n:], loop_gain_ambient=gain_amb[n:])


def ambient_temperature(cfg: SimConfig, hour_of_day: np.ndarray) -> np.ndarray:
    """Outdoor wet-bulb temperature per tick: mean + diurnal sinusoid + OU noise."""
    rng = rng_for(cfg.seed, STREAM_SUPPLY)
    n = hour_of_day.size
    diurnal = cfg.t_ambient_diurnal_amp_c * np.cos(2 * np.pi * (hour_of_day - 15.0) / 24.0)
    phi = float(np.exp(-cfg.save_every_s / (cfg.t_ambient_noise_tau_h * 3600.0)))
    eps = rng.standard_normal(n) * cfg.t_ambient_noise_c * np.sqrt(1.0 - phi ** 2)
    ou = np.empty(n)
    x = rng.standard_normal() * cfg.t_ambient_noise_c
    for k in range(n):
        x = phi * x + eps[k]
        ou[k] = x
    return cfg.t_ambient_mean_c + diurnal + ou


def steady_state(ss: StateSpace, power: np.ndarray, t_ambient: float) -> np.ndarray:
    """Full state [T, theta] the hall settles to under constant power and ambient."""
    return np.concatenate([ss.gain @ power + ss.gain_ambient * t_ambient,
                           ss.loop_gain @ power + ss.loop_gain_ambient * t_ambient])


def simulate_thermal(cfg: SimConfig, hw: Hardware, ss: StateSpace, util: np.ndarray,
                     t_ambient: np.ndarray, T0: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Integrate chip and loop temperatures.

    ``util`` and ``t_ambient`` have one row per tick and are held constant over
    the tick.  Outputs are sampled at the *start* of each tick: ``temp[k]`` is
    the state at t_k, ``power[k]`` / ``throttle[k]`` are the values applied
    from t_k, so ``temp[k+1]`` is the response to ``(temp[k], util[k])``.

    ``T0``: optional initial chip temperatures (N,) or full state (N + L,).
    By default the run starts from the steady state of the first tick's load.
    """
    n_ticks, n = util.shape
    sub = cfg.substeps
    Phi, Gam, gam = ss.Phi, ss.Gam, ss.gam
    p_base = cfg.p_idle_w + (cfg.p_max_w - cfg.p_idle_w) * util.astype(np.float64)
    t_on = cfg.throttle_temp_c
    t_off = cfg.throttle_temp_c - cfg.throttle_hysteresis_c
    factor = cfg.throttle_factor

    x = steady_state(ss, p_base[0], float(t_ambient[0]))
    if T0 is not None:
        T0 = np.asarray(T0, dtype=np.float64)
        if T0.size == x.size:
            x = T0.copy()
        else:
            x[:n] = T0
    throttled = x[:n] > t_on

    temp = np.empty((n_ticks, n))
    loop = np.empty((n_ticks, x.size - n))
    power = np.empty((n_ticks, n))
    thr = np.empty((n_ticks, n), dtype=bool)
    for k in range(n_ticks):
        pk = p_base[k]
        amb_drive = gam * t_ambient[k]
        T = x[:n]
        throttled = (T > t_on) | (throttled & (T > t_off))
        any_thr = bool(throttled.any())
        P = np.where(throttled, factor * pk, pk) if any_thr else pk
        temp[k] = T
        loop[k] = x[n:]
        power[k] = P
        thr[k] = throttled
        drive = Gam @ P + amb_drive
        for _ in range(sub):
            x = Phi @ x + drive
            T = x[:n]
            if any_thr or T.max() > t_on:
                new = (T > t_on) | (throttled & (T > t_off))
                if not np.array_equal(new, throttled):
                    throttled = new
                    any_thr = bool(throttled.any())
                    P = np.where(throttled, factor * pk, pk)
                    drive = Gam @ P + amb_drive

    q = temp @ ss.Qt.T + loop @ ss.Qth.T                    # (K, N) heat into the coolant
    rack_of_server = np.zeros(ss.E.shape[1], dtype=np.int64)
    rack_of_server[hw.server_of] = hw.rack_of
    t_in = loop[:, rack_of_server]                          # (K, S) server coolant inlet
    t_out = t_in + (q @ ss.E) / flow_capacity(cfg, hw.flow_lpm)[None, :]
    return dict(temp=temp, power=power, throttle=thr, loop=loop, heat=q, t_inlet=t_in, t_outlet=t_out)


def observe(cfg: SimConfig, hw: Hardware, temp_true: np.ndarray) -> np.ndarray:
    """Sensor model: true temperature + fixed per-chip offset + white noise."""
    rng = rng_for(cfg.seed, STREAM_SENSOR)
    noise = rng.standard_normal(temp_true.shape) * cfg.sensor_noise
    return temp_true + hw.sensor_offset[None, :] + noise
