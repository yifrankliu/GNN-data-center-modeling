"""Thermal model: hidden hardware parameters, the linear state-space form of
the RC network, and the time integration with throttling.

Model (chip i in server s(i), slots ordered along the airflow)::

    P_i      = (P_idle + (P_max - P_idle) u_i) * (0.7 if throttled_i else 1)
    P_srv    = sum of chip power per server
    T_in     = T_supply + D_eff @ P_srv                      (per server)
    T_out    = T_in + P_srv / (rho c_p V_s)
    q_j      = (T_j - T_air_j) / R_j                         (heat chip j gives the air)
    T_air_i  = T_in[s(i)] + kappa * sum_{j upstream of i} q_j / (rho c_p V_s)
    C_i dT_i/dt = P_i - (T_i - T_air_i)/R_i + sum_j G_ij (T_j - T_i)

with ``D_eff = recirculation_scale * D`` and ``kappa = intra_server_coupling``
(which also scales the conduction matrix G).  Everything except the throttle
is linear, so the model is assembled once as ``dT/dt = A T + B P + c T_supply``
and stepped with the exact zero-order-hold discretisation at ``dt_s``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.linalg import expm

from .config import SimConfig
from .layout import recirculation_matrix
from .workload import STREAM_HARDWARE, STREAM_SENSOR, STREAM_SUPPLY, rng_for


@dataclass
class Hardware:
    """Hidden ground-truth parameters of one simulated room."""

    R: np.ndarray              # (N,) chip-to-air resistance, K/W
    C: np.ndarray              # (N,) heat capacity, J/K
    airflow: np.ndarray        # (S,) server airflow, m^3/s
    sensor_offset: np.ndarray  # (N,) fixed sensor bias, deg C
    D: np.ndarray              # (S, S) effective recirculation matrix (scale applied), K/W
    G: np.ndarray              # (N, N) effective chip-chip conductance (coupling applied), W/K
    server_of: np.ndarray      # (N,) server index of each chip
    slot_of: np.ndarray        # (N,) slot index of each chip


@dataclass
class StateSpace:
    A: np.ndarray       # (N, N) 1/s
    B: np.ndarray       # (N, N) K/(W s)
    c: np.ndarray       # (N,)   1/s
    Phi: np.ndarray     # exp(A dt)
    Gam: np.ndarray     # discrete input matrix for power
    gam: np.ndarray     # discrete input vector for supply temperature
    Dp: np.ndarray      # (S, N) inlet rise per watt of chip power
    E: np.ndarray       # (N, S) chip -> server membership
    gain: np.ndarray    # (N, N) steady-state dT_i/dP_j, K/W
    gain_supply: np.ndarray  # (N,) steady-state dT_i/dT_supply


def build_hardware(cfg: SimConfig, chips: pd.DataFrame, servers: pd.DataFrame) -> Hardware:
    """Draw per-chip R, C, sensor offset and per-server airflow.

    The standard-normal draws depend only on the seed, so two configs that
    differ only in ``heterogeneity`` get the same pattern at different
    amplitude.  Draws are clipped to +-``hetero_clip_sigma`` and applied
    log-normally (R, C, airflow) or additively (sensor offset).
    """
    n, s = len(chips), len(servers)
    rng = rng_for(cfg.seed, STREAM_HARDWARE)
    clip = cfg.hetero_clip_sigma
    z_r = np.clip(rng.standard_normal(n), -clip, clip)
    z_c = np.clip(rng.standard_normal(n), -clip, clip)
    z_off = np.clip(rng.standard_normal(n), -clip, clip)
    z_flow = np.clip(rng.standard_normal(s), -clip, clip)
    h = cfg.heterogeneity
    R = cfg.r_chip_k_per_w * np.exp(h * cfg.hetero_r_coef * z_r)
    C = cfg.c_chip_j_per_k * np.exp(h * cfg.hetero_c_coef * z_c)
    airflow = cfg.airflow_m3s * np.exp(h * cfg.hetero_airflow_coef * z_flow)
    offset = h * cfg.hetero_offset_c * z_off

    server_of = chips["server_id"].to_numpy()
    slot_of = chips["slot"].to_numpy()
    same_server = server_of[:, None] == server_of[None, :]
    adjacent = np.abs(slot_of[:, None] - slot_of[None, :]) == 1
    G = cfg.intra_server_coupling * cfg.g_cond_w_per_k * (same_server & adjacent).astype(float)
    D = cfg.recirculation_scale * recirculation_matrix(cfg, servers)
    return Hardware(R=R, C=C, airflow=airflow, sensor_offset=offset, D=D, G=G,
                    server_of=server_of, slot_of=slot_of)


def build_state_space(cfg: SimConfig, hw: Hardware) -> StateSpace:
    n, s = hw.R.size, hw.airflow.size
    E = np.zeros((n, s))
    E[np.arange(n), hw.server_of] = 1.0
    Gc = np.diag(1.0 / hw.R)
    flow_cap = cfg.rho_air * cfg.cp_air * hw.airflow  # (S,) W/K
    same_server = hw.server_of[:, None] == hw.server_of[None, :]
    upstream = same_server & (hw.slot_of[None, :] < hw.slot_of[:, None])  # [i, j]: j upstream of i
    Mpre = upstream / flow_cap[hw.server_of][:, None]
    Kp = cfg.intra_server_coupling * Mpre @ Gc
    W = np.linalg.inv(np.eye(n) + Kp)              # T_air = W (E T_in + Kp T)
    Lg = np.diag(hw.G.sum(axis=1)) - hw.G
    Dp = hw.D @ E.T                                # (S, N)
    Cinv = 1.0 / hw.C
    A = Cinv[:, None] * (-Gc + Gc @ W @ Kp - Lg)
    B = Cinv[:, None] * (np.eye(n) + Gc @ W @ E @ Dp)
    c = Cinv * (Gc @ W @ E @ np.ones(s))

    # exact zero-order-hold discretisation via one augmented matrix exponential
    M = np.zeros((2 * n + 1, 2 * n + 1))
    M[:n, :n] = A
    M[:n, n:2 * n] = B
    M[:n, 2 * n] = c
    EM = expm(M * cfg.dt_s)
    Phi, Gam, gam = EM[:n, :n], EM[:n, n:2 * n], EM[:n, 2 * n]
    # exact zeros where the continuous system is decoupled (guards against expm round-off)
    decoupled = (np.abs(A) + np.abs(B)) == 0
    Phi = np.where(decoupled, 0.0, Phi)
    Gam = np.where(decoupled, 0.0, Gam)

    gain = -np.linalg.solve(A, B)
    gain_supply = -np.linalg.solve(A, c)
    return StateSpace(A=A, B=B, c=c, Phi=Phi, Gam=Gam, gam=gam, Dp=Dp, E=E, gain=gain,
                      gain_supply=gain_supply)


def supply_temperature(cfg: SimConfig, hour_of_day: np.ndarray) -> np.ndarray:
    """CRAC supply temperature per tick: mean + small diurnal sinusoid + OU noise."""
    rng = rng_for(cfg.seed, STREAM_SUPPLY)
    n = hour_of_day.size
    diurnal = cfg.t_supply_diurnal_amp_c * np.cos(2 * np.pi * (hour_of_day - 15.0) / 24.0)
    phi = float(np.exp(-cfg.save_every_s / (cfg.t_supply_noise_tau_h * 3600.0)))
    eps = rng.standard_normal(n) * cfg.t_supply_noise_c * np.sqrt(1.0 - phi ** 2)
    ou = np.empty(n)
    x = rng.standard_normal() * cfg.t_supply_noise_c
    for k in range(n):
        x = phi * x + eps[k]
        ou[k] = x
    return cfg.t_supply_mean_c + diurnal + ou


def simulate_thermal(cfg: SimConfig, hw: Hardware, ss: StateSpace, util: np.ndarray,
                     t_supply: np.ndarray, T0: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Integrate chip temperatures.

    ``util`` and ``t_supply`` have one row per tick and are held constant over
    the tick.  Outputs are sampled at the *start* of each tick: ``temp[k]`` is
    the state at t_k, ``power[k]`` / ``throttle[k]`` are the values applied
    from t_k, so ``temp[k+1]`` is the response to ``(temp[k], util[k])``.
    """
    n_ticks, n = util.shape
    sub = cfg.substeps
    Phi, Gam, gam = ss.Phi, ss.Gam, ss.gam
    p_base = cfg.p_idle_w + (cfg.p_max_w - cfg.p_idle_w) * util.astype(np.float64)
    t_on = cfg.throttle_temp_c
    t_off = cfg.throttle_temp_c - cfg.throttle_hysteresis_c
    factor = cfg.throttle_factor

    if T0 is None:  # steady state for the first tick's load
        T = ss.gain @ p_base[0] + ss.gain_supply * t_supply[0]
    else:
        T = np.array(T0, dtype=np.float64)
    throttled = T > t_on

    temp = np.empty((n_ticks, n))
    power = np.empty((n_ticks, n))
    thr = np.empty((n_ticks, n), dtype=bool)
    for k in range(n_ticks):
        pk = p_base[k]
        ts_drive = gam * t_supply[k]
        throttled = (T > t_on) | (throttled & (T > t_off))
        any_thr = bool(throttled.any())
        P = np.where(throttled, factor * pk, pk) if any_thr else pk
        temp[k] = T
        power[k] = P
        thr[k] = throttled
        drive = Gam @ P + ts_drive
        for _ in range(sub):
            T = Phi @ T + drive
            if any_thr or T.max() > t_on:
                new = (T > t_on) | (throttled & (T > t_off))
                if not np.array_equal(new, throttled):
                    throttled = new
                    any_thr = bool(throttled.any())
                    P = np.where(throttled, factor * pk, pk)
                    drive = Gam @ P + ts_drive

    p_srv = power @ ss.E                                   # (K, S)
    t_in = t_supply[:, None] + power @ ss.Dp.T             # (K, S)
    t_out = t_in + p_srv / (cfg.rho_air * cfg.cp_air * hw.airflow)[None, :]
    return dict(temp=temp, power=power, throttle=thr, t_inlet=t_in, t_outlet=t_out)


def observe(cfg: SimConfig, hw: Hardware, temp_true: np.ndarray) -> np.ndarray:
    """Sensor model: true temperature + fixed per-chip offset + white noise."""
    rng = rng_for(cfg.seed, STREAM_SENSOR)
    noise = rng.standard_normal(temp_true.shape) * cfg.sensor_noise
    return temp_true + hw.sensor_offset[None, :] + noise
