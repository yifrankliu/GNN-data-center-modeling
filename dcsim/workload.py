"""Workload: non-homogeneous Poisson job arrivals and a chip scheduler.

The job *trace* (arrival tick, duration, size, intensity) is drawn from its own
random stream and depends only on the seed, the layout size and the workload
parameters, so presets that differ only in physics share it exactly.  Placement
uses a second stream.
"""
from __future__ import annotations

from collections import deque
from typing import Tuple

import numpy as np
import pandas as pd

from .config import SimConfig

# independent random streams, combined with the user seed
STREAM_WORKLOAD = 0
STREAM_PLACEMENT = 1
STREAM_HARDWARE = 2
STREAM_SENSOR = 3
STREAM_SUPPLY = 4


def rng_for(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(stream)]))


def tick_clock(cfg: SimConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(time_s, hour_of_day, day_of_week) for every simulated tick, including
    burn-in ticks (negative time).  Values refer to the *start* of the tick."""
    k = np.arange(-cfg.burn_ticks, cfg.n_ticks)
    time_s = k * cfg.save_every_s
    hours_abs = time_s / 3600.0
    hour_of_day = np.mod(hours_abs, 24.0)
    day_of_week = np.mod(np.floor(hours_abs / 24.0).astype(int) + cfg.start_weekday, 7)
    return time_s, hour_of_day, day_of_week


def offered_load(cfg: SimConfig, hour_of_day: np.ndarray, day_of_week: np.ndarray) -> np.ndarray:
    """Target fraction of chips busy: flat off-peak level plus a weekday
    9am-5pm plateau with logistic ramps."""
    r = max(cfg.ramp_hours, 1e-6) / 4.0  # logistic scale; ramp_hours ~ 10-90 % rise time
    window = 1.0 / (1.0 + np.exp(-(hour_of_day - cfg.peak_start_hour) / r))
    window *= 1.0 / (1.0 + np.exp((hour_of_day - cfg.peak_end_hour) / r))
    weekday = (day_of_week < 5).astype(float)
    return cfg.offpeak_load + (cfg.peak_load - cfg.offpeak_load) * window * weekday


def mean_job_duration_s(cfg: SimConfig) -> float:
    return cfg.job_duration_median_min * 60.0 * float(np.exp(cfg.job_duration_sigma ** 2 / 2.0))


def arrival_rate_per_s(cfg: SimConfig, hour_of_day: np.ndarray, day_of_week: np.ndarray) -> np.ndarray:
    """Job arrival rate lambda(t).  Offered load = lambda * E[size] * E[duration] / n_chips."""
    mean_size = (cfg.job_min_chips + cfg.job_max_chips) / 2.0
    n_chips = cfg.layout_spec.n_chips
    return offered_load(cfg, hour_of_day, day_of_week) * n_chips / (mean_size * mean_job_duration_s(cfg))


def draw_job_trace(cfg: SimConfig) -> pd.DataFrame:
    """Draw arrivals and job attributes (no placement)."""
    rng = rng_for(cfg.seed, STREAM_WORKLOAD)
    _, hod, dow = tick_clock(cfg)
    lam = arrival_rate_per_s(cfg, hod, dow) * cfg.save_every_s
    counts = rng.poisson(lam)
    n_jobs = int(counts.sum())
    arrival_idx = np.repeat(np.arange(len(counts)), counts)  # index into simulated ticks
    dur_s = np.exp(np.log(cfg.job_duration_median_min * 60.0) + cfg.job_duration_sigma * rng.standard_normal(n_jobs))
    dur_s = np.clip(dur_s, cfg.save_every_s, cfg.job_duration_max_hours * 3600.0)
    dur_ticks = np.maximum(1, np.ceil(dur_s / cfg.save_every_s - 1e-9).astype(int))
    size = rng.integers(cfg.job_min_chips, cfg.job_max_chips + 1, size=n_jobs)
    intensity = rng.uniform(cfg.job_min_intensity, cfg.job_max_intensity, size=n_jobs)
    return pd.DataFrame(
        dict(job_id=np.arange(n_jobs), arrival_idx=arrival_idx, duration_ticks=dur_ticks,
             n_chips=size, intensity=intensity)
    )


def _pick_chips(policy: str, free: np.ndarray, size: int, cps: int, rng: np.random.Generator) -> np.ndarray:
    free_idx = np.flatnonzero(free)
    if policy == "random":
        return rng.choice(free_idx, size=size, replace=False)
    server = free_idx // cps
    free_per_server = np.bincount(server, minlength=free.size // cps)
    if policy == "pack":
        # fill the fullest (fewest free chips) servers first, lowest id first
        order = np.lexsort((free_idx, server, free_per_server[server]))
        return free_idx[order[:size]]
    if policy == "spread":
        # one chip at a time from the emptiest servers, round-robin
        first = np.searchsorted(server, server, side="left")
        rank_in_server = np.arange(free_idx.size) - first
        tie = rng.random(free.size // cps)[server]
        order = np.lexsort((tie, -free_per_server[server], rank_in_server))
        return free_idx[order[:size]]
    raise ValueError(policy)


def simulate_workload(cfg: SimConfig) -> Tuple[np.ndarray, pd.DataFrame]:
    """Run the scheduler.

    Returns
    -------
    util : (burn_ticks + n_ticks, n_chips) float32
        Utilization applied during each tick (constant within a tick).
    jobs : DataFrame
        One row per job that started.  Tick columns are relative to dataset
        t = 0, so jobs from the burn-in have negative ticks.
    """
    spec = cfg.layout_spec
    n_chips, cps = spec.n_chips, spec.chips_per_server
    trace = draw_job_trace(cfg)
    rng = rng_for(cfg.seed, STREAM_PLACEMENT)
    total = cfg.burn_ticks + cfg.n_ticks

    util = np.zeros((total, n_chips), dtype=np.float32)
    free = np.ones(n_chips, dtype=bool)
    releases = [[] for _ in range(total + 1)]  # tick -> list of chip arrays to free
    queue: deque = deque()

    arr_idx = trace["arrival_idx"].to_numpy()
    dur = trace["duration_ticks"].to_numpy()
    size = trace["n_chips"].to_numpy()
    inten = trace["intensity"].to_numpy()
    start_idx = np.full(len(trace), -1, dtype=np.int64)
    chips_of = [None] * len(trace)

    n_free = n_chips
    ptr = 0
    n_jobs = len(trace)
    for k in range(total):
        for chips in releases[k]:
            free[chips] = True
            n_free += chips.size
        while ptr < n_jobs and arr_idx[ptr] == k:
            queue.append(ptr)
            ptr += 1
        while queue and size[queue[0]] <= n_free:  # strict FIFO
            j = queue.popleft()
            chips = np.sort(_pick_chips(cfg.scheduler_policy, free, int(size[j]), cps, rng))
            free[chips] = False
            n_free -= chips.size
            end = min(k + int(dur[j]), total)
            util[k:end, chips] = inten[j]
            releases[end].append(chips)
            start_idx[j] = k
            chips_of[j] = chips

    started = start_idx >= 0
    tick = cfg.save_every_s
    b = cfg.burn_ticks
    jobs = pd.DataFrame(
        dict(
            job_id=trace["job_id"].to_numpy()[started],
            arrival_tick=arr_idx[started] - b,
            start_tick=start_idx[started] - b,
            end_tick=start_idx[started] + dur[started] - b,  # exclusive
            arrival_time_s=(arr_idx[started] - b) * tick,
            start_time_s=(start_idx[started] - b) * tick,
            end_time_s=(start_idx[started] + dur[started] - b) * tick,
            wait_s=(start_idx[started] - arr_idx[started]) * tick,
            duration_s=dur[started] * tick,
            n_chips=size[started],
            intensity=inten[started],
            chips=[" ".join(map(str, chips_of[j])) for j in np.flatnonzero(started)],
        )
    )
    return util, jobs
