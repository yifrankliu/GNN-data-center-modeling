"""Configuration, layouts and named presets for the liquid-cooled data-center
thermal simulator.

Every number that shapes a dataset lives in :class:`SimConfig`.  The eight
"exposed" parameters (the main knobs) come first;
everything after them is a physical constant or modelling choice with a
documented default.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Dict

# --------------------------------------------------------------------------- #
# Layouts
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LayoutSpec:
    """Room geometry and plumbing.  Racks stand side by side in rows; servers
    stack vertically in a rack; the chips of a server sit in series on one
    cold-plate line (slot 0 gets the coolant first, the last slot gets it
    last).  Consecutive racks share a coolant distribution unit (CDU):
    ``cdu_id = rack_id // racks_per_cdu``.  All CDUs hang off one facility
    water loop."""

    name: str
    rows: int
    racks_per_row: int
    servers_per_rack: int
    chips_per_server: int
    racks_per_cdu: int = 2
    rack_pitch_m: float = 0.6      # x distance between rack centres
    row_pitch_m: float = 2.4       # y distance between rows (aisle pitch)
    rack_height_m: float = 1.8     # usable height shared by the servers
    rack_base_m: float = 0.2       # height of the lowest server's bottom
    slot_pitch_m: float = 0.15     # y distance between chips in a server
    slot_offset_m: float = 0.15    # y distance from server face to slot 0

    @property
    def n_racks(self) -> int:
        return self.rows * self.racks_per_row

    @property
    def n_cdus(self) -> int:
        return -(-self.n_racks // self.racks_per_cdu)

    @property
    def n_servers(self) -> int:
        return self.n_racks * self.servers_per_rack

    @property
    def n_chips(self) -> int:
        return self.n_servers * self.chips_per_server


LAYOUTS: Dict[str, LayoutSpec] = {
    # default: 2 CDUs x 2 racks x 8 servers x 4 chips = 128 chips, one row
    "A": LayoutSpec("A", rows=1, racks_per_row=4, servers_per_rack=8, chips_per_server=4, racks_per_cdu=2),
    # two rows of three racks, one CDU per row: 2 CDUs x 3 racks x 8 x 4 = 192 chips
    "B": LayoutSpec("B", rows=2, racks_per_row=3, servers_per_rack=8, chips_per_server=4, racks_per_cdu=3),
    # one long row of tall racks with 2-chip servers: 3 CDUs x 2 racks x 10 x 2 = 120 chips
    "C": LayoutSpec("C", rows=1, racks_per_row=6, servers_per_rack=10, chips_per_server=2, racks_per_cdu=2),
}

SCHEDULER_POLICIES = ("random", "pack", "spread")

# --------------------------------------------------------------------------- #
# Simulation config
# --------------------------------------------------------------------------- #

BASE_SEED = 3650


@dataclass(frozen=True)
class SimConfig:
    # ---- exposed parameters -------------------------------------------------
    loop_coupling: float = 1.0           # multiplier on the rack, CDU and facility loop temperature rises
    intra_server_coupling: float = 1.0   # multiplier on coolant preheat + chip-chip conduction
    heterogeneity: float = 0.02          # relative spread (std) of per-chip R and C; 0 = identical
    scheduler_policy: str = "random"     # "random" | "pack" | "spread"
    sensor_noise: float = 0.1            # std of white sensor noise, deg C
    layout: str = "A"                    # key into LAYOUTS
    days: float = 14.0                   # simulated length
    seed: int = BASE_SEED

    # ---- time grid ----------------------------------------------------------
    dt_s: float = 5.0                    # thermal integration step
    save_every_s: float = 60.0           # saved sample period (= scheduler tick)
    start_weekday: int = 1               # 0 = Monday.  Tuesday start -> val and test each hold one weekday + one weekend day
    burn_in_hours: float = 6.0           # simulated before t=0 and discarded

    # ---- workload -----------------------------------------------------------
    offpeak_load: float = 0.25           # offered load (fraction of chips busy) nights/weekends
    peak_load: float = 0.80              # offered load 9am-5pm on weekdays
    peak_start_hour: float = 9.0
    peak_end_hour: float = 17.0
    ramp_hours: float = 0.5              # logistic ramp width at both edges of the peak
    job_duration_median_min: float = 20.0
    job_duration_sigma: float = 0.8      # lognormal shape
    job_duration_max_hours: float = 12.0
    job_min_chips: int = 1
    job_max_chips: int = 8
    job_min_intensity: float = 0.3
    job_max_intensity: float = 1.0

    # ---- power --------------------------------------------------------------
    p_idle_w: float = 150.0
    p_max_w: float = 1000.0

    # ---- coolant and ambient ------------------------------------------------
    rho_coolant: float = 997.0           # kg/m^3 (water)
    cp_coolant: float = 4180.0           # J/(kg K)
    coolant_flow_lpm: float = 6.0        # per-server coolant flow, litres per minute
    t_ambient_mean_c: float = 20.0       # outdoor wet-bulb temperature seen by the cooling tower
    t_ambient_diurnal_amp_c: float = 3.0 # sinusoid peaking at 15:00
    t_ambient_noise_c: float = 0.5       # stationary std of an OU process
    t_ambient_noise_tau_h: float = 2.0

    # ---- cooling loops (rack manifold -> CDU -> facility water / cooling tower)
    # Each loop sits above its parent by  approach * (heat load / full-load heat),
    # and follows that value with a first-order lag.
    rack_approach_c: float = 1.5         # rack coolant inlet above CDU supply at full rack load
    cdu_approach_c: float = 4.0          # CDU supply above facility water at full CDU load
    tower_approach_c: float = 4.0        # facility water above ambient wet-bulb at full hall load
    rack_tau_s: float = 60.0             # lag of the rack-level loop
    cdu_tau_s: float = 300.0             # lag of the CDU secondary loop
    facility_tau_s: float = 1800.0       # lag of the facility water loop
    rack_coupling: float = 1.0           # per-level multipliers (on top of loop_coupling)
    cdu_coupling: float = 1.0
    facility_coupling: float = 1.0

    # ---- chip RC network ----------------------------------------------------
    r_chip_k_per_w: float = 0.05         # chip-to-coolant thermal resistance (cold plate)
    c_chip_j_per_k: float = 800.0        # chip + cold plate heat capacity (tau = RC = 40 s)
    g_cond_w_per_k: float = 0.6          # conductance 1/R_ij between adjacent slots at coupling 1
    throttle_temp_c: float = 90.0
    throttle_factor: float = 0.7         # power multiplier while throttled (30 % cut)
    throttle_hysteresis_c: float = 2.0   # throttle releases below throttle_temp - hysteresis

    # ---- heterogeneity spreads (multiplied by `heterogeneity`) --------------
    hetero_r_coef: float = 1.0           # std(log R) = heterogeneity * coef
    hetero_c_coef: float = 1.0           # std(log C)
    hetero_flow_coef: float = 0.5        # std(log coolant flow), per server
    hetero_loop_coef: float = 1.0        # std(log loop resistance), per rack / CDU / facility loop
    hetero_offset_c: float = 10.0        # std(sensor offset) in deg C = heterogeneity * this
    hetero_clip_sigma: float = 2.0       # draws are clipped to +-2 sigma

    # ---- chronological split (days) -----------------------------------------
    val_days: float = 2.0
    test_days: float = 2.0

    # ------------------------------------------------------------------------
    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(f"unknown layout {self.layout!r}; choose from {sorted(LAYOUTS)}")
        if self.scheduler_policy not in SCHEDULER_POLICIES:
            raise ValueError(
                f"unknown scheduler_policy {self.scheduler_policy!r}; choose from {SCHEDULER_POLICIES}"
            )
        for name in ("loop_coupling", "intra_server_coupling", "heterogeneity", "sensor_noise",
                     "rack_coupling", "cdu_coupling", "facility_coupling"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.days <= 0:
            raise ValueError("days must be > 0")
        ratio = self.save_every_s / self.dt_s
        if abs(ratio - round(ratio)) > 1e-9 or ratio < 1:
            raise ValueError("save_every_s must be a whole multiple of dt_s")
        n_ticks = self.days * 86400.0 / self.save_every_s
        if abs(n_ticks - round(n_ticks)) > 1e-6:
            raise ValueError("days must be a whole number of save intervals")
        if not 1 <= self.job_min_chips <= self.job_max_chips:
            raise ValueError("need 1 <= job_min_chips <= job_max_chips")
        if self.job_max_chips > self.layout_spec.n_chips:
            raise ValueError("job_max_chips exceeds the number of chips in the layout")

    # derived ---------------------------------------------------------------
    @property
    def layout_spec(self) -> LayoutSpec:
        return LAYOUTS[self.layout]

    @property
    def substeps(self) -> int:
        return int(round(self.save_every_s / self.dt_s))

    @property
    def n_ticks(self) -> int:
        return int(round(self.days * 86400.0 / self.save_every_s))

    @property
    def burn_ticks(self) -> int:
        return int(round(self.burn_in_hours * 3600.0 / self.save_every_s))

    @property
    def ticks_per_day(self) -> int:
        return int(round(86400.0 / self.save_every_s))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SimConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise TypeError(f"unknown config parameter(s): {sorted(unknown)}")
        return cls(**d)

    def with_(self, **changes: Any) -> "SimConfig":
        return replace(self, **changes)


EXPOSED_PARAMS = (
    "loop_coupling",
    "intra_server_coupling",
    "heterogeneity",
    "scheduler_policy",
    "sensor_noise",
    "layout",
    "days",
    "seed",
)

# --------------------------------------------------------------------------- #
# Presets.  Every layout-A preset uses BASE_SEED, so they share the job trace
# (arrival times, durations, sizes, intensities *and* placement) and the
# underlying hardware random draws; only the physics knob changes.
# --------------------------------------------------------------------------- #

PRESETS: Dict[str, Dict[str, Any]] = {
    "base": {},
    "coupling_zero": {"loop_coupling": 0.0, "intra_server_coupling": 0.0},
    "coupling_low": {"loop_coupling": 0.5, "intra_server_coupling": 0.5},
    "coupling_high": {"loop_coupling": 2.0, "intra_server_coupling": 2.0},
    "hetero_zero": {"heterogeneity": 0.0},
    "hetero_high": {"heterogeneity": 0.10},
    "layout_b": {"layout": "B", "seed": BASE_SEED + 1},
    "layout_c": {"layout": "C", "seed": BASE_SEED + 2},
}


def preset_config(name: str, **overrides: Any) -> SimConfig:
    """Config for a named preset, optionally with parameter overrides."""
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    params = dict(PRESETS[name])
    params.update(overrides)
    return SimConfig.from_dict(params)
