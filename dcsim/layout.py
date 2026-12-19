"""Room geometry: static chip/server tables, the geometric adjacency a
practitioner could draw from a floor plan, and the hidden recirculation matrix D.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import LayoutSpec, SimConfig

# geometric edge types
EDGE_SAME_SERVER = 0   # two chips in one server
EDGE_VERTICAL = 1      # vertically adjacent servers in one rack
EDGE_LATERAL = 2       # same-height servers in neighbouring racks of one row
EDGE_CROSS_AISLE = 3   # same-height servers in facing racks of neighbouring rows
EDGE_TYPE_NAMES = {
    EDGE_SAME_SERVER: "same_server",
    EDGE_VERTICAL: "vertical",
    EDGE_LATERAL: "lateral",
    EDGE_CROSS_AISLE: "cross_aisle",
}


def build_tables(spec: LayoutSpec) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (chips, servers, racks) static tables with ids and coordinates.

    Ordering is rack-major: chip_id = ((rack * servers_per_rack) + level) *
    chips_per_server + slot, so chips of a server are contiguous and in airflow
    order.
    """
    server_pitch = spec.rack_height_m / spec.servers_per_rack
    rack_rows = []
    server_rows = []
    chip_rows = []
    for rack in range(spec.n_racks):
        row = rack // spec.racks_per_row
        col = rack % spec.racks_per_row
        x = col * spec.rack_pitch_m
        y0 = row * spec.row_pitch_m
        row_end = col in (0, spec.racks_per_row - 1)
        rack_rows.append(
            dict(rack_id=rack, row=row, col=col, x=x, y=y0, z=spec.rack_base_m + spec.rack_height_m / 2,
                 is_row_end=int(row_end))
        )
        for level in range(spec.servers_per_rack):
            server = rack * spec.servers_per_rack + level
            z = spec.rack_base_m + (level + 0.5) * server_pitch
            depth = spec.slot_offset_m + (spec.chips_per_server - 1) * spec.slot_pitch_m / 2
            server_rows.append(
                dict(server_id=server, rack_id=rack, row=row, col=col, level=level,
                     x=x, y=y0 + depth, z=z, is_row_end=int(row_end))
            )
            for slot in range(spec.chips_per_server):
                chip = server * spec.chips_per_server + slot
                chip_rows.append(
                    dict(chip_id=chip, rack_id=rack, server_id=server, slot=slot, row=row, col=col,
                         level=level, x=x, y=y0 + spec.slot_offset_m + slot * spec.slot_pitch_m, z=z,
                         is_row_end=int(row_end))
                )
    return pd.DataFrame(chip_rows), pd.DataFrame(server_rows), pd.DataFrame(rack_rows)


def _edges_from_pairs(pairs, types, xyz) -> Dict[str, np.ndarray]:
    if len(pairs) == 0:
        return dict(edge_index=np.zeros((2, 0), np.int64), edge_type=np.zeros(0, np.int64),
                    edge_dist=np.zeros(0, np.float32))
    ei = np.asarray(pairs, dtype=np.int64).T
    order = np.lexsort((ei[0], ei[1]))  # sort by target, then source
    ei = ei[:, order]
    et = np.asarray(types, dtype=np.int64)[order]
    dist = np.linalg.norm(xyz[ei[0]] - xyz[ei[1]], axis=1).astype(np.float32)
    return dict(edge_index=ei, edge_type=et, edge_dist=dist)


def _server_neighbour_pairs(servers: pd.DataFrame):
    """Directed (source, target, type) pairs between physically adjacent servers."""
    key = {(r.row, r.col, r.level): r.server_id for r in servers.itertuples()}
    out = []
    for (row, col, level), sid in key.items():
        for d_row, d_col, d_level, etype in (
            (0, 0, 1, EDGE_VERTICAL), (0, 0, -1, EDGE_VERTICAL),
            (0, 1, 0, EDGE_LATERAL), (0, -1, 0, EDGE_LATERAL),
            (1, 0, 0, EDGE_CROSS_AISLE), (-1, 0, 0, EDGE_CROSS_AISLE),
        ):
            other = key.get((row + d_row, col + d_col, level + d_level))
            if other is not None:
                out.append((other, sid, etype))
    return out


def geometric_graphs(chips: pd.DataFrame, servers: pd.DataFrame, racks: pd.DataFrame,
                     spec: LayoutSpec) -> Dict[str, Dict[str, np.ndarray]]:
    """Geometric adjacency at chip, server and rack level.

    Uses only what a floor plan shows.  Edges are stored in both directions,
    PyG style (row 0 = source, row 1 = target).

    chip level: every pair of chips in the same server, plus every chip pair
    between physically adjacent servers (above/below, left/right, across the
    aisle).  Inter-server edges join all chip pairs because recirculated heat
    enters through the shared server inlet.
    """
    cps = spec.chips_per_server
    srv_pairs = _server_neighbour_pairs(servers)

    chip_pairs, chip_types = [], []
    for s in range(spec.n_servers):
        base = s * cps
        for a in range(cps):
            for b in range(cps):
                if a != b:
                    chip_pairs.append((base + a, base + b))
                    chip_types.append(EDGE_SAME_SERVER)
    for src, dst, etype in srv_pairs:
        for a in range(cps):
            for b in range(cps):
                chip_pairs.append((src * cps + a, dst * cps + b))
                chip_types.append(etype)

    rack_key = {(r.row, r.col): r.rack_id for r in racks.itertuples()}
    rack_pairs, rack_types = [], []
    for (row, col), rid in rack_key.items():
        for d_row, d_col, etype in ((0, 1, EDGE_LATERAL), (0, -1, EDGE_LATERAL),
                                    (1, 0, EDGE_CROSS_AISLE), (-1, 0, EDGE_CROSS_AISLE)):
            other = rack_key.get((row + d_row, col + d_col))
            if other is not None:
                rack_pairs.append((other, rid))
                rack_types.append(etype)

    xyz = lambda df: df[["x", "y", "z"]].to_numpy(float)
    return {
        "chip": _edges_from_pairs(chip_pairs, chip_types, xyz(chips)),
        "server": _edges_from_pairs([(a, b) for a, b, _ in srv_pairs], [t for _, _, t in srv_pairs], xyz(servers)),
        "rack": _edges_from_pairs(rack_pairs, rack_types, xyz(racks)),
    }


def recirculation_matrix(cfg: SimConfig, servers: pd.DataFrame) -> np.ndarray:
    """Heat-recirculation matrix D (K/W) at ``recirculation_scale = 1``.

    ``D[i, j]`` is the inlet temperature rise of server *i* per watt dissipated
    by server *j*::

        D[i, j] = k * s_i * a_ij * exp(-dist_ij / L)

    * ``exp(-dist/L)``: decays with centre-to-centre distance.
    * ``a_ij``: vertical asymmetry, hot exhaust rises, so a source below the
      receiver counts (1 + a) and one above counts (1 - a).
    * ``s_i``: receiver susceptibility, larger near the rack top and for racks at
      a row end, where exhaust wraps around into the cold aisle.
    * ``k``: set so the mean row sum equals ``recirc_mean_gain_k_per_w``.

    The diagonal (a server re-ingesting its own exhaust) is kept.
    """
    xyz = servers[["x", "y", "z"]].to_numpy(float)
    z = xyz[:, 2]
    dist = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    dz = z[:, None] - z[None, :]  # receiver height minus source height
    asym = 1.0 + cfg.recirc_vertical_asym * np.sign(np.round(dz, 9))
    z_rel = (z - z.min()) / max(z.max() - z.min(), 1e-12)
    suscept = (1.0 + cfg.recirc_top_boost * z_rel ** 2) * (
        1.0 + cfg.recirc_row_end_boost * servers["is_row_end"].to_numpy(float)
    )
    D = suscept[:, None] * asym * np.exp(-dist / cfg.recirc_decay_m)
    D *= cfg.recirc_mean_gain_k_per_w / D.sum(axis=1).mean()
    return D
