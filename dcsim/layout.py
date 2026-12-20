"""Room geometry and plumbing: static chip/server/rack/CDU tables, the cooling
loop tree (rack -> CDU -> facility), the hierarchy graph built from it, and the
floor-plan adjacency (kept as a control: in a liquid-cooled hall physical
proximity carries no heat).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import LayoutSpec

# cooling-loop levels (also the node levels of the hierarchy graph, chip = 0)
LEVEL_CHIP, LEVEL_RACK, LEVEL_CDU, LEVEL_FACILITY = 0, 1, 2, 3
LEVEL_NAMES = {LEVEL_CHIP: "chip", LEVEL_RACK: "rack", LEVEL_CDU: "cdu", LEVEL_FACILITY: "facility"}

# hierarchy edge types
HIER_CHAIN_DOWN = 0   # chip -> the next chip downstream on the same cold-plate line
HIER_CHAIN_UP = 1     # the reverse
HIER_UP = 2           # child -> parent (chip -> rack, rack -> CDU, CDU -> facility)
HIER_DOWN = 3         # parent -> child
HIER_TYPE_NAMES = {HIER_CHAIN_DOWN: "chain_down", HIER_CHAIN_UP: "chain_up", HIER_UP: "up", HIER_DOWN: "down"}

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
    chips_per_server + slot, so chips of a server are contiguous and in coolant
    order.  Every table carries ``cdu_id = rack_id // racks_per_cdu``.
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
        cdu = rack // spec.racks_per_cdu
        rack_rows.append(
            dict(rack_id=rack, cdu_id=cdu, row=row, col=col, x=x, y=y0, z=spec.rack_base_m + spec.rack_height_m / 2,
                 is_row_end=int(row_end))
        )
        for level in range(spec.servers_per_rack):
            server = rack * spec.servers_per_rack + level
            z = spec.rack_base_m + (level + 0.5) * server_pitch
            depth = spec.slot_offset_m + (spec.chips_per_server - 1) * spec.slot_pitch_m / 2
            server_rows.append(
                dict(server_id=server, rack_id=rack, cdu_id=cdu, row=row, col=col, level=level,
                     x=x, y=y0 + depth, z=z, is_row_end=int(row_end))
            )
            for slot in range(spec.chips_per_server):
                chip = server * spec.chips_per_server + slot
                chip_rows.append(
                    dict(chip_id=chip, rack_id=rack, cdu_id=cdu, server_id=server, slot=slot, row=row, col=col,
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

    # CDUs: neighbours in id order (they serve consecutive racks)
    cdus = build_cdu_table(racks)
    cdu_pairs = [(a, b) for k in range(len(cdus) - 1) for a, b in ((k, k + 1), (k + 1, k))]

    xyz = lambda df: df[["x", "y", "z"]].to_numpy(float)
    return {
        "chip": _edges_from_pairs(chip_pairs, chip_types, xyz(chips)),
        "server": _edges_from_pairs([(a, b) for a, b, _ in srv_pairs], [t for _, _, t in srv_pairs], xyz(servers)),
        "rack": _edges_from_pairs(rack_pairs, rack_types, xyz(racks)),
        "cdu": _edges_from_pairs(cdu_pairs, [EDGE_LATERAL] * len(cdu_pairs), xyz(cdus)),
    }


def build_cdu_table(racks: pd.DataFrame) -> pd.DataFrame:
    """One row per CDU: id, number of racks served, centroid of those racks."""
    g = racks.groupby("cdu_id")
    return pd.DataFrame(dict(cdu_id=g["rack_id"].count().index, n_racks=g["rack_id"].count().to_numpy(),
                             x=g["x"].mean().to_numpy(), y=g["y"].mean().to_numpy(), z=g["z"].mean().to_numpy()))


def loop_tree(chips: pd.DataFrame, racks: pd.DataFrame) -> Dict[str, np.ndarray]:
    """The cooling-loop tree above the chips.

    Loop nodes are ordered racks, then CDUs, then the facility loop, so with R
    racks and K CDUs: rack r is loop r, CDU k is loop R + k, the facility loop
    is loop R + K.

    Returns ``level`` (L,), ``parent`` (L,; index of the parent loop, -1 for the
    facility loop, whose parent is the outdoor ambient) and ``members``
    (L, N) bool: chip i sits below loop n.
    """
    n = len(chips)
    n_racks = len(racks)
    cdu_of_rack = racks["cdu_id"].to_numpy()
    n_cdus = int(cdu_of_rack.max()) + 1
    L = n_racks + n_cdus + 1
    level = np.concatenate([np.full(n_racks, LEVEL_RACK), np.full(n_cdus, LEVEL_CDU), [LEVEL_FACILITY]])
    parent = np.concatenate([n_racks + cdu_of_rack, np.full(n_cdus, n_racks + n_cdus), [-1]]).astype(np.int64)
    members = np.zeros((L, n), dtype=bool)
    members[chips["rack_id"].to_numpy(), np.arange(n)] = True
    members[n_racks + chips["cdu_id"].to_numpy(), np.arange(n)] = True
    members[L - 1] = True
    return dict(level=level.astype(np.int64), parent=parent, members=members)


def hierarchy_graph(chips: pd.DataFrame, racks: pd.DataFrame) -> Dict[str, np.ndarray]:
    """The plumbing as one graph over chips *and* loops.

    Nodes: the N chips (ids 0..N-1), then one node per loop in :func:`loop_tree`
    order (rack r -> N + r, CDU k -> N + R + k, facility -> N + R + K).
    Edges (row 0 = source, row 1 = target), with a type each:

    * ``chain_down`` / ``chain_up``: neighbouring chips on one cold-plate line.
    * ``up``: child -> parent (chip -> its rack, rack -> its CDU, CDU -> facility).
    * ``down``: parent -> child.

    Returns ``node_level`` (N + L,), ``edge_index`` (2, E), ``edge_type`` (E,).
    """
    n = len(chips)
    tree = loop_tree(chips, racks)
    server, slot = chips["server_id"].to_numpy(), chips["slot"].to_numpy()
    src, dst, typ = [], [], []
    for i in range(n - 1):
        if server[i] == server[i + 1] and slot[i + 1] == slot[i] + 1:
            src += [i, i + 1]
            dst += [i + 1, i]
            typ += [HIER_CHAIN_DOWN, HIER_CHAIN_UP]
    child = np.concatenate([np.arange(n), n + np.flatnonzero(tree["parent"] >= 0)])
    par = np.concatenate([n + chips["rack_id"].to_numpy(), n + tree["parent"][tree["parent"] >= 0]])
    for c, q in zip(child.tolist(), par.tolist()):
        src += [c, q]
        dst += [q, c]
        typ += [HIER_UP, HIER_DOWN]
    ei = np.array([src, dst], dtype=np.int64)
    et = np.array(typ, dtype=np.int64)
    order = np.lexsort((ei[0], ei[1]))
    node_level = np.concatenate([np.full(n, LEVEL_CHIP), tree["level"]]).astype(np.int64)
    return dict(node_level=node_level, edge_index=ei[:, order], edge_type=et[order])
