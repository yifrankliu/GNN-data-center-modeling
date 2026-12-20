"""The two graph models.

* :class:`TypedGCN`: ``layers`` rounds of typed message passing; every node
  updates in every round, so information moves one hop per layer.
* :class:`UpDownGNN`: one sweep up the cooling hierarchy (chips -> racks ->
  CDUs -> facility) and one sweep back down, level by level.

Both return one prediction per chip and have no weights that depend on the
number of chips, so a trained model can be moved to another layout with
``model.graph = other_prepared.graph("hierarchy")``.
"""
from __future__ import annotations

import torch
from torch import nn

from .data import Graph
from .layers import TypedGraphConv, messages

CHAIN_DOWN, CHAIN_UP, UP, DOWN = 0, 1, 2, 3     # hierarchy edge types (dcsim.layout)


class TypedGCN(nn.Module):
    def __init__(self, graph: Graph, hidden: int = 32, layers: int = 4, typed: bool = True):
        super().__init__()
        self.graph = graph if typed else graph.merged()
        d_in, n_types = int(self.graph.cols.numel()), self.graph.n_types
        dims = [d_in] + [hidden] * layers
        self.convs = nn.ModuleList(TypedGraphConv(a, b, n_types) for a, b in zip(dims[:-1], dims[1:]))
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, all nodes, F) -> (B, n_chips)
        g = self.graph
        adj = g.stacked()
        h = torch.relu(self.convs[0](g.select(x), adj))
        for conv in self.convs[1:]:
            h = h + torch.relu(conv(h, adj))                 # residual: later layers refine
        return self.head(h).squeeze(-1)[:, : g.n_chips]


class UpDownGNN(nn.Module):
    """Level-by-level sweep on the hierarchy graph.

    1. chips exchange messages along their cold-plate line (``chain_steps`` rounds);
    2. up: racks read their chips, then CDUs read their racks, then the facility
       node reads the CDUs;
    3. down: CDUs read the facility node, racks read their CDU, chips read their rack;
    4. chips exchange along the line once more (one round).

    ``down=False`` stops after step 2 (the "bottom-up only" ablation): chips
    then never hear back from the loops above them.
    """

    def __init__(self, graph: Graph, hidden: int = 32, chain_steps: int = 3, down: bool = True):
        super().__init__()
        if graph.n_types != 4:
            raise ValueError("UpDownGNN needs the hierarchy graph")
        self.graph, self.chain_steps, self.use_down = graph, chain_steps, down
        self.n_levels = int(graph.node_level.max()) + 1                   # chip, rack, CDU, facility
        self.enc = nn.Linear(int(graph.cols.numel()), hidden)
        self.chain_pre = TypedGraphConv(hidden, hidden, 2)
        self.chain_post = TypedGraphConv(hidden, hidden, 2)
        self.up = nn.ModuleList(nn.Linear(2 * hidden, hidden) for _ in range(self.n_levels - 1))
        self.down = nn.ModuleList(nn.Linear(2 * hidden, hidden) for _ in range(self.n_levels - 1))
        self.head = nn.Linear(hidden, 1)

    def _sweep(self, h, adj, lins, levels):
        level = self.graph.node_level
        for lin, lvl in zip(lins, levels):
            new = torch.relu(lin(torch.cat([h, messages(h, adj)], dim=-1)))
            h = torch.where((level == lvl)[None, :, None], new, h)      # only this level updates
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.graph
        chain = g.stacked((CHAIN_DOWN, CHAIN_UP))
        h = torch.relu(self.enc(g.select(x)))
        for _ in range(self.chain_steps):
            h = h + torch.relu(self.chain_pre(h, chain))
        h = self._sweep(h, g.stacked((UP,)), self.up, range(1, self.n_levels))
        if self.use_down:
            h = self._sweep(h, g.stacked((DOWN,)), self.down, range(self.n_levels - 2, -1, -1))
            h = h + torch.relu(self.chain_post(h, chain))
        return self.head(h).squeeze(-1)[:, : g.n_chips]
