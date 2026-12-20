"""Message passing on a fixed graph, batched over samples."""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


def stack_adjacency(edges: Sequence, n_nodes: int) -> torch.Tensor:
    """Sparse (R * n_nodes, n_nodes) matrix holding one weighted adjacency per
    edge type, stacked: row ``r * n_nodes + v``, column ``u`` is the weight of
    the type-r edge u -> v.  One sparse product then gives every node its
    messages of every type."""
    rows, cols, vals = [], [], []
    for r, (src, dst, w) in enumerate(edges):
        rows.append(dst + r * n_nodes)
        cols.append(src)
        vals.append(w)
    index = torch.stack([torch.cat(rows), torch.cat(cols)])
    return torch.sparse_coo_tensor(index, torch.cat(vals), (len(edges) * n_nodes, n_nodes)).coalesce()


def messages(h: torch.Tensor, stacked: torch.Tensor) -> torch.Tensor:
    """(B, N, d) node states -> (B, N, R * d): for every node and every edge
    type r, the weighted sum of its type-r neighbours' states."""
    b, n, d = h.shape
    r = stacked.shape[0] // n
    flat = h.permute(1, 0, 2).reshape(n, b * d)
    out = torch.sparse.mm(stacked, flat)                    # (R * N, B * d)
    return out.reshape(r, n, b, d).permute(2, 1, 0, 3).reshape(b, n, r * d)


class TypedGraphConv(nn.Module):
    """One message-passing layer with a separate weight matrix per edge type::

        h_v' = W_self h_v + sum_r W_r * (sum over edges u -> v of type r of a_uv h_u) + b

    implemented as one linear map on ``[h_v, messages of type 1, ..., type R]``.
    With one edge type this is the plain graph convolution used in class (a
    degree-1 filter in the adjacency matrix).  The activation is applied by the
    caller.
    """

    def __init__(self, d_in: int, d_out: int, n_types: int):
        super().__init__()
        self.lin = nn.Linear((1 + n_types) * d_in, d_out)

    def forward(self, h: torch.Tensor, stacked: torch.Tensor) -> torch.Tensor:
        return self.lin(torch.cat([h, messages(h, stacked)], dim=-1))
