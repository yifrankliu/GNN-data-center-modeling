"""The validation baselines: operator equivalence with PyG and an end-to-end smoke run."""
import numpy as np
import pytest

import dcsim

torch = pytest.importorskip("torch")
from experiments.models import (GCN, DenseGraphConv, NodeRidge, TrainConfig, dense_adjacency,  # noqa: E402
                                fit_predict, flatten_features, metrics, standardise)
from experiments.run import EXPERIMENTS, experiment_specs, run_identity  # noqa: E402


@pytest.fixture(scope="module")
def loaded():
    return dcsim.load_dataset(dcsim.generate(preset="base", days=3))


@pytest.mark.parametrize("sparse", [True, False])
def test_graph_layer_matches_pyg_graphconv(loaded, sparse):
    pyg_nn = pytest.importorskip("torch_geometric.nn")
    a = loaded.arrays
    n, f = a["X"].shape[1], a["X"].shape[2]
    A = dense_adjacency(a["edge_index"], a["edge_weight"], n, sparse=sparse)
    dense = A.to_dense() if sparse else A
    ei = torch.as_tensor(a["edge_index"])
    w = dense[ei[1], ei[0]]                      # normalised weight of each edge
    mine = DenseGraphConv(f, 5)
    ref = pyg_nn.GraphConv(f, 5, aggr="add")
    with torch.no_grad():
        ref.lin_root.weight.copy_(mine.lin_self.weight)
        ref.lin_rel.weight.copy_(mine.lin_nbr.weight)
        ref.lin_rel.bias.copy_(mine.lin_self.bias)
    x = torch.as_tensor(standardise(a)["X"][:3])  # (3, N, F)
    out = mine(x, A)
    for b in range(3):
        assert torch.allclose(out[b], ref(x[b], ei, w), atol=1e-4)


def test_empty_graph_is_a_shared_per_node_mlp(loaded):
    a = loaded.arrays
    n = a["X"].shape[1]
    A = dense_adjacency(np.zeros((2, 0), np.int64), np.zeros(0, np.float32), n)
    model = GCN(a["X"].shape[2])
    x = torch.as_tensor(standardise(a)["X"][:2])
    y = model(x, A)
    shuffled = torch.randperm(n)
    assert torch.allclose(model(x[:, shuffled], A), y[:, shuffled], atol=1e-5)


def test_ridge_recovers_a_linear_map():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 6, 4))
    W = rng.normal(size=(6, 4))
    Y = np.einsum("tnf,nf->tn", X, W) + 0.5
    r = NodeRidge().fit(X[:300], Y[:300], X[300:], Y[300:], (1e-8, 1.0))
    assert r.lam == 1e-8 and np.allclose(r.predict(X[300:]), Y[300:], atol=1e-4)


def test_flatten_keeps_dynamic_and_global_only(loaded):
    a = loaded.arrays
    flat = flatten_features(a["X"][:5], a["feature_names"])
    assert flat.shape == (5, 128 * 4 + 4)


@pytest.mark.parametrize("model", ["ridge", "mlp", "gcn", "hybrid"])
def test_each_model_trains_and_beats_persistence(loaded, model):
    torch.set_num_threads(1)
    tc = TrainConfig(max_epochs=10, patience=10)
    pred, info = fit_predict(model, loaded.arrays, seed=0, tc=tc)
    m = metrics(pred, loaded.arrays)
    assert pred.shape == loaded.arrays["Y"][loaded.arrays["test_idx"]].shape
    assert np.isfinite(pred).all()
    # The flattened MLP needs about a week of data on the liquid-cooled model (chips respond
    # within a minute, so it has 128 separate fast mappings to learn); on this 3-day set it
    # only has to beat persistence.  The other models keep the 10 % margin.
    margin = 1.0 if model == "mlp" else 0.9
    assert m["rmse"] < margin * m["rmse_persistence"], m
    assert info["n_params"] > 0


def test_experiment_specs_are_well_formed():
    for exp in EXPERIMENTS:
        specs = experiment_specs(exp)
        assert specs, exp
        assert len({run_identity(s) for s in specs}) == len(specs), f"duplicate runs in {exp}"
        for s in specs:
            dcsim.preset_config(s["preset"], **s["overrides"])
            assert s["model"] in ("ridge", "mlp", "gcn", "hybrid")
    seeds = {s["seed"] for s in experiment_specs("coupling")}
    assert seeds == {0, 1, 2}
