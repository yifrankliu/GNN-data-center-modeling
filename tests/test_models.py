"""The models in ``models/``: data alignment, message passing, reach, transfer, and a smoke run."""
import numpy as np
import pytest

import dcsim

torch = pytest.importorskip("torch")
from models import HORIZON, TrainConfig, build_model, predict, prepare, run_model, score  # noqa: E402
from models.layers import messages  # noqa: E402


@pytest.fixture(scope="module")
def prep():
    return prepare(dcsim.generate(preset="base", days=3))


def _chip(prep, **where):
    c = prep.ds.chips
    mask = np.ones(len(c), bool)
    for k, v in where.items():
        mask &= c[k].to_numpy() == v
    return int(np.flatnonzero(mask)[0])


def test_prepare_alignment(prep):
    a, names, n = prep.ds.arrays, prep.feature_names, prep.n_chips
    k = prep.arrays["sample_index"]
    assert prep.horizon == HORIZON == 5
    # target: sensor temperature change HORIZON minutes later, chips only
    assert np.allclose(prep.Y_raw, a["temp_obs"][k + HORIZON] - a["temp_obs"][k], atol=1e-5)
    assert prep.Y.shape == (len(k), n) and prep.X.shape[:2] == (len(k), n + a["loop_members"].shape[0])
    # scheduled-load features: mean over the window and the last minute before the target
    X = prep.X.numpy() * prep.stats["std"] + prep.stats["mean"]
    assert np.allclose(X[:, :n, names.index("util_target")], a["util"][k + HORIZON - 1], atol=1e-5)
    window = np.mean([a["util"][k + j] for j in range(HORIZON)], axis=0)
    assert np.allclose(X[:, :n, names.index("util_future_mean")], window, atol=1e-5)
    # rack / CDU / facility nodes start with nothing but their level flag
    level = prep.cols("level").numpy()
    rest = np.setdiff1d(np.arange(len(names)), level)
    assert (prep.X[:, n:][:, :, rest] == 0).all()
    assert (prep.X[:, n:][:, :, level].sum(dim=-1) == 1).all() and (prep.X[:, :n, level[0]] == 1).all()
    # chronological split, no overlap
    assert prep.train.max() < prep.val.min() and prep.val.max() < prep.test.min()


def test_messages_match_a_dense_sum(prep):
    g = prep.graph("hierarchy")
    h = torch.randn(3, g.n_nodes, 5)
    out = messages(h, g.stacked()).reshape(3, g.n_nodes, g.n_types, 5)
    for r, (src, dst, w) in enumerate(g.edges):
        A = torch.zeros(g.n_nodes, g.n_nodes)
        A[dst, src] = w
        assert torch.allclose(out[:, :, r], torch.einsum("vu,bud->bvd", A, h), atol=1e-5)
        assert torch.allclose(A.sum(dim=1)[A.sum(dim=1) > 0], torch.tensor(1.0))   # mean over neighbours
    # the untyped graph has the same edges under one type
    merged = prep.graph("hierarchy").merged()
    assert merged.n_types == 1 and merged.edges[0][0].numel() == sum(e[0].numel() for e in g.edges)


def _moved(model, prep, source, target=0):
    """Does changing chip ``source``'s features change the prediction for chip ``target``?"""
    with torch.no_grad():
        x = prep.X[:4].clone()
        base = model(x)[:, target].clone()
        x[:, source, prep.cols("dynamic")] += 3.0
        # exactly zero when no path exists; tiny but non-zero through several mean-pooling steps
        return bool((model(x)[:, target] - base).abs().max() > 0)


def test_typed_gcn_reach_grows_one_hop_per_layer(prep):
    """chip -> rack -> chip is 2 hops; chip -> rack -> CDU -> rack -> chip is 4;
    through the facility node it is 6."""
    same_line = _chip(prep, server_id=0, slot=1)
    same_rack = _chip(prep, rack_id=0, server_id=1)
    same_cdu = _chip(prep, rack_id=1)
    other_cdu = _chip(prep, cdu_id=1)
    reach = {}
    for layers in (1, 2, 4, 6):
        model = build_model("typed_gcn", prep, TrainConfig(layers=layers, seed=1)).eval()
        reach[layers] = [_moved(model, prep, s) for s in (same_line, same_rack, same_cdu, other_cdu)]
    assert reach[1] == [True, False, False, False]
    assert reach[2] == [True, True, False, False]
    assert reach[4] == [True, True, True, False]
    assert reach[6] == [True, True, True, True]


def test_updown_reaches_everything_and_bottom_up_only_does_not(prep):
    sources = [_chip(prep, rack_id=0, server_id=1), _chip(prep, rack_id=1), _chip(prep, cdu_id=1)]
    full = build_model("updown", prep, TrainConfig(seed=1)).eval()
    up_only = build_model("updown", prep, TrainConfig(seed=1), down=False).eval()
    assert all(_moved(full, prep, s) for s in sources)
    assert not any(_moved(up_only, prep, s) for s in sources)
    # both still see the chip just upstream on the same cold-plate line
    assert _moved(full, prep, _chip(prep, server_id=0, slot=0), target=1)
    assert _moved(up_only, prep, _chip(prep, server_id=0, slot=0), target=1)


def test_graph_choices(prep):
    n = prep.n_chips
    for name in ("geometric", "true", "random", "none"):
        g = prep.graph(name)
        assert g.n_nodes == n and g.n_types == 1 and g.cols.numel() == len(prep.feature_names) - 4
        model = build_model("typed_gcn", prep, graph=name)
        assert model(prep.X[:2]).shape == (2, n)
    assert prep.graph("none").edges[0][0].numel() == 0
    h = prep.graph("hierarchy")
    assert h.n_nodes > n and h.n_types == 4


def test_graph_models_move_to_another_layout_and_the_flat_mlp_cannot(prep):
    other = prepare(dcsim.generate(preset="layout_c", days=1), stats=prep.stats)
    assert other.n_chips == 120 != prep.n_chips
    for name in ("typed_gcn", "updown"):
        model = build_model(name, prep)
        model.graph = other.graph("hierarchy")
        pred = predict(model, other)
        assert pred.shape == (len(other.test), 120) and np.isfinite(pred).all()
    agg = build_model("agg_mlp", prep)
    agg.agg = other.aggregators()
    assert predict(agg, other).shape == (len(other.test), 120)
    with pytest.raises(RuntimeError):
        predict(build_model("flat_mlp", prep), other)


@pytest.mark.parametrize("name", ["ridge", "flat_mlp", "agg_mlp", "typed_gcn", "updown"])
def test_each_model_trains_and_beats_persistence(prep, name):
    torch.set_num_threads(1)
    r = run_model(name, prep, TrainConfig(max_epochs=4, patience=4))
    assert np.isfinite(r["rmse"]) and r["n_params"] > 0
    assert r["rmse"] < r["rmse_persistence"], r
    assert run_model("persistence", prep)["rmse"] == pytest.approx(r["rmse_persistence"])
    assert score(np.zeros_like(prep.Y_raw[prep.test]), prep)["rmse"] == pytest.approx(r["rmse_persistence"])


def test_fixed_epoch_size_and_cosine_schedule(prep):
    torch.set_num_threads(1)
    plain = run_model("agg_mlp", prep, TrainConfig(max_epochs=2, patience=2))
    again = run_model("agg_mlp", prep, TrainConfig(max_epochs=2, patience=2, epoch_samples=len(prep.train)))
    assert plain["rmse"] == pytest.approx(again["rmse"])          # default epoch = the whole training split
    r = run_model("agg_mlp", prep, TrainConfig(max_epochs=3, patience=3, schedule="cosine", epoch_samples=5000))
    assert r["epochs"] == 3 and np.isfinite(r["rmse"]) and np.isfinite(r["val_rmse"])
    with pytest.raises(ValueError):
        run_model("agg_mlp", prep, TrainConfig(schedule="linear"))
