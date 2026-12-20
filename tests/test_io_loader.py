import numpy as np
import pytest
import yaml

import dcsim
from dcsim.loader import build_graph


def test_save_load_roundtrip(small, tmp_path):
    path = dcsim.save_dataset(small, tmp_path / "ds")
    for f in ("data.npz", "chips.csv", "servers.csv", "racks.csv", "cdus.csv", "jobs.csv", "edges.csv", "config.yaml"):
        assert (path / f).exists(), f
    back = dcsim.load_saved(path)
    assert back.config == small.config
    assert set(back.arrays) == set(small.arrays)
    for k, v in small.arrays.items():
        assert np.array_equal(v, back.arrays[k]), k
        assert v.dtype == back.arrays[k].dtype, k
    assert back.content_hash() == small.content_hash()
    assert np.allclose(back.chips[["R_k_per_w", "C_j_per_k", "sensor_offset_c"]],
                       small.chips[["R_k_per_w", "C_j_per_k", "sensor_offset_c"]])
    assert len(back.jobs) == len(small.jobs)
    doc = yaml.safe_load((path / "config.yaml").read_text())
    assert doc["seed"] == small.seed and doc["config"]["seed"] == small.seed
    assert doc["meta"]["git_commit"] and doc["meta"]["content_hash"] == small.content_hash()
    assert {c["name"] for c in doc["meta"]["checks"]} >= {"temperature_range"}


def test_static_chip_table(small):
    cols = {"chip_id", "rack_id", "server_id", "slot", "x", "y", "z", "R_k_per_w", "C_j_per_k", "sensor_offset_c"}
    assert cols <= set(small.chips.columns)
    assert small.chips["chip_id"].tolist() == list(range(128))
    assert small.chips.groupby("server_id").size().eq(4).all()
    assert small.chips[["x", "y", "z"]].drop_duplicates().shape[0] == 128


def test_split_is_chronological(base):
    a = base.arrays
    tr, va, te = a["train_idx"], a["val_idx"], a["test_idx"]
    assert tr[-1] < va[0] and va[-1] < te[0]
    assert (len(tr), len(va), len(te)) == (10 * 1440, 2 * 1440, 2 * 1440)
    assert np.array_equal(np.concatenate([tr, va, te]), np.arange(base.n_steps))


def test_geometric_graph(small):
    a = small.arrays
    ei, et, dist = a["geo_chip_edge_index"], a["geo_chip_edge_type"], a["geo_chip_edge_dist"]
    assert ei.shape[0] == 2 and ei.shape[1] == et.size == dist.size
    assert (ei[0] != ei[1]).all()
    pairs = set(map(tuple, ei.T))
    assert all((j, i) in pairs for i, j in pairs), "stored in both directions"
    srv = small.chips["server_id"].to_numpy()
    same = et == 0
    assert (srv[ei[0, same]] == srv[ei[1, same]]).all() and same.sum() == 32 * 4 * 3
    assert (srv[ei[0, ~same]] != srv[ei[1, ~same]]).all()
    xyz = small.chips[["x", "y", "z"]].to_numpy()
    assert np.allclose(dist, np.linalg.norm(xyz[ei[0]] - xyz[ei[1]], axis=1), atol=1e-6)
    assert set(np.unique(et)) == {0, 1, 2}


@pytest.mark.parametrize("level,n_nodes", [("chip", 128), ("server", 32), ("rack", 4), ("cdu", 2)])
def test_load_dataset_levels(small, level, n_nodes):
    data, arrays, ds = dcsim.load_dataset(small, level=level)
    T = small.n_steps - 1
    F = len(arrays["feature_names"])
    assert arrays["X"].shape == (T, n_nodes, F) and arrays["Y"].shape == (T, n_nodes)
    if data is not None:  # the PyG view exists only when torch_geometric is installed (optional)
        assert data.x.shape == (n_nodes, T, F) and data.y.shape == (n_nodes, T)
        assert data.num_nodes == n_nodes and data.pos.shape == (n_nodes, 3)
        assert data.edge_index.shape[0] == 2 and data.edge_attr.shape == (data.edge_index.shape[1], 2)
        assert int(data.edge_index.max()) < n_nodes
    assert arrays["edge_index"].shape[0] == 2 and (not arrays["edge_index"].size or int(arrays["edge_index"].max()) < n_nodes)
    assert np.isfinite(arrays["X"]).all() and np.isfinite(arrays["Y"]).all()
    assert ds is small


def test_targets_and_horizon(small):
    obs = small.arrays["temp_obs"]
    for h in (1, 5):
        _, d, _ = dcsim.load_dataset(small, horizon=h, target="delta_temp")
        _, t, _ = dcsim.load_dataset(small, horizon=h, target="temp")
        k = d["sample_index"]
        assert np.allclose(d["Y"], obs[k + h] - obs[k], atol=1e-5)
        assert np.allclose(t["Y"], obs[k + h], atol=1e-5)
        assert np.allclose(d["X"][:, :, d["feature_names"].index("temp_obs")], obs[k])
        assert np.allclose(d["X"][:, :, d["feature_names"].index("util")], small.arrays["util"][k])
        assert np.allclose(d["Y_true"], small.arrays["temp_true"][k + h] - small.arrays["temp_true"][k], atol=1e-5)


def test_loader_split_and_train_days(base):
    _, full, _ = dcsim.load_dataset(base)
    _, part, _ = dcsim.load_dataset(base, train_days=3)
    assert len(part["train_idx"]) == 3 * 1440 - 1
    assert np.array_equal(part["test_idx"], full["test_idx"]) and np.array_equal(part["val_idx"], full["val_idx"])
    assert np.array_equal(part["train_idx"], full["train_idx"][: len(part["train_idx"])])
    tr, va, te = full["train_idx"], full["val_idx"], full["test_idx"]
    assert tr.max() < va.min() and va.max() < te.min()
    # no sample's target leaks across a block boundary
    k = full["sample_index"]
    assert k[tr].max() + 1 < k[va].min() and k[va].max() + 1 < k[te].min()
    with pytest.raises(ValueError):
        dcsim.load_dataset(base, train_days=13)


def test_graph_options(small):
    geo = build_graph(small, "chip", "geometric")
    rnd = build_graph(small, "chip", "random")
    tru = build_graph(small, "chip", "true")
    none = build_graph(small, "chip", "none")
    assert none["edge_index"].shape == (2, 0)
    assert rnd["edge_index"].shape == geo["edge_index"].shape
    assert np.array_equal(np.bincount(rnd["edge_index"][1], minlength=128),
                          np.bincount(geo["edge_index"][1], minlength=128))
    assert (rnd["edge_index"][0] != rnd["edge_index"][1]).all()
    assert not np.array_equal(rnd["edge_index"], geo["edge_index"])
    # true graph: strongest incoming influences, weights in (0, 1]
    S = small.arrays["influence"]
    src, dst = tru["edge_index"]
    assert (src != dst).all() and (tru["edge_weight"] > 0).all() and tru["edge_weight"].max() == pytest.approx(1.0)
    kept = S[dst, src]
    for i in (0, 63, 127):
        off = np.delete(S[i], i)
        assert kept[dst == i].min() >= np.sort(off)[-16] - 1e-12
    zero = dcsim.generate(preset="coupling_zero", days=0.5)
    assert build_graph(zero, "chip", "true")["edge_index"].shape == (2, 0)


def test_feature_options(small):
    _, a, _ = dcsim.load_dataset(small, history=3, include_server_coolant=True, include_loop_sensors=True,
                                 known_future_load=True, horizon=5)
    names = a["feature_names"]
    assert {"temp_obs_lag2", "t_inlet", "t_outlet", "t_rack", "t_cdu", "t_facility", "util_future_mean", "slot_frac",
            "t_ambient"} <= set(names)
    # a chip's rack-loop feature is its server's coolant inlet
    assert np.array_equal(a["X"][:, :, names.index("t_rack")], a["X"][:, :, names.index("t_inlet")])
    k = a["sample_index"]
    assert k[0] == 2
    assert np.allclose(a["X"][:, :, names.index("temp_obs_lag2")], small.arrays["temp_obs"][k - 2])
    fut = np.mean([small.arrays["util"][k + j] for j in range(5)], axis=0)
    assert np.allclose(a["X"][:, :, names.index("util_future_mean")], fut, atol=1e-5)
    _, n, _ = dcsim.load_dataset(small, normalize=True)
    assert abs(n["X"][n["train_idx"]][:, :, 0].mean()) < 1e-3
    assert n["Y"][n["train_idx"]].std() == pytest.approx(1.0, abs=1e-3)


def test_server_level_aggregation(small):
    _, a, _ = dcsim.load_dataset(small, level="server", target="temp")
    obs = small.arrays["temp_obs"].reshape(small.n_steps, 32, 4).mean(axis=2)
    assert np.allclose(a["Y"], obs[1:], atol=1e-4)
    power = small.arrays["power"].reshape(small.n_steps, 32, 4).sum(axis=2)
    assert np.allclose(a["X"][:, :, a["feature_names"].index("power")], power[:-1], rtol=1e-5)


def test_pyg_data_runs_through_a_gnn_layer(small):
    torch = pytest.importorskip("torch")
    pyg_nn = pytest.importorskip("torch_geometric.nn")
    data, arrays, _ = dcsim.load_dataset(small)
    conv = pyg_nn.GraphConv(data.x.shape[-1], 8)
    out = conv(data.x[:, 0], data.edge_index, data.edge_weight)
    assert out.shape == (128, 8) and torch.isfinite(out).all()
    gcn = pyg_nn.GCNConv(data.x.shape[-1], 8)
    assert gcn(data.x[:, int(data.train_idx[0])], data.edge_index, data.edge_weight).shape == (128, 8)


def test_load_dataset_by_name_caches_and_by_params(tmp_path):
    params = dict(days=0.5, seed=5)
    _, a, ds = dcsim.load_dataset(params)
    assert ds.config.seed == 5 and a["X"].shape[0] == 719
    path = dcsim.save_dataset(ds, tmp_path / "mine")
    _, b, _ = dcsim.load_dataset(str(path))
    assert np.array_equal(a["X"], b["X"])
    with pytest.raises(KeyError):
        dcsim.load_dataset("not_a_preset", data_dir=tmp_path)


def test_frozen_datasets(base, tmp_path, monkeypatch):
    import json
    from dcsim import loader
    frozen = json.loads(loader.FROZEN_FILE.read_text())
    assert set(frozen) == {"base", "layout_b", "layout_c"}
    assert loader.fingerprint(base) == frozen["base"]
    for name in ("layout_b", "layout_c"):
        assert loader.fingerprint(dcsim.generate(preset=name)) == frozen[name], name
    fake = tmp_path / "frozen.json"
    fake.write_text(json.dumps({"base": "0" * 64}))
    monkeypatch.setattr(loader, "FROZEN_FILE", fake)
    with pytest.raises(RuntimeError, match="frozen fingerprint"):
        loader.check_frozen("base", base)


def test_hierarchy_graph_loader(small):
    """graph="hierarchy": chips first, then one node per rack, CDU and the facility loop."""
    N, L = small.n_chips, small.n_racks + small.n_cdus + 1
    _, a, _ = dcsim.load_dataset(small, graph="hierarchy")
    _, chip_only, _ = dcsim.load_dataset(small, graph="none")
    names = a["feature_names"]
    assert a["X"].shape[1] == N + L and a["Y"].shape[1] == N + L and a["pos"].shape == (N + L, 3)
    assert a["node_mask"].sum() == N and a["node_mask"][:N].all() and not a["node_mask"][N:].any()
    assert a["node_level"].tolist() == [0] * N + [1] * small.n_racks + [2] * small.n_cdus + [3]
    assert names[-4:] == ["is_chip", "is_rack", "is_cdu", "is_facility"]
    # chip rows are untouched; loop rows are the mean of the chips below them; loop targets are 0
    F = len(chip_only["feature_names"])
    assert np.array_equal(a["X"][:, :N, :F], chip_only["X"]) and np.array_equal(a["Y"][:, :N], chip_only["Y"])
    util = names.index("util")
    rack0 = small.chips["rack_id"].to_numpy() == 0
    assert np.allclose(a["X"][:, N, util], chip_only["X"][:, rack0, util].mean(axis=1), atol=1e-6)
    assert np.allclose(a["X"][:, N + L - 1, util], chip_only["X"][:, :, util].mean(axis=1), atol=1e-6)
    assert (a["Y"][:, N:] == 0).all() and a["y_std"] == pytest.approx(chip_only["y_std"])
    # edges: weights of each type entering a node sum to 1; every chip hears from its rack
    ei, et, w = a["edge_index"], a["edge_type"], a["edge_weight"]
    assert int(ei.max()) == N + L - 1
    total = np.zeros((N + L, 4))
    np.add.at(total, (ei[1], et), w)
    assert np.allclose(total[total > 0], 1.0)
    down = et == 3
    assert np.array_equal(np.sort(ei[1][down & (ei[1] < N)]), np.arange(N))
    assert np.array_equal(ei[0][down & (ei[1] < N)], N + small.chips["rack_id"].to_numpy()[ei[1][down & (ei[1] < N)]])
    with pytest.raises(ValueError):
        dcsim.load_dataset(small, level="rack", graph="hierarchy")

