import yaml

import dcsim
from dcsim.cli import main as cli_main


def test_cli_generate(tmp_path, capsys):
    assert cli_main(["generate", "--preset", "hetero_zero", "--days", "0.5", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "hetero_zero" / "data.npz").exists()
    ds = dcsim.load_saved(tmp_path / "hetero_zero")
    assert ds.config.heterogeneity == 0 and ds.config.days == 0.5
    assert cli_main(["generate", "--all", "--days", "0.25", "--out", str(tmp_path / "all")]) == 0
    assert sorted(p.name for p in (tmp_path / "all").iterdir()) == sorted(dcsim.PRESETS)
    assert cli_main(["list"]) == 0
    assert "coupling_high" in capsys.readouterr().out
