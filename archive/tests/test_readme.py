"""The README parameter and preset tables must match the code."""
import re
from pathlib import Path

import yaml

from dcsim.config import PRESETS, SimConfig, preset_config

README = (Path(__file__).resolve().parent.parent / "README.md").read_text()


def _rows(section: str):
    body = README.split(f"## {section}")[1].split("\n## ")[0]
    for line in body.splitlines():
        m = re.match(r"\|\s*`(\w+)`\s*\|\s*([^|]*?)\s*\|", line)
        if m:
            yield m.group(1), m.group(2)


def test_every_parameter_documented_with_its_default():
    defaults = SimConfig().to_dict()
    documented = dict(_rows("Parameters"))
    assert set(documented) == set(defaults)
    for name, text in documented.items():
        assert yaml.safe_load(text) == defaults[name], (name, text, defaults[name])


def test_presets_documented():
    documented = dict(_rows("Presets"))
    assert set(documented) == set(PRESETS)
    body = README.split("## Presets")[1].split("\n## ")[0]
    for name in PRESETS:
        line = next(l for l in body.splitlines() if l.startswith(f"| `{name}`"))
        assert line.rstrip("| ").split("|")[-1].strip() == str(preset_config(name).seed)
    assert "`heterogeneity = 0.10`" in body and PRESETS["hetero_high"]["heterogeneity"] == 0.10
