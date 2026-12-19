"""Command line interface::

    python -m dcsim generate --preset base
    python -m dcsim generate --all
    python -m dcsim generate --preset base --set heterogeneity=0.05 --seed 7 --name my_run
    python -m dcsim plots --preset base --out docs
    python -m dcsim list
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .config import PRESETS, SimConfig, preset_config
from .dataset import save_dataset
from .generator import generate
from .loader import default_data_dir, get_dataset


def _parse_overrides(pairs: Optional[List[str]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        out[key.strip()] = yaml.safe_load(value)
    return out


def _generate_one(name: str, overrides: Dict[str, Any], out_root: Path, folder: Optional[str], plots: bool) -> None:
    t0 = time.perf_counter()
    ds = generate(preset=name, strict=False, **overrides)
    target = out_root / (folder or name)
    bad = [c for c in ds.meta["checks"] if c["status"] == "fail"]
    for c in ds.meta["checks"]:
        print(f"    [{c['status']:4s}] {c['name']}: {c['detail']}")
    if bad:
        print(f"  {name}: FAILED sanity checks, not saved", file=sys.stderr)
        raise SystemExit(1)
    save_dataset(ds, target)
    print(f"  {name}: {ds.summary()}")
    print(f"  saved to {target}  ({time.perf_counter() - t0:.1f} s incl. write)")
    if plots:
        from .plots import save_sanity_plots

        for p in save_sanity_plots(ds, target / "plots").values():
            print(f"    plot {p}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dcsim", description="Synthetic data-center thermal data generator")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="generate and save dataset(s)")
    g.add_argument("--preset", default="base", choices=sorted(PRESETS))
    g.add_argument("--all", action="store_true", help="generate every preset")
    g.add_argument("--out", default=None, help="output root (default: ./data or $DCSIM_DATA_DIR)")
    g.add_argument("--name", default=None, help="folder name (default: the preset name)")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--days", type=float, default=None)
    g.add_argument("--set", action="append", metavar="KEY=VALUE", help="override any SimConfig field (repeatable)")
    g.add_argument("--plots", action="store_true", help="also write sanity plots into the dataset folder")

    p = sub.add_parser("plots", help="write the sanity plots for a preset or dataset folder")
    p.add_argument("--preset", default="base", help="preset name or dataset folder")
    p.add_argument("--out", default="docs")

    sub.add_parser("list", help="list presets and their parameter overrides")

    args = parser.parse_args(argv)

    if args.command == "list":
        for name, params in PRESETS.items():
            print(f"{name:14s} {params if params else '(all defaults)'}")
        print("\ndefaults:")
        for k, v in SimConfig().to_dict().items():
            print(f"  {k} = {v}")
        return 0

    if args.command == "plots":
        from .plots import save_sanity_plots

        ds = get_dataset(args.preset)
        for path in save_sanity_plots(ds, args.out).values():
            print(path)
        return 0

    overrides = _parse_overrides(args.set)
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.days is not None:
        overrides["days"] = args.days
    out_root = Path(args.out) if args.out else default_data_dir()
    names = list(PRESETS) if args.all else [args.preset]
    if args.all and args.name:
        raise SystemExit("--name cannot be combined with --all")
    for name in names:
        preset_config(name, **overrides)  # validate before doing any work
    print(f"writing to {out_root}")
    for name in names:
        _generate_one(name, overrides, out_root, args.name, args.plots)
    return 0
