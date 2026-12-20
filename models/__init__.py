"""Models for per-chip temperature prediction on dcsim data.

    from models import prepare, run_model
    prep = prepare("base")                         # features, targets, split, graphs
    result = run_model("typed_gcn", prep)          # train, select on validation, score on test

Model names: persistence, ridge, flat_mlp, agg_mlp, typed_gcn, updown.
"""
from .data import HORIZON, Graph, Prepared, prepare  # noqa: F401
from .train import MODELS, TrainConfig, build_model, predict, run_model, score  # noqa: F401
