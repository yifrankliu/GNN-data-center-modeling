Results from 3 seed(s); every neural model has at least 3.

## Default hall, 10 training days (test RMSE, deg C)

- No change: 8.55
- Baselines: Per-chip ridge: 1.632
- Baselines: Flat MLP: 1.135 ± 0.009
- Baselines: MLP with hand-built hierarchy features: 0.370 ± 0.005
- Same 4-layer network, different graph: No edges: 0.829 ± 0.001
- Same 4-layer network, different graph: Random graph: 0.713 ± 0.002
- Same 4-layer network, different graph: Floor-plan graph: 0.508 ± 0.016
- Same 4-layer network, different graph: Plumbing graph, one edge type: 0.358 ± 0.033
- Same 4-layer network, different graph: Plumbing graph: 0.312 ± 0.008
- Same 4-layer network, different graph: True-influence graph: 0.320 ± 0.004
- Depth on the plumbing graph: 2 layers (reaches the rack): 0.421 ± 0.027
- Depth on the plumbing graph: 4 layers (reaches the CDU): 0.312 ± 0.008
- Depth on the plumbing graph: 6 layers (reaches the facility loop): 0.305 ± 0.007
- One sweep per level: Upward sweep only: 0.365 ± 0.002
- One sweep per level: Up and down sweep: 0.304 ± 0.005

## Test RMSE against training days

- GCN, plumbing graph: 1 d 0.47 ± 0.02, 3 d 0.39 ± 0.01, 7 d 0.32 ± 0.00, 10 d 0.31 ± 0.01
- Hand-built MLP: 1 d 0.42 ± 0.01, 3 d 0.39 ± 0.00, 7 d 0.37 ± 0.00, 10 d 0.37 ± 0.00
- Flat MLP: 1 d 8.53 ± 0.07, 3 d 2.99 ± 0.04, 7 d 1.47 ± 0.01, 10 d 1.14 ± 0.01
- Per-chip ridge: 1 d 1.96, 3 d 1.92, 7 d 1.62, 10 d 1.63

## Moving a model trained on the default hall (test RMSE, deg C)

- GCN, plumbing graph: default hall 0.31 ± 0.01; Hall B moved 0.36 ± 0.00, trained there 0.31 ± 0.00; Hall C moved 1.52 ± 0.44, trained there 0.31 ± 0.00
- Up and down sweep: default hall 0.30 ± 0.00; Hall B moved 0.33 ± 0.01, trained there n/a; Hall C moved 0.43 ± 0.03, trained there n/a
- Hand-built MLP: default hall 0.37 ± 0.00; Hall B moved 0.39 ± 0.00, trained there 0.38 ± 0.00; Hall C moved 0.79 ± 0.03, trained there 0.33 ± 0.00
- Flat MLP: cannot be applied to another hall (its input and output sizes are fixed).
