## coupling_split

| condition | Per-node ridge | GCN, no edges | GCN (geometric graph) | GCN no edges − GCN |
|---|---|---|---|---|
| recirculation only | 0.157 ± 0.001 | 0.196 ± 0.010 | 0.182 ± 0.007 | +0.013 ± 0.004 |
| intra-server only | 0.501 ± 0.007 | 0.319 ± 0.008 | 0.264 ± 0.004 | +0.055 ± 0.004 |
| both (base) | 0.547 ± 0.006 | 0.336 ± 0.006 | 0.262 ± 0.005 | +0.074 ± 0.002 |

## coupling

| condition | Per-node ridge | MLP (flattened) | GCN, no edges | GCN (geometric graph) |
|---|---|---|---|---|
| zero (0) | 0.116 ± 0.000 | 0.227 ± 0.003 | 0.189 ± 0.009 | 0.180 ± 0.006 |
| low (0.5) | 0.322 ± 0.003 | 0.207 ± 0.006 | 0.243 ± 0.004 | 0.210 ± 0.008 |
| base (1) | 0.547 ± 0.006 | 0.178 ± 0.004 | 0.336 ± 0.006 | 0.262 ± 0.005 |
| high (2) | 0.825 ± 0.014 | 0.297 ± 0.032 | 0.520 ± 0.017 | 0.377 ± 0.016 |

## coupling_gap

| condition | ridge − GCN | GCN no edges − GCN |
|---|---|---|
| zero (0) | -0.064 ± 0.007 | +0.008 ± 0.005 |
| low (0.5) | +0.111 ± 0.006 | +0.033 ± 0.004 |
| base (1) | +0.284 ± 0.005 | +0.074 ± 0.002 |
| high (2) | +0.448 ± 0.015 | +0.144 ± 0.016 |

## hetero

| condition | Per-node ridge | MLP (flattened) | GCN, no edges | GCN (geometric graph) |
|---|---|---|---|---|
| zero (0) | 0.547 ± 0.006 | 0.178 ± 0.005 | 0.313 ± 0.009 | 0.237 ± 0.010 |
| base (0.02) | 0.547 ± 0.006 | 0.178 ± 0.004 | 0.336 ± 0.006 | 0.262 ± 0.005 |
| high (0.10) | 0.549 ± 0.005 | 0.204 ± 0.018 | 0.533 ± 0.024 | 0.455 ± 0.025 |

## hetero_gap

| condition | ridge − GCN | GCN no edges − GCN |
|---|---|---|
| zero (0) | +0.310 ± 0.006 | +0.076 ± 0.003 |
| base (0.02) | +0.284 ± 0.005 | +0.074 ± 0.002 |
| high (0.10) | +0.094 ± 0.022 | +0.078 ± 0.016 |

## graph

| condition | GCN test RMSE |
|---|---|
| True coupling graph | 0.191 ± 0.008 |
| Geometric graph | 0.262 ± 0.005 |
| Random graph | 0.308 ± 0.001 |
| No message passing | 0.336 ± 0.006 |

## scheduler

| condition | Per-node ridge | MLP (flattened) | GCN, no edges | GCN (geometric graph) | GCN no edges − GCN geometric |
|---|---|---|---|---|---|
| random | 0.116 ± 0.000 | 0.227 ± 0.003 | 0.189 ± 0.009 | 0.180 ± 0.006 | +0.008 ± 0.005 |
| pack | 0.116 ± 0.000 | 0.283 ± 0.010 | 0.181 ± 0.013 | 0.176 ± 0.002 | +0.005 ± 0.011 |

## scheduler_het0

| condition | Per-node ridge | GCN, no edges | GCN (geometric graph) | GCN no edges − GCN geometric |
|---|---|---|---|---|
| random | 0.116 ± 0.000 | 0.116 ± 0.001 | 0.118 ± 0.001 | -0.002 ± 0.002 |
| pack | 0.116 ± 0.000 | 0.113 ± 0.003 | 0.117 ± 0.001 | -0.004 ± 0.003 |

## hybrid

| condition | Per-node ridge | GCN (geometric graph) | Hybrid (GCN on ridge residuals) |
|---|---|---|---|
| coupling_zero | 0.116 ± 0.000 | 0.180 ± 0.006 | 0.116 ± 0.000 |
| coupling_low | 0.322 ± 0.003 | 0.210 ± 0.008 | 0.184 ± 0.004 |
| base | 0.547 ± 0.006 | 0.262 ± 0.005 | 0.249 ± 0.004 |
| coupling_high | 0.825 ± 0.014 | 0.377 ± 0.016 | 0.354 ± 0.004 |
| hetero_zero | 0.547 ± 0.006 | 0.237 ± 0.010 | 0.225 ± 0.002 |
| hetero_high | 0.549 ± 0.005 | 0.455 ± 0.025 | 0.313 ± 0.005 |

## train_size

| condition | Per-node ridge | MLP (flattened) | GCN (geometric graph) |
|---|---|---|---|
| 1 day | 0.594 ± 0.016 | 1.352 ± 0.034 | 0.426 ± 0.013 |
| 3 days | 0.584 ± 0.013 | 0.589 ± 0.065 | 0.292 ± 0.018 |
| 7 days | 0.546 ± 0.004 | 0.190 ± 0.006 | 0.265 ± 0.008 |
| 10 days | 0.547 ± 0.006 | 0.178 ± 0.004 | 0.262 ± 0.005 |

## granularity

| condition | Per-node ridge | MLP (flattened) | GCN (geometric graph) | persistence |
|---|---|---|---|---|
| chip (128 nodes) | 0.547 ± 0.006 | 0.178 ± 0.004 | 0.262 ± 0.005 | 1.379 |
| server (32 nodes) | 0.139 ± 0.001 | 0.146 ± 0.003 | 0.134 ± 0.009 | 0.809 |
| rack (4 nodes) | 0.047 ± 0.001 | 0.054 ± 0.003 | 0.050 ± 0.002 | 0.419 |

## transfer

| setting | test on layout B | test on layout C |
|---|---|---|
| GCN trained on base, zero-shot | 0.288 ± 0.008 | 1.397 ± 0.160 |
| GCN without edges trained on base, zero-shot | 0.335 ± 0.009 | 1.168 ± 0.092 |
| GCN trained on the target layout | 0.265 ± 0.011 | 0.233 ± 0.011 |
| Per-node ridge trained on the target layout | 0.533 ± 0.004 | 0.398 ± 0.012 |
| GCN trained on base without position features, zero-shot | 0.453 ± 0.014 | 0.483 ± 0.006 |

The GCN without position features scores 0.466 ± 0.009 on its own layout (base).

For reference, the same GCN on its own layout (base test split): 0.262 ± 0.005. Persistence RMSE: layout B 1.359, layout C 1.376.

## history

| condition | Per-node ridge | MLP (flattened) | GCN (geometric graph) | ridge − GCN |
|---|---|---|---|---|
| coupling_zero, history 1 | 0.116 ± 0.000 | 0.227 ± 0.003 | 0.180 ± 0.006 | -0.064 ± 0.007 |
| coupling_zero, history 2 | 0.112 ± 0.000 | 0.251 ± 0.003 | 0.159 ± 0.004 | -0.047 ± 0.004 |
| coupling_zero, history 3 | 0.111 ± 0.000 | 0.258 ± 0.003 | 0.146 ± 0.002 | -0.035 ± 0.002 |
| base, history 1 | 0.547 ± 0.006 | 0.178 ± 0.004 | 0.262 ± 0.005 | +0.284 ± 0.005 |
| base, history 2 | 0.207 ± 0.001 | 0.204 ± 0.002 | 0.188 ± 0.005 | +0.019 ± 0.005 |
| base, history 3 | 0.188 ± 0.002 | 0.214 ± 0.006 | 0.179 ± 0.007 | +0.010 ± 0.008 |
| coupling_high, history 1 | 0.825 ± 0.014 | 0.297 ± 0.032 | 0.377 ± 0.016 | +0.448 ± 0.015 |
| coupling_high, history 2 | 0.281 ± 0.011 | 0.269 ± 0.021 | 0.242 ± 0.010 | +0.040 ± 0.003 |
| coupling_high, history 3 | 0.272 ± 0.010 | 0.274 ± 0.016 | 0.232 ± 0.009 | +0.040 ± 0.001 |
