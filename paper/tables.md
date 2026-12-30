# Audited forecast and detection estimates

Positive change denotes reduced macro scaled MAE. Brackets give paired 95% circular block intervals in percentage points. Each comparator was selected using development data except for the explicit ablations.

## Experiment 001

| Panel | Origins | Selected numeric | Numeric error | Full error | Change vs numeric |
|---|---:|---|---:|---:|---:|
| Social 2026 | 576 | `numeric_feedback` | 7.148825 | 7.463892 | -4.407% [-7.648, -0.890] |
| UCI News | 705 | `numeric_feedback` | 0.650265 | 0.651474 | -0.186% [-0.743, +0.379] |
| BGL | 1265 | `numeric` | 0.204339 | 0.204339 | -0.00008% [-0.277, +0.457] |

## Experiment 002

| Panel | Origins | Selected numeric | Numeric error | Full error | Change vs numeric |
|---|---:|---|---:|---:|---:|
| Social 2025 | 540 | `raw_numeric` | 0.803513 | 0.802401 | +0.138% [-0.254, +0.536] |
| Social 2026 | 576 | `raw_numeric` | 5.823623 | 5.837043 | -0.230% [-2.064, +2.237] |
| UCI News | 705 | `numeric` | 0.666434 | 0.670280 | -0.577% [-0.957, -0.186] |
| BGL | 1265 | `ridge` | 0.204355 | 0.204329 | +0.012% [-0.172, +0.232] |

## Effect of correcting the full proposal in 002

| Panel | Raw error | Corrected error | Relative gain | Wrong direction, raw → corrected | Overshoot, raw → corrected |
|---|---:|---:|---:|---:|---:|
| Social 2025 | 0.817131 | 0.802401 | +1.803% [+1.083, +2.425] | 0.08534 → 0.03431 | 0.01602 → 0.00541 |
| Social 2026 | 5.871651 | 5.837043 | +0.589% [-3.951, +3.568] | 0.88359 → 0.36576 | 0.24125 → 0.07975 |
| UCI News | 0.689086 | 0.670280 | +2.729% [+2.075, +3.456] | 0.09162 → 0.02171 | 0.01805 → 0.00297 |
| BGL | 0.205674 | 0.204329 | +0.654% [+0.201, +1.196] | 0.00347 → 0.00101 | 0.00203 → 0.00083 |

## Social 2026 horizon diagnostics in 001

| Forecast horizon | Change vs selected numeric | Change vs online ridge |
|---|---:|---:|
| 2 hours | +2.599% | -30.655% |
| 6 hours | -2.851% | -28.757% |
| 24 hours | -10.215% | -12.299% |

## Detection on BGL

| Experiment | Detector | Segments hit | Recall | False alarms / normal hours | FPR | AP | Mean delay on hits (h) |
|---|---|---:|---:|---:|---:|---:|---:|
| 001 | `numeric_feedback` | 10/107 | 9.35% | 7/1120 | 0.625% | 0.26193 | 0.00 |
| 001 | `numeric` | 10/107 | 9.35% | 15/1120 | 1.339% | 0.25567 | 0.00 |
| 001 | `full` | 7/107 | 6.54% | 7/1120 | 0.625% | 0.26984 | 0.00 |
| 001 | `unweighted` | 11/107 | 10.28% | 11/1120 | 0.982% | 0.27433 | 0.00 |
| 001 | `rolling` | 26/107 | 24.30% | 92/1120 | 8.214% | 0.26470 | 0.00 |
| 002 | `ridge` | 2/107 | 1.87% | 7/1120 | 0.625% | 0.27538 | 0.00 |
| 002 | `full` | 1/107 | 0.93% | 5/1120 | 0.446% | 0.27283 | 0.00 |

BGL detection in 002 is diagnostic. For the second experiment only the 2025 cohort is a separate temporal check. All previously opened panels are development evidence.
