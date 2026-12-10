## Hidden test (test slice, ~84 selected records): mean ± sd over runs

| group | n | lt_1_pct | lt_50_pct | lt_100_pct | lt_100_lift_pp | mean_energy | mean_energy_improvement |
|---|---|---|---|---|---|---|---|
| reference (5 seeds + method.sh rerun) | 6 | 5.9 ± 2.1 | 85.9 ± 3.5 | 93.6 ± 1.9 | 56.6 ± 1.9 | 0.028 ± 0.004 | 0.374 ± 0.004 |
| better: 3x data (3 seeds) | 3 | 4.8 ± 1.7 | 90.8 ± 2.6 | 95.6 ± 3.1 | 58.6 ± 3.1 | 0.022 ± 0.005 | 0.380 ± 0.005 |
| better: 6x data (1 seed) | 1 | 5.0 | 91.2 | 98.8 | 61.8 | 0.016 | 0.386 |
| more epochs (30) | 1 | 8.6 | 74.1 | 87.7 | 50.7 | 0.045 | 0.357 |
| weaker: 1 epoch | 1 | 7.4 | 64.2 | 75.3 | 38.3 | 0.062 | 0.340 |
| weaker: 1000 train | 1 | 6.0 | 63.1 | 72.6 | 35.6 | 0.068 | 0.334 |
| ablation: no angles | 1 | 3.7 | 84.1 | 95.1 | 58.1 | 0.028 | 0.373 |

## Full-pool diagnostic: top-150 of all 3000 pool candidates (both slices), mean ± sd

| group | n | lt_1 | lt_50 | lt_100 | mean hull dist (meV) | pool MAE (meV) |
|---|---|---|---|---|---|---|
| reference (5 seeds + method.sh rerun) | 6 | 8.6 ± 1.8 | 88.1 ± 3.8 | 94.1 ± 2.2 | 27.0 ± 4.0 | 161.3 ± 9.4 |
| better: 3x data (3 seeds) | 3 | 7.1 ± 2.7 | 91.1 ± 2.2 | 95.1 ± 2.2 | 20.8 ± 4.1 | 129.7 ± 2.5 |
| better: 6x data (1 seed) | 1 | 8.0 | 92.0 | 98.0 | 19.5 | 124.3 |
| more epochs (30) | 1 | 10.0 | 75.3 | 89.3 | 41.1 | 154.6 |
| weaker: 1 epoch | 1 | 6.0 | 61.3 | 74.0 | 70.1 | 228.7 |
| weaker: 1000 train | 1 | 7.3 | 62.7 | 72.0 | 80.1 | 230.1 |
| ablation: no angles | 1 | 6.7 | 88.7 | 95.3 | 29.2 | 167.9 |

## Full-pool diagnostic: top-300 of all 3000 pool candidates (both slices), mean ± sd

| group | n | lt_1 | lt_50 | lt_100 | mean hull dist (meV) | pool MAE (meV) |
|---|---|---|---|---|---|---|
| reference (5 seeds + method.sh rerun) | 6 | 6.9 ± 0.5 | 78.7 ± 3.5 | 89.8 ± 1.9 | 39.5 ± 4.6 | 161.3 ± 9.4 |
| better: 3x data (3 seeds) | 3 | 8.3 ± 0.7 | 85.9 ± 2.9 | 92.7 ± 2.5 | 31.0 ± 5.2 | 129.7 ± 2.5 |
| better: 6x data (1 seed) | 1 | 9.0 | 89.0 | 96.3 | 26.7 | 124.3 |
| more epochs (30) | 1 | 8.7 | 72.3 | 85.3 | 49.3 | 154.6 |
| weaker: 1 epoch | 1 | 5.0 | 61.7 | 75.7 | 74.1 | 228.7 |
| weaker: 1000 train | 1 | 6.3 | 60.3 | 73.0 | 77.2 | 230.1 |
| ablation: no angles | 1 | 7.0 | 81.0 | 91.3 | 40.2 | 167.9 |
