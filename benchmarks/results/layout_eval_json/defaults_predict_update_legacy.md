numba threads: 12, seeds: 2
mnist: train (60000, 784) float32, test (10000, 784)
fashion: train (60000, 784) float32, test (10000, 784)

#### Predict: per layer; 'vs refit' is ARI with the test rows' labels from fits on all 70k rows

| data | layer | clusters | train noise | vote: vs refit | vote: vs truth | vote: noise | embedding: vs refit | embedding: vs truth | embedding: noise | refit vs refit (test rows) | refit layer clusters | train vs truth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mnist | 0 | 1429 | 0.731 | 0.143 ± 0.000 | 0.001 | 0.779 | 0.149 ± 0.003 | -0.000 | 0.781 | 0.229 ± 0.000 | 1669/1642 | 0.000 |
| mnist | 1 | 243 | 0.728 | 0.263 ± 0.000 | 0.002 | 0.769 | 0.265 ± 0.012 | 0.001 | 0.750 | 0.368 ± 0.000 | 316/301 | 0.001 |
| mnist | 2 | 100 | 0.679 | 0.333 ± 0.013 | 0.007 | 0.721 | 0.327 ± 0.010 | 0.006 | 0.705 | 0.408 ± 0.000 | 119/125 | 0.007 |
| mnist | 3 | 48 | 0.616 | 0.403 ± 0.002 | 0.022 | 0.657 | 0.385 ± 0.002 | 0.023 | 0.633 | 0.433 ± 0.000 | 47/47 | 0.025 |
| mnist | 4 | 20 | 0.425 | 0.338 ± 0.047 | 0.207 | 0.441 | 0.335 ± 0.050 | 0.210 | 0.427 | 0.310 ± 0.000 | 23/19 | 0.210 |
| mnist | 5 | 10 | 0.042 | 0.920 ± 0.000 | 0.899 | 0.041 | 0.923 ± 0.000 | 0.896 | 0.043 | 0.942 ± 0.000 | 10/10 | 0.911 |
| mnist | 6 | 5 | 0.009 | 0.710 ± 0.259 | 0.466 | 0.007 | 0.709 ± 0.255 | 0.467 | 0.015 | 0.701 ± 0.241 | 5/10 | 0.471 |
| fashion | 0 | 1439 | 0.708 | 0.162 ± 0.003 | 0.002 | 0.737 | 0.174 ± 0.010 | 0.001 | 0.769 | 0.220 ± 0.000 | 1682/1700 | 0.001 |
| fashion | 1 | 757 | 0.694 | 0.212 ± 0.045 | 0.002 | 0.723 | 0.219 ± 0.047 | 0.001 | 0.739 | 0.280 ± 0.060 | 516/1700 | 0.001 |
| fashion | 2 | 232 | 0.633 | 0.344 ± 0.011 | 0.005 | 0.661 | 0.345 ± 0.020 | 0.005 | 0.655 | 0.389 ± 0.000 | 204/299 | 0.005 |
| fashion | 3 | 102 | 0.549 | 0.436 ± 0.023 | 0.015 | 0.573 | 0.414 ± 0.027 | 0.015 | 0.553 | 0.438 ± 0.000 | 90/120 | 0.014 |
| fashion | 4 | 47 | 0.473 | 0.457 ± 0.003 | 0.046 | 0.500 | 0.440 ± 0.003 | 0.051 | 0.477 | 0.497 ± 0.000 | 39/49 | 0.051 |
| fashion | 5 | 19 | 0.363 | 0.482 ± 0.017 | 0.140 | 0.375 | 0.488 ± 0.001 | 0.147 | 0.358 | 0.477 ± 0.000 | 20/17 | 0.144 |
| fashion | 6 | 7 | 0.132 | 0.466 ± 0.011 | 0.385 | 0.143 | 0.472 ± 0.012 | 0.391 | 0.130 | 0.578 ± 0.000 | 9/8 | 0.394 |


#### Predict: timings

| data | prepare_prediction (s) | 10k vote (s) | 10k embedding (s) | single predict (ms) | labels_ layer |
|---|---|---|---|---|---|
| mnist | 0.26 | 0.10 | 0.12 | 0.04 | 5 |
| fashion | 0.20 | 0.12 | 0.12 | 0.04 | 6 |


#### Update: cost per stage (s)

| data | new rows | k-NN | fuzzy graph | embedding | recluster | index refresh | total (excl. refresh) |
|---|---|---|---|---|---|---|---|
| mnist | 100 | 0.07 | 0.08 | 0.00 | 0.74 | 0.19 | 0.91 |
| mnist | 1000 | 0.09 | 0.07 | 0.00 | 0.75 | 0.21 | 0.96 |
| mnist | 10000 | 0.31 | 0.09 | 0.00 | 0.81 | 0.31 | 1.38 |
| fashion | 100 | 0.07 | 0.10 | 0.00 | 0.87 | 0.30 | 1.09 |
| fashion | 1000 | 0.19 | 0.09 | 0.00 | 0.86 | 0.32 | 1.24 |
| fashion | 10000 | 0.34 | 0.08 | 0.00 | 0.97 | 0.21 | 1.64 |


#### Refit on all 70k rows (s)

| data | fit |
|---|---|
| mnist | 2.64 |
| fashion | 3.39 |


#### Update: k-NN recall@15 (tie-aware) after adding the 10k test rows

| data | old rows: updated | old rows: scratch | new rows: updated | new rows: scratch |
|---|---|---|---|---|
| mnist | 0.9903 | 0.9895 | 0.9962 | 0.9889 |
| fashion | 0.9695 | 0.9622 | 0.9965 | 0.9685 |


#### Update (10k rows): labels_ stability on existing rows, agreement with refits, ARI with true labels, median drift of existing rows (in median embedding NN distances)

| data | optimize | stability | agreement with refit | vs truth | drift |
|---|---|---|---|---|---|
| mnist | new | 0.982 ± 0.001 | 0.934 ± 0.001 | 0.899 ± 0.001 | 0.00 ± 0.00 |
| mnist | all | 0.974 ± 0.001 | 0.945 ± 0.001 | 0.908 ± 0.003 | 0.98 ± 0.00 |
| mnist | all (initial_alpha=0.05) | 0.965 ± 0.000 | 0.945 ± 0.001 | 0.916 ± 0.002 | 2.48 ± 0.00 |
| mnist | all (n_epochs=5) | 0.983 ± 0.000 | 0.939 ± 0.000 | 0.909 ± 0.002 | 0.31 ± 0.00 |
| mnist | refit on all rows | 0.940 ± 0.001 | 0.937 ± 0.000 | 0.893 ± 0.001 |  |
| fashion | new | 0.641 ± 0.000 | 0.604 ± 0.000 | 0.331 ± 0.000 | 0.00 ± 0.00 |
| fashion | all | 0.780 ± 0.133 | 0.570 ± 0.065 | 0.385 ± 0.016 | 1.25 ± 0.00 |
| fashion | all (initial_alpha=0.05) | 0.561 ± 0.051 | 0.621 ± 0.003 | 0.367 ± 0.005 | 3.36 ± 0.01 |
| fashion | all (n_epochs=5) | 0.864 ± 0.003 | 0.479 ± 0.001 | 0.384 ± 0.001 | 0.39 ± 0.00 |
| fashion | refit on all rows | 0.482 ± 0.009 | 0.581 ± 0.000 | 0.340 ± 0.012 |  |


#### Moving window (60k rows; each step expires the oldest 5k and adds 5k): update vs refitting the window

| data | step | update (s) | refit (s) | k-NN recall: updated | k-NN recall: scratch | stability: update | stability: refit | vs truth: update | vs truth: refit |
|---|---|---|---|---|---|---|---|---|---|
| mnist | 1 | 1.48 | 1.80 | 0.9896 | 0.9861 | 0.980 | 0.925 | 0.895 | 0.887 |
| mnist | 2 | 1.33 | 2.00 | 0.9907 | 0.9860 | 0.989 | 0.856 | 0.899 | 0.836 |
| fashion | 1 | 1.52 | 1.78 | 0.9816 | 0.9682 | 0.497 | 0.423 | 0.322 | 0.314 |
| fashion | 2 | 1.38 | 1.83 | 0.9845 | 0.9660 | 0.755 | 0.614 | 0.332 | 0.358 |

