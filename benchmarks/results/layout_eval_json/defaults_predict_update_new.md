numba threads: 12, seeds: 2
mnist: train (60000, 784) float32, test (10000, 784)
fashion: train (60000, 784) float32, test (10000, 784)

#### Predict: per layer; 'vs refit' is ARI with the test rows' labels from fits on all 70k rows

| data | layer | clusters | train noise | vote: vs refit | vote: vs truth | vote: noise | embedding: vs refit | embedding: vs truth | embedding: noise | refit vs refit (test rows) | refit layer clusters | train vs truth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mnist | 0 | 1502 | 0.718 | 0.111 ± 0.002 | 0.000 | 0.764 | 0.145 ± 0.003 | 0.000 | 0.716 | 0.168 ± 0.000 | 1683/1710 | 0.000 |
| mnist | 1 | 375 | 0.709 | 0.233 ± 0.013 | 0.002 | 0.746 | 0.276 ± 0.010 | 0.002 | 0.692 | 0.310 ± 0.000 | 281/330 | 0.001 |
| mnist | 2 | 149 | 0.686 | 0.288 ± 0.009 | 0.004 | 0.720 | 0.324 ± 0.013 | 0.005 | 0.673 | 0.350 ± 0.000 | 106/136 | 0.005 |
| mnist | 3 | 47 | 0.433 | 0.391 ± 0.014 | 0.088 | 0.479 | 0.393 ± 0.011 | 0.096 | 0.441 | 0.455 ± 0.000 | 51/44 | 0.111 |
| mnist | 4 | 21 | 0.249 | 0.313 ± 0.050 | 0.380 | 0.267 | 0.324 ± 0.045 | 0.393 | 0.250 | 0.464 ± 0.000 | 22/19 | 0.406 |
| mnist | 5 | 10 | 0.003 | 0.961 ± 0.001 | 0.924 | 0.002 | 0.950 ± 0.000 | 0.915 | 0.022 | 0.987 ± 0.000 | 10/10 | 0.940 |
| mnist | 6 | 4 | 0.099 | 0.635 ± 0.098 | 0.504 | 0.101 | 0.630 ± 0.097 | 0.503 | 0.106 | 0.667 ± 0.000 | 4/3 | 0.509 |
| fashion | 0 | 1474 | 0.708 | 0.131 ± 0.010 | 0.001 | 0.731 | 0.150 ± 0.000 | 0.001 | 0.666 | 0.191 ± 0.000 | 1715/1713 | 0.000 |
| fashion | 1 | 377 | 0.634 | 0.247 ± 0.024 | 0.004 | 0.659 | 0.279 ± 0.019 | 0.005 | 0.588 | 0.317 ± 0.000 | 396/528 | 0.003 |
| fashion | 2 | 169 | 0.543 | 0.353 ± 0.001 | 0.014 | 0.568 | 0.367 ± 0.001 | 0.014 | 0.503 | 0.409 ± 0.000 | 165/175 | 0.012 |
| fashion | 3 | 81 | 0.405 | 0.352 ± 0.017 | 0.036 | 0.422 | 0.364 ± 0.027 | 0.041 | 0.375 | 0.423 ± 0.000 | 68/88 | 0.038 |
| fashion | 4 | 39 | 0.248 | 0.420 ± 0.003 | 0.175 | 0.258 | 0.426 ± 0.007 | 0.181 | 0.238 | 0.511 ± 0.000 | 32/41 | 0.179 |
| fashion | 5 | 12 | 0.204 | 0.552 ± 0.015 | 0.333 | 0.213 | 0.553 ± 0.014 | 0.326 | 0.218 | 0.627 ± 0.000 | 15/11 | 0.341 |


#### Predict: timings

| data | prepare_prediction (s) | 10k vote (s) | 10k embedding (s) | single predict (ms) | labels_ layer |
|---|---|---|---|---|---|
| mnist | 0.27 | 0.09 | 0.12 | 0.04 | 5 |
| fashion | 0.28 | 0.12 | 0.15 | 0.04 | 5 |


#### Update: cost per stage (s)

| data | new rows | k-NN | fuzzy graph | embedding | recluster | index refresh | total (excl. refresh) |
|---|---|---|---|---|---|---|---|
| mnist | 100 | 0.09 | 0.10 | 0.00 | 1.00 | 0.20 | 1.22 |
| mnist | 1000 | 0.10 | 0.08 | 0.00 | 0.98 | 0.21 | 1.22 |
| mnist | 10000 | 0.31 | 0.09 | 0.00 | 1.38 | 0.43 | 1.96 |
| fashion | 100 | 0.06 | 0.07 | 0.00 | 1.05 | 0.21 | 1.22 |
| fashion | 1000 | 0.14 | 0.08 | 0.00 | 0.90 | 0.23 | 1.20 |
| fashion | 10000 | 0.43 | 0.09 | 0.00 | 1.15 | 0.22 | 1.99 |


#### Refit on all 70k rows (s)

| data | fit |
|---|---|
| mnist | 3.72 |
| fashion | 3.16 |


#### Update: k-NN recall@15 (tie-aware) after adding the 10k test rows

| data | old rows: updated | old rows: scratch | new rows: updated | new rows: scratch |
|---|---|---|---|---|
| mnist | 0.9903 | 0.9895 | 0.9962 | 0.9889 |
| fashion | 0.9695 | 0.9622 | 0.9965 | 0.9685 |


#### Update (10k rows): labels_ stability on existing rows, agreement with refits, ARI with true labels, median drift of existing rows (in median embedding NN distances)

| data | optimize | stability | agreement with refit | vs truth | drift |
|---|---|---|---|---|---|
| mnist | new | 0.998 ± 0.000 | 0.976 ± 0.000 | 0.936 ± 0.000 | 0.00 ± 0.00 |
| mnist | all | 0.997 ± 0.000 | 0.982 ± 0.000 | 0.939 ± 0.000 | 3.87 ± 0.01 |
| mnist | all (initial_alpha=0.05) | 0.994 ± 0.001 | 0.985 ± 0.000 | 0.941 ± 0.000 | 5.86 ± 0.00 |
| mnist | all (n_epochs=5) | 0.997 ± 0.000 | 0.977 ± 0.000 | 0.936 ± 0.000 | 1.09 ± 0.00 |
| mnist | refit on all rows | 0.983 ± 0.000 | 0.987 ± 0.000 | 0.941 ± 0.001 |  |
| fashion | new | 0.749 ± 0.000 | 0.657 ± 0.000 | 0.403 ± 0.000 | 0.00 ± 0.00 |
| fashion | all | 0.617 ± 0.000 | 0.694 ± 0.001 | 0.436 ± 0.000 | 4.89 ± 0.01 |
| fashion | all (initial_alpha=0.05) | 0.590 ± 0.029 | 0.659 ± 0.029 | 0.425 ± 0.008 | 7.12 ± 0.01 |
| fashion | all (n_epochs=5) | 0.674 ± 0.074 | 0.622 ± 0.010 | 0.377 ± 0.001 | 1.45 ± 0.00 |
| fashion | refit on all rows | 0.571 ± 0.015 | 0.642 ± 0.000 | 0.415 ± 0.018 |  |

