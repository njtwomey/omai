# Before and after: the efficiency work of 2026-12

The same workloads against two trees of the engine, one fresh node process per tree per sample, alternating before and after.
Written by `scripts/perf/compare.ts` (the command and the method are at the top of that file); do not edit the tables by hand.

- Date: 2026-12-05
- Before: `463bae601` (docs/aifn: review of the ml-concepts engine gaps (what the engine needs, what the site composes, ...); the engine source last changed at `1b47a0311`
- After: `21fdfc1b4` (scripts/perf: five workloads declare why their result differs (the pairwise order of the tensor ...); the engine source last changed at `3fd91f3aa`
- Machine: Apple M1 Pro, 10 cores, 16 GB; darwin 24.6.0 (arm64), node v24.22.1
- Load average (1, 5 and 15 minutes) when the run started: 8.17, 8.4, 8.43; when it ended: 7.66, 8.08, 8.67; the 1-minute figure when each workload started: 6.86 to 20.74
- Samples: 9 measured pairs per workload after one discarded pair (a workload measured more often says so); a figure is the median of the samples, in brackets the smallest and largest; the gain is the median before over the median after.
- Timings carry about 20 to 30% noise on a shared machine (other agents and the owner were using it). A gain is marked as within the noise when the interquartile ranges of the two sets of samples overlap. Read gains below about 1.3x as no change.
- A workload is a call of a few milliseconds to a few hundred; an inner repeat is named in its description (x 200). Only APIs present in both trees are used.
- Result: the hash of the first call's result in each tree. Where it differs the size of the difference is read from a sketch of the output numbers; differences that were decided (last-bit changes) carry their reason, any other difference is marked.

Measured 144 of 145 workloads; geometric mean of the gains 6.25x (all workloads count the same, so it says little about any one program).

## The biggest gains

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `splines/cubic-spline-1024` cubicSpline on 1,024 knots, built and evaluated at 1,024 points | 3.54 s (3.28 s to 3.89 s) | 595.5 us (576.6 us to 616.1 us) | **5947x** | differs, decided: banded solve (last bits); largest difference 2e-19 of the largest entry |
| `special/gauss-hermite-64` gaussHermite(64) nodes and weights, x 100 | 135.4 ms (132.3 ms to 140.3 ms) | 96.5 us (88.0 us to 115.3 us) | **1403x** | same |
| `interpolation/interp1d-cubic` interp1d with kind cubic on 300 knots, built and evaluated at 300 points | 126.8 ms (111.7 ms to 132.4 ms) | 157.4 us (154.8 us to 161.2 us) | **805x** | differs, decided: the spline kinds fit one spline (last bits); largest difference 2e-18 of the largest entry |
| `signal/bpe-tokenize-long-word` bpeTokenize of one word of 3,000 characters with a model of 300 tokens trained on short words, x 5 | 1.67 s (1.65 s to 1.73 s) | 7.19 ms (6.87 ms to 7.76 ms) | **232x** | same |
| `interpolation/make-interp-spline` makeInterpSpline of 300 points, evaluated at 300 points | 28.4 ms (26.5 ms to 32.7 ms) | 149.0 us (145.4 us to 156.6 us) | **191x** | same |
| `models/agglomerative-ward-1000` agglomerativeClustering with ward linkage into 4 clusters, n = 1,000 points in the plane | 5.23 s (5.07 s to 5.42 s) | 36.1 ms (34.7 ms to 39.9 ms) | **145x** | same |
| `interpolation/interp-1000` interp of 1,000 queries on 1,000 knots, x 5 | 49.7 ms (48.4 ms to 51.4 ms) | 359.6 us (335.5 us to 368.8 us) | **138x** | same |
| `interpolation/regular-grid` regularGridInterpolator on a 100 x 100 grid, 1,000 queries, x 10 | 154.8 ms (144.5 ms to 163.3 ms) | 1.24 ms (1.19 ms to 1.28 ms) | **125x** | same |
| `linalg/sylvester-30` solveSylvester for 30 x 30 matrices | 331.3 ms (324.0 ms to 344.2 ms) | 2.76 ms (2.67 ms to 2.85 ms) | **120x** | differs, decided: Bartels-Stewart instead of the Kronecker system (last bits); largest difference 2e-13 of the largest entry |
| `tensor/topk-1e5` topk (k = 10) of a vector of 1e5, x 5 | 188.4 ms (182.9 ms to 192.3 ms) | 1.85 ms (1.80 ms to 1.89 ms) | **102x** | same |
| `signal/medfilt-101` medfilt with a window of 101 on 20,000 samples | 285.7 ms (281.1 ms to 292.0 ms) | 3.22 ms (3.09 ms to 3.31 ms) | **89x** | same |
| `measures/concordance-8000` concordanceIndex of 8,000 survival times with censoring and a noisy risk score | 205.6 ms (201.6 ms to 212.4 ms) | 2.65 ms (2.29 ms to 2.75 ms) | **77x** | same |

## Slower or unchanged

Workloads whose gain is below 1.1x. A gain below 1 that is not marked as within the noise would be a slowdown.

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `tensor/matmul-batched-3x3` matmul of 1,000 batched 3 x 3 matrices with 3 x 1 vectors, x 20 (the small-batch path) | 489.7 us (473.5 us to 501.2 us) | 576.5 us (566.9 us to 597.2 us) | 0.85x slower | same |
| `tensor/add-1e5` add of two vectors of 1e5, x 50 | 9.14 ms (8.71 ms to 9.43 ms) | 9.12 ms (8.65 ms to 9.43 ms) | 1.00x (within the noise) | same |
| `tensor/logsumexp` logsumexp over the rows of a 1000 x 100 matrix, x 10 | 7.94 ms (7.81 ms to 8.08 ms) | 8.06 ms (7.66 ms to 8.29 ms) | 0.98x slower | differs, decided: the row sums of 100 values add in the pairwise order of the tensor sums (last bits); largest difference 2e-18 of the largest entry |
| `linalg/sylvester-5` solveSylvester for 5 x 5 matrices, x 100 (the size where the new route was reported slower) | 2.85 ms (2.78 ms to 2.90 ms) | 3.34 ms (3.27 ms to 3.39 ms) | 0.85x slower | differs, decided: Bartels-Stewart instead of the Kronecker system (last bits); largest difference 1e-14 of the largest entry |
| `random/normal-1e6` normal draws, 1e6 values | 53.8 ms (53.0 ms to 56.4 ms) | 49.1 ms (48.6 ms to 51.8 ms) | **1.10x** | same |
| `reductions/sum-columns-1000x1000` sum down the columns (axis 0, which stays in order) of a 1000 x 1000 matrix, x 5 | 5.35 ms (5.23 ms to 5.46 ms) | 5.17 ms (5.08 ms to 5.33 ms) | **1.04x** | same |
| `nn/silu-forward` silu of 8 x 16 x 32 x 32, forward, x 5 | 11.6 ms (11.5 ms to 12.3 ms) | 10.6 ms (10.6 ms to 10.7 ms) | **1.09x** | same |

## Results that changed

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `tensor/softmax-1e5` softmax over the rows of a 1000 x 100 matrix, x 10 | 13.6 ms (13.4 ms to 13.9 ms) | 8.71 ms (8.53 ms to 8.81 ms) | **1.56x** | differs, decided: the row sums of 100 values add in the pairwise order of the tensor sums (last bits); largest difference 2e-17 of the largest entry |
| `tensor/logsumexp` logsumexp over the rows of a 1000 x 100 matrix, x 10 | 7.94 ms (7.81 ms to 8.08 ms) | 8.06 ms (7.66 ms to 8.29 ms) | 0.98x slower | differs, decided: the row sums of 100 values add in the pairwise order of the tensor sums (last bits); largest difference 2e-18 of the largest entry |
| `autodiff/mlp-step` loss and gradient of an 8-32-32-1 network on 64 rows, x 50 | 25.5 ms (25.0 ms to 26.1 ms) | 11.1 ms (10.7 ms to 11.4 ms) | **2.30x** | differs, decided: the mean of the 64 squared errors adds in the pairwise order of the tensor sums (last bits); largest difference 2e-18 of the largest entry |
| `autodiff/logistic-grad` gradient of the logistic loss, 300 rows and 6 features, x 100 | 6.92 ms (6.64 ms to 7.18 ms) | 2.30 ms (2.28 ms to 2.49 ms) | **3.01x** | differs, decided: the softplus gradient is the sigmoid now (last bits); largest difference 1e-16 of the largest entry |
| `autodiff/hessian-6d` Hessian of the logistic loss, 300 rows and 6 features, x 50 | 36.7 ms (35.1 ms to 38.3 ms) | 4.65 ms (4.58 ms to 5.10 ms) | **7.89x** | differs, decided: the softplus gradient is the sigmoid now (last bits); largest difference 1e-16 of the largest entry |
| `autodiff/hessian-30d` Hessian of the logistic loss, 300 rows and 30 features, x 10 | 55.9 ms (52.5 ms to 58.5 ms) | 6.00 ms (5.69 ms to 6.32 ms) | **9.33x** | differs, decided: the softplus gradient is the sigmoid now (last bits); largest difference 4e-16 of the largest entry |
| `autodiff/grad-through-hessian` gradient of the sum of the Hessian of the logistic loss, 6 features, x 5 | 8.49 ms (8.03 ms to 8.99 ms) | 646.1 us (628.8 us to 671.9 us) | **13x** | differs, decided: gradients through a Hessian are batched, and the softplus gradient is the sigmoid (last bits); largest difference 5e-16 of the largest entry |
| `autodiff/lbfgs-rosenbrock-20` L-BFGS on the Rosenbrock function in 20 dimensions, x 3 | 13.3 ms (12.6 ms to 15.0 ms) | 10.00 ms (9.01 ms to 12.4 ms) | **1.33x** | differs, decided: the 19 terms of the objective add in the pairwise order of the tensor sums, and L-BFGS follows the last bits to a stopping point 6e-9 away; largest difference 6e-9 of the largest entry |
| `autodiff/newton-logistic` Newton on a ridge logistic regression, 300 rows and 6 features, x 5 | 15.2 ms (14.9 ms to 16.6 ms) | 2.95 ms (2.84 ms to 3.28 ms) | **5.14x** | differs, decided: the Hessian is batched and the softplus gradient is the sigmoid (last bits); largest difference 3e-16 of the largest entry |
| `linalg/svd-500x50` svd of a 500 x 50 matrix, x 2 | 39.0 ms (38.8 ms to 39.5 ms) | 14.7 ms (14.5 ms to 16.7 ms) | **2.65x** | differs, decided: the tall SVD reduces by QR first (last bits); largest difference 6e-16 of the largest entry |
| `linalg/inv-150` inv of a 150 x 150 matrix, x 3 | 24.8 ms (24.3 ms to 25.1 ms) | 13.7 ms (13.6 ms to 14.2 ms) | **1.81x** | differs, decided: the forward inverse is formed from the LU factors, as LAPACK getri (last bits); largest difference 3e-16 of the largest entry |
| `linalg/sylvester-30` solveSylvester for 30 x 30 matrices | 331.3 ms (324.0 ms to 344.2 ms) | 2.76 ms (2.67 ms to 2.85 ms) | **120x** | differs, decided: Bartels-Stewart instead of the Kronecker system (last bits); largest difference 2e-13 of the largest entry |
| `linalg/sylvester-5` solveSylvester for 5 x 5 matrices, x 100 (the size where the new route was reported slower) | 2.85 ms (2.78 ms to 2.90 ms) | 3.34 ms (3.27 ms to 3.39 ms) | 0.85x slower | differs, decided: Bartels-Stewart instead of the Kronecker system (last bits); largest difference 1e-14 of the largest entry |
| `interpolation/interp1d-cubic` interp1d with kind cubic on 300 knots, built and evaluated at 300 points | 126.8 ms (111.7 ms to 132.4 ms) | 157.4 us (154.8 us to 161.2 us) | **805x** | differs, decided: the spline kinds fit one spline (last bits); largest difference 2e-18 of the largest entry |
| `fft/real-1000` rfft of real input of length 1,000, x 200 | 37.8 ms (37.0 ms to 39.5 ms) | 1.76 ms (1.71 ms to 1.84 ms) | **22x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 2e-16 of the largest entry |
| `fft/complex-1000` fft of complex input of length 1,000, x 200 | 36.8 ms (35.8 ms to 37.2 ms) | 3.58 ms (3.55 ms to 3.82 ms) | **10x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 1e-16 of the largest entry |
| `fft/real-1024` rfft of real input of length 1,024, x 196 | 8.42 ms (8.13 ms to 8.64 ms) | 1.90 ms (1.89 ms to 2.06 ms) | **4.43x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 7e-17 of the largest entry |
| `fft/complex-1024` fft of complex input of length 1,024, x 196 | 6.22 ms (6.07 ms to 6.28 ms) | 3.06 ms (2.95 ms to 3.10 ms) | **2.04x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 5e-17 of the largest entry |
| `fft/real-4096` rfft of real input of length 4,096, x 49 | 7.38 ms (7.21 ms to 7.60 ms) | 2.01 ms (1.96 ms to 2.03 ms) | **3.67x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 5e-17 of the largest entry |
| `fft/complex-4096` fft of complex input of length 4,096, x 49 | 6.10 ms (5.96 ms to 6.26 ms) | 3.13 ms (3.02 ms to 3.44 ms) | **1.95x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 3e-17 of the largest entry |
| `fft/real-10000` rfft of real input of length 10,000, x 20 | 73.3 ms (70.3 ms to 78.1 ms) | 2.26 ms (2.23 ms to 2.38 ms) | **32x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 6e-17 of the largest entry |
| `fft/complex-10000` fft of complex input of length 10,000, x 20 | 71.0 ms (69.2 ms to 73.7 ms) | 3.73 ms (3.68 ms to 3.79 ms) | **19x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 9e-16 of the largest entry |
| `special/erf-1e5` erf of 1e5 values, x 2 | 47.4 ms (46.7 ms to 48.6 ms) | 4.92 ms (4.80 ms to 5.07 ms) | **9.65x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 8e-16 of the largest entry |
| `special/ndtr-1e5` ndtr of 1e5 values, x 2 | 141.9 ms (139.6 ms to 143.4 ms) | 5.52 ms (5.50 ms to 5.73 ms) | **26x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 1e-15 of the largest entry |
| `special/ndtri-2e4` ndtri of 2e4 probabilities, x 2 | 112.8 ms (111.0 ms to 113.7 ms) | 4.96 ms (4.86 ms to 5.06 ms) | **23x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 2e-15 of the largest entry |
| `special/normal-expectation` normalExpectation of x^2 and sin x by 20-point rules at 1,000 means and scales, x 200 | 13.8 ms (13.3 ms to 14.7 ms) | 1.02 ms (848.8 us to 1.15 ms) | **13x** | differs, decided: the 20 weighted nodes add in the pairwise order of the tensor sums (last bits); largest difference 1e-16 of the largest entry |
| `learners/group-lasso` group lasso over 20 penalties, n = 100, d = 12, 4 groups | 10.8 ms (10.1 ms to 11.5 ms) | 5.03 ms (4.52 ms to 5.29 ms) | **2.15x** | differs, decided: solves on the Gram form (iterates differ in the last bits); largest difference 7e-17 of the largest entry |
| `learners/enet-path` four elastic-net paths of 100 penalties, 442 x 10 (l1 ratios 1, 0.7, 0.5, 0.1) | 172.7 ms (168.6 ms to 197.1 ms) | 4.52 ms (4.18 ms to 5.31 ms) | **38x** | differs, decided: solves on the Gram matrix (last bits); largest difference 1e-17 of the largest entry |
| `splines/cubic-spline-1024` cubicSpline on 1,024 knots, built and evaluated at 1,024 points | 3.54 s (3.28 s to 3.89 s) | 595.5 us (576.6 us to 616.1 us) | **5947x** | differs, decided: banded solve (last bits); largest difference 2e-19 of the largest entry |
| `splines/vmd` variational mode decomposition with 3 modes of a signal of 1,000 samples | 33.9 ms (33.4 ms to 34.9 ms) | 5.24 ms (5.07 ms to 6.30 ms) | **6.46x** | differs, decided: the FFT is mixed-radix now (last bits); largest difference 1e-18 of the largest entry |
| `reductions/sum-1e6` sum of a vector of 1e6, x 5 | 5.18 ms (5.04 ms to 6.30 ms) | 2.63 ms (2.52 ms to 4.30 ms) | **1.97x** | differs, decided: blocked pairwise summation along a contiguous axis (last bits); largest difference 3e-14 of the largest entry |
| `reductions/mean-1e6` mean of a vector of 1e6, x 5 | 5.11 ms (5.07 ms to 5.47 ms) | 2.58 ms (2.53 ms to 2.65 ms) | **1.98x** | differs, decided: blocked pairwise summation along a contiguous axis (last bits); largest difference 3e-14 of the largest entry |
| `reductions/variance-1e6` variance of a vector of 1e6, x 5 | 31.9 ms (30.9 ms to 33.2 ms) | 24.8 ms (24.6 ms to 26.5 ms) | **1.29x** | differs, decided: blocked pairwise summation along a contiguous axis (last bits); largest difference 2e-14 of the largest entry |
| `reductions/sum-rows-1000x1000` sum over the rows (the contiguous axis) of a 1000 x 1000 matrix, x 5 | 5.19 ms (5.15 ms to 5.41 ms) | 2.51 ms (2.47 ms to 2.56 ms) | **2.07x** | differs, decided: blocked pairwise summation along a contiguous axis (last bits); largest difference 2e-16 of the largest entry |
| `nn/avg-pool-global-forward` avgPool over the whole 32 x 32 map (one window of 1,024 values a channel) of 8 x 16 x 32 x 32, forward, x 20 | 10.6 ms (9.06 ms to 15.0 ms) | 9.15 ms (8.19 ms to 12.2 ms) | 1.16x (within the noise) | differs, decided: a window of eight values or more along a contiguous axis adds in the pairwise order (last bits); largest difference 8e-18 of the largest entry |
| `nn/layer-norm-forward` layerNorm over the last two axes (32 x 32, with scale and shift) of 8 x 16 x 32 x 32, forward, x 5 | 10.4 ms (10.3 ms to 11.0 ms) | 4.08 ms (3.92 ms to 4.20 ms) | **2.56x** | differs, decided: the row statistics add in the pairwise order of the tensor sums (last bits); largest difference 3e-16 of the largest entry |
| `nn/layer-norm-gradient` layerNorm over the last two axes (32 x 32, with scale and shift) of 8 x 16 x 32 x 32, forward and gradient, x 2 | 15.3 ms (14.9 ms to 16.3 ms) | 7.29 ms (7.07 ms to 7.81 ms) | **2.10x** | differs, decided: the row statistics add in the pairwise order of the tensor sums (last bits); fused backward pass (input gradient within 3e-16 of the largest entry); largest difference 8e-16 of the largest entry |
| `nn/batch-norm-gradient` batchNorm (training, with scale and shift) of 8 x 16 x 32 x 32, forward and gradient, x 3 | 33.6 ms (32.2 ms to 36.7 ms) | 5.93 ms (5.72 ms to 6.90 ms) | **5.67x** | differs, decided: fused backward pass (input gradient within 3e-16 of the largest entry); largest difference 2e-16 of the largest entry |
| `nn/group-norm-forward` groupNorm with 4 groups (with scale and shift) of 8 x 16 x 32 x 32, forward, x 8 | 16.0 ms (15.8 ms to 16.5 ms) | 4.98 ms (4.89 ms to 5.41 ms) | **3.21x** | differs, decided: the row statistics add in the pairwise order of the tensor sums (last bits); largest difference 6e-16 of the largest entry |
| `nn/group-norm-gradient` groupNorm with 4 groups (with scale and shift) of 8 x 16 x 32 x 32, forward and gradient, x 3 | 25.1 ms (24.1 ms to 25.6 ms) | 9.38 ms (9.16 ms to 9.87 ms) | **2.67x** | differs, decided: the row statistics add in the pairwise order of the tensor sums (last bits); fused backward pass (input gradient within 3e-16 of the largest entry); largest difference 9e-16 of the largest entry |
| `nn/silu-gradient` silu of 8 x 16 x 32 x 32, forward and gradient, x 2 | 13.6 ms (13.2 ms to 15.9 ms) | 10.6 ms (10.4 ms to 10.8 ms) | **1.27x** | differs, decided: fused backward pass (input gradient within 3e-16 of the largest entry); largest difference 2e-16 of the largest entry |
| `nn/gelu-forward` gelu (the erf form) of 8 x 16 x 32 x 32, forward, x 3 | 31.7 ms (31.0 ms to 113.6 ms) | 6.06 ms (5.91 ms to 9.57 ms) | **5.24x** | differs, decided: FDLIBM rational forms of erf (last bits); largest difference 2e-16 of the largest entry |
| `nn/gelu-gradient` gelu (the erf form) of 8 x 16 x 32 x 32, forward and gradient, x 2 | 30.2 ms (28.6 ms to 31.2 ms) | 9.58 ms (9.09 ms to 9.94 ms) | **3.16x** | differs, decided: FDLIBM rational forms of erf (last bits); fused backward pass (input gradient within 3e-16 of the largest entry); largest difference 1e-16 of the largest entry |
| `nn/elu-gradient` elu of 8 x 16 x 32 x 32, forward and gradient, x 2 | 20.8 ms (20.0 ms to 22.8 ms) | 7.82 ms (7.63 ms to 8.23 ms) | **2.66x** | differs, decided: fused backward pass (input gradient within 3e-16 of the largest entry); largest difference 5e-17 of the largest entry |
| `nn/lstm-200-gradient` LSTM over 200 steps (batch 8, input 16, hidden 32), forward and gradient | 253.9 ms (215.7 ms to 409.2 ms) | 28.7 ms (27.5 ms to 50.5 ms) | **8.84x** | differs, decided: fused cell: the hidden-weight gradient moves in the last bits (3.4e-16 of the largest entry); largest difference 4e-17 of the largest entry |
| `nn/gru-200-gradient` GRU over 200 steps (batch 8, input 16, hidden 32), forward and gradient | 181.9 ms (178.5 ms to 191.6 ms) | 22.2 ms (21.3 ms to 23.6 ms) | **8.20x** | differs, decided: fused cell: the hidden-weight gradient moves in the last bits (3.4e-16 of the largest entry); largest difference 2e-16 of the largest entry |
| `models/gam-two-smooths` gam with two cubic regression smooths (k = 10), n = 500, REML: fit and predict | 22.7 ms (21.5 ms to 30.0 ms) | 9.99 ms (9.56 ms to 10.9 ms) | **2.27x** | differs, decided: the tensor sums add in the pairwise order (last bits); largest difference 9e-19 of the largest entry |
| `models/gam-tensor-smooth` gam with a tensor smooth te(x0, x1) (5 x 5 basis), n = 500, REML: fit and predict | 45.3 ms (44.0 ms to 47.2 ms) | 16.7 ms (16.4 ms to 17.5 ms) | **2.71x** | differs, decided: the tensor sums add in the pairwise order (last bits); largest difference 2e-18 of the largest entry |
| `models/rvm-200` relevanceVectorMachine with the default kernel, n = 200 on a noisy curve, 40 updates: fit and predict | 2.58 s (2.55 s to 2.66 s) | 409.9 ms (285.5 ms to 419.2 ms) | **6.29x** | differs, decided: the posterior covariance from the Cholesky inverse of the precision (last bits); largest difference 5e-15 of the largest entry |
| `models/nnls-500x50` nnls on a 500 x 50 matrix with a sparse non-negative solution | 83.0 ms (81.4 ms to 84.2 ms) | 5.31 ms (5.15 ms to 7.06 ms) | **16x** | differs, decided: each active-set step solves by a Cholesky factor, not an SVD (agreement 1.8e-13); largest difference 3e-17 of the largest entry |
| `signal/cwt-2000` cwt with the Morlet wavelet at 20 scales (3 to 60) of a signal of 2,000 samples | 24.3 ms (24.0 ms to 25.0 ms) | 7.41 ms (6.93 ms to 7.89 ms) | **3.28x** | differs, decided: the convolution of a scale of 100 samples or more is by the FFT (last bits); largest difference 2e-14 of the largest entry |
| `signal/moving-average-500` movingAverage with a window of 500 on 32,768 samples, x 20 | 328.3 ms (326.0 ms to 331.7 ms) | 6.41 ms (6.03 ms to 7.01 ms) | **51x** | differs, decided: windows of 16 samples and more are summed by a running sum (last bits); largest difference 3e-15 of the largest entry |
| `signal/time-series-features-3000` timeSeriesFeatures of a series of 3,000 samples (the efficient set) | 124.8 ms (117.8 ms to 130.0 ms) | 12.9 ms (12.6 ms to 14.4 ms) | **9.64x** | differs, decided: the tensor sums add in the pairwise order (last bits); largest difference 6e-20 of the largest entry |
| `vision/block-matching-128` blockMatching on a 128 x 128 stereo pair (window 9, 16 disparities) | 241.4 ms (182.8 ms to 252.8 ms) | 6.67 ms (6.49 ms to 7.02 ms) | **36x** | differs, decided: window sums by running sums with a bounded drift (last bits); largest difference 4e-16 of the largest entry |
| `vision/non-local-means-128` nonLocalMeans of a 128 x 128 image (patch 7, search radius 6, h 0.3) | 1.41 s (1.40 s to 1.42 s) | 60.9 ms (59.4 ms to 93.9 ms) | **23x** | differs, decided: patch distances by running sums (last bits, about 1e-12 relative at most); largest difference 8e-16 of the largest entry |

## Not measured

- `sessions/trueskill-through-time-1000` cannot run in the before tree (M.trueskillThroughTime is not a function); in the after tree it takes 201.0 ms (197.5 ms to 250.6 ms)

## Notes

<!-- notes:start -->
**Reading the table.** The workloads are small (a few milliseconds to a few hundred a call; the slowest before the work took five seconds), so the gains are those at that size. Where the complexity of the work changed (the cubic spline and the interpolators' dense weights, Sylvester by the Kronecker system, `gaussHermite` rebuilt on every call, agglomerative clustering, the Datalog and Prolog resolution, the BPE tokenizer) the gain grows with the size: a 1,024-knot spline took 3.5 s before and 0.6 ms now. Of the 144 measured workloads the median gain is 3.87x and the geometric mean 6.25x; 109 gained 2x or more, 44 gained 10x or more and 10 gained 100x or more.

**Slower.** Two small-size cases, both named in their agents' reports:

- `tensor/matmul-batched-3x3` (1,000 products of 3 x 3 by 3 x 1) is 0.85x. The register-blocked product (`a73c1fc47`, agent matmul) is slow for products with fewer than four rows or columns; `eca88654c` (tensorfollow) gave small products their own loops and recovered most of it, and about 10 to 15% remains against the loop before the blocking. Open follow-up: a small-batch path.
- `linalg/sylvester-5` (5 x 5) is 0.85x: Bartels-Stewart (`e9afa29a1`, agent matrixeq) pays two Schur decompositions, which the Kronecker system did not at n = 5; it wins well before n = 30 (120x there).

A third showed in the first run of this table and is fixed: the control `reductions/sum-columns-1000x1000` (column sums stay in order, so it should not have moved) was 0.87x, because the block loop of `reduceLanes64` indexed its accumulators as `acc[o * inner + k]`, which keeps a bounds check the old loop did not have. `3fd91f3aa` indexes them from a view that starts at 0; the control is 1.04x and the result is bit-identical.

**Flat or small.** `tensor/add-1e5` (1.00x) and `tensor/logsumexp` (0.98x) are one pass over the data in both trees. `random/normal-1e6` (1.1x) and `random/uniform-1e6` (1.24x) are the Box-Muller transform and the counter-based generator. `sessions/toy-session` (1.16x) is the counting step itself. `reductions/variance-1e6` (1.29x), `nn/silu-forward` (1.09x), `nn/avg-pool-2x2-forward` (1.24x), `nn/avg-pool-global-forward` (1.16x), `nn/silu-gradient` (1.27x) and `autodiff/vmap-grad` (1.28x) gained little: they are memory bound, or their time is in the elementwise kernels that the programme already had.

**Results that changed.** 89 results are bit-identical and 55 differ, all by decided last-bit changes (each row says which); none differs that was not decided. The largest differences are `linalg/sylvester-30` (2e-13 of the largest entry, Bartels-Stewart against the Kronecker system), `autodiff/lbfgs-rosenbrock-20` (6e-9: the objective's sums add in the pairwise order and the optimiser follows the last bits to a stopping point that far away), the sums of 1e6 values (3e-14, the blocked pairwise order of numpy, which is the more accurate of the two; `docs/perf/pairwise-summation.md`), `nnls` (1.8e-13) and `nonLocalMeans` (about 1e-12 relative); the rest are 1e-15 or less. The distances and neighbours, the trees, forests, boosting and k-means, the linear programs, the solves and factorisations other than the SVD and the inverse, the support vector machines, agglomerative and spectral clustering, the Prolog and Datalog runs, the dynamics workloads, the survival and coding workloads, the sessions and the EP runs are bit-identical.

**Not measured.** `sessions/trueskill-through-time-1000` needs `trueskillThroughTime`, which the older tree does not have; it is timed in the newer tree only (about 211 ms for 4 sweeps over 1,000 matches). `sessions/ep-sweep-10000` is the closest pair: a factor-granularity sweep over a chain of 10,000 factors, 12x.

**Three workloads are not what their names say.** `models/spectral-300` moves its points by `call * 1e-9` on every call after the first: the newer tree keeps the last four spectral embeddings by the values of the rows, and a repeated fit of the same points costs 2 ms against 146 ms cold, a gain no program has; the first call, which is the one hashed, is unshifted, so the 15x is the cold figure. `models/rvm-200` runs 40 updates (`maxIter: 40`; with the default 300 the fit takes 19 s before and 2.8 s now, 6.8x). `dynamics/chaos-game-4000` runs 4,000 steps of one point each, so that the number of steps is the size of the cloud.

**The machine and the method.** The machine was not quiet: the 1-minute load average when each workload started ran from 7 to 21 on a 10-core machine, with a long-running Python job of the owner's using about three cores through the whole run, other sessions at work, and the harness niced. Samples are medians of nine (or more where the row says so) fresh processes alternating before and after; rows marked within the noise have overlapping interquartile ranges, and a gain below about 1.3x is no change. A first version of the harness forced a full collection between the warm-up and the timed calls; that threw away the optimised code and made the next call of some old kernels up to ten times slower (`linalg/eigh-300` showed 15x instead of 3.3x), so the harness no longer collects and every figure here was measured without it. The harness keeps one json per pair of trees: a commit of the engine between two groups starts a new file, so a re-measurement after a change is a run of every group.
<!-- notes:end -->

## tensor

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `tensor/matmul-64` matmul of two 64 x 64 matrices, x 100 | 27.7 ms (27.3 ms to 28.3 ms) | 8.95 ms (8.90 ms to 9.15 ms) | **3.10x** | same |
| `tensor/matmul-256` matmul of two 256 x 256 matrices | 20.5 ms (20.3 ms to 21.3 ms) | 5.73 ms (5.52 ms to 5.77 ms) | **3.59x** | same |
| `tensor/matmul-batched-3x3` matmul of 1,000 batched 3 x 3 matrices with 3 x 1 vectors, x 20 (the small-batch path) | 489.7 us (473.5 us to 501.2 us) | 576.5 us (566.9 us to 597.2 us) | 0.85x slower | same |
| `tensor/add-1e5` add of two vectors of 1e5, x 50 | 9.14 ms (8.71 ms to 9.43 ms) | 9.12 ms (8.65 ms to 9.43 ms) | 1.00x (within the noise) | same |
| `tensor/greater-1e5` comparison greater of two vectors of 1e5, x 50 | 30.7 ms (30.5 ms to 31.2 ms) | 8.47 ms (8.32 ms to 8.67 ms) | **3.63x** | same |
| `tensor/sum-axes-0-2` sum over axes [0, 2] of a 50 x 50 x 50 tensor, x 100 | 47.6 ms (46.9 ms to 54.4 ms) | 9.75 ms (9.65 ms to 9.88 ms) | **4.88x** | same |
| `tensor/transpose-500` transpose of a 500 x 500 matrix, x 20 | 20.8 ms (19.9 ms to 24.8 ms) | 9.34 ms (9.26 ms to 9.80 ms) | **2.23x** | same |
| `tensor/transpose-2048` transpose of a 2048 x 2048 matrix | 56.3 ms (55.1 ms to 71.1 ms) | 12.0 ms (11.2 ms to 12.8 ms) | **4.69x** | same |
| `tensor/argsort-1e5` argsort of a vector of 1e5 | 36.7 ms (35.0 ms to 36.8 ms) | 13.8 ms (13.5 ms to 16.1 ms) | **2.66x** | same |
| `tensor/topk-1e5` topk (k = 10) of a vector of 1e5, x 5 | 188.4 ms (182.9 ms to 192.3 ms) | 1.85 ms (1.80 ms to 1.89 ms) | **102x** | same |
| `tensor/cumsum-1e5` cumsum of a vector of 1e5, x 20 | 6.67 ms (6.61 ms to 6.77 ms) | 3.55 ms (3.42 ms to 3.70 ms) | **1.88x** | same |
| `tensor/softplus-1e5` softplus of a vector of 1e5, x 10 | 69.8 ms (67.7 ms to 71.6 ms) | 18.1 ms (17.9 ms to 18.4 ms) | **3.87x** | same |
| `tensor/softmax-1e5` softmax over the rows of a 1000 x 100 matrix, x 10 | 13.6 ms (13.4 ms to 13.9 ms) | 8.71 ms (8.53 ms to 8.81 ms) | **1.56x** | differs, decided: the row sums of 100 values add in the pairwise order of the tensor sums (last bits); largest difference 2e-17 of the largest entry |
| `tensor/logsumexp` logsumexp over the rows of a 1000 x 100 matrix, x 10 | 7.94 ms (7.81 ms to 8.08 ms) | 8.06 ms (7.66 ms to 8.29 ms) | 0.98x slower | differs, decided: the row sums of 100 values add in the pairwise order of the tensor sums (last bits); largest difference 2e-18 of the largest entry |
| `tensor/toRows` toRows of 4,000 numbers into 1,000 rows of 4, x 100 | 34.6 ms (34.2 ms to 35.3 ms) | 1.22 ms (1.20 ms to 1.25 ms) | **28x** | same |
| `tensor/tensor-2000x2` tensor() of a nested array of 2,000 x 2, x 50 | 5.31 ms (5.20 ms to 5.39 ms) | 978.3 us (970.1 us to 1.03 ms) | **5.43x** | same |

## autodiff

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `autodiff/grad-14-ops` gradient of a scalar function of 14 operations, x 2,000 | 19.9 ms (19.5 ms to 20.3 ms) | 15.0 ms (14.8 ms to 15.7 ms) | **1.33x** | same |
| `autodiff/grad-175-ops` gradient of a scalar function of 175 operations, x 100 | 12.6 ms (11.7 ms to 12.9 ms) | 8.61 ms (8.48 ms to 8.96 ms) | **1.46x** | same |
| `autodiff/mlp-step` loss and gradient of an 8-32-32-1 network on 64 rows, x 50 | 25.5 ms (25.0 ms to 26.1 ms) | 11.1 ms (10.7 ms to 11.4 ms) | **2.30x** | differs, decided: the mean of the 64 squared errors adds in the pairwise order of the tensor sums (last bits); largest difference 2e-18 of the largest entry |
| `autodiff/logistic-grad` gradient of the logistic loss, 300 rows and 6 features, x 100 | 6.92 ms (6.64 ms to 7.18 ms) | 2.30 ms (2.28 ms to 2.49 ms) | **3.01x** | differs, decided: the softplus gradient is the sigmoid now (last bits); largest difference 1e-16 of the largest entry |
| `autodiff/hessian-6d` Hessian of the logistic loss, 300 rows and 6 features, x 50 | 36.7 ms (35.1 ms to 38.3 ms) | 4.65 ms (4.58 ms to 5.10 ms) | **7.89x** | differs, decided: the softplus gradient is the sigmoid now (last bits); largest difference 1e-16 of the largest entry |
| `autodiff/hessian-30d` Hessian of the logistic loss, 300 rows and 30 features, x 10 | 55.9 ms (52.5 ms to 58.5 ms) | 6.00 ms (5.69 ms to 6.32 ms) | **9.33x** | differs, decided: the softplus gradient is the sigmoid now (last bits); largest difference 4e-16 of the largest entry |
| `autodiff/jacrev-20` jacrev of tanh(W x) for a 20 x 20 matrix, x 20 | 3.61 ms (3.41 ms to 4.13 ms) | 368.3 us (362.8 us to 428.6 us) | **9.81x** | same |
| `autodiff/vmap-grad` vmap of the gradient of sum tanh(W x), 256 rows of 20, x 50 | 20.2 ms (20.1 ms to 20.9 ms) | 15.7 ms (15.3 ms to 18.8 ms) | **1.28x** | same |
| `autodiff/grad-through-hessian` gradient of the sum of the Hessian of the logistic loss, 6 features, x 5 | 8.49 ms (8.03 ms to 8.99 ms) | 646.1 us (628.8 us to 671.9 us) | **13x** | differs, decided: gradients through a Hessian are batched, and the softplus gradient is the sigmoid (last bits); largest difference 5e-16 of the largest entry |
| `autodiff/lbfgs-rosenbrock-20` L-BFGS on the Rosenbrock function in 20 dimensions, x 3 | 13.3 ms (12.6 ms to 15.0 ms) | 10.00 ms (9.01 ms to 12.4 ms) | **1.33x** | differs, decided: the 19 terms of the objective add in the pairwise order of the tensor sums, and L-BFGS follows the last bits to a stopping point 6e-9 away; largest difference 6e-9 of the largest entry |
| `autodiff/newton-logistic` Newton on a ridge logistic regression, 300 rows and 6 features, x 5 | 15.2 ms (14.9 ms to 16.6 ms) | 2.95 ms (2.84 ms to 3.28 ms) | **5.14x** | differs, decided: the Hessian is batched and the softplus gradient is the sigmoid (last bits); largest difference 3e-16 of the largest entry |
| `autodiff/nuts-10d` NUTS on a 10-dimensional Gaussian with a hand-written gradient, 100 warm-up and 100 draws | 29.8 ms (27.7 ms to 31.2 ms) | 6.56 ms (5.88 ms to 8.81 ms) | **4.54x** | same |
| `autodiff/hmc-10d` HMC (10 leapfrog steps) on a 10-dimensional Gaussian with a hand-written gradient, 100 warm-up and 100 draws | 8.67 ms (7.76 ms to 9.85 ms) | 4.78 ms (4.25 ms to 5.85 ms) | **1.82x** | same |

## linalg

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `linalg/solve-400` solve with one 50 x 50 matrix and a batch of 400 right-hand sides, x 5 | 170.5 ms (162.6 ms to 177.2 ms) | 11.7 ms (11.3 ms to 12.4 ms) | **15x** | same |
| `linalg/vmap-solve-400` vmap of solve over 400 vectors with one 50 x 50 matrix, x 5 | 166.1 ms (163.4 ms to 177.5 ms) | 11.8 ms (11.7 ms to 12.1 ms) | **14x** | same |
| `linalg/choSolve` choSolve with a 100 x 100 factor and 50 right-hand sides, x 20 | 20.4 ms (20.0 ms to 21.0 ms) | 13.6 ms (13.5 ms to 14.0 ms) | **1.49x** | same |
| `linalg/cholesky-100` cholesky of a 100 x 100 matrix, x 50 | 17.8 ms (17.3 ms to 19.0 ms) | 12.6 ms (12.4 ms to 12.8 ms) | **1.41x** | same |
| `linalg/eigh-300` eigh of a 300 x 300 symmetric matrix | 254.6 ms (139.0 ms to 262.9 ms) | 80.0 ms (77.3 ms to 81.7 ms) | **3.18x** | same |
| `linalg/eigvalsh-200` eigvalsh of a 200 x 200 symmetric matrix, x 3 | 226.1 ms (110.5 ms to 229.7 ms) | 20.9 ms (20.5 ms to 21.3 ms) | **11x** | same |
| `linalg/svd-500x50` svd of a 500 x 50 matrix, x 2 | 39.0 ms (38.8 ms to 39.5 ms) | 14.7 ms (14.5 ms to 16.7 ms) | **2.65x** | differs, decided: the tall SVD reduces by QR first (last bits); largest difference 6e-16 of the largest entry |
| `linalg/qr-300x210` qr of a 300 x 210 matrix | 41.6 ms (41.3 ms to 42.2 ms) | 23.0 ms (22.6 ms to 23.5 ms) | **1.81x** | same |
| `linalg/triangular-solve-200` solveTriangular with a 200 x 200 matrix and 200 right-hand sides, x 5 | 38.4 ms (37.9 ms to 39.2 ms) | 25.4 ms (25.2 ms to 25.6 ms) | **1.51x** | same |
| `linalg/inv-150` inv of a 150 x 150 matrix, x 3 | 24.8 ms (24.3 ms to 25.1 ms) | 13.7 ms (13.6 ms to 14.2 ms) | **1.81x** | differs, decided: the forward inverse is formed from the LU factors, as LAPACK getri (last bits); largest difference 3e-16 of the largest entry |
| `linalg/sylvester-30` solveSylvester for 30 x 30 matrices | 331.3 ms (324.0 ms to 344.2 ms) | 2.76 ms (2.67 ms to 2.85 ms) | **120x** | differs, decided: Bartels-Stewart instead of the Kronecker system (last bits); largest difference 2e-13 of the largest entry |
| `linalg/sylvester-5` solveSylvester for 5 x 5 matrices, x 100 (the size where the new route was reported slower) | 2.85 ms (2.78 ms to 2.90 ms) | 3.34 ms (3.27 ms to 3.39 ms) | 0.85x slower | differs, decided: Bartels-Stewart instead of the Kronecker system (last bits); largest difference 1e-14 of the largest entry |
| `linalg/mvn-covariance-grad` gradient of the log-density of a 30-dimensional normal in its covariance, 200 points, x 5 | 6.05 ms (5.85 ms to 6.71 ms) | 3.30 ms (3.18 ms to 3.62 ms) | **1.83x** | same |

## interpolation

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `interpolation/interp-1000` interp of 1,000 queries on 1,000 knots, x 5 | 49.7 ms (48.4 ms to 51.4 ms) | 359.6 us (335.5 us to 368.8 us) | **138x** | same |
| `interpolation/interp1d-cubic` interp1d with kind cubic on 300 knots, built and evaluated at 300 points | 126.8 ms (111.7 ms to 132.4 ms) | 157.4 us (154.8 us to 161.2 us) | **805x** | differs, decided: the spline kinds fit one spline (last bits); largest difference 2e-18 of the largest entry |
| `interpolation/make-interp-spline` makeInterpSpline of 300 points, evaluated at 300 points | 28.4 ms (26.5 ms to 32.7 ms) | 149.0 us (145.4 us to 156.6 us) | **191x** | same |
| `interpolation/regular-grid` regularGridInterpolator on a 100 x 100 grid, 1,000 queries, x 10 | 154.8 ms (144.5 ms to 163.3 ms) | 1.24 ms (1.19 ms to 1.28 ms) | **125x** | same |

## fft

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `fft/real-1000` rfft of real input of length 1,000, x 200 | 37.8 ms (37.0 ms to 39.5 ms) | 1.76 ms (1.71 ms to 1.84 ms) | **22x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 2e-16 of the largest entry |
| `fft/complex-1000` fft of complex input of length 1,000, x 200 | 36.8 ms (35.8 ms to 37.2 ms) | 3.58 ms (3.55 ms to 3.82 ms) | **10x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 1e-16 of the largest entry |
| `fft/real-1024` rfft of real input of length 1,024, x 196 | 8.42 ms (8.13 ms to 8.64 ms) | 1.90 ms (1.89 ms to 2.06 ms) | **4.43x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 7e-17 of the largest entry |
| `fft/complex-1024` fft of complex input of length 1,024, x 196 | 6.22 ms (6.07 ms to 6.28 ms) | 3.06 ms (2.95 ms to 3.10 ms) | **2.04x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 5e-17 of the largest entry |
| `fft/real-4096` rfft of real input of length 4,096, x 49 | 7.38 ms (7.21 ms to 7.60 ms) | 2.01 ms (1.96 ms to 2.03 ms) | **3.67x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 5e-17 of the largest entry |
| `fft/complex-4096` fft of complex input of length 4,096, x 49 | 6.10 ms (5.96 ms to 6.26 ms) | 3.13 ms (3.02 ms to 3.44 ms) | **1.95x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 3e-17 of the largest entry |
| `fft/real-10000` rfft of real input of length 10,000, x 20 | 73.3 ms (70.3 ms to 78.1 ms) | 2.26 ms (2.23 ms to 2.38 ms) | **32x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 6e-17 of the largest entry |
| `fft/complex-10000` fft of complex input of length 10,000, x 20 | 71.0 ms (69.2 ms to 73.7 ms) | 3.73 ms (3.68 ms to 3.79 ms) | **19x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 9e-16 of the largest entry |

## special

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `special/erf-1e5` erf of 1e5 values, x 2 | 47.4 ms (46.7 ms to 48.6 ms) | 4.92 ms (4.80 ms to 5.07 ms) | **9.65x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 8e-16 of the largest entry |
| `special/ndtr-1e5` ndtr of 1e5 values, x 2 | 141.9 ms (139.6 ms to 143.4 ms) | 5.52 ms (5.50 ms to 5.73 ms) | **26x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 1e-15 of the largest entry |
| `special/ndtri-2e4` ndtri of 2e4 probabilities, x 2 | 112.8 ms (111.0 ms to 113.7 ms) | 4.96 ms (4.86 ms to 5.06 ms) | **23x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 2e-15 of the largest entry |
| `special/betainc-grad` gradient of the sum of betainc(2, 3, x) in x over 2,000 points, x 5 | 33.9 ms (32.8 ms to 35.5 ms) | 11.5 ms (11.2 ms to 11.7 ms) | **2.96x** | same |
| `special/normal-expectation` normalExpectation of x^2 and sin x by 20-point rules at 1,000 means and scales, x 200 | 13.8 ms (13.3 ms to 14.7 ms) | 1.02 ms (848.8 us to 1.15 ms) | **13x** | differs, decided: the 20 weighted nodes add in the pairwise order of the tensor sums (last bits); largest difference 1e-16 of the largest entry |
| `special/gauss-hermite-64` gaussHermite(64) nodes and weights, x 100 | 135.4 ms (132.3 ms to 140.3 ms) | 96.5 us (88.0 us to 115.3 us) | **1403x** | same |

## distances

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `distances/cdist-500` cdist of 500 x 8 against 500 x 8, x 3 | 106.7 ms (95.8 ms to 118.7 ms) | 8.17 ms (8.02 ms to 10.8 ms) | **13x** | same |
| `distances/distance-matrix-1000` distanceMatrix of 1,000 points in 3 dimensions | 136.3 ms (133.2 ms to 139.3 ms) | 9.22 ms (8.27 ms to 9.94 ms) | **15x** | same |
| `distances/brute-knn-500` brute-force 5 nearest neighbours of 500 queries among 1,000 points in 8 dimensions | 200.6 ms (198.2 ms to 230.1 ms) | 9.82 ms (9.71 ms to 10.4 ms) | **20x** | same |
| `distances/dbscan-500` DBSCAN on 500 points in 3 dimensions | 89.3 ms (85.0 ms to 98.0 ms) | 13.7 ms (13.0 ms to 14.3 ms) | **6.50x** | same |

## random

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `random/normal-1e6` normal draws, 1e6 values | 53.8 ms (53.0 ms to 56.4 ms) | 49.1 ms (48.6 ms to 51.8 ms) | **1.10x** | same |
| `random/uniform-1e6` uniform draws, 1e6 values | 40.2 ms (38.7 ms to 45.4 ms) | 32.4 ms (31.2 ms to 33.0 ms) | **1.24x** | same |

## learners

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `learners/decision-tree` decision tree classifier, 1,000 x 10, depth 8: fit and predict | 137.8 ms (131.3 ms to 148.3 ms) | 10.3 ms (10.1 ms to 10.7 ms) | **13x** | same |
| `learners/random-forest` random forest classifier, 100 trees, 500 x 10: fit and predict | 707.2 ms (668.1 ms to 733.6 ms) | 249.8 ms (231.5 ms to 258.2 ms) | **2.83x** | same |
| `learners/gradient-boosting` gradient boosting regressor, 20 stages of depth 3, 500 x 10: fit and predict | 94.8 ms (92.6 ms to 98.1 ms) | 20.0 ms (19.0 ms to 20.4 ms) | **4.75x** | same |
| `learners/hist-boosting` histogram gradient boosting classifier, 20 iterations, 1,000 x 10: fit and predict | 96.2 ms (92.7 ms to 106.5 ms) | 33.4 ms (31.5 ms to 42.2 ms) | **2.88x** | same |
| `learners/kmeans` k-means with 5 clusters on 2,000 x 2 | 28.7 ms (27.0 ms to 29.9 ms) | 6.83 ms (4.40 ms to 8.43 ms) | **4.21x** | same |
| `learners/group-lasso` group lasso over 20 penalties, n = 100, d = 12, 4 groups | 10.8 ms (10.1 ms to 11.5 ms) | 5.03 ms (4.52 ms to 5.29 ms) | **2.15x** | differs, decided: solves on the Gram form (iterates differ in the last bits); largest difference 7e-17 of the largest entry |
| `learners/enet-path` four elastic-net paths of 100 penalties, 442 x 10 (l1 ratios 1, 0.7, 0.5, 0.1) | 172.7 ms (168.6 ms to 197.1 ms) | 4.52 ms (4.18 ms to 5.31 ms) | **38x** | differs, decided: solves on the Gram matrix (last bits); largest difference 1e-17 of the largest entry |
| `learners/linprog-small` linprog on the 256 separability programs of 8 points in the plane (3 variables, 8 rows) | 125.6 ms (117.8 ms to 146.4 ms) | 28.2 ms (25.7 ms to 30.9 ms) | **4.46x** | same |

## sessions

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `sessions/toy-session` a session of 100,000 steps of a counting method, logging every 100 steps | 31.1 ms (27.9 ms to 48.1 ms) | 26.8 ms (22.3 ms to 37.9 ms) | **1.16x** | same |
| `sessions/ep-radon-logs-off` expectation propagation on the radon model, session with the logs off | 2.22 s (2.20 s to 2.26 s) | 1.45 s (1.43 s to 1.46 s) | **1.53x** | same |
| `sessions/ep-sweep-10000` one factor-granularity EP sweep over a chain of 10,000 factors | 1.49 s (1.47 s to 1.53 s) | 119.8 ms (114.1 ms to 124.8 ms) | **12x** | same |

## splines

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `splines/cubic-spline-1024` cubicSpline on 1,024 knots, built and evaluated at 1,024 points | 3.54 s (3.28 s to 3.89 s) | 595.5 us (576.6 us to 616.1 us) | **5947x** | differs, decided: banded solve (last bits); largest difference 2e-19 of the largest entry |
| `splines/vmd` variational mode decomposition with 3 modes of a signal of 1,000 samples | 33.9 ms (33.4 ms to 34.9 ms) | 5.24 ms (5.07 ms to 6.30 ms) | **6.46x** | differs, decided: the FFT is mixed-radix now (last bits); largest difference 1e-18 of the largest entry |
| `splines/rademacher-20000` empirical Rademacher complexity of 10 hypotheses on 50 samples, 20,000 sign draws | 705.2 ms (659.4 ms to 906.4 ms) | 112.4 ms (110.1 ms to 130.2 ms) | **6.27x** | same |

## reductions

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `reductions/sum-1e6` sum of a vector of 1e6, x 5 | 5.18 ms (5.04 ms to 6.30 ms) | 2.63 ms (2.52 ms to 4.30 ms) | **1.97x** | differs, decided: blocked pairwise summation along a contiguous axis (last bits); largest difference 3e-14 of the largest entry |
| `reductions/mean-1e6` mean of a vector of 1e6, x 5 | 5.11 ms (5.07 ms to 5.47 ms) | 2.58 ms (2.53 ms to 2.65 ms) | **1.98x** | differs, decided: blocked pairwise summation along a contiguous axis (last bits); largest difference 3e-14 of the largest entry |
| `reductions/variance-1e6` variance of a vector of 1e6, x 5 | 31.9 ms (30.9 ms to 33.2 ms) | 24.8 ms (24.6 ms to 26.5 ms) | **1.29x** | differs, decided: blocked pairwise summation along a contiguous axis (last bits); largest difference 2e-14 of the largest entry |
| `reductions/sum-rows-1000x1000` sum over the rows (the contiguous axis) of a 1000 x 1000 matrix, x 5 | 5.19 ms (5.15 ms to 5.41 ms) | 2.51 ms (2.47 ms to 2.56 ms) | **2.07x** | differs, decided: blocked pairwise summation along a contiguous axis (last bits); largest difference 2e-16 of the largest entry |
| `reductions/sum-columns-1000x1000` sum down the columns (axis 0, which stays in order) of a 1000 x 1000 matrix, x 5 | 5.35 ms (5.23 ms to 5.46 ms) | 5.17 ms (5.08 ms to 5.33 ms) | **1.04x** | same |

## nn

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `nn/max-pool-2x2-forward` maxPool 2 x 2 of 8 x 16 x 32 x 32, forward, x 20 | 11.7 ms (11.1 ms to 12.8 ms) | 4.83 ms (4.79 ms to 5.03 ms) | **2.42x** | same |
| `nn/max-pool-2x2-gradient` maxPool 2 x 2 of 8 x 16 x 32 x 32, forward and gradient, x 5 | 21.8 ms (20.8 ms to 23.0 ms) | 6.83 ms (6.60 ms to 7.04 ms) | **3.20x** | same |
| `nn/avg-pool-2x2-forward` avgPool 2 x 2 of 8 x 16 x 32 x 32, forward, x 10 | 6.96 ms (6.58 ms to 7.33 ms) | 5.63 ms (5.17 ms to 6.10 ms) | **1.24x** | same |
| `nn/avg-pool-2x2-gradient` avgPool 2 x 2 of 8 x 16 x 32 x 32, forward and gradient, x 5 | 10.6 ms (9.76 ms to 16.3 ms) | 5.64 ms (5.36 ms to 5.81 ms) | **1.88x** | same |
| `nn/avg-pool-global-forward` avgPool over the whole 32 x 32 map (one window of 1,024 values a channel) of 8 x 16 x 32 x 32, forward, x 20 | 10.6 ms (9.06 ms to 15.0 ms) | 9.15 ms (8.19 ms to 12.2 ms) | 1.16x (within the noise) | differs, decided: a window of eight values or more along a contiguous axis adds in the pairwise order (last bits); largest difference 8e-18 of the largest entry |
| `nn/avg-pool-global-gradient` avgPool over the whole 32 x 32 map (one window of 1,024 values a channel) of 8 x 16 x 32 x 32, forward and gradient, x 10 | 10.6 ms (10.0 ms to 12.0 ms) | 6.90 ms (6.81 ms to 7.32 ms) | **1.54x** | same |
| `nn/depthwise-conv2d-forward` depthwise conv2d (16 groups, 3 x 3, padding 1) of 8 x 16 x 32 x 32, forward, x 2 | 13.2 ms (10.8 ms to 17.6 ms) | 6.66 ms (6.00 ms to 6.79 ms) | **1.98x** | same |
| `nn/depthwise-conv2d-gradient` depthwise conv2d (16 groups, 3 x 3, padding 1) of 8 x 16 x 32 x 32, forward and gradient | 31.0 ms (29.6 ms to 67.2 ms) | 15.2 ms (12.3 ms to 16.9 ms) | **2.04x** | same |
| `nn/layer-norm-forward` layerNorm over the last two axes (32 x 32, with scale and shift) of 8 x 16 x 32 x 32, forward, x 5 | 10.4 ms (10.3 ms to 11.0 ms) | 4.08 ms (3.92 ms to 4.20 ms) | **2.56x** | differs, decided: the row statistics add in the pairwise order of the tensor sums (last bits); largest difference 3e-16 of the largest entry |
| `nn/layer-norm-gradient` layerNorm over the last two axes (32 x 32, with scale and shift) of 8 x 16 x 32 x 32, forward and gradient, x 2 | 15.3 ms (14.9 ms to 16.3 ms) | 7.29 ms (7.07 ms to 7.81 ms) | **2.10x** | differs, decided: the row statistics add in the pairwise order of the tensor sums (last bits); fused backward pass (input gradient within 3e-16 of the largest entry); largest difference 8e-16 of the largest entry |
| `nn/batch-norm-forward` batchNorm (training, with scale and shift) of 8 x 16 x 32 x 32, forward, x 10 | 32.0 ms (31.6 ms to 32.6 ms) | 4.01 ms (3.95 ms to 4.15 ms) | **7.99x** | same |
| `nn/batch-norm-gradient` batchNorm (training, with scale and shift) of 8 x 16 x 32 x 32, forward and gradient, x 3 | 33.6 ms (32.2 ms to 36.7 ms) | 5.93 ms (5.72 ms to 6.90 ms) | **5.67x** | differs, decided: fused backward pass (input gradient within 3e-16 of the largest entry); largest difference 2e-16 of the largest entry |
| `nn/group-norm-forward` groupNorm with 4 groups (with scale and shift) of 8 x 16 x 32 x 32, forward, x 8 | 16.0 ms (15.8 ms to 16.5 ms) | 4.98 ms (4.89 ms to 5.41 ms) | **3.21x** | differs, decided: the row statistics add in the pairwise order of the tensor sums (last bits); largest difference 6e-16 of the largest entry |
| `nn/group-norm-gradient` groupNorm with 4 groups (with scale and shift) of 8 x 16 x 32 x 32, forward and gradient, x 3 | 25.1 ms (24.1 ms to 25.6 ms) | 9.38 ms (9.16 ms to 9.87 ms) | **2.67x** | differs, decided: the row statistics add in the pairwise order of the tensor sums (last bits); fused backward pass (input gradient within 3e-16 of the largest entry); largest difference 9e-16 of the largest entry |
| `nn/silu-forward` silu of 8 x 16 x 32 x 32, forward, x 5 | 11.6 ms (11.5 ms to 12.3 ms) | 10.6 ms (10.6 ms to 10.7 ms) | **1.09x** | same |
| `nn/silu-gradient` silu of 8 x 16 x 32 x 32, forward and gradient, x 2 | 13.6 ms (13.2 ms to 15.9 ms) | 10.6 ms (10.4 ms to 10.8 ms) | **1.27x** | differs, decided: fused backward pass (input gradient within 3e-16 of the largest entry); largest difference 2e-16 of the largest entry |
| `nn/gelu-forward` gelu (the erf form) of 8 x 16 x 32 x 32, forward, x 3 | 31.7 ms (31.0 ms to 113.6 ms) | 6.06 ms (5.91 ms to 9.57 ms) | **5.24x** | differs, decided: FDLIBM rational forms of erf (last bits); largest difference 2e-16 of the largest entry |
| `nn/gelu-gradient` gelu (the erf form) of 8 x 16 x 32 x 32, forward and gradient, x 2 | 30.2 ms (28.6 ms to 31.2 ms) | 9.58 ms (9.09 ms to 9.94 ms) | **3.16x** | differs, decided: FDLIBM rational forms of erf (last bits); fused backward pass (input gradient within 3e-16 of the largest entry); largest difference 1e-16 of the largest entry |
| `nn/elu-forward` elu of 8 x 16 x 32 x 32, forward, x 5 | 18.5 ms (17.5 ms to 22.1 ms) | 7.60 ms (7.51 ms to 7.79 ms) | **2.43x** | same |
| `nn/elu-gradient` elu of 8 x 16 x 32 x 32, forward and gradient, x 2 | 20.8 ms (20.0 ms to 22.8 ms) | 7.82 ms (7.63 ms to 8.23 ms) | **2.66x** | differs, decided: fused backward pass (input gradient within 3e-16 of the largest entry); largest difference 5e-17 of the largest entry |
| `nn/lstm-200-forward` LSTM over 200 steps (batch 8, input 16, hidden 32), forward | 31.4 ms (29.0 ms to 34.6 ms) | 11.4 ms (10.9 ms to 12.0 ms) | **2.76x** | same |
| `nn/lstm-200-gradient` LSTM over 200 steps (batch 8, input 16, hidden 32), forward and gradient | 253.9 ms (215.7 ms to 409.2 ms) | 28.7 ms (27.5 ms to 50.5 ms) | **8.84x** | differs, decided: fused cell: the hidden-weight gradient moves in the last bits (3.4e-16 of the largest entry); largest difference 4e-17 of the largest entry |
| `nn/gru-200-forward` GRU over 200 steps (batch 8, input 16, hidden 32), forward | 23.5 ms (22.9 ms to 24.8 ms) | 7.70 ms (7.48 ms to 8.00 ms) | **3.05x** | same |
| `nn/gru-200-gradient` GRU over 200 steps (batch 8, input 16, hidden 32), forward and gradient | 181.9 ms (178.5 ms to 191.6 ms) | 22.2 ms (21.3 ms to 23.6 ms) | **8.20x** | differs, decided: fused cell: the hidden-weight gradient moves in the last bits (3.4e-16 of the largest entry); largest difference 2e-16 of the largest entry |

## models

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `models/gam-two-smooths` gam with two cubic regression smooths (k = 10), n = 500, REML: fit and predict | 22.7 ms (21.5 ms to 30.0 ms) | 9.99 ms (9.56 ms to 10.9 ms) | **2.27x** | differs, decided: the tensor sums add in the pairwise order (last bits); largest difference 9e-19 of the largest entry |
| `models/gam-tensor-smooth` gam with a tensor smooth te(x0, x1) (5 x 5 basis), n = 500, REML: fit and predict | 45.3 ms (44.0 ms to 47.2 ms) | 16.7 ms (16.4 ms to 17.5 ms) | **2.71x** | differs, decided: the tensor sums add in the pairwise order (last bits); largest difference 2e-18 of the largest entry |
| `models/svc-1000` svc with the rbf kernel (C = 1), n = 1,000 on a noisy ring: fit and predict | 192.4 ms (185.7 ms to 212.9 ms) | 53.2 ms (50.4 ms to 60.3 ms) | **3.62x** | same |
| `models/svr-500` svr with the rbf kernel (C = 10, epsilon 0.05), n = 500 on a noisy curve: fit and predict | 494.5 ms (488.5 ms to 514.5 ms) | 149.4 ms (145.0 ms to 155.6 ms) | **3.31x** | same |
| `models/agglomerative-ward-1000` agglomerativeClustering with ward linkage into 4 clusters, n = 1,000 points in the plane | 5.23 s (5.07 s to 5.42 s) | 36.1 ms (34.7 ms to 39.9 ms) | **145x** | same |
| `models/spectral-300` spectralClustering into 4 clusters (rbf affinity, gamma 0.5), n = 300 points in the plane, each call on shifted points | 1.09 s (576.1 ms to 1.13 s) | 72.7 ms (71.9 ms to 80.5 ms) | **15x** | same |
| `models/gp-predict-300` gpRegression fitted once on n = 300 (rbf kernel, no hyperparameter search): predictWithStd at 100 points, x 5 | 141.8 ms (136.7 ms to 146.6 ms) | 32.5 ms (31.9 ms to 34.8 ms) | **4.37x** | same |
| `models/rvm-200` relevanceVectorMachine with the default kernel, n = 200 on a noisy curve, 40 updates: fit and predict | 2.58 s (2.55 s to 2.66 s) | 409.9 ms (285.5 ms to 419.2 ms) | **6.29x** | differs, decided: the posterior covariance from the Cholesky inverse of the precision (last bits); largest difference 5e-15 of the largest entry |
| `models/nnls-500x50` nnls on a 500 x 50 matrix with a sparse non-negative solution | 83.0 ms (81.4 ms to 84.2 ms) | 5.31 ms (5.15 ms to 7.06 ms) | **16x** | differs, decided: each active-set step solves by a Cholesky factor, not an SVD (agreement 1.8e-13); largest difference 3e-17 of the largest entry |
| `models/logistic-irls-5000x20` linearModel binomial by iteratively reweighted least squares, 5,000 x 20: fit and predict | 38.7 ms (37.1 ms to 42.2 ms) | 29.4 ms (27.9 ms to 36.2 ms) | **1.32x** | same |

## signal

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `signal/dtw-2000` dtw of two series of 2,000 samples (symmetric2, no window): distance and path | 187.3 ms (180.1 ms to 193.0 ms) | 80.8 ms (77.5 ms to 82.6 ms) | **2.32x** | same |
| `signal/stump-2000` stump, the matrix profile of a series of 2,000 samples with windows of 50 | 50.5 ms (28.0 ms to 53.4 ms) | 23.7 ms (20.9 ms to 25.9 ms) | **2.13x** | same |
| `signal/cross-correlation-lag-8000` crossCorrelationLag of two noisy signals of 8,000 samples (the second delayed by 37), x 3 | 199.0 ms (192.8 ms to 211.7 ms) | 6.46 ms (6.26 ms to 6.55 ms) | **31x** | same |
| `signal/cwt-2000` cwt with the Morlet wavelet at 20 scales (3 to 60) of a signal of 2,000 samples | 24.3 ms (24.0 ms to 25.0 ms) | 7.41 ms (6.93 ms to 7.89 ms) | **3.28x** | differs, decided: the convolution of a scale of 100 samples or more is by the FFT (last bits); largest difference 2e-14 of the largest entry |
| `signal/moving-average-500` movingAverage with a window of 500 on 32,768 samples, x 20 | 328.3 ms (326.0 ms to 331.7 ms) | 6.41 ms (6.03 ms to 7.01 ms) | **51x** | differs, decided: windows of 16 samples and more are summed by a running sum (last bits); largest difference 3e-15 of the largest entry |
| `signal/medfilt-101` medfilt with a window of 101 on 20,000 samples | 285.7 ms (281.1 ms to 292.0 ms) | 3.22 ms (3.09 ms to 3.31 ms) | **89x** | same |
| `signal/time-series-features-3000` timeSeriesFeatures of a series of 3,000 samples (the efficient set) | 124.8 ms (117.8 ms to 130.0 ms) | 12.9 ms (12.6 ms to 14.4 ms) | **9.64x** | differs, decided: the tensor sums add in the pairwise order (last bits); largest difference 6e-20 of the largest entry |
| `signal/bpe-tokenize-long-word` bpeTokenize of one word of 3,000 characters with a model of 300 tokens trained on short words, x 5 | 1.67 s (1.65 s to 1.73 s) | 7.19 ms (6.87 ms to 7.76 ms) | **232x** | same |

## vision

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `vision/nms-4000` nms of 4,000 boxes at an IoU threshold of 0.5 | 617.0 ms (539.5 ms to 639.5 ms) | 23.9 ms (23.3 ms to 24.9 ms) | **26x** | same |
| `vision/gaussian-blur-256` gaussianBlur of a 256 x 256 image with a 15 x 15 kernel and sigma 3, x 5 | 99.4 ms (94.5 ms to 109.5 ms) | 20.1 ms (15.4 ms to 25.1 ms) | **4.94x** | same |
| `vision/median-filter-5x5` a 5 x 5 median filter of a 256 x 256 image, x 2 | 121.9 ms (121.3 ms to 124.6 ms) | 46.8 ms (45.7 ms to 48.9 ms) | **2.60x** | same |
| `vision/block-matching-128` blockMatching on a 128 x 128 stereo pair (window 9, 16 disparities) | 241.4 ms (182.8 ms to 252.8 ms) | 6.67 ms (6.49 ms to 7.02 ms) | **36x** | differs, decided: window sums by running sums with a bounded drift (last bits); largest difference 4e-16 of the largest entry |
| `vision/non-local-means-128` nonLocalMeans of a 128 x 128 image (patch 7, search radius 6, h 0.3) | 1.41 s (1.40 s to 1.42 s) | 60.9 ms (59.4 ms to 93.9 ms) | **23x** | differs, decided: patch distances by running sums (last bits, about 1e-12 relative at most); largest difference 8e-16 of the largest entry |
| `vision/knn-match-800` knnMatch of 800 descriptors of 128 entries against 800, 2 neighbours each | 253.7 ms (250.1 ms to 264.3 ms) | 35.3 ms (34.5 ms to 36.3 ms) | **7.18x** | same |
| `vision/geometric-scenes-500` the geometricScenes generator: 500 images of 64 x 64 with their edge maps and corners | 880.9 ms (860.9 ms to 930.2 ms) | 305.3 ms (296.6 ms to 320.4 ms) | **2.88x** | same |

## logic

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `logic/prolog-list-1600` a Prolog query that builds a list of 1,600 items with range and walks it with len | 833.7 ms (831.0 ms to 858.5 ms) | 11.0 ms (10.1 ms to 11.4 ms) | **76x** | same |
| `logic/datalog-closure-200` the least model of the transitive closure of a chain of 200 edges (about 20,000 facts) | 2.02 s (1.96 s to 2.09 s) | 47.2 ms (43.9 ms to 51.4 ms) | **43x** | same |

## dynamics

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `dynamics/correlation-dimension-1600` correlationDimension of a series of 1,600 points of the Henon map, embedding dimension 4 | 567.0 ms (558.1 ms to 597.2 ms) | 19.2 ms (18.9 ms to 26.8 ms) | **30x** | same |
| `dynamics/lyapunov-800` largestLyapunovExponent with the default options of a series of 800 points of the logistic map, x 10 | 153.2 ms (150.9 ms to 155.9 ms) | 4.67 ms (4.62 ms to 4.74 ms) | **33x** | same |
| `dynamics/chaos-game-4000` the chaos game of Sierpinski triangle for 4,000 steps of one point | 26.9 ms (25.4 ms to 27.8 ms) | 2.00 ms (1.98 ms to 2.04 ms) | **13x** | same |
| `dynamics/heat-2d-crank-nicolson` the 2-D heat equation on a 41 x 41 grid by Crank-Nicolson, 200 steps, every 10th kept | 427.4 ms (377.6 ms to 446.5 ms) | 251.7 ms (244.1 ms to 254.7 ms) | **1.70x** | same |
| `dynamics/dyna-q-taxi-1000` Dyna-Q with 50 planning steps trained for 1,000 steps in the Taxi environment | 265.0 ms (258.0 ms to 278.9 ms) | 34.3 ms (32.6 ms to 35.8 ms) | **7.73x** | same |

## measures

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `measures/concordance-8000` concordanceIndex of 8,000 survival times with censoring and a noisy risk score | 205.6 ms (201.6 ms to 212.4 ms) | 2.65 ms (2.29 ms to 2.75 ms) | **77x** | same |
| `measures/silhouette-4000` silhouetteScore of 4,000 points in the plane in 4 groups | 2.61 s (2.56 s to 2.75 s) | 147.3 ms (119.5 ms to 150.5 ms) | **18x** | same |
| `measures/range-encode-20000` rangeEncode of 20,000 symbols of an alphabet of 256 with the adaptive model, x 3 | 121.1 ms (119.4 ms to 127.3 ms) | 5.38 ms (5.31 ms to 5.52 ms) | **23x** | same |
