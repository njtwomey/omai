# Before and after: the efficiency work of 2026-12

The same workloads against two trees of the engine, one fresh node process per tree per sample, alternating before and after.
Written by `scripts/perf/compare.ts` (the command and the method are at the top of that file); do not edit the tables by hand.

- Date: 2026-12-04
- Before: `463bae601` (docs/aifn: review of the ml-concepts engine gaps (what the engine needs, what the site composes, ...); the engine source last changed at `1b47a0311`
- After: `2ab58901e` (scripts/perf compare: no forced collection between calls (it threw away the optimised code and ...); the engine source last changed at `a5c4b6aac`
- Machine: Apple M1 Pro, 10 cores, 16 GB; darwin 24.6.0 (arm64), node v24.22.1
- Load average (1, 5 and 15 minutes) when the run started: 9.87, 13.48, 15.28; when it ended: 20.18, 20.9, 16.34; the 1-minute figure when each workload started: 5.82 to 43.21
- Samples: 9 measured pairs per workload after one discarded pair (a workload measured more often says so); a figure is the median of the samples, in brackets the smallest and largest; the gain is the median before over the median after.
- Timings carry about 20 to 30% noise on a shared machine (other agents and the owner were using it). A gain is marked as within the noise when the interquartile ranges of the two sets of samples overlap. Read gains below about 1.3x as no change.
- A workload is a call of a few milliseconds to a few hundred; an inner repeat is named in its description (x 200). Only APIs present in both trees are used.
- Result: the hash of the first call's result in each tree. Where it differs the size of the difference is read from a sketch of the output numbers; differences that were decided (last-bit changes) carry their reason, any other difference is marked.

Measured 80 of 81 workloads; geometric mean of the gains 6.33x (all workloads count the same, so it says little about any one program).

## The biggest gains

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `splines/cubic-spline-1024` cubicSpline on 1,024 knots, built and evaluated at 1,024 points | 4.06 s (3.62 s to 5.89 s) | 705.3 us (642.8 us to 1.02 ms) | **5756x** | differs, decided: banded solve (last bits); largest difference 2e-19 of the largest entry |
| `special/gauss-hermite-64` gaussHermite(64) nodes and weights, x 100 | 151.3 ms (141.6 ms to 257.2 ms) | 128.4 us (99.8 us to 148.7 us) | **1178x** | same |
| `interpolation/interp1d-cubic` interp1d with kind cubic on 300 knots, built and evaluated at 300 points | 130.6 ms (112.8 ms to 133.7 ms) | 159.8 us (146.5 us to 169.4 us) | **817x** | differs, decided: the spline kinds fit one spline (last bits); largest difference 2e-18 of the largest entry |
| `interpolation/make-interp-spline` makeInterpSpline of 300 points, evaluated at 300 points | 28.1 ms (27.2 ms to 30.8 ms) | 151.0 us (149.6 us to 165.4 us) | **186x** | same |
| `interpolation/interp-1000` interp of 1,000 queries on 1,000 knots, x 5 | 52.3 ms (48.6 ms to 65.2 ms) | 359.3 us (331.9 us to 413.4 us) | **146x** | same |
| `interpolation/regular-grid` regularGridInterpolator on a 100 x 100 grid, 1,000 queries, x 10 | 163.7 ms (158.4 ms to 173.9 ms) | 1.25 ms (1.20 ms to 1.32 ms) | **131x** | same |
| `linalg/sylvester-30` solveSylvester for 30 x 30 matrices | 334.8 ms (325.0 ms to 351.5 ms) | 2.76 ms (2.59 ms to 2.86 ms) | **121x** | differs, decided: Bartels-Stewart instead of the Kronecker system (last bits); largest difference 2e-13 of the largest entry |
| `tensor/topk-1e5` topk (k = 10) of a vector of 1e5, x 5 | 188.6 ms (183.7 ms to 212.0 ms) | 1.87 ms (1.74 ms to 1.90 ms) | **101x** | same |
| `fft/real-10000` rfft of real input of length 10,000, x 20 | 74.7 ms (68.9 ms to 80.8 ms) | 2.28 ms (2.16 ms to 2.84 ms) | **33x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 6e-17 of the largest entry |
| `learners/enet-path` four elastic-net paths of 100 penalties, 442 x 10 (l1 ratios 1, 0.7, 0.5, 0.1) | 207.0 ms (163.8 ms to 385.7 ms) | 6.73 ms (4.35 ms to 10.8 ms) | **31x** | differs, decided: solves on the Gram matrix (last bits); largest difference 1e-17 of the largest entry |
| `tensor/toRows` toRows of 4,000 numbers into 1,000 rows of 4, x 100 | 34.9 ms (32.6 ms to 39.0 ms) | 1.32 ms (1.15 ms to 1.52 ms) | **26x** | same |
| `special/ndtr-1e5` ndtr of 1e5 values, x 2 | 149.7 ms (136.3 ms to 156.1 ms) | 5.76 ms (5.53 ms to 7.50 ms) | **26x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 1e-15 of the largest entry |

## Slower or unchanged

Workloads whose gain is below 1.1x. A gain below 1 that is not marked as within the noise would be a slowdown.

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `tensor/matmul-batched-3x3` matmul of 1,000 batched 3 x 3 matrices with 3 x 1 vectors, x 20 (the small-batch path) (15 samples) | 530.2 us (494.8 us to 780.1 us) | 617.0 us (582.5 us to 766.1 us) | 0.86x slower | same |
| `tensor/add-1e5` add of two vectors of 1e5, x 50 (25 samples) | 10.5 ms (9.19 ms to 12.1 ms) | 10.6 ms (8.68 ms to 13.2 ms) | 0.99x (within the noise) | same |
| `tensor/logsumexp` logsumexp over the rows of a 1000 x 100 matrix, x 10 (25 samples) | 8.60 ms (7.87 ms to 13.3 ms) | 9.12 ms (8.24 ms to 15.1 ms) | 0.94x (within the noise) | same |
| `linalg/sylvester-5` solveSylvester for 5 x 5 matrices, x 100 (the size where the new route was reported slower) (15 samples) | 3.21 ms (2.96 ms to 3.61 ms) | 3.73 ms (3.53 ms to 6.56 ms) | 0.86x slower | differs, decided: Bartels-Stewart instead of the Kronecker system (last bits); largest difference 1e-14 of the largest entry |

## Results that changed

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `autodiff/logistic-grad` gradient of the logistic loss, 300 rows and 6 features, x 100 | 8.04 ms (7.15 ms to 8.89 ms) | 2.55 ms (2.33 ms to 3.45 ms) | **3.16x** | differs, decided: the softplus gradient is the sigmoid now (last bits); largest difference 1e-16 of the largest entry |
| `autodiff/hessian-6d` Hessian of the logistic loss, 300 rows and 6 features, x 50 | 39.8 ms (36.8 ms to 52.3 ms) | 5.39 ms (4.82 ms to 6.84 ms) | **7.38x** | differs, decided: the softplus gradient is the sigmoid now (last bits); largest difference 1e-16 of the largest entry |
| `autodiff/hessian-30d` Hessian of the logistic loss, 300 rows and 30 features, x 10 | 55.6 ms (51.0 ms to 88.9 ms) | 6.21 ms (5.63 ms to 6.96 ms) | **8.95x** | differs, decided: the softplus gradient is the sigmoid now (last bits); largest difference 4e-16 of the largest entry |
| `autodiff/grad-through-hessian` gradient of the sum of the Hessian of the logistic loss, 6 features, x 5 | 8.25 ms (7.39 ms to 9.63 ms) | 638.7 us (587.8 us to 657.3 us) | **13x** | differs, decided: gradients through a Hessian are batched, and the softplus gradient is the sigmoid (last bits); largest difference 5e-16 of the largest entry |
| `autodiff/newton-logistic` Newton on a ridge logistic regression, 300 rows and 6 features, x 5 | 15.5 ms (14.3 ms to 16.4 ms) | 3.05 ms (2.74 ms to 3.74 ms) | **5.09x** | differs, decided: the Hessian is batched and the softplus gradient is the sigmoid (last bits); largest difference 2e-19 of the largest entry |
| `linalg/svd-500x50` svd of a 500 x 50 matrix, x 2 | 38.8 ms (38.6 ms to 39.7 ms) | 14.7 ms (14.2 ms to 15.0 ms) | **2.64x** | differs, decided: the tall SVD reduces by QR first (last bits); largest difference 6e-16 of the largest entry |
| `linalg/inv-150` inv of a 150 x 150 matrix, x 3 | 24.7 ms (24.3 ms to 25.4 ms) | 13.7 ms (12.9 ms to 14.2 ms) | **1.80x** | differs, decided: the forward inverse is formed from the LU factors, as LAPACK getri (last bits); largest difference 3e-16 of the largest entry |
| `linalg/sylvester-30` solveSylvester for 30 x 30 matrices | 334.8 ms (325.0 ms to 351.5 ms) | 2.76 ms (2.59 ms to 2.86 ms) | **121x** | differs, decided: Bartels-Stewart instead of the Kronecker system (last bits); largest difference 2e-13 of the largest entry |
| `linalg/sylvester-5` solveSylvester for 5 x 5 matrices, x 100 (the size where the new route was reported slower) (15 samples) | 3.21 ms (2.96 ms to 3.61 ms) | 3.73 ms (3.53 ms to 6.56 ms) | 0.86x slower | differs, decided: Bartels-Stewart instead of the Kronecker system (last bits); largest difference 1e-14 of the largest entry |
| `interpolation/interp1d-cubic` interp1d with kind cubic on 300 knots, built and evaluated at 300 points | 130.6 ms (112.8 ms to 133.7 ms) | 159.8 us (146.5 us to 169.4 us) | **817x** | differs, decided: the spline kinds fit one spline (last bits); largest difference 2e-18 of the largest entry |
| `fft/real-1000` rfft of real input of length 1,000, x 200 | 39.4 ms (38.6 ms to 42.9 ms) | 1.86 ms (1.79 ms to 1.93 ms) | **21x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 2e-16 of the largest entry |
| `fft/complex-1000` fft of complex input of length 1,000, x 200 | 38.3 ms (36.2 ms to 64.5 ms) | 3.83 ms (3.58 ms to 4.39 ms) | **10x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 1e-16 of the largest entry |
| `fft/real-1024` rfft of real input of length 1,024, x 196 | 9.12 ms (8.72 ms to 9.80 ms) | 2.03 ms (1.96 ms to 2.13 ms) | **4.49x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 7e-17 of the largest entry |
| `fft/complex-1024` fft of complex input of length 1,024, x 196 | 6.25 ms (6.13 ms to 6.96 ms) | 3.09 ms (3.00 ms to 3.17 ms) | **2.03x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 5e-17 of the largest entry |
| `fft/real-4096` rfft of real input of length 4,096, x 49 | 7.60 ms (7.03 ms to 7.99 ms) | 2.05 ms (1.98 ms to 2.17 ms) | **3.70x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 5e-17 of the largest entry |
| `fft/complex-4096` fft of complex input of length 4,096, x 49 | 6.35 ms (5.92 ms to 6.97 ms) | 3.14 ms (3.01 ms to 3.24 ms) | **2.02x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 3e-17 of the largest entry |
| `fft/real-10000` rfft of real input of length 10,000, x 20 | 74.7 ms (68.9 ms to 80.8 ms) | 2.28 ms (2.16 ms to 2.84 ms) | **33x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 6e-17 of the largest entry |
| `fft/complex-10000` fft of complex input of length 10,000, x 20 | 72.5 ms (67.6 ms to 80.2 ms) | 3.75 ms (3.56 ms to 3.87 ms) | **19x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 9e-16 of the largest entry |
| `special/erf-1e5` erf of 1e5 values, x 2 | 48.0 ms (47.2 ms to 54.1 ms) | 5.00 ms (4.86 ms to 5.65 ms) | **9.60x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 8e-16 of the largest entry |
| `special/ndtr-1e5` ndtr of 1e5 values, x 2 | 149.7 ms (136.3 ms to 156.1 ms) | 5.76 ms (5.53 ms to 7.50 ms) | **26x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 1e-15 of the largest entry |
| `special/ndtri-2e4` ndtri of 2e4 probabilities, x 2 | 117.3 ms (111.0 ms to 153.4 ms) | 5.27 ms (4.94 ms to 5.82 ms) | **22x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 2e-15 of the largest entry |
| `learners/group-lasso` group lasso over 20 penalties, n = 100, d = 12, 4 groups | 14.8 ms (11.3 ms to 17.5 ms) | 8.24 ms (6.83 ms to 13.0 ms) | **1.80x** | differs, decided: solves on the Gram form (iterates differ in the last bits); largest difference 7e-17 of the largest entry |
| `learners/enet-path` four elastic-net paths of 100 penalties, 442 x 10 (l1 ratios 1, 0.7, 0.5, 0.1) | 207.0 ms (163.8 ms to 385.7 ms) | 6.73 ms (4.35 ms to 10.8 ms) | **31x** | differs, decided: solves on the Gram matrix (last bits); largest difference 1e-17 of the largest entry |
| `splines/cubic-spline-1024` cubicSpline on 1,024 knots, built and evaluated at 1,024 points | 4.06 s (3.62 s to 5.89 s) | 705.3 us (642.8 us to 1.02 ms) | **5756x** | differs, decided: banded solve (last bits); largest difference 2e-19 of the largest entry |
| `splines/vmd` variational mode decomposition with 3 modes of a signal of 1,000 samples | 34.3 ms (31.7 ms to 42.8 ms) | 5.29 ms (5.06 ms to 5.97 ms) | **6.49x** | differs, decided: the FFT is mixed-radix now (last bits); largest difference 1e-18 of the largest entry |

## Not measured

- `sessions/trueskill-through-time-1000` cannot run in the before tree (M.trueskillThroughTime is not a function); in the after tree it takes 211.0 ms (203.2 ms to 232.5 ms)

## Notes

<!-- notes:start -->
**Reading the table.** The workloads are small (5 to 500 ms a call), so the gains are those at that size. Where the complexity of the work changed (the cubic spline and the interpolators' dense weights, Sylvester by the Kronecker system, `gaussHermite` rebuilt on every call) the gain grows with the size: a 1,024-knot spline took 4 s before and under a millisecond now. Of 80 measured workloads the median gain is 4.1x, the geometric mean 6.3x, 25 gained 10x or more and 22 gained less than 2x.

**Slower.** No workload got slower beyond the noise at a size where the new code was meant to help. Two small-size cases did, and both were already named in their agents' reports:

- `tensor/matmul-batched-3x3` (1,000 products of 3 x 3 by 3 x 1) is 0.86x: 26.5 to 30.9 microseconds per 1,000 products. The cause is the register-blocked product of `a73c1fc47` (agent matmul), which is slow for products with fewer than four rows or columns; `eca88654c` (tensorfollow) gave small products their own loops and recovered most of it (36 to 29 microseconds), about 10 to 15% remains against the loop before the blocking. Open follow-up: a small-batch path.
- `linalg/sylvester-5` (5 x 5) is 0.86x: Bartels-Stewart (`e9afa29a1`, agent matrixeq) pays two Schur decompositions, which the Kronecker system did not at n = 5; it wins well before n = 30 (121x there).

**Flat.** `tensor/add-1e5` (0.99x) and `tensor/logsumexp` (0.94x, 25 samples each) did not change: each is one pass over the data in both trees, and the work of the composites agent is in the gradients and in `softplus`, `softmax` and the shares of `maximum` and `minimum`, which this table covers only through `tensor/softmax-1e5` (1.5x), `tensor/softplus-1e5` (3.9x) and the gradients. `autodiff/lbfgs-rosenbrock-20` (1.1x), `random/normal-1e6` (1.1x, 25 samples), `random/uniform-1e6` (1.2x) and `sessions/toy-session` (1.2x) gained little: their time is mostly the objective's tensor operations, the Box-Muller transform and the counting step itself.

**Results that changed.** 55 results are bit-identical and 25 differ, all by decided last-bit changes (each row says which): the largest difference is 2e-13 of the largest entry (`linalg/sylvester-30`, Bartels-Stewart against the Kronecker system) and 1e-14 at n = 5; the `erf`, `ndtr` and `ndtri` workloads differ by 1e-15 to 2e-15, the FFT workloads by at most 9e-16, the Hessians and gradients through `softplus` by 5e-16, the SVD by 6e-16 and `inv` by 3e-16; the rest are below 1e-16. No result differs that was not decided. The tensor workloads, the distances and neighbours, the trees, forests, boosting and k-means, the linear programs, the solves and factorisations other than the SVD and the inverse, the sessions and the EP runs are bit-identical.

**Not measured.** `sessions/trueskill-through-time-1000` needs `trueskillThroughTime`, which the older tree does not have; it is timed in the newer tree only (211 ms for 4 sweeps over 1,000 matches). `sessions/ep-sweep-10000` is the closest pair: a factor-granularity sweep over a chain of 10,000 factors, 12x.

**The machine and the method.** The 1-minute load average when each workload started ran from 6 to 43 on a 10-core machine, with other agents and the owner at work; samples are medians of nine (or more where the row says so) fresh processes alternating before and after, niced. Rows marked within the noise have overlapping interquartile ranges. A first version of the harness forced a full collection between the warm-up and the timed calls; that threw away the optimised code and made the next call of some old kernels up to ten times slower (`linalg/eigh-300` showed 15x instead of 3.3x), so the harness no longer collects and every figure here was measured without it.
<!-- notes:end -->

## tensor

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `tensor/matmul-64` matmul of two 64 x 64 matrices, x 100 | 28.6 ms (27.1 ms to 53.4 ms) | 9.39 ms (8.85 ms to 14.7 ms) | **3.04x** | same |
| `tensor/matmul-256` matmul of two 256 x 256 matrices | 21.1 ms (20.7 ms to 32.1 ms) | 6.38 ms (5.76 ms to 7.42 ms) | **3.30x** | same |
| `tensor/matmul-batched-3x3` matmul of 1,000 batched 3 x 3 matrices with 3 x 1 vectors, x 20 (the small-batch path) (15 samples) | 530.2 us (494.8 us to 780.1 us) | 617.0 us (582.5 us to 766.1 us) | 0.86x slower | same |
| `tensor/add-1e5` add of two vectors of 1e5, x 50 (25 samples) | 10.5 ms (9.19 ms to 12.1 ms) | 10.6 ms (8.68 ms to 13.2 ms) | 0.99x (within the noise) | same |
| `tensor/greater-1e5` comparison greater of two vectors of 1e5, x 50 | 32.3 ms (31.0 ms to 33.3 ms) | 9.07 ms (8.37 ms to 10.8 ms) | **3.57x** | same |
| `tensor/sum-axes-0-2` sum over axes [0, 2] of a 50 x 50 x 50 tensor, x 100 | 52.4 ms (49.1 ms to 61.0 ms) | 11.0 ms (9.94 ms to 11.7 ms) | **4.76x** | same |
| `tensor/transpose-500` transpose of a 500 x 500 matrix, x 20 | 23.4 ms (22.6 ms to 28.6 ms) | 10.7 ms (10.1 ms to 14.4 ms) | **2.19x** | same |
| `tensor/transpose-2048` transpose of a 2048 x 2048 matrix | 61.1 ms (59.6 ms to 66.3 ms) | 12.8 ms (12.1 ms to 15.3 ms) | **4.78x** | same |
| `tensor/argsort-1e5` argsort of a vector of 1e5 | 37.1 ms (35.9 ms to 41.7 ms) | 16.1 ms (13.8 ms to 16.9 ms) | **2.31x** | same |
| `tensor/topk-1e5` topk (k = 10) of a vector of 1e5, x 5 | 188.6 ms (183.7 ms to 212.0 ms) | 1.87 ms (1.74 ms to 1.90 ms) | **101x** | same |
| `tensor/cumsum-1e5` cumsum of a vector of 1e5, x 20 | 6.86 ms (6.63 ms to 12.2 ms) | 3.92 ms (3.64 ms to 4.39 ms) | **1.75x** | same |
| `tensor/softplus-1e5` softplus of a vector of 1e5, x 10 | 72.0 ms (70.3 ms to 76.1 ms) | 18.7 ms (18.4 ms to 19.8 ms) | **3.85x** | same |
| `tensor/softmax-1e5` softmax over the rows of a 1000 x 100 matrix, x 10 | 14.6 ms (13.9 ms to 16.0 ms) | 10.0 ms (9.46 ms to 11.0 ms) | **1.46x** | same |
| `tensor/logsumexp` logsumexp over the rows of a 1000 x 100 matrix, x 10 (25 samples) | 8.60 ms (7.87 ms to 13.3 ms) | 9.12 ms (8.24 ms to 15.1 ms) | 0.94x (within the noise) | same |
| `tensor/toRows` toRows of 4,000 numbers into 1,000 rows of 4, x 100 | 34.9 ms (32.6 ms to 39.0 ms) | 1.32 ms (1.15 ms to 1.52 ms) | **26x** | same |
| `tensor/tensor-2000x2` tensor() of a nested array of 2,000 x 2, x 50 | 5.55 ms (5.15 ms to 5.90 ms) | 1.03 ms (994.3 us to 1.14 ms) | **5.36x** | same |

## autodiff

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `autodiff/grad-14-ops` gradient of a scalar function of 14 operations, x 2,000 | 21.1 ms (19.7 ms to 22.4 ms) | 15.9 ms (15.0 ms to 21.3 ms) | **1.33x** | same |
| `autodiff/grad-175-ops` gradient of a scalar function of 175 operations, x 100 | 13.4 ms (12.7 ms to 15.1 ms) | 9.13 ms (8.63 ms to 10.1 ms) | **1.47x** | same |
| `autodiff/mlp-step` loss and gradient of an 8-32-32-1 network on 64 rows, x 50 | 27.0 ms (24.4 ms to 28.3 ms) | 11.5 ms (10.5 ms to 12.5 ms) | **2.35x** | same |
| `autodiff/logistic-grad` gradient of the logistic loss, 300 rows and 6 features, x 100 | 8.04 ms (7.15 ms to 8.89 ms) | 2.55 ms (2.33 ms to 3.45 ms) | **3.16x** | differs, decided: the softplus gradient is the sigmoid now (last bits); largest difference 1e-16 of the largest entry |
| `autodiff/hessian-6d` Hessian of the logistic loss, 300 rows and 6 features, x 50 | 39.8 ms (36.8 ms to 52.3 ms) | 5.39 ms (4.82 ms to 6.84 ms) | **7.38x** | differs, decided: the softplus gradient is the sigmoid now (last bits); largest difference 1e-16 of the largest entry |
| `autodiff/hessian-30d` Hessian of the logistic loss, 300 rows and 30 features, x 10 | 55.6 ms (51.0 ms to 88.9 ms) | 6.21 ms (5.63 ms to 6.96 ms) | **8.95x** | differs, decided: the softplus gradient is the sigmoid now (last bits); largest difference 4e-16 of the largest entry |
| `autodiff/jacrev-20` jacrev of tanh(W x) for a 20 x 20 matrix, x 20 | 3.64 ms (3.43 ms to 4.56 ms) | 376.4 us (360.8 us to 477.1 us) | **9.67x** | same |
| `autodiff/vmap-grad` vmap of the gradient of sum tanh(W x), 256 rows of 20, x 50 | 21.0 ms (19.6 ms to 41.9 ms) | 15.7 ms (14.5 ms to 18.9 ms) | **1.34x** | same |
| `autodiff/grad-through-hessian` gradient of the sum of the Hessian of the logistic loss, 6 features, x 5 | 8.25 ms (7.39 ms to 9.63 ms) | 638.7 us (587.8 us to 657.3 us) | **13x** | differs, decided: gradients through a Hessian are batched, and the softplus gradient is the sigmoid (last bits); largest difference 5e-16 of the largest entry |
| `autodiff/lbfgs-rosenbrock-20` L-BFGS on the Rosenbrock function in 20 dimensions, x 3 (25 samples) | 15.6 ms (12.9 ms to 43.1 ms) | 14.0 ms (12.0 ms to 24.3 ms) | 1.11x (within the noise) | same |
| `autodiff/newton-logistic` Newton on a ridge logistic regression, 300 rows and 6 features, x 5 | 15.5 ms (14.3 ms to 16.4 ms) | 3.05 ms (2.74 ms to 3.74 ms) | **5.09x** | differs, decided: the Hessian is batched and the softplus gradient is the sigmoid (last bits); largest difference 2e-19 of the largest entry |
| `autodiff/nuts-10d` NUTS on a 10-dimensional Gaussian with a hand-written gradient, 100 warm-up and 100 draws | 29.9 ms (27.7 ms to 35.6 ms) | 7.04 ms (5.72 ms to 7.27 ms) | **4.25x** | same |
| `autodiff/hmc-10d` HMC (10 leapfrog steps) on a 10-dimensional Gaussian with a hand-written gradient, 100 warm-up and 100 draws | 8.15 ms (7.66 ms to 8.83 ms) | 4.50 ms (4.31 ms to 4.87 ms) | **1.81x** | same |

## linalg

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `linalg/solve-400` solve with one 50 x 50 matrix and a batch of 400 right-hand sides, x 5 | 169.9 ms (162.4 ms to 174.2 ms) | 11.8 ms (11.5 ms to 12.2 ms) | **14x** | same |
| `linalg/vmap-solve-400` vmap of solve over 400 vectors with one 50 x 50 matrix, x 5 | 176.1 ms (163.7 ms to 187.5 ms) | 12.0 ms (11.6 ms to 13.1 ms) | **15x** | same |
| `linalg/choSolve` choSolve with a 100 x 100 factor and 50 right-hand sides, x 20 | 20.9 ms (20.4 ms to 22.5 ms) | 14.0 ms (13.6 ms to 15.5 ms) | **1.49x** | same |
| `linalg/cholesky-100` cholesky of a 100 x 100 matrix, x 50 | 18.1 ms (17.0 ms to 19.9 ms) | 12.7 ms (12.6 ms to 13.0 ms) | **1.42x** | same |
| `linalg/eigh-300` eigh of a 300 x 300 symmetric matrix | 257.2 ms (253.7 ms to 287.0 ms) | 78.5 ms (75.5 ms to 93.3 ms) | **3.28x** | same |
| `linalg/eigvalsh-200` eigvalsh of a 200 x 200 symmetric matrix, x 3 | 116.2 ms (109.4 ms to 233.3 ms) | 21.4 ms (20.6 ms to 22.9 ms) | **5.43x** | same |
| `linalg/svd-500x50` svd of a 500 x 50 matrix, x 2 | 38.8 ms (38.6 ms to 39.7 ms) | 14.7 ms (14.2 ms to 15.0 ms) | **2.64x** | differs, decided: the tall SVD reduces by QR first (last bits); largest difference 6e-16 of the largest entry |
| `linalg/qr-300x210` qr of a 300 x 210 matrix | 41.5 ms (41.0 ms to 44.5 ms) | 22.7 ms (22.6 ms to 23.2 ms) | **1.83x** | same |
| `linalg/triangular-solve-200` solveTriangular with a 200 x 200 matrix and 200 right-hand sides, x 5 | 40.3 ms (38.0 ms to 45.7 ms) | 25.8 ms (25.3 ms to 27.0 ms) | **1.56x** | same |
| `linalg/inv-150` inv of a 150 x 150 matrix, x 3 | 24.7 ms (24.3 ms to 25.4 ms) | 13.7 ms (12.9 ms to 14.2 ms) | **1.80x** | differs, decided: the forward inverse is formed from the LU factors, as LAPACK getri (last bits); largest difference 3e-16 of the largest entry |
| `linalg/sylvester-30` solveSylvester for 30 x 30 matrices | 334.8 ms (325.0 ms to 351.5 ms) | 2.76 ms (2.59 ms to 2.86 ms) | **121x** | differs, decided: Bartels-Stewart instead of the Kronecker system (last bits); largest difference 2e-13 of the largest entry |
| `linalg/sylvester-5` solveSylvester for 5 x 5 matrices, x 100 (the size where the new route was reported slower) (15 samples) | 3.21 ms (2.96 ms to 3.61 ms) | 3.73 ms (3.53 ms to 6.56 ms) | 0.86x slower | differs, decided: Bartels-Stewart instead of the Kronecker system (last bits); largest difference 1e-14 of the largest entry |
| `linalg/mvn-covariance-grad` gradient of the log-density of a 30-dimensional normal in its covariance, 200 points, x 5 | 6.04 ms (5.69 ms to 6.53 ms) | 3.60 ms (3.47 ms to 4.32 ms) | **1.68x** | same |

## interpolation

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `interpolation/interp-1000` interp of 1,000 queries on 1,000 knots, x 5 | 52.3 ms (48.6 ms to 65.2 ms) | 359.3 us (331.9 us to 413.4 us) | **146x** | same |
| `interpolation/interp1d-cubic` interp1d with kind cubic on 300 knots, built and evaluated at 300 points | 130.6 ms (112.8 ms to 133.7 ms) | 159.8 us (146.5 us to 169.4 us) | **817x** | differs, decided: the spline kinds fit one spline (last bits); largest difference 2e-18 of the largest entry |
| `interpolation/make-interp-spline` makeInterpSpline of 300 points, evaluated at 300 points | 28.1 ms (27.2 ms to 30.8 ms) | 151.0 us (149.6 us to 165.4 us) | **186x** | same |
| `interpolation/regular-grid` regularGridInterpolator on a 100 x 100 grid, 1,000 queries, x 10 | 163.7 ms (158.4 ms to 173.9 ms) | 1.25 ms (1.20 ms to 1.32 ms) | **131x** | same |

## fft

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `fft/real-1000` rfft of real input of length 1,000, x 200 | 39.4 ms (38.6 ms to 42.9 ms) | 1.86 ms (1.79 ms to 1.93 ms) | **21x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 2e-16 of the largest entry |
| `fft/complex-1000` fft of complex input of length 1,000, x 200 | 38.3 ms (36.2 ms to 64.5 ms) | 3.83 ms (3.58 ms to 4.39 ms) | **10x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 1e-16 of the largest entry |
| `fft/real-1024` rfft of real input of length 1,024, x 196 | 9.12 ms (8.72 ms to 9.80 ms) | 2.03 ms (1.96 ms to 2.13 ms) | **4.49x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 7e-17 of the largest entry |
| `fft/complex-1024` fft of complex input of length 1,024, x 196 | 6.25 ms (6.13 ms to 6.96 ms) | 3.09 ms (3.00 ms to 3.17 ms) | **2.03x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 5e-17 of the largest entry |
| `fft/real-4096` rfft of real input of length 4,096, x 49 | 7.60 ms (7.03 ms to 7.99 ms) | 2.05 ms (1.98 ms to 2.17 ms) | **3.70x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 5e-17 of the largest entry |
| `fft/complex-4096` fft of complex input of length 4,096, x 49 | 6.35 ms (5.92 ms to 6.97 ms) | 3.14 ms (3.01 ms to 3.24 ms) | **2.02x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 3e-17 of the largest entry |
| `fft/real-10000` rfft of real input of length 10,000, x 20 | 74.7 ms (68.9 ms to 80.8 ms) | 2.28 ms (2.16 ms to 2.84 ms) | **33x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 6e-17 of the largest entry |
| `fft/complex-10000` fft of complex input of length 10,000, x 20 | 72.5 ms (67.6 ms to 80.2 ms) | 3.75 ms (3.56 ms to 3.87 ms) | **19x** | differs, decided: mixed-radix transforms, real input at half length (last bits); largest difference 9e-16 of the largest entry |

## special

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `special/erf-1e5` erf of 1e5 values, x 2 | 48.0 ms (47.2 ms to 54.1 ms) | 5.00 ms (4.86 ms to 5.65 ms) | **9.60x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 8e-16 of the largest entry |
| `special/ndtr-1e5` ndtr of 1e5 values, x 2 | 149.7 ms (136.3 ms to 156.1 ms) | 5.76 ms (5.53 ms to 7.50 ms) | **26x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 1e-15 of the largest entry |
| `special/ndtri-2e4` ndtri of 2e4 probabilities, x 2 | 117.3 ms (111.0 ms to 153.4 ms) | 5.27 ms (4.94 ms to 5.82 ms) | **22x** | differs, decided: FDLIBM rational forms (last bits, within the 1e-10 tier); largest difference 2e-15 of the largest entry |
| `special/betainc-grad` gradient of the sum of betainc(2, 3, x) in x over 2,000 points, x 5 | 38.4 ms (34.8 ms to 49.5 ms) | 11.2 ms (11.1 ms to 20.7 ms) | **3.41x** | same |
| `special/normal-expectation` normalExpectation of x^2 and sin x by 20-point rules at 1,000 means and scales, x 200 | 17.6 ms (14.2 ms to 35.0 ms) | 1.40 ms (1.04 ms to 2.31 ms) | **13x** | same |
| `special/gauss-hermite-64` gaussHermite(64) nodes and weights, x 100 | 151.3 ms (141.6 ms to 257.2 ms) | 128.4 us (99.8 us to 148.7 us) | **1178x** | same |

## distances

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `distances/cdist-500` cdist of 500 x 8 against 500 x 8, x 3 | 136.7 ms (106.3 ms to 192.3 ms) | 10.6 ms (8.73 ms to 17.3 ms) | **13x** | same |
| `distances/distance-matrix-1000` distanceMatrix of 1,000 points in 3 dimensions | 163.4 ms (140.8 ms to 276.3 ms) | 12.4 ms (8.56 ms to 15.0 ms) | **13x** | same |
| `distances/brute-knn-500` brute-force 5 nearest neighbours of 500 queries among 1,000 points in 8 dimensions | 241.5 ms (209.9 ms to 403.3 ms) | 10.5 ms (8.97 ms to 21.9 ms) | **23x** | same |
| `distances/dbscan-500` DBSCAN on 500 points in 3 dimensions | 104.7 ms (94.2 ms to 371.6 ms) | 44.1 ms (30.1 ms to 48.6 ms) | **2.38x** | same |

## random

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `random/normal-1e6` normal draws, 1e6 values (25 samples) | 59.4 ms (53.9 ms to 89.1 ms) | 52.2 ms (48.8 ms to 105.1 ms) | 1.14x (within the noise) | same |
| `random/uniform-1e6` uniform draws, 1e6 values | 40.3 ms (38.5 ms to 66.2 ms) | 32.8 ms (32.0 ms to 38.3 ms) | **1.23x** | same |

## learners

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `learners/decision-tree` decision tree classifier, 1,000 x 10, depth 8: fit and predict | 177.8 ms (146.5 ms to 235.6 ms) | 15.7 ms (14.2 ms to 21.3 ms) | **11x** | same |
| `learners/random-forest` random forest classifier, 100 trees, 500 x 10: fit and predict | 803.2 ms (690.9 ms to 1.03 s) | 294.8 ms (239.5 ms to 349.9 ms) | **2.72x** | same |
| `learners/gradient-boosting` gradient boosting regressor, 20 stages of depth 3, 500 x 10: fit and predict | 110.6 ms (100.8 ms to 149.0 ms) | 28.5 ms (25.3 ms to 51.2 ms) | **3.88x** | same |
| `learners/hist-boosting` histogram gradient boosting classifier, 20 iterations, 1,000 x 10: fit and predict | 118.2 ms (106.8 ms to 155.0 ms) | 41.6 ms (34.4 ms to 133.8 ms) | **2.84x** | same |
| `learners/kmeans` k-means with 5 clusters on 2,000 x 2 | 41.3 ms (28.2 ms to 130.6 ms) | 9.11 ms (5.51 ms to 26.4 ms) | **4.53x** | same |
| `learners/group-lasso` group lasso over 20 penalties, n = 100, d = 12, 4 groups | 14.8 ms (11.3 ms to 17.5 ms) | 8.24 ms (6.83 ms to 13.0 ms) | **1.80x** | differs, decided: solves on the Gram form (iterates differ in the last bits); largest difference 7e-17 of the largest entry |
| `learners/enet-path` four elastic-net paths of 100 penalties, 442 x 10 (l1 ratios 1, 0.7, 0.5, 0.1) | 207.0 ms (163.8 ms to 385.7 ms) | 6.73 ms (4.35 ms to 10.8 ms) | **31x** | differs, decided: solves on the Gram matrix (last bits); largest difference 1e-17 of the largest entry |
| `learners/linprog-small` linprog on the 256 separability programs of 8 points in the plane (3 variables, 8 rows) | 126.3 ms (109.2 ms to 179.8 ms) | 28.4 ms (26.4 ms to 33.8 ms) | **4.45x** | same |

## sessions

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `sessions/toy-session` a session of 100,000 steps of a counting method, logging every 100 steps | 27.1 ms (26.6 ms to 28.4 ms) | 23.3 ms (22.7 ms to 23.9 ms) | **1.16x** | same |
| `sessions/ep-radon-logs-off` expectation propagation on the radon model, session with the logs off | 2.61 s (2.28 s to 3.10 s) | 1.73 s (1.51 s to 2.49 s) | **1.51x** | same |
| `sessions/ep-sweep-10000` one factor-granularity EP sweep over a chain of 10,000 factors | 1.56 s (1.51 s to 1.66 s) | 127.5 ms (124.8 ms to 155.0 ms) | **12x** | same |

## splines

| Workload | Before | After | Gain | Result |
| --- | --- | --- | --- | --- |
| `splines/cubic-spline-1024` cubicSpline on 1,024 knots, built and evaluated at 1,024 points | 4.06 s (3.62 s to 5.89 s) | 705.3 us (642.8 us to 1.02 ms) | **5756x** | differs, decided: banded solve (last bits); largest difference 2e-19 of the largest entry |
| `splines/vmd` variational mode decomposition with 3 modes of a signal of 1,000 samples | 34.3 ms (31.7 ms to 42.8 ms) | 5.29 ms (5.06 ms to 5.97 ms) | **6.49x** | differs, decided: the FFT is mixed-radix now (last bits); largest difference 1e-18 of the largest entry |
| `splines/rademacher-20000` empirical Rademacher complexity of 10 hypotheses on 50 samples, 20,000 sign draws | 875.0 ms (721.6 ms to 1.01 s) | 117.8 ms (108.7 ms to 131.0 ms) | **7.43x** | same |
