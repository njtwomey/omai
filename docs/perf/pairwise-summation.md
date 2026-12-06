# Pairwise summation (tensor review TB-22)

Sums along a contiguous axis add in numpy's blocked pairwise order. This page is what changed, what did not, what it measured
and every pin that moved with it. The decision is the owner's (`docs/code-review/decisions.md`, "Summation order").

## The scheme

numpy's `pairwise_sum` (`numpy/core/src/umath/loops_utils.h.src`), as `pairwiseSumRange(xs, start, n)` in `base/numbers.ts`:
- fewer than 8 numbers: added in order from zero;
- up to 128: eight running sums, one per position modulo 8, over the first `n - n % 8` numbers, combined as
  `((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))`, then the remaining numbers added to that in order;
- above 128: the first half (`n / 2` rounded down to a multiple of 8) and the rest, each summed this way, then added.

A sum of `-0` is `+0`, as before and as numpy's. The kernel exists twice in the file, one for `Float64Array` and one for any array
like: a single copy called with all three kinds of storage was about ten times slower (the call site turned megamorphic).
`pairwiseSum` (and so `meanOf` and `varianceOf`) takes the same scheme.

## What uses it

| Place                                                                                                                                                              | Order now                                                                                           |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------- |
| `sum`, `mean`, `variance`, `std`, `norm` along an axis that is contiguous in memory (the last axis, or every axis when the reduction is over all of them), float64 | pairwise                                                                                            |
| the same for float32                                                                                                                                               | each row widened to float64, summed pairwise, rounded once (float32 keeps its float64 accumulation) |
| the sums inside the fused `logsumexp`, its gradient pass and `softmax` along the last axis                                                                         | pairwise (the exponentials are formed inside the eight-sum leaf, not stored)                        |
| the row statistics (mean, variance, the two backward sums) of the fused layer and RMS normalisation, group and instance normalisation                              | pairwise                                                                                            |
| `pairwiseSum`, `meanOf`, `varianceOf` of `base`                                                                                                                    | pairwise                                                                                            |

The fused kernels equal the composition of tensor operations bit for bit, as before, because both sum in this order; the
tests compare them at lane lengths around the block sizes (7, 8, 9, 100, 127 to 130, 257, 1000, 3000).

## What stayed in order, and why

- **Sums down a column and over a block of leading axes** (an inner stride above 1): numpy adds the rows in order for axis 0 of a
  C-ordered array, so staying in order is what matches it. The cases `long/sum/columns` of the fixture check this.
- **Axes with a gap** (`foldStrided`): kept in order on purpose. The channel statistics of batch normalisation and the
  gradients of the scale and shift are bit-coupled to it by the fused normalisation kernels, and making them pairwise would
  change those without a gain (their strides are not contiguous).
- **`cumsum`**: a scan is sequential in numpy too.
- **`int32` and `bool`**: exact whatever the order.
- **The BLAS kernels** (`ddot`, `dnrm2`, `dgemv` and the matrix products): fixed-order kernels with the order of the reference
  BLAS, which `np.dot` and `np.linalg.norm` (a dot) use. Not changed, as decided. The fixture case `long/norm/2` is therefore at the
  default tolerance and not exact.
- **The fused bandwidth criteria of `stats/_bandwidth.ts`**: sums over the n x n pairs added in storage order by loops that
  never hold the pairs. A pairwise sum over them would need the pairs in memory. Against the tensor expressions they replaced,
  which are pairwise now, they agree to a few units in the last place (the test checks 1e-12 and the criterion to the bit
  against the expression with its sums in order).
- **The sums of other `lib/` code** that run their own loops (`kahanSum`, the numerics routines that accumulate in a loop)
  are not touched; the tensor sums and `pairwiseSum` are the two places that changed.

## Measured

One process, the engine of the commit before this change against the engine after it, alternating, the smallest of 15 to 40
repeats of three rounds. Float64, values in (-0.5, 0.5), a loaded shared machine (load average 16 to 24): read ratios within
10% as no change. Ratio is after over before.

| Shape       | Axis        | `sum` | `mean` | `variance` |
| ----------- | ----------- | ----- | ------ | ---------- |
| 1e5         | all         | 0.55  | 0.53   | 0.61       |
| 100 x 1000  | -1 (rows)   | 0.49  | 0.50   | 0.81       |
| 100 x 1000  | 0 (columns) | 1.03  | 1.01   | 1.00       |
| 1000 x 100  | -1          | 0.54  | 0.54   | 0.82       |
| 1000 x 100  | 0           | 0.99  | 0.99   | 0.92       |
| 1e6         | all         | 0.49  | 0.50   | 0.73       |
| 1000 x 1000 | -1          | 0.50  | 0.49   | 0.83       |
| 1000 x 1000 | 0           | 1.01  | 1.00   | 1.00       |

Absolute times: `sum` of 1e6 numbers 1.00 ms before, 0.49 ms after; `variance` 5.2 ms before, 3.8 ms after. Sums down columns are
unchanged by design. The fused `logsumexp` over long rows is 1.04x faster, `softmax` over rows of 10 about 16% slower (the
call per row costs more than eight accumulators save; rows under 8 are summed in an inline loop in the callers).

## Accuracy

The sum of six datasets against `math.fsum` (exactly rounded; the sets of 1e5 also against `mpmath` at 60 digits, which agrees), with
numpy 2.5.4, a Neumaier compensated sum and the plain running sum for comparison. Error in units in the last place of the exact sum.

| Dataset                                       | n   | numpy               | engine after | engine before (running sum)               | Neumaier |
| --------------------------------------------- | --- | ------------------- | ------------ | ----------------------------------------- | -------- |
| uniform [0, 1)                                | 1e6 | 0                   | 0            | 0                                         | 0        |
| a million tenths (exact sum 100000)           | 1e6 | 2                   | 2            | 91,600 (1.3e-11 relative)                 | 0        |
| cancelling, magnitudes 1 to 1e8, random signs | 1e6 | 1                   | 1            | 258 (5.6e-14)                             | 0        |
| cancelling, magnitudes 1 to 1e8, random signs | 1e5 | 0                   | 0            | 23 (2.6e-15)                              | 0        |
| 1 + 1e-9 u, u in (-0.5, 0.5)                  | 1e5 | 0                   | 0            | 34 (5.0e-15)                              | 0        |
| 1e16, then 99,998 ones, then -1e16            | 1e5 | 99,986 (rel 1.2e-4) | 99,986       | 0 (rel 1: every one is lost against 1e16) | 99,998   |

(The last row is the case that no uncompensated order solves; the engine now gives numpy's result, the running sum gave 0.)
In every dataset the engine's sum is numpy's bit for bit, and so is the variance (`np.var`; the exact variance, by fractions, is
within 1 unit in the last place of both on the sets that have a well-conditioned variance, and the engine's before was 32 and
about 2e6 units off on the cancelling and the offset sets).

The one-off scripts that made these numbers are not kept in the repository (they ran from the scratch directory, numpy and
`math.fsum` as the references); the tests keep the closed forms: a million tenths against the exact BigInt sum within two
units in the last place (`base/numbers.test.ts`, `tensor/ops/reduce.pairwise.test.ts`), and numpy's own routine transcribed
as the reference for the order (`numbers.test.ts`, bit equality at lengths 0 to 4097).

## The fixture

`oracle/cases/tensor/ops/reduce.py` gains 26 cases (`long/...`): `sum`, `mean`, `variance`, `std` and `logsumexp` over rows of 1000 and
4097 (unit and wide-range data), down the columns of a 1000 x 3 array and over a whole 40 x 50 array, and the norm of a vector of
1000. The first four are at tolerance 0 (the same bits as numpy); `logsumexp` (the exponential of the two libraries differs) and
`norm` (numpy takes a BLAS dot) at the default 1e-12. All 283 cases of `ops.golden.test.ts` pass. No other fixture moved: every
other golden test in the domains that ran passed unchanged, so no other fixture was regenerated.

## Pins retaken

The hash pins named here have since been replaced by reference tests (`*.references.test.ts`: the definition by brute force, closed forms and invariants, with tolerances); the table is the record of what moved when the sums changed order.

Each of these failed with the new order and passed again with the sums added in storage order (the kernels switched to a plain
loop for the check, then restored), so the change is the order of the additions and nothing else. Hash pins cannot say how far a
number moved; the others say it.

| Test file                                                          | What moved                                                                                                                                                                                                                                                                                                                                                                   |
| ------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tensor/ops/linear.test.ts` (`PINNED.taylor`)                      | one entry, one unit in the last place (7e-16 relative)                                                                                                                                                                                                                                                                                                                       |
| `optim/minimize/lbfgsb.test.ts`                                    | five trajectories: values one unit in the last place; the free n = 20 run now ends after 117 iterations (115 before) and the memory-20 run after 157 (159), both converged; function counts 139 to 144 and 191 to 195                                                                                                                                                        |
| `optim/optimiser-steps.test.ts`                                    | two hashes (`adam after clipping` and `lamb`: the global norm and the trust ratio are sums of squares of 12 entries)                                                                                                                                                                                                                                                         |
| `dists/distribution.guards.test.ts`                                | two hashes of one family's pins                                                                                                                                                                                                                                                                                                                                              |
| `numerics/quadrature/adaptive.algorithm.test.ts`                   | the error estimate of one capped run, 1.0295454516688618e-5 to 1.0295454516695557e-5 (6.7e-13 relative; the value is the same)                                                                                                                                                                                                                                               |
| `nn/blocks/scans.pins.test.ts`, `nn/functional/scans.pins.test.ts` | the hashes of the gradients (the values did not move): the sums over batch and time of the backward pass                                                                                                                                                                                                                                                                     |
| `cluster/spectral.pins.test.ts`                                    | three hashes (the degree sums of the affinity matrix)                                                                                                                                                                                                                                                                                                                        |
| `datasets/classification.test.ts`                                  | four hashes of the mixture generators: the data did not move, the posterior and the program's log density moved by up to 3e-15 relative                                                                                                                                                                                                                                      |
| `signal/filters/apply.test.ts`                                     | one gradient entry, one unit in the last place                                                                                                                                                                                                                                                                                                                               |
| `gp/regression.test.ts`                                            | the fit by optimiser: theta 4e-13 and 6.5e-12 relative, the log marginal likelihood 3e-14, the predictions up to 1.1e-12 (the optimiser stops on a tolerance)                                                                                                                                                                                                                |
| `tune/bayesian-loop.test.ts`                                       | the points refined by L-BFGS-B: 1.2e-10, 1.4e-10 (two refined starts), 8.1e-10 (the argmin of the acquisition) and 9e-10 (a point of the Branin run), against closeTo tolerances of 5e-11 and 5e-10; the same stopping rule ends at another point of a flat valley                                                                                                           |
| `fairness/preprocessing.test.ts`                                   | the fair-representation fit ends at another point of a flat valley (prototype (4.757, 6.175) to (3.645, 5.217), objective 0.707986 to 0.707991); the test already documents that one unit in the last place of one feature moves this fit between such points (TB-21)                                                                                                        |
| `gam/penalised.pins.test.ts`                                       | `outer-gaussian` and `outer-tensor`: the criterion of the first outer steps by 1.3e-9 and 2.3e-9 relative (a far start on a nearly flat criterion), the last two by 1e-16; smoothing parameters, degrees of freedom, deviances and scale by up to 1.2e-11; the coefficients of the tensor fit by up to 1.5e-10. The comparison is at 1e-10, so these are findings, see below |
| `probprog/variational/engines/_monitor.test.ts`                    | five window means, one unit in the last place                                                                                                                                                                                                                                                                                                                                |
| `probprog/variational/engines/laplace.test.ts`                     | the floored-scale model ends `failed` (the Cholesky factor of the singular Hessian does not exist with the new order of eight sums) where it ended `completed` with the singular covariance said in words; the test now allows both, as its sibling for the centred model does, and keeps the boundary check                                                                 |
| `stats/_bandwidth.test.ts`                                         | the criterion to the bit against the expression with its sums in storage order; the criterion and its derivative against the expressions as they are to 1e-12 (the derivative cannot be compared in order: the sums that fold the cotangent of a scalar are the tensor's)                                                                                                    |
| `nn/functional/normalisation.fused.test.ts`                        | the reference chain of instance normalisation now takes the statistics of each lane (the tensor `mean` and `variance` over the spatial axes) instead of batch normalisation of the batch folded into the channels, whose sums over axes with a gap stay in order and so no longer equal the fused rows                                                                       |

### Findings for the owner

- The outer GAM iteration is sensitive: a last-bit change of its inputs moves the first criteria by 1e-9 and a tensor fit's
  coefficients by 1.5e-10, past the 1e-10 of its pins. The pins were retaken with the numbers recorded above.
- The L-BFGS-B based tests (the Bayesian loop, the fair representation, the GP fit, the trajectories) end at other points of flat
  valleys after a last-bit change. The solver's stopping rule, not the sums, decides how far they move.
- The floored-scale Laplace fit sits on a singular Hessian: whether its Cholesky factor exists is a matter of the last bits.
- Not run, by the standing light-testing order: `message-passing`, `probprog/ep`, `probprog/model` and `probprog/inference`, the
  EP and VI digests and the full gate. They sum with the tensor `sum` and may hold pins that moved; a run of them, and of the
  digests, belongs to the main session. The two tests with explicit time limits (`bayesian-gam-ep.test.ts` ARD at 30 s,
  `guides-semi-implicit.test.ts` bimodal at 120 s) pass alone and time out on this loaded machine in a batch, as they do with the old order.
