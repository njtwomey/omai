# Random and distribution layer review (2026-11-14)

A read-only correctness review of `packages/engine/src/lib/random` (keys, the Philox generator, the samplers, permutations and
selections, `Context` key derivation) and `packages/engine/src/lib/dists` (continuous, discrete and multivariate families,
`exponential-family`, `conjugacy`, `divergences`, `relaxed`, `compose`, `bijectors/`). Nothing in the source, tests or fixtures
was changed. Every finding was reproduced by running it, except where the text says "derived" (worked out by hand from the code)
or "suspected". The one-line reproductions can be pasted into a scratch script
(`node --conditions=source --experimental-transform-types`).

Two earlier reviews are on main and are not repeated: `docs/numerics-review.md` (ids `N-F01` to `N-F38`: special functions,
linear algebra) and `docs/autodiff-review.md` (ids `A-F01` to `A-F31`). Where a finding here has its root in a function they
cover I cite the id. Ids in this document: `R` random, `D` distributions (including divergences, conjugacy, relaxed and
exponential-family), `B` bijectors.

## How this was measured

- Random generation: `philox4x32` checked against its published test vector (it is in the file's `@example`). Statistics at
  1e6 and 1e7 words of one key, then the key relationships (below). The machine was loaded by other agents, so the large runs are
  single, niced, and the sample sizes of the permutation and selection tests are 2e5, not 1e6; I say so where it matters.
- Distributions: a grid of 181 parameter sets over 37 univariate families (continuous and discrete) against scipy 1.x from the main
  checkout's `.venv`: at each set the `logProb`, `cdf`, `sf`, `logCdf`, `logSf` at the quantiles `1e-300 ... 1 - 1e-15` (and the upper
  tails `1e-300 ... 1e-3`), the support edges and one ulp outside them, `ppf` and `isf` at the same probabilities, `mean`, `variance`
  and `entropy`: about 19,000 numbers, 8,700 of them at points whose tail probability is at least 1e-8. Where scipy and the engine
  disagreed I judged the two with mpmath (30 to 80 digits) or by integrating the engine's own density; scipy was wrong more than
  once (listed under "scipy errors that are not engine errors"), so a disagreement alone is not a finding.
- Samplers: 107 sampler configurations at 1e5 draws each, Kolmogorov-Smirnov (continuous) or Pearson chi-square (discrete, bins
  pooled to an expected count of 5) against the scipy distribution. The algorithm switch points are in the set: gamma shape
  0.001 / 0.01 / 0.3 / 0.99 / 1 / 1.01 / 3 / 100 / 1e4, Poisson 29.9 / 30 / 30.1 / 100 / 1e4 / 1e7, binomial with `n min(p, 1 - p)`
  at 29.0 / 30 / 30.3, 60 and 1e6, Student t with 0.05 to 30 degrees of freedom.
- Platform dependence: `perturb.ts` (copied from `scratchpad/cifix/`, not edited) moves `exp`, `log`, `sin`, `cos`, `tan`, `pow`,
  `log1p`, `expm1`, `tanh`, `sinh`, `cosh` by one ulp in 10 percent of calls; I ran each sampler at the same key without and with it
  and compared the output bit for bit. This stands in for x64 against arm64 V8; I could not run on x64.
- Bijectors: forward and inverse over `-1e5 ... 1e5`, log-determinants against mpmath (elementwise) and against central finite
  differences of the Jacobian (structured, dimension 1 to 12).
- Counts quoted with a key are for the keys used in the scripts; the rates are properties of the samplers and vary with the key within sampling error.
- Scripts are in the scratchpad (`scratchpad/corerandom/`) and are not committed. Timings are arm64 Node 24 under load, so only
  orders of magnitude are meaningful.

## Contents

1. Summary and top ten
2. Findings, ranked within each area (random R01 to R08, distributions D01 to D23, bijectors B01 to B02)
3. Determinism contract across platforms (measured table)
4. Scipy errors that are not engine errors
5. What is solid
6. Test gaps
7. Improvements
8. What I could not examine

---

## 1. Summary

33 findings.

| Severity                                                       | Count |
| -------------------------------------------------------------- | ----- |
| wrong result                                                   | 7     |
| silent inaccuracy                                              | 11    |
| crash or NaN (non-finite or thrown where the answer is finite) | 3     |
| fragile                                                        | 5     |
| performance                                                    | 1     |
| API                                                            | 6     |

The generator and the key discipline are in very good shape: Philox4x32-10 passed every statistical test at 1e7 words, every
avalanche and sibling-stream test, and the integer samplers (Poisson, binomial, categorical, permutation, subsample, choice) are
platform independent for practical purposes. The distribution layer is accurate to about 1e-14 over the bulk for the
well-trodden families and the bijector log-determinants agree with finite differences to 1e-9 at every dimension tested. The
defects are at the edges: samplers that are built on quantile functions or on ratios of gamma variates break in the far tail or
for small shapes, tails of families that fall back on the `1 - cdf` defaults of `defineDistribution`, a few numerically
integrated entropies, and integer type limits.

### Top ten

1. **D01** `truncatedNormal(...).sample`/`rsample`/`ppf` return `Infinity` once the lower bound is above about 7.5 standard deviations
   (`truncatedNormal(0, 1, 8, 9)`: 17 percent of draws bad; `(30, 31)`: all `Infinity`; `(-40, -39)`: all `-Infinity`).
2. **D02** `beta(a, b)`, `dirichlet(alpha)` and `fDistribution` samples are `NaN` for small shapes: `beta(1e-3, 1e-3)` 22.7 percent
   `NaN`, `dirichlet([1e-3, 1e-3, 1e-3])` 10.4 percent all-`NaN` rows, `dirichlet([1e-5, 1e-5])` 98.5 percent (the `random.beta` and
   `random.dirichlet` in the layer below use logarithms and give none).
3. **R07** Every continuous sampler differs in the last bit between platforms for 1 to 20 percent of its draws (measured by
   perturbation: normal 12.5 percent, exponential 10 percent, gamma 0.2 to 20 percent, beta 13 to 15 percent, von Mises 17 percent);
   the integer samplers do not (0 of 20,000 for every one). A test that compares continuous draws exactly passes on one platform and
   fails on the other.
4. **D03** The F distribution loses its heavy tail: `fDistribution(3, 0.1).cdf(6.05e18)` is `1` (true `0.9`),
   `.ppf(0.9)` is `Infinity` (true `6.05e18`), `fDistribution(1, 1).ppf(1 - 1e-15)` is `Infinity` (true `4.05e29`).
5. **R02** Integer draws that do not fit an int32 wrap silently in `randint` (low bound), `subsample` and `multinomial`:
   `subsample(key, 3e9, 5)` returns negative indices, `multinomial(key, 3e9, [1], 1)` returns `-1294967296`.
6. **D04** The `defineDistribution` defaults (`isf = ppf(1 - q)`, `sf = 1 - cdf`, `logCdf = log(cdf)`) are used by many families although
   the contract says every family supplies its own: `skewNormal(0, 1, 0).isf(1e-300)` is `Infinity` (true `37.05`), the
   `isf(1e-15)` of the inverse Gaussian is off by 2e-4, `uniform`, `triangular`, `frechet`, `cauchy` lose one digit per decade of tail.
7. **D07** `gamma(1, r)`, `chi2(2)`, `erlang(1, r)` and `weibull(1, s)` have `logProb(0) = NaN` (true `log r`, `-0.693`, `log r`, `-log s`).
8. **D11** The numerically integrated entropies are wrong where the quadrature bulk is mis-sized:
   `inverseGaussian(1, 1000).entropy()` is `-7.0048` (true `-2.0357`), `noncentralChi2(50, 1000)` `4.834` (true `5.577`), `johnsonSU(-2, 0.5, 3, 4)`
   `4.295` (true `6.863`).
9. **D12** The generalised extreme value distribution is not smooth in `xi` near 0: `variance` at `xi = 1e-9` is `9992` (true `14.804`), `cdf` has
   relative error 7e-8.
10. **D08** `gammainc(a, x)` is `NaN` for `x >= 1e150` (not in the numerics review), so the gamma, chi-square and Erlang `cdf`, `sf`,
    `logCdf`, `logSf` are `NaN` there, and `negativeBinomial(...).cdf(1e308)` is `NaN`.

---

## 2. Findings

Format: id, title, severity, location, minimal reproduction (observed against reference and how the reference was got), suggested
fix. Paths are under `packages/engine/src/lib/` and line numbers are of the main checkout at the time of the review.

### Random (`random/`)

#### R01 `categorical` rejects weights that are valid but overflow, and a `+Infinity` logit

Severity: API (crash). `random/discrete.ts:70-80` (`cumulative`), `:118-123` (`categorical`).

`cumulative` sums the raw weights, so two weights of `1e308` give an infinite total, and the logits path computes `exp(x - max)`
which is `NaN` for `x = max = Infinity`.

```ts
categorical(key(0), [1e308, 1e308], [4]) // throws value "weights must be non-negative with a positive finite sum"; the distribution (0.5, 0.5) is valid
categorical(key(0), [Infinity, 0], [4], { logits: true }) // throws; a logit of +Infinity is a point mass on category 0
categorical(key(0), [-Infinity, -Infinity], [4], { logits: true }) // throws (correct: no mass)
```

Reference: the exact normalised probabilities. The same function with `[1e-300 ...]` and `[-1000, ...]` logits is exact (chi-square
p = 0.31 at 2e5 draws), so only the overflow end is affected.
Fix: divide by the largest weight before summing (as the logits path already subtracts the maximum), and treat a `+Infinity`
logit as a point mass on the (first) such entry.

#### R02 Integer draws that do not fit an `int32` wrap silently in `randint`, `subsample` and `multinomial`

Severity: wrong result. `random/discrete.ts:14-23` (`ints` checks only `v <= INT32_MAX`), `:158-171` (`multinomial` writes an
`Int32Array` directly), `random/permutation.ts:155-157` (`subsample`).

```ts
randint(key(2024), [4], -3e9, -2e9).data // [1898657169, -2015401266, 1641251502, -2102103551]   every value is outside [-3e9, -2e9)
subsample(key(2024), 3e9, 5).data // [-1601277948, -1341171097, 1038852618, 1725805924, 1811069618]  negative "indices"
multinomial(key(2024), 3e9, [1], 1).data // [-1294967296]   (3e9 mod 2^32 as a signed int)
```

Reference: arithmetic. `poisson`, `binomial` and `geometric` go through `ints` and throw for a draw above `2147483647`
("does not fit an int32"), which is the right behaviour; the three above skip or half-implement it.
Fix: check both ends in `ints` (`v >= -2147483648`), route `subsample` (when `n > 2^31`) and `multinomial` (when `n > 2^31`) through it
or return `float64`; also say in the docs that counts above `2^31 - 1` are not supported (a float64 tensor would remove the limit).

#### R03 Key paths hash names to 32 bits, so independent names can share randomness

Severity: fragile. `random/key.ts:134-139` (`hashName`, FNV-1a, 32 bits), `:149-163` (`keyFromPath`); used by `Context.key` (`context/context.ts`).

A name is folded in as one 32-bit word, so any two names with the same FNV-1a hash get the same key, and a numeric part equal to the hash
of a name does too.

```ts
// over all 4-character names from [a-z0-9_] (1,874,161 names): 580 collide with an earlier name
keyFromPath(7, 'gv_u').words // same words as ...
keyFromPath(7, '15xa').words
```

Reference: counted by enumeration (expected from the birthday bound: `1.87e6^2 / (2 * 2^32) = 408`, observed 580). With a few hundred
names the chance is negligible, but a context that names parts by data (feature names, stage names, ids) can hit it silently, and
the two parts then draw the same numbers.
Fix: hash to 64 bits (two independent FNV variants, or the 53-bit cyrb53) and fold both words in; keep the 32-bit numeric parts
distinct from hashed names by folding a type tag first.

#### R04 `uniform(low, high)` can return `high`, against its documented `[low, high)`

Severity: wrong result (probability 2^-53 per draw in the generic case; certain at that draw for narrow ranges at a large offset).
`random/continuous.ts:61` (`low + (high - low) * u`).

`unitDouble` returns at most `1 - 2^-53`. For `low = 1, high = 2` the largest draw is `1 + (1 - 2^-53) = 2 - 2^-53`, which is not
representable and rounds to even: `2`.

```ts
1 + (2 - 1) * (1 - 2 ** -53) // 2            (high is excluded by the documentation)
100 + 2 ** -46 * (1 - 2 ** -53) === 100 + 2 ** -46 // true
```

Reference: arithmetic. numpy and JAX have the same property and handle it with a `max`/`nextafter` clamp.
Fix: `Math.min(low + (high - low) * u, nextDown(high))` when `high > low`, or document the closed interval for non-unit ranges.

#### R05 `choice` without replacement builds an n-length permutation and checks weights inconsistently

Severity: performance (and API). `random/permutation.ts:93` (hand-built `new Array(n).fill(1)`, which the repository convention forbids),
`:97-99`, `:100-110`.

```ts
choice(key(0), 2e7, 2, { replace: false }) // 6.2 s, 80 MB: a full permutation of 2e7 for 2 indices. subsample(key(0), 2e7, 2) takes < 1 ms
choice(key(0), 3, 2, { replace: false, weights: [1, NaN, 1] }).data // [2, 0]: the NaN weight is silently treated as zero
choice(key(0), 3, 2, { replace: true, weights: [1, NaN, 1] }) // throws value (correct); a weight of -1 behaves the same way
```

Reference: timing, and the two calls above. The weighted Efraimidis-Spirakis path is correct (ordered pairs of `[1, 2, 3, 4, 0.5]`
against the exact sequential probabilities: chi-square p = 0.75 at 2e5 draws).
Fix: use Floyd (`subsample` order-randomised) when `size << n` and there are no weights; validate the weights the same way in both
branches (`!(w >= 0)` throws).

#### R06 Size arguments are not validated; input limits are undocumented

Severity: API. `random/permutation.ts:26-28` (`permutation`), `random/discrete.ts` (`poisson`, `binomial`, `geometric`).

```ts
permutation(key(0), -1) // RangeError "Invalid typed array length: -1" (not an OmaiError)
permutation(key(0), 2.5) // OmaiError shape "data of length 2 does not fill shape [2.5]"
permutation(key(0), NaN) // OmaiError shape "data of length 0 does not fill shape [NaN]"
choice(key(0), 0, 0) // throws categorical "weights must be non-negative with a positive finite sum" (an empty selection from an empty population)
poisson(key(0), 3e9, [1]) // throws "a draw of 3000000000 does not fit an int32" (correct, but undocumented: rates above about 2.1e9 cannot be drawn)
```

Fix: validate `n` as a non-negative integer with code `value` in `permutation`, `choice`, `shuffle`; return an empty tensor for `choice(key, 0, 0)`;
document the int32 output limit on every integer sampler.

#### R07 Continuous draws are not bit-identical across platforms; integer draws are

Severity: fragile (by construction; the measured rates are the finding). Section 3 has the table.

The generator itself (Philox on `Math.imul` and float64 arithmetic that is exact) and `unitDouble` are bit-identical everywhere. Every
continuous sampler then applies `Math.log`, `Math.exp`, `Math.sin`, `Math.cos`, `Math.tan` or `Math.pow`, which differ in the last
bit between V8 on x64 and arm64 for about 9 percent of inputs. A one-ulp move of those functions at rate 0.1 changed
12.5 percent of normal draws, 10 percent of exponential, 10 percent of Laplace and logistic, 10 percent of Cauchy, 17.7 percent of Gumbel,
17 percent of von Mises, 13 to 15 percent of beta, 20 percent of Dirichlet entries, 13 percent of multivariate normal entries: by at most
2e-16 relative in most cases, but by 4e-13 (Gumbel, the double logarithm), 8e-13 (multivariate normal, the cancellation in the
matrix product) and 8e-11 (von Mises, `atan2` of a `sin`/`cos` pair). All integer-valued samplers gave 0 differences in 20,000 draws
because their decisions compare a uniform against a threshold that is a transcendental function of the parameters, and a one-ulp
change flips such a decision with probability about 1e-16 per draw (derived).
Fix: nothing to change in the samplers (a platform-independent `log` would cost speed for no practical gain). Tests that fix a key
and compare continuous draws must use a tolerance (1e-12 relative covers all of the above except Gumbel, von Mises and
multivariate normal, which need 1e-9), or compare integer-valued functions of the draw.

#### R08 Small-shape gamma, chi-square and Student t draws underflow to exact zeros or infinities

Severity: fragile (the limit is the double format; the behaviour is undocumented). `random/_variates.ts:36-39` (`gammaOne`, `alpha < 1`),
`random/continuous.ts:408-420` (`chisquare`, `studentT`).

The boost `exp(log(Gamma(alpha + 1)) + log(1 - u) / alpha)` underflows to 0 when `-log(1 - u) / alpha > 745`:

```ts
gamma(key(1), [1e5], 1e-3) // KS statistic 0.474: about 47 percent of draws are exactly 0 (true P(X < 5e-324) = 0.475)
chisquare(key(1), [1e5], 0.01) // 2.4 percent exact zeros (true 2.4 percent)
studentT(key(2), [20000], 0.01) // 519 draws (2.6 percent) are +-Infinity (z / sqrt(0))
beta(key(1), [1e5], 0.1, 0.1) // 1.3 percent of draws are exactly 1.0 (1 - 1e-17 rounds to 1)
```

Reference: the true probabilities are derived from `P(X < t) = t^alpha / Gamma(alpha + 1)` for small `t`. The draws are correct up to
the double format, but the consequence is a downstream `log` of 0, or `logProb(1) = -Infinity`. `random.beta` and `random.dirichlet`
already form the ratio in log space, which avoids the `NaN` (see D02) and leaves only the exact `1.0`.
Fix: document the regime; offer a log-space draw (`logGamma`, `logBeta`, `logDirichlet`) for sparse priors.

### Distributions (`dists/`)

#### D01 `truncatedNormal` quantile, `sample` and `rsample` return `Infinity` for far-out bounds

Severity: wrong result. `dists/continuous/normal.ts:198-202` (`ppf`): `ndtri(ndtr(a) + q (ndtr(b) - ndtr(a)))`. The comment above it says
"through the upper tail when a > 0 for accuracy", but the code does not.

`ndtr(a)` rounds to 1 for `a >= 8.3` (and to 0 for `a <= -38.5`), so the argument of `ndtri` is exactly 1 or 0. `sample` and `rsample` are
`ppf(uniformOpen(...))`.

```ts
const d = truncatedNormal(0, 1, 8, 9)
d.sample(key(4), [20000]) // 3505 of 20000 draws are Infinity or outside [8, 9]; the mean of the finite draws is 8.0829 (true mean 8.12119, exact `(phi(8) - phi(9)) / (Phi(9) - Phi(8))` in mpmath)
truncatedNormal(0, 1, 30, 31).sample(key(3), [5]).data // [Infinity, Infinity, Infinity, Infinity, Infinity]
truncatedNormal(0, 1, -40, -39).sample(key(3), [5]).data // all -Infinity
truncatedNormal(0, 1, 30, 40).ppf(0.5) // Infinity       mpmath: 30.02307046782731 (root of the exact interval CDF)
truncatedNormal(0, 1, 5, 9).ppf(0.999999999999999) // Infinity       mpmath: 8.99972150
truncatedNormal(0, 1, 5, 9).isf(1e-15) // Infinity       mpmath: 8.99972150
```

Reference: mpmath `erfc`-based interval CDF at 60 digits, root by `findroot`. The same intervals through the lower layer
`random.truncatedNormal(key, shape, 30, 31)` (Robert's sampler) give `30.019, 30.036, 30.023`, correct. Up to bounds `[7, 8]` the draws are finite and
their means agree with the exact means within sampling error (`[4, 5]`: 4.2174 against 4.2168; `[5, 6]`: 5.1838 against 5.1831;
`[7, 8]`: 7.1377 against 7.1371, with 1 draw in 20,000 outside the interval), so the breakdown is sharp from about 7.5.
Fix: compute `ppf` in the tail where the bounds lie: for `a > 0` invert the upper tail, `x = -ndtri(sf(b) + (1 - q)(sf(a) - sf(b)))`
with `sf(t) = ndtr(-t)`, and for far tails work with `logNdtr` and an inverse of the log CDF (the library has `logIntervalProbability`
already used by `logZ`); the sampler could also use the existing `random.truncatedNormal` (Robert, 1995) when `rsample` gradients
are not needed.

#### D02 `beta`, `dirichlet` and `fDistribution` samples are `NaN` for small shapes

Severity: crash or NaN. `dists/continuous/bounded.ts:132-136` (beta `rsample`: `g1 / (g1 + g2)`), `dists/multivariate/simplex.ts:80-83`
(`g / sum(g)`), `dists/continuous/sampling-distributions.ts:126-130` (F `rsample`), `dists/_sampling.ts:45` (`gammaVariates`).

The gamma draws underflow to 0 when the shape is small (R08), so the ratio is `0 / 0`.

```ts
beta(1e-3, 1e-3).sample(key(1), [20000]) // 4533 NaN (22.7 percent)
dirichlet([1e-3, 1e-3, 1e-3]).sample(key(77), [20000]) // 6246 NaN entries; 2082 rows (10.4 percent) are all NaN or do not sum to 1
dirichlet([1e-5, 1e-5]).sample(key(77), [20000]) // 39406 NaN of 40000 entries (98.5 percent)
dirichlet([0.01, 0.01, 0.01]).sample(key(77), [20000]) // no NaN, but 9620 of 60000 entries are exactly 1 and 30 exactly 0
random.dirichlet(key(77), [1e-3, 1e-3, 1e-3], 20000) // 0 NaN: the lower layer forms the ratio from logarithms
```

Reference: `random.beta` / `random.dirichlet` (which use `logGammaOne` and a softmax) on the same parameters, and the derived
underflow probability `P(X < 5e-324) = 0.475` for shape 1e-3 (both of two underflow with probability 0.226, observed 0.227).
Sparse Dirichlet priors (`alpha = 1 / K` for large `K`, topic models, stick-breaking surrogates) are in this regime.
Fix: draw `log G` (the primitive `gammaSample` can return the logarithm with the same implicit-reparameterisation derivative
`d log x / d alpha = (dx/dalpha) / x`) and form beta, Dirichlet and F through `softmax` / `sigmoid` of log differences.

#### D03 The F distribution loses its heavy tail in `cdf`, `ppf` and `isf`

Severity: wrong result. `dists/continuous/sampling-distributions.ts:116-121` (`cdf`, `ppf`), root in `numerics/special/cdf.ts:175` (`fdtr`).

`fdtr` forms `d1 x / (d1 x + d2)` and calls `betainc`: when `d2` is small and `x` large the argument rounds to `1`. `ppf` computes
`m v / (n (1 - v))` with `v = betaincinv(...)`, which is `Infinity` when `v` rounds to 1.

```ts
fDistribution(3, 0.1).cdf(6.053012694828571e18) // 1                       mpmath betainc: 0.9    (rel 0.11)
fDistribution(3, 0.1).sf(6.053012694828571e18) // 0.09999999999999995     (correct: sf uses the complement)
fDistribution(3, 0.1).ppf(0.9) // Infinity                mpmath: 6.0530126948286e18
fDistribution(1, 1).ppf(0.999999999999999) // Infinity                mpmath: 4.052847345693503e29
fDistribution(0.5, 0.5).ppf(0.99999999) // Infinity                scipy: 8.46e30
```

Reference: mpmath `betainc(d1/2, d2/2, 0, d1 x / (d1 x + d2), regularized=True)` at 60 digits and `findroot` for the quantiles.
`isf` is correct (it uses the swapped parameters).
Fix: evaluate `cdf` as `1 - fdtrc` only when `cdf < 1/2` and otherwise through `betainc(d2/2, d1/2, d2 / (d1 x + d2))`; in `ppf`
use `ppf(q) = isf(1 - q)` computed from `betaincinv(hm, hn, 1 - q)` for `q > 1/2` (the same fix as N-F02 for `betaincinv` near 1).

#### D04 `defineDistribution` defaults lose the tails, and many families use them

Severity: silent inaccuracy. `dists/distribution.ts:202-229` (the `logCdf`, `sf`, `logSf`, `isf` defaults). The doc comment at lines 140-147
says "a family used in its tails should supply `sf`, `logSf` and `isf` itself, as every family of the library does"; that is not so.

Reproduced (reference mpmath unless noted):

```ts
skewNormal(0, 1, 0).isf(1e-15) // 7.937924142553753      true 7.941345326170997 (the normal quantile; rel 4.3e-4);  .sf(7.9413453) is 1e-15 (accurate), so only isf is lossy
skewNormal(0, 1, 0).isf(1e-300) // Infinity               true 37.0471
inverseGaussian(1, 1).isf(1e-15) // 58.32581727019881      true 58.31447889802011 (mpmath root of sf; rel 1.9e-4)
inverseGaussian(1, 1).ppf(0.999999999999999) // 58.3258      true 58.3145
truncatedNormal(0, 1, 5, 9).isf(1e-300) // Infinity     true 8.9998
laplace(0, 1).isf(1e-300) // Infinity               true 690.0824
noncentralChi2(3, 1).isf(1e-300) // Infinity               true ~1455 (scipy)
noncentralChi2(50, 1000).logCdf(1439.5262807813306) // -1.0000191502698953e-8   true -1.0000001316e-8 (rel 1.9e-5; log(cdf) with cdf = 1 - 1e-8)
uniform(-3, 7).sf(6.999999999999989) // 1.0658e-15    true 1.1102e-15 (rel 4 percent; 1 - cdf)
```

Families whose `sf`/`logSf`/`logCdf`/`isf` fall back, by measurement on the grid: `uniform`, `triangular`, `frechet` (`logSf`),
`cauchy` and `halfCauchy` (`logCdf`), `pareto` (`cdf`/`logCdf` near the scale), `skewNormal`, `inverseGaussian` and `truncatedNormal` (`isf`),
`laplace` and `asymmetricLaplace` (`isf`), the three non-central families, `hypergeometric` and `negativeBinomial`
(`sf` as `1 - cdfBySum`, relative error about 1e-16 / tail: `hypergeometric(1000000, 1000, 10000).logSf(31)` is -17.78270 against -17.78276). `poisson`
and `binomial` are fine (their `sf` goes through `gammaincc` / `betainc`; scipy's `poisson(1e6).sf` is the inaccurate one, section 4).
The loss is one digit per decade of tail probability, so it is invisible in the bulk, matters for p-values below 1e-8 and for
tail-driven quantities such as value at risk, and is total below 1e-16.
Fix: give each of these families its own `isf`/`logCdf` (most have a closed form), and change the default `logCdf` to
`where(cdf > 1/2, log1p(-sf), log(cdf))` and the default `isf` to a quantile of `1 - q` computed through `sf` when `sf` is supplied.

#### D05 `laplace.ppf` loses the lower tail

Severity: silent inaccuracy, then wrong result. `dists/continuous/heavy-tailed.ts:235-238`: `mu - s * sign(d) * log1p(-2 |d|)` with `d = q - 1/2`.

`1 - 2 |d|` is `2 q` computed by subtraction from 1: at `q = 1e-15` the result is off by 2.4e-5 and at `q <= 1.1e-16` it is exactly 0 so
the logarithm is `-Infinity`.

```ts
laplace(0, 1).ppf(1e-15) // -33.84642881178094    exact log(2e-15) = -33.84562921435074 (rel 2.4e-5)
laplace(0, 1).ppf(1e-16) // -36.04365338911715    exact -36.14821430734479 (rel 2.9e-3)
laplace(0, 1).ppf(1e-17) // -Infinity             exact -38.45079940033883
```

Reference: the closed form `log(2 q)` for `q < 1/2` (and `-log(2 (1 - q))` above), evaluated in double.
Fix: branch on `q < 1/2` and use `log(2 q)` / `-log1p(-q) - log 2 ...` directly.

#### D06 Student t with very large degrees of freedom is inaccurate

Severity: silent inaccuracy. `dists/continuous/heavy-tailed.ts:89-91` (`lgamma((nu + 1) / 2) - lgamma(nu / 2)`).

The two `lgamma` values are about `nu log nu / 2` each, so their difference carries an absolute error of `1e-16 * nu log nu`.

```ts
studentT(1e12).logProb(0) // -0.919125500888974     mpmath -0.9189385332049227 (normal limit -0.9189385332046727); rel 2.0e-4
studentT(1e8).logProb(0) // -0.9189385254645419    mpmath -0.9189385357046727 ...  rel 1.1e-8
studentT(1e6).logProb(0) // -0.9189387828200424    mpmath -0.9189387832046727 ...  rel 4.2e-10
studentT(1e12).ppf(0.1) // -1.28154317926892      mpmath root of the exact cdf -1.281551565545447 (rel 6.5e-6)
studentT(1e12).entropy() // 1.4180948050768922     numeric integration of the engine's density 1.41886020; normal limit 1.418938533
```

Reference: mpmath `loggamma` at 60 digits.
Fix: use `lgamma(x + 1/2) - lgamma(x) = 1/2 log x - 1/(8 x) + 1/(192 x^3) ...` for `x = nu / 2 > 1e5`, or `lbeta`-based
`-log(sqrt(nu) B(1/2, nu/2))`, which has no cancellation.

#### D07 `gamma`, `chi2`, `erlang` and `weibull` with shape 1 have `logProb(0) = NaN`

Severity: crash or NaN. `dists/continuous/gamma.ts:84-89` (the `(alpha - 1) log x` term at `x = 0` is `0 * -Infinity`), the same pattern in `weibull`.

```ts
gamma(1, 1).logProb(0) // NaN     true 0
gamma(1, 2).logProb(0) // NaN     true log 2 = 0.693
chi2(2).logProb(0) // NaN     true log 0.5 = -0.693
erlang(1, 3).logProb(0) // NaN     true log 3 = 1.099
weibull(1, 2).logProb(0) // NaN     true log 0.5
gamma(1, 1).prob(0) // NaN
```

Reference: the density at 0 is `rate` for shape 1 (limit of the continuous density; scipy returns `1`).
`gamma(2, 1)`, `gamma(0.5, 1)` and `exponential(1)` are correct (`-Infinity`, `+Infinity`, `0`), so the shape-1 case is the one that slips.
Fix: use `xlogy(alpha - 1, x)` (zero where the first argument is zero) in both.

#### D08 `gammainc` is `NaN` for very large `x`, so gamma-family and negative binomial `cdf` are `NaN`

Severity: crash or NaN. Root in `numerics/special/_incomplete.ts:168` (`gammainc`) and `betainc` (not in `docs/numerics-review.md`).

```ts
gammainc(2, 1e100) // 1             (correct)
gammainc(2, 1e150) // NaN           true 1
gammaincc(2, 1e200) // NaN           true 0
gamma(2, 1).cdf(1e200) // NaN
chi2(2).cdf(1e150) // NaN
gamma(0.5, 1).logSf(1e300) // NaN           true -1e300
betainc(3, 1e308, 0.4) // NaN           true 1
negativeBinomial(3, 0.4).cdf(1e308) // NaN
negativeBinomial(3, 0.4).logProb(1e308) // NaN   true -Infinity
```

Reference: the limit, and `gammainc(2, 1e100) = 1` from the same function. Suspected cause: an intermediate square of `x` in the
continued fraction overflows near `1.3e154`.
Fix: return 1 (or 0) when `x > a + 1e3 * sqrt(a) + 1e3` before the series or continued fraction runs.

#### D09 `beta` `cdf` and `sf` are wrong for tiny `x` with small `a`

Severity: silent inaccuracy / wrong result. `dists/continuous/bounded.ts:127-128` (`sf` as `betainc(q, p, 1 - x)`).

```ts
beta(0.001, 50).sf(1.0594069230028433e-303) // 1             mpmath 0.5 (1 - 1e-303 rounds to 1)
beta(0.001, 50).cdf(5e-324) // 0.4771321995688694    mpmath 0.47713789641998788 (rel 1.2e-5)
```

Reference: mpmath `betainc(a, b, 0, x, regularized=True)` at 40 digits. The relative error of `cdf` is the incomplete beta's own
(numerics); the `sf` failure is the `1 - x`.
Fix: `sf = 1 - cdf` when `x < 1/2` (cheap, accurate there), `betainc(q, p, 1 - x)` otherwise.

#### D10 `ppf` and `isf` are not `NaN` for probabilities outside `[0, 1]` for several families

Severity: API (silent wrong). `dists/distribution.ts:200-203` (the `ppf` wrapper passes any non-NaN `q` through); family `ppf`s.

```ts
exponential(1).ppf(-0.1) // -0.0953      a negative waiting time (scipy: NaN)
uniform(0, 1).ppf(1.1) // 1.1          (scipy: NaN)
pareto(2, 1).ppf(-0.1) // 0.9535       below the scale
discreteUniform(0, 5).ppf(1.1) // 6            outside the support
bernoulli({ probs: 0.3 }).ppf(1.1) // 1
generalisedPareto(0, 1, 0.5).ppf(-0.1) // -0.0931
truncatedNormal(0, 1, -1, 2).ppf(-0.1) // -1.427    outside [-1, 2]
halfNormal(1).ppf(-0.1) // -0.1257    a negative half-normal
weibull(0.5, 1).ppf(-0.1) // 0.0091     (scipy NaN)
normal(0, 1).ppf(1.5) // NaN  (correct)   gamma, studentT, laplace: NaN as well
```

Fix: in the wrapper, `where(q >= 0 && q <= 1, ..., NaN)`, once, for every family.

#### D11 Numerically integrated entropies are wrong where the quadrature bulk is mis-sized

Severity: wrong result. `dists/continuous/gamma.ts:361` (`inverseGaussian`: bulk scale `mu^2 / (mu + lambda)`), `continuous/sampling-distributions.ts:235` and `:346`
(`noncentralChi2`, `noncentralT`), `continuous/heavy-tailed.ts:485` and `:560` (`johnsonSU`, `sinhArcsinh`: bulk `mean +- sqrt(variance)`),
`continuous/normal.ts` (`skewNormal`), `dists/_numeric.ts:293` (`numericEntropy`).

Reference: `-integral p log p` computed with 16-node Gauss-Legendre in 4000 panels on a hand-chosen bulk, from the engine's own
`logProb` (which agrees with scipy):

```ts
inverseGaussian(1, 1000).entropy() // -7.004782514109304    numeric -2.03568873   (normal approx 0.5 log(2 pi e 1e-3) = -2.0357)
inverseGaussian(1000, 1).entropy() // 3.3045491969736056    numeric 3.23476190
inverseGaussian(50, 0.5).entropy() // 2.499830567730735     numeric 2.45114025
noncentralChi2(50, 1000).entropy() // 4.834316526555906     numeric 5.57735134   (normal approx 0.5 log(2 pi e 4100) = 5.58)
johnsonSU(-2, 0.5, 3, 4).entropy() // 4.294864263662535     numeric 6.86348092
skewNormal(0, 1, 50).entropy() // 0.7426056910815558    numeric 0.74020116   (rel 3.2e-3)
studentT(1e12).entropy() // 1.4180948050768922    numeric 1.41886020   (D06)
```

The cases where the bulk is well sized are exact to 1e-8 (`inverseGaussian(1, 1)`, `noncentralChi2(3, 1)`, `johnsonSU(1, 2, 0, 1)`,
`skewNormal(0, 1, 3)`). The scipy values for Poisson(1e6), binomial(1e6, 0.5), negative binomial entropies differ from the engine's, but
there scipy is the one that is wrong (section 4).
Fix: size the bulk from the quantiles (`ppf(1e-12)` to `ppf(1 - 1e-12)`, in log scale for positive heavy tails) rather than from moments, or
integrate in probability space `-int log p(F^-1(u)) du` with the tanh-sinh rule `quantileExpectation` already uses.

#### D12 Generalised extreme value is inaccurate for small `|xi|`

Severity: wrong result (variance), silent inaccuracy (cdf). `dists/continuous/extreme.ts:143` (`logT` through `log1p(arg - 1)`), `:172` (`variance`),
`:46` (`SMALL = 1e-12` is the switch to the Gumbel limit).

`arg = 1 + xi z` rounds before `log1p(arg - 1)` takes the logarithm, which loses `log10(1 / (xi z))` digits; the variance
`(Gamma(1 - 2 xi) - Gamma(1 - xi)^2) / xi^2` cancels to `xi^2` out of order-1 terms, so `xi = 1e-9` loses all digits.

```ts
generalisedExtremeValue(2, 3, 1e-9).variance() // 9992.007221626409    true pi^2 / 6 * 9 = 14.804406601634037 (xi = 0 gives exactly that)
generalisedExtremeValue(2, 3, 1e-5).variance() // 14.804957260139416   (rel 3.7e-5)
generalisedExtremeValue(2, 3, 1e-9).cdf(3.0995387619464907) // 0.4999999651502087   exp(-(1 + xi z)^(-1/xi)) at 60 digits: 0.5 (rel 7e-8)
generalisedExtremeValue(2, 3, 1e-9).mean() // 3.7316454936633363   3.7316469947045987 (rel 4e-7)
generalisedPareto(0, 1, 1e-9).variance() // 1.000000004          (fine)
```

Fix: take `log1p(xi * z)` directly in `logT`, and use the Gumbel value for the moments when `|xi| < 1e-3`, with a series in `xi`
(or a `lgamma1p` based form) between 1e-3 and 1e-1.

#### D13 Non-central t, chi-square and F are inaccurate in the tails and slow

Severity: silent inaccuracy, performance. `dists/continuous/sampling-distributions.ts:154-463`.

```ts
noncentralT(1, 0.5).sf(55676109.69343018) // 1.0160957408800186e-8    mpmath integral of the exact mixture: 1.00000000502e-8 (rel 1.6e-2)
noncentralT(1, 0.5).ppf(0.99999999) // 48999671.51              exact 55676109.69 (rel 0.12)
noncentralChi2(50, 1000).logCdf(1439.5262807813306) // -1.0000191502698953e-8   -1.0000001316e-8 (rel 1.9e-5; log of cdf near 1, D04)
noncentralChi2(50, 1000).sf(1913.4128455383775) // 9.999483955733477e-31    1e-30 (rel 5e-5)
noncentralF(10, 50, 30).sf(26.15734591482004) // 1.0000001937626735e-8    1.0000000000000151e-8 mpmath series (rel 1.9e-7)
```

Evaluating `noncentralChi2(10, 100)` with the ten calls of the grid (about 40 points each) took 29 s (the quantile is by bisection over a series cdf), and
`noncentralChi2(50, 1000)` 15 s, against milliseconds for the central families.
Fix: use the Poisson-mixture series with its tail truncated by a bound on the remainder (Ding 1992), switch to the complementary series
for the upper tail, and evaluate quantiles with a bracketed secant on the cdf from the normal-approximation start.

#### D14 Discrete tails from `cdfBySum` carry the rounding of a cumulative sum

Severity: silent inaccuracy. `dists/discrete/_support.ts:61-70` (`cdfBySum`: `cumsum(exp(logPmf))`), used by `hypergeometric` and the like.

```ts
hypergeometric(1000, 500, 100).sf(75) // 2.0283161150658202e-8    exact (sum of mpmath binomials) 2.0283130696331938e-8 (rel 1.5e-6)
hypergeometric(1000, 500, 100).ppf(0.999999999999999) // 100                      scipy 86 (the cumulative sum never reaches 1 - 1e-15)
hypergeometric(1000000, 1000, 10000).logSf(31) // -17.782705635468087      -17.782760505563324 (rel 3.1e-6)
```

Fix: sum the smaller tail directly (from `x` upward for `sf`) with `logsumexp` of the log pmf, and take `ppf` from the tail
that is smaller than 1/2.

#### D15 The studentised range distribution's upper tail has an absolute floor

Severity: silent inaccuracy. `dists/continuous/studentised-range.ts` (the quadrature of `1 - G`; the code comment near line 122 says
the tail beyond 40 "is only rounding").

```ts
studentisedRange(3, 10).sf(80) // 3.081302990537438e-10    scipy 1.976e-13 (the true tail falls like x^-10)
studentisedRange(3, 10).sf(40) // 4.990178270602996e-10    scipy 1.951e-10
studentisedRange(3, 10).sf(20) // 1.6867327368164098e-7    scipy 1.6835e-7 (rel 1.9e-3)
studentisedRange(3, 10).cdf(3.5) // 0.9228966888536287       scipy 0.9228966891615896 (rel 3e-10; bulk is fine)
```

The bulk is accurate (3e-10) and fast (16 ms), the quantile is fast too (0.1 to 1.3 s for `q` down to 1e-30), but `sf` flattens
at an absolute 3e-10.
Fix: integrate the complementary function `P(R > x)` directly in the upper tail instead of `1 - cdf`.

#### D16 `truncatedNormal` `sf` and `logSf` lose accuracy next to the upper bound

Severity: silent inaccuracy. `dists/continuous/normal.ts:219-220` (`logUpper` as `logIntervalProbability(clip(z), b)` of nearly equal arguments).

```ts
truncatedNormal(0, 1, -1, 2).logSf(1.9999999999999998) // -Infinity      mpmath -38.866986546
truncatedNormal(0, 1, -9, -5).sf(-5.000000000000001) // 5.329e-15      mpmath 5.1865e-15 (rel 2.7e-2)
```

Fix: use the same tail-first evaluation as D01 for `logUpper`, and the difference `Phi(b) - Phi(x)` through `ndtr` of the nearer
tail rather than the log of two close masses.

#### D17 Relaxed distributions return exact 0 and 1 at low temperature

Severity: fragile. `dists/relaxed.ts:94` (`rsample: ppf(uniformOpen)`, `sigmoid((l + logit u) / t)`).

At temperature `t` the logit of a draw is `(l + L) / t`, which exceeds 36.7 (the point where `sigmoid` rounds to 1) with probability
`P(L > 36.7 t - l)`:

```ts
// relaxedBernoulli(t, { logits: l }).sample(key(9), [20000]): number of draws that are exactly 1
// t = 0.05, l = 0: 2705 (13.5 percent), KS against the exact cdf rejects (D = 0.135, p ~ 0); t = 0.1, l = -2: 73; t = 0.5 or above: 0
relaxedBernoulli(0.05, { logits: 0 }).logProb(1) // -Infinity   (the sample's own log density)
```

Reference: the analytic cdf `sigmoid(t logit y - l)` (KS p = 0.34 for `t >= 0.5`). The densities (relaxed Bernoulli, relaxed one-hot
categorical with `K = 3`) integrate to 1 (1.0000000000 and 1.000000 at `t >= 1`; 0.996 at `t = 0.7` with the singular boundaries) and the
entropy formula matches its derivation.
Fix: return the logit-space draw (`(l + L) / t`) and the softmax log-space draw for the Gumbel-softmax, or document that
`t < 0.2` yields endpoint atoms.

#### D18 Cauchy and Student t `logProb` overflow for `|x| > 1.3e154`

Severity: silent inaccuracy. `dists/continuous/heavy-tailed.ts:152` (`log1p(square(z))`), `:89-91`.

```ts
cauchy(0, 1).logProb(-3.183098861837907e299) // -Infinity     true -1380.4063259105778
studentT(3).logProb(1e200) // -Infinity     true -1842
normal(0, 1).logProb(1e200) // -Infinity     (correct: -5e399 is below the double range)
```

Fix: `log1p(z^2) = 2 log|z| + log1p(1 / z^2)` for `|z| > 1e8`.

#### D19 Discrete quantiles at an exact boundary are off by one

Severity: silent inaccuracy. `dists/_numeric.ts:176` (`discretePpf`), `dists/discrete/counts.ts` (`negativeBinomial` `ppf`).

```ts
negativeBinomial(3, 0.5).ppf(0.5) // 3     the pmf is 0.125, 0.1875, 0.1875, so F(2) = 0.5 exactly and the smallest k with F(k) >= 0.5 is 2 (scipy: 2)
```

`betainc` returns `0.49999999999999994` at `k = 2`.
Fix: accept `F(k) >= q (1 - 4 eps)` in `discretePpf` (scipy does the same).

#### D20 Divergences: different `n`, `p = 1`, large shapes

Severity: wrong result / crash or NaN / silent inaccuracy. `dists/divergences.ts` (`binomial/binomial`, `geometric/geometric`, `gamma/gamma`).

```ts
klDivergence(binomial(10, 0.3), binomial(12, 0.3)) // 0         true Infinity (the supports differ); the rule multiplies by n_p and ignores n_q
klDivergence(geometric(1.0), geometric(0.5)) // NaN       true log 2 = 0.6931 (0 * log 0)
klDivergence(gamma(1e4, 1), gamma(10100, 1.01)) // 2.48353834564341e-5     scipy.integrate.quad 2.48353842463e-5 (rel 3.2e-8)
klDivergence(gamma(1e8, 1), gamma(100010000, 1)) // 0.4999835232156329      quad 0.4999834500304254 (rel 1.5e-7)
```

Everything else I tested agrees with an independent value to 1e-10 or better (61 pairs against `scipy.integrate.quad` or direct summation: normal,
log-normal, half-normal, gamma, inverse gamma, chi-square, exponential, exponential/gamma, beta, Laplace, Gumbel, uniform (including the infinite
cases), Pareto (including the infinite case), Weibull, inverse Gaussian through the exponential-family route, Bernoulli, binomial, Poisson,
geometric, categorical; plus von Mises against quadrature (agreement 1e-15 to 3e-14), multivariate normal 3 x 3 and Dirichlet against the closed form
(1e-15), Wishart against a Monte Carlo estimate with 4e4 draws (1.0248 against 1.0165 +- 0.0084)), with the infinite-KL cases right. Three of the 61
references were themselves unreliable (`inverseGamma(0.5, 1)` against `(4, 3)` and `beta(0.01, 0.01)` against `(100, 100)`, where the integral is dominated
by a singular end and the heavy tail; `weibull(0.5, 1)` against `(4, 3)`, 4e-7), and the engine's values are consistent with the transformation argument
(KL is invariant under `x -> 1 / x`, which maps the inverse gamma to a gamma).
Fix: return `Infinity` when `n_p != n_q` (or throw), guard `geometric` with `xlogy`, and use `lgamma` differences by the
Stirling series for shapes above 1e3.

#### D21 Conjugate updates do not validate observations

Severity: fragile. `dists/conjugacy.ts` (`categorical`, `bernoulli`, `pareto` and `uniform` entries).

The posterior parameters themselves are exact for the 18 pairs tested (section 5). The observations are not checked:

```ts
conjugatePosterior(dirichlet([2, 3, 4]), 'categorical', 'probs', [0, 1, 5, -1, 0.5]).params.concentration // [3, 4, 4]: the three invalid observations are ignored
conjugatePosterior(beta(1, 1), 'bernoulli', 'probs', [1, 2, 0]).params // Beta(4, 1): the 2 counts as success
conjugatePosterior(gamma(1, 1), 'pareto', 'b', [0.5, 2], { scale: 1 }).params // a posterior; the observation 0.5 has zero likelihood
conjugatePosterior(gamma(1, 1), 'poisson', 'rate', [1, -2, 0]) // throws "gamma: concentration must be positive (got 0)", not a message about the data
```

The `uniform` / `high` entry has no `low` among its `fixed` parameters, so it is valid only for `uniform(0, theta)` (derived from the
likelihood `theta^-n 1{theta > max x}`; a `uniform(low, theta)` with `low != 0` would use the wrong update).
Fix: validate the support of the observations in each `posterior` (the likelihood's own `inSupport`) and take `low` as a fixed
parameter of the uniform pair.

#### D22 Parameter validation holes

Severity: API. `dists/discrete/categorical.ts`, `dists/multivariate/simplex.ts`, `dists/compose/mixture.ts:59-62`, `dists/continuous/normal.ts`.

Accepted at construction (the other 35 of the 41 invalid parameter sets tested throw with code `value` and a clear message):

```ts
categorical({ probs: [0, 0] })          // built; logProb is NaN
categorical({ logits: [NaN, 0] })       // built; logProb is NaN
multinomial(3, [0, 0])                  // built
dirichlet([1])                          // built; logProb(1) throws shape
mixture({ probs: [0.5, 0.7] }, [...])   // built; weights silently renormalised
mixture({ probs: [1.5, -0.5] }, [...])  // built; logProb is NaN
normal(Infinity, 1)                     // built; logProb(1) = -Infinity
wishart(1, { covariance: I2 })          // throws "df must be positive (got 0)": the message shows df - dim + 1, not the argument
```

Fix: the `probs` constraint should require a positive sum, `mixture` should require non-negative weights, and the `wishart` message should
quote the user's `df`.

#### D23 Boundary values are inconsistent between families

Severity: API. Several `logProb` at a support edge.

```ts
beta(1, 1).logProb(0) // -Infinity    true 0 (density 1 on [0, 1])
beta(1, 3).logProb(0) // -Infinity    true log 3 = 1.0986
beta(0.5, 0.5).logProb(0) // -Infinity    true +Infinity; weibull(0.5, 1).logProb(0) = +Infinity is consistent with that
transformed(normal(0, 3), sigmoid()).logProb(0) // NaN (and at 1); other families return -Infinity outside the support
```

The documented contract ("-Infinity outside the support") holds outside; the edge itself is where it differs. 24 families
were tabulated at NaN, +-Infinity, one ulp outside each edge and the edge: all are `-Infinity` outside, `NaN` in gives `NaN`, and `cdf` is 0 below and 1 above.
Fix: state the edge convention (closed support, density by continuity) and implement it, or return `-Infinity` at open ends.

### Bijectors (`dists/bijectors/`)

#### B01 `kumaraswamyCdf` log-determinant loses accuracy near 1

Severity: silent inaccuracy. `dists/bijectors/elementwise.ts:283-296` (`log1p(neg(xPowA(x)))` with `xPowA = exp(a log x)`).

```ts
kumaraswamyCdf(0.3, 5).forwardLogDetJacobian(1 - 1e-15) // -142.1472880159278    mpmath -142.5687300785591 (0.3 percent)
kumaraswamyCdf(2, 3).forwardLogDetJacobian(0.99999999) // -33.6633076686095     mpmath -33.66330766750727 (rel 3.3e-11)
```

Fix: `log(-expm1(a log x))` instead of `log1p(-exp(a log x))`.

#### B02 `lowerCholesky.inverse` and the correlation inverse do not check their domain

Severity: API. `dists/bijectors/structured.ts` (`lowerCholesky` `inverse`).

```ts
bijectors.lowerCholesky().inverse([
  [1, 0],
  [1, -1],
]) // [0, 1, NaN]: the log of a negative diagonal, without an error
```

Fix: a `value` error (or NaN by contract, documented) for a non-positive diagonal; `correlationCholesky.inverse` already returns finite values
only for unit-norm rows and should say what it does otherwise.

---

## 3. Determinism contract across platforms

Measured by perturbing `Math.exp`, `log`, `sin`, `cos`, `tan`, `pow`, `log1p`, `expm1`, `tanh`, `sinh`, `cosh` by one ulp in 10 percent of
calls (`perturb.ts`), same key, 20,000 draws per row (6,000 for the `dists` rows): the fraction of outputs that differ in at
least one bit, and the largest relative difference.

| Sampler (library)                                                                                                                                                              | Depends on                                           | Fraction of draws that differ                                                               | Largest relative difference            |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------- | ------------------------------------------------------------------------------------------- | -------------------------------------- |
| `uniform`, `randint`, `bernoulli`, `categorical` (probabilities and logits), `aliasSample`, `permutation`, `subsample`, `choice` (weighted too), `reservoir`, `scrambledSobol` | bits, `+ - * /`                                      | 0                                                                                           | 0                                      |
| `poisson` (rates 3, 50, 1e6), `binomial` (waiting and BTPE), `multinomial`, `geometric`                                                                                        | `exp`/`log` inside a comparison                      | 0 of 20,000 each                                                                            | 0                                      |
| `normal` (Box-Muller: `log`, `sqrt`, `cos`, `sin`)                                                                                                                             | transcendental                                       | 12.5 percent                                                                                | 5.6e-16                                |
| `exponential`, `laplace`, `logistic`, `cauchy`                                                                                                                                 | `log`, `tan`                                         | 9.9, 9.9, 10.4, 10.2 percent                                                                | 2.2e-16                                |
| `gumbel`                                                                                                                                                                       | double `log`                                         | 17.7 percent                                                                                | 4.1e-13                                |
| `truncatedNormal` (Robert)                                                                                                                                                     | `exp`, `log`, polar normal                           | 0 to 11 percent by interval                                                                 | 3e-15                                  |
| `gamma` (Marsaglia-Tsang)                                                                                                                                                      | `log` in the polar normal and the check              | 0.2 percent (shape 100) to 1.5 percent (shape 1); 20 percent (shape 0.5, `exp`/`log` boost) | 1.3e-14                                |
| `beta`, `chisquare`, `studentT`                                                                                                                                                | gamma plus `exp`                                     | 13, 1, 12 percent                                                                           | 7e-15                                  |
| `dirichlet`, `multivariateNormal`, `vonMises`                                                                                                                                  | gamma / normal plus softmax, matrix product, `atan2` | 20, 13, 17 percent                                                                          | 3e-15, 8e-13, 8e-11                    |
| `dists.normal`, `studentT`, `exponential`, `laplace`, `weibull`, `gamma`, `beta`, `dirichlet`, `mvn`, `wishart`, `lkj`, `vonMises` `.sample`                                   | as above                                             | 0.8 to 15 percent                                                                           | 1.4e-14 (wishart), 1.1e-10 (von Mises) |
| `dists.poisson`, `binomial`, `negativeBinomial`, `categorical`, `hypergeometric` `.sample`                                                                                     | as above                                             | 0                                                                                           | 0                                      |

The key functions are exempt: `split`, `foldIn`, `keyFromPath` and `randomBits` use only `Math.imul`, `>>> 0` and exact float64
products, and are bit-identical on every platform. So are `uniform`, the integer draws and the permutations.

## 4. Scipy errors that are not engine errors

Checked with mpmath or by integrating the engine's density; recorded so nobody "fixes" the engine toward scipy.
- `scipy.stats.poisson(1e6).entropy()` is 2.769 and `binom(1e6, 0.5).entropy()` is 3.614; the correct values are 8.3267 and 7.6335
  (`0.5 log(2 pi e variance)`), which the engine returns. `nbinom(10, 1e-4).entropy()` 0.148 (engine 11.746, correct), and
  `poisson(1e4).entropy()` 6.0216 (engine 6.0241, correct).
- `scipy.stats.gamma(1e8, scale=1e-8).ppf(1e-8)` is off by 6e-6; the engine's cdf matches mpmath to 3e-12 there.
- `scipy.stats.halfnorm.ppf(1e-15)` is 1.391e-15; the engine's 1.2533e-15 is `sqrt(pi / 2) * 1e-15`, correct.
- `scipy.stats.t(3).ppf(1e-300)` is `-inf`; the engine returns `-1.03e100`, correct.
- `scipy.stats.f.isf(1e-100)` for `F(1, 1)` is `inf`; the engine's 4.05e199 is correct.
- `scipy.stats.geom(1.0).ppf(q)` is 0; 1 is correct.
- The mpmath checks of the incomplete gamma function at `a = 1e8` needed a quadrature in place of `gammainc` (which does not converge).

## 5. What is solid

Counts are of comparisons against scipy in the interior of the support at tail probabilities of at least 1e-8 (the table in the first
column group), then the same at all depths. "Worst" is the largest relative error found; where scipy was the wrong one it is not counted.

**Generator and keys.** Philox4x32-10 reproduces the reference vector. At 1e7 words of `key(12345)`: per-bit balance worst z = -2.08
(32 bits, p = 0.04, a single bit in 32), byte-lane chi-square p = 0.58, 0.06, 0.20, 0.37 (255 df), 1000-bin uniform chi-square p = 0.46,
serial correlation at lags 1, 2, 3, 7, 64 |z| <= 1.3, runs up/down z = 0.04, 53-bit integer low bits balanced (|z| <= 1.9), byte-pair
chi-square (65,535 df) p = 0.048, birthday spacings (`m = 512`, `n = 2^25`, 5000 repetitions) p = 0.87. Avalanche (4,000 inputs, every
single-bit flip of the key and data words, every output bit): mean flipped bits of 64 is 31.98 to 32.00 for `split(k)[0]`, `split(k)[1]`,
`foldIn(k, i)`, the first bits block and `foldIn(key(seed), 0)`; the largest cell z is 3.4 to 3.6, below the 3.9 to 4.2 expected for the cell counts. Key
relationships at 3 x 300,000 draws each, correlation z, xor-popcount z and equal-word counts all inside noise: `split(k)[0]` against `[1]`,
`foldIn(k, 5)` against `foldIn(k, 6)`, `foldIn(k, 0)` against `foldIn(k, 1)`, `key(s)` against `key(s + 1)` and `key(s + 2^32)`, parent against
`split(k)[0]` and against `foldIn(k, 0)`, child against grandchild, `split(k)[0]` against `foldIn(k, 0)`, `keyFromPath(s, 'a')` against `'b'`.
`split(k, 3)[0]` equals `split(k, 2)[0]` by design (prefix stable). 200,000 `split` children and 200,000 `foldIn` children are all distinct. The first
draw of `foldIn(k, i)` over 3e5 `i`, and of `key(i)` over 3e5 sequential seeds, passes a 100-bin chi-square (p = 0.35, 0.64) and has no serial
correlation. `unitDouble` uses 53 bits exactly: minimum 0 (possible, probability 2^-53), maximum `1 - 2^-53`, no bias in the low bits.

**Selections.** `permutation(n = 5)` over 2e5 draws: all 120 outcomes, chi-square p = 0.86; the position matrix of `n = 12` p = 0.87.
`subsample(8, 3)`: all 56 subsets p = 0.33; inclusion probability of every index of `subsample(10, 4)` 0.398 to 0.403 (0.4). `choice` without
replacement ordered pairs of 5: p = 0.097; weighted, against the exact sequential probabilities, p = 0.75. `categorical([1, 2, 3, 4])`,
the same with `1e-300` weights and with logits near `-1000`: identical counts, p = 0.31. `randint(0, 6)` p = 0.35.

**Samplers.** 107 configurations at 1e5 draws: no rejection at the 1e-4 level for any continuous or discrete sampler of the
library at the algorithm switch points (gamma shape 0.01 to 1e4, Poisson 0.5 to 1e7 with the Knuth/PTRS switch at 29.9, 30, 30.1,
binomial with `n min(p, 1 - p)` at 29, 30, 30.3 and `n = 1e6`, the waiting-time/BTPE switch, Student t 0.5 to 30, noncentral chi-square,
noncentral t and F, Johnson SU, GEV, GPD, skew-normal 3 and -8, von Mises `kappa = 1e-9` to 50, truncated normal `[-1, 2]`, `[3, 4]`, `[-0.1, 0.1]`,
`[-1e-3, 2e-3]`, `[2, 3]` with bounds `[-5, 9]`), except for the representation limits in R08 and D02 and the far tail of D01.
Wishart (mean and variance of `W_11`: 10.003 against 10, 40.39 against 40), inverse Wishart (mean 0.667, 0.167, 0.336 against S/3),
LKJ (the marginal of `r_12` for `d = 4`, `eta = 2` against Beta(3, 3) on [-1, 1]: KS p = 0.195; every draw has unit diagonal, every
Cholesky row unit norm), multinomial (rows sum to `n`: 50,000 of 50,000), multivariate normal with a nearly singular covariance
(`[[1, 1], [1, 1 + 1e-12]]`: the standard deviation of `x_0 - x_1` is 9.95e-7 against 1e-6), categorical counts.

**Univariate families against scipy**, worst relative error over `logProb`, `cdf`, `sf`, `logCdf`, `logSf`, `ppf`, `isf` at points of the
interior whose tail probability is at least 1e-8 (the shallow-tail grid; 8,200 comparisons over 37 families; the integer-valued `ppf`
counts as off by one in relative-to-`max(|ref|, 1)` terms). Where the worst value belongs to a scipy error it says so. Every call on the
grid returned a value (no throws).

| Family                    | Checks | Worst                                                                               | Family                       | Checks        | Worst                                                                           |
| ------------------------- | ------ | ----------------------------------------------------------------------------------- | ---------------------------- | ------------- | ------------------------------------------------------------------------------- |
| normal                    | 200    | 5.5e-15                                                                             | exponential                  | 142           | 8.7e-16                                                                         |
| logistic                  | 122    | 4.7e-16                                                                             | gumbel                       | 142           | 5.6e-16                                                                         |
| weibull                   | 279    | 7.5e-16                                                                             | log-normal                   | 205           | 1.2e-14                                                                         |
| Johnson SU                | 161    | 8.6e-15                                                                             | erlang                       | 132           | 3.0e-14                                                                         |
| inverse gamma             | 218    | 1.6e-13                                                                             | generalised Pareto           | 279           | 1.1e-13                                                                         |
| Laplace                   | 152    | 6.8e-11                                                                             | geometric                    | 236           | 1.2e-15                                                                         |
| discrete uniform          | 166    | 5.0e-11                                                                             | binomial                     | 263           | 2.9e-10                                                                         |
| beta-binomial             | 191    | 1.2e-9                                                                              | chi-square                   | 269           | 1.5e-9 (df 1e6, `cdf`)                                                          |
| inverse Gaussian          | 225    | 6.1e-9 (`logSf` tail, D04)                                                          | skew-normal                  | 186           | 3.3e-8 (`logCdf`)                                                               |
| gamma                     | 372    | 6.3e-6 at shape 1e8: scipy's `ppf` (the engine's cdf there matches mpmath to 3e-12) | Poisson                      | 394           | 1.4e-6 at rate 1e6: scipy's `sf` (the engine's matches mpmath to 3e-15)         |
| half-normal               | 117    | 6.1e-9 (`ppf` at 1e-8: scipy; engine right)                                         | uniform, triangular          | 127, 166      | 5e-9 (`logSf`, D04 default)                                                     |
| Fréchet                   | 201    | 5e-9 (`logSf`, D04 default)                                                         | Cauchy, half-Cauchy          | 157, 162      | 1.1e-8, 6.1e-9 (`logCdf`, D04 default)                                          |
| Pareto                    | 253    | 2.6e-8 (`logSf` near the scale, D04)                                                | asymmetric Laplace           | 196           | 2.4e-5 (`isf` at 1e-15, D04; after mapping the scale as the documentation says) |
| generalised extreme value | 274    | 6.4e-7 (xi = 1e-9, D12)                                                             | Student t                    | 402           | 2.0e-4 (df 1e12, D06)                                                           |
| truncated normal          | 236    | 1.1e-4 (`ppf`, D01)                                                                 | beta                         | 308           | 1 (D09, small `a`)                                                              |
| F                         | 250    | 1 (D03)                                                                             | non-central chi-square, F, t | 235, 130, 171 | 1.9e-5, 2.4e-4, 1.2e-1 (D13)                                                    |
| negative binomial         | 354    | D19 (`ppf` by one at an exact boundary)                                             | hypergeometric               | 245           | 5.5e-5 (D14)                                                                    |

At deeper tails (1e-300 to 1e-8) the same families have the failures listed in D01 to D16, and the families not named in those findings
(normal, gumbel, logistic, Weibull, exponential, Erlang, inverse gamma, generalised Pareto, log-normal, Johnson SU, beta-binomial, discrete uniform,
geometric) were accurate to 1e-12 or better at every depth except where the support or the double format itself ends (`x = 5e-324`).

**Exponential family.** 26 families (normal at two scales, log-normal, half-normal, exponential, gamma at two shapes, chi-square,
inverse gamma, inverse Gaussian, beta at two shapes, Weibull, Pareto, Laplace, Bernoulli by probability and by logit 40, binomial, Poisson,
geometric, negative binomial, categorical, multinomial, Dirichlet, multivariate normal, Wishart, von Mises): `sum eta . T(x) - A(eta) + log h(x)`
reproduces `logProb` to 1e-16 (relative to `max(1, |logProb|)`; the exception is `normal(1e8, 1e-3)` where the natural
parameter `mu / sigma^2 = 1e14` makes the reconstruction cancel to 7e5 relative error, inherent in the parameterisation); `fromNatural`
round trips to 1e-15; `meanParameters` (the gradient of the log-partition) agrees with the sample mean of `T(x)` over 20,000 draws within 1.8 standard errors
for every family; the Fisher information is symmetric.

**Conjugacy.** 18 pairs (Bernoulli, binomial, geometric, negative binomial with a beta prior; Poisson, exponential, gamma rate, Pareto shape
with a gamma prior; normal mean, log-normal mean, normal variance (inverse gamma), categorical and multinomial (Dirichlet), uniform bound
(Pareto), multivariate normal mean, inverse Wishart covariance, Wishart precision): log prior + log likelihood - log posterior is constant to
1.1e-14 over 25 grid points (5 for the multivariate pairs). Wrong prior family, missing known parameter and unknown pair throw with
code `value` / `not-implemented` and clear messages.

**Closed-form divergences.** 61 pairs against `scipy.integrate.quad` or direct summation: worst relative error 1e-12 in the normal family
and 3e-11 for the beta family at `(0.5, 0.5)`; the exceptions are D20. von Mises (`I0`, `I1`) to 3e-14; multivariate normal 3 x 3 and
Dirichlet match the closed form to 1e-15; Wishart agrees with a Monte Carlo estimate.

**Densities of the transformed and composed families.** `transformed` with `[exp, affine(1, 2)]` and `[affine(1, 2), exp]` match the analytic
density to 1e-15 (chain order: the first element acts first); `transformed(normal, exp)` equals `logNormal` to 8 digits from `1e-300` to `1e300`;
`mixture` logProb, mean, variance, cdf to 1e-15 and its samples pass KS (p = 0.098); `truncated(normal)` equals `truncatedNormal`;
`truncated(exponential, low 5)` is memoryless to the digit; `censored` has the atoms `log Phi(-1)` at both ends.

**Bijectors.** Elementwise (mpmath, 29 points from `-1e5` to `1e5`): `exp`, `softplus`, `sigmoid`, `tanh`, `normalCdf`, `affine`, `power`, `sinhArcsinh`:
forward to 2e-16, log-determinant to 4e-16 relative (the tails of `sigmoid` at +-800 give `-800`, finite; `softplus` at -800, `-800`; `tanh` at
400, `-798.6`; `exp` at 710, `Infinity` as it should). Round trips are exact wherever the forward value is not saturated (the exceptions are
the representation limit of the output: `sigmoid(30)` carries 3 significant digits of `1 - y`). Structured, log-determinant against central
finite differences of the Jacobian (step 1e-5), `x ~ N(0, 0.7^2)`:

| Transform                                                                                      | Dimensions  | Largest difference                              |
| ---------------------------------------------------------------------------------------------- | ----------- | ----------------------------------------------- |
| `stickBreaking` (R^d to the simplex of d + 1, first d coordinates)                             | 1 to 12     | 1.2e-10 (log-determinants between -1.4 and -39) |
| `correlationCholesky` (strictly lower entries of L)                                            | 2 to 12     | 6.0e-10                                         |
| `correlationCholesky` then `choleskyOuterProduct('correlation')` (strictly lower entries of R) | 2 to 12     | 4.7e-9 (FD error, d = 9)                        |
| `lowerCholesky` and then `choleskyOuterProduct('covariance')`                                  | 1 to 8      | 5.5e-10                                         |
| `ordered`                                                                                      | 1, 2, 5, 12 | exact                                           |

Round trips at dimension 12: 4.4e-16 (`correlationCholesky`), 7.8e-16 (`stickBreaking`, simplex sums to 1 to 2e-16). `correlationCholesky`
stays finite at `x = [30, -30, 800]` (log-determinant -1745), round-trips `[20, 20, 20]` and `[12, -15, 20]` exactly; batch shapes follow the leading
axes (`[3, 2, 4]` to `[3, 2, 5]`, `[3, 6]` to `[3, 4, 4]` with a `[3]` log-determinant); `chain` applies left to right and its log-determinant sums
per element with the right rank reduction. The volume of correlation matrices implied by `lkj(d, 1).logProb(I)`: `-log 2` (d = 2),
`-log(pi^2 / 2)` (d = 3), `-log(32 pi^2 / 27)` (d = 4, known), to 8 digits.

**Normalisation.** The densities of the families without a scipy counterpart (Kumaraswamy 2 and 3, logit-normal, sinh-arcsinh, Marchenko-Pastur
at ratio 0.5, johnsonSU) integrate to 1.000000000 (composite 12-point Gauss-Legendre over `ppf(1e-13)` to `ppf(1 - 1e-13)`; Marchenko-Pastur at ratio 2
integrates to 0.5, correct: the atom at 0 has the other half); the discrete ones sum to 1 to 1e-12 (Poisson 30, negative binomial with `n = 0.3`,
beta-binomial, hypergeometric, geometric with `p = 0.001`, zero-inflated Poisson, ordered logistic). The heavy-tailed and singular-endpoint
cases (GEV with `xi = 0.3`, non-central t) integrate to 0.83 to 1.0001 with this simple rule; those are limits of the rule, and their densities
were compared to scipy pointwise instead.

**Batching and validation.** `normal([[0], [1]], [1, 2, 3])` has batch shape `[2, 3]` and `logProb`, `mean`, `sample([4])` follow `[..., 2, 3]`;
mismatched shapes throw `shape`; 35 of 41 invalid parameter sets throw `value` with the parameter name and the constraint (the six that do not are D22, and `poisson(0)`, which is valid).

## 6. Test gaps

- `dists/samplers.gof.test.ts` runs 20,000 draws at default parameters; it has no small-shape beta/Dirichlet/chi-square case (D02, R08),
  no far-tail truncated normal (D01), no Student t with `df < 1`, no Poisson/binomial at the switch points `29.9 / 30 / 30.1`, and no
  `NaN` count assertion. A test that counts non-finite draws for `beta(1e-3, 1e-3)` and `truncatedNormal(0, 1, 8, 9)` would have caught D01 and D02.
- No test for exact comparisons across platforms: the CI failures of this month came from comparing continuous draws bit for bit (R07). A
  helper `expectDrawsClose(a, b, { rel: 1e-12 })` and a rule that a test never asserts a continuous draw with `toBe` would remove the class.
- `random/` has no test for the int32 limits (R02), the overflowing weights (R01), `uniform` at the interval end (R04), key-name collisions
  (R03), or invalid `n` (R06). The existing `permutation.property.test.ts` and `keys.test.ts` are a good base.
- Distribution tail tests stop at about 1e-10: `isf(1e-300)`, `logCdf` in the upper tail, `ppf(1 - 1e-15)` and values at `1e150 ... 1e308`
  are not exercised (D03, D04, D05, D08). A generic contract test (`dists/contract.test.ts` exists) that, for every family and a few
  parameter sets, asserts `isf(q) == ppf(1 - q)` only where it is accurate and `cdf(ppf(q)) == q` to a relative tolerance for `q` from `1e-300`
  to `1 - 1e-15` would find most of D04 at once, together with `cdf(+1e308) in {0, 1}`.
- No parameter-extreme tests for `studentT` (df 1e6 to 1e12), `generalisedExtremeValue` (xi = 1e-9), `gamma` shape 1 at `x = 0`, `chi2(2)` at 0 (D06, D07, D12).
- `ppf`/`isf` of probabilities outside `[0, 1]` and `logProb` at support edges are untested (D10, D23).
- Entropy: only a few families are checked against an independent computation (D11). An integration test (`-int p log p` on
  the quantile range) for all numerically integrated entropies at a narrow, a wide and a heavy-tailed parameter set would catch
  mis-sized bulks.
- `bijectors/*.property.test.ts` cover round trips; there is no finite-difference check of the log-determinants of `stickBreaking`
  and `correlationCholesky` from dimension 1 to 12 and no test of `kumaraswamyCdf` near 1 (B01); the scripts used here do that in 90 lines.
- Conjugacy has no test of observation validation and no brute-force posterior check for the multivariate pairs (D21).

## 7. Improvements

- Log-space draws for sparse priors: `logGamma`, `logBeta`, `logDirichlet` samplers (R08, D02), and `sampleLogit` for the relaxed
  distributions (D17).
- A single `ppf` range guard in `defineDistribution`, and a generic tail-safe `isf`/`logCdf` (D04, D10).
- A 64-bit `keyFromPath` hash (R03) and a `keyFromPath` that rejects an empty name.
- Distributions users expect that are missing or partial: Student-t/Cauchy `logProb` for huge `|x|`; `betaPrime`, `logLaplace`, `kappa4`, `burr`, `dagum`,
  `lomax` (Pareto II), `nakagami`, `rayleigh`, `rice`, `maxwell`, `loglogistic`, `exponentiated Weibull`, `generalised gamma`, `skew-t` (only the sinh-arcsinh
  and Johnson SU skewed families exist), `tukey lambda`, `von Mises` entropy by closed form, `Zipf`, `logarithmic series`, `Skellam`, `Conway-Maxwell-Poisson`,
  `Dirichlet-multinomial` sampling checks at large totals, `multivariate t`, `matrix t`, `Gaussian mixture` quantiles (the `mixture` `ppf` is a root find; it
  worked at `q = 0.3`). The `compose.truncated` of any family reuses the base's tail functions, which is why the generic combination is accurate.
- A `Distribution.logProb` convention for the support edge (D23) and a documented dtype for counts above 2^31 (R02): a `float64` count tensor.
- `numerics/special` `gammainc`/`betainc` guards at huge arguments (D08) and a Stirling-series `lgammaDiff(x, 1/2)` helper (D06, D20) would fix four findings
  from one change.
- Platform-stable draws: if exact reproducibility across platforms is wanted for tests, `normal` could use the ziggurat (integer comparisons plus
  one `exp` per rare tail draw), which cuts the platform-sensitive draws from about 12 percent to a fraction of a percent; I did not implement this and do not
  recommend it unless a test needs it.
- `choice` and friends should not allocate `n` when the sample is small (R05).

## 8. What I could not examine

- Real x64: only the one-ulp emulation was run (R07). The measured rates depend on the perturbation model (10 percent of calls, either direction).
- Multivariate families beyond Dirichlet, Wishart, inverse Wishart, LKJ, multivariate normal, multinomial and categorical: the copulas,
  `vonMisesFisher`, `powerSpherical`, `matrixNormal`, `lowRankMultivariateNormal`, `dirichletMultinomial`, `logisticNormal` densities and samplers against scipy
  or an independent integral.
- `dists/families/` (the GLM dispersion families, links, GAMLSS and extended families) and `compose/conditional.ts`: read, not run.
- The flows in `bijectors/flows.ts` (planar, radial, spline, residual, autoregressive, couplings, `luLinear`): their log-determinants against the autodiff
  Jacobian determinant were not run (the elementwise and structured bijectors were); only the structure of `affineCoupling` and `autoregressive` was read.
- `random/sequences.ts` (Sobol', Halton, Latin hypercube, Poisson disk): not examined except that `scrambledSobol` is platform stable. Its golden tests compare to scipy.
- Float32 tensors through the samplers and distributions (every number above is float64).
- Differentiability of the sampler primitives (`rsample` gradients): `gammaSample` implicit reparameterisation is covered by the autodiff review's method but not by a
  finite-difference check here.
- A TestU01 battery: the practical tests above were implemented (chi-square, serial correlation, runs, birthday spacings, bit balance, byte pairs, avalanche, sibling and
  parent-child correlation) at 1e6 to 1e7 words; no BigCrush-level statement is made. The load on the machine limited the large sample sizes of the permutation and
  selection tests to 2e5 draws and of the sampler tests to 1e5 per configuration.
