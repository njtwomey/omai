# Variational inference in omai: the programme

This is the plan for building up variational inference (VI) and stochastic variational inference (SVI) the way expectation
propagation (EP) was built up. It rests on two documents written on 2026-11-13: [`svi-survey.md`](svi-survey.md) (what the field has)
and [`svi-audit.md`](svi-audit.md) (what omai has, how it behaves, 30 gaps with evidence). Read their summaries first. This file holds the
decisions: the scope, the names, the structure, the order of work and the status. Section 7 is the status and is kept up to date by
the work that changes it.

## 1. Scope

VI here is the whole family: mean-field and structured VI, coordinate ascent and variational message passing (VMP, in `message-passing`),
SVI with guides and estimators of the ELBO, natural-gradient and amortised VI, and the neighbours that give a variational answer
(Laplace, Pathfinder, Stein). Models can be written as a spec (`defineModel`), as a program, or as a factor graph.

## 2. Names

EP calls its small verified problems **atoms**. The audit shows that VI fails in different ways from EP: a variational answer is wrong
because of the shape of the posterior (too narrow, one mode, a funnel, discrete latents), not because one factor lacks a rule. The
verified problems for VI are therefore organised by that difficulty. The names are:

| name | meaning |
| --- | --- |
| **target** | a posterior with a reference answer (exact, quadrature or a stored NUTS run) and a stated difficulty: correlated, funnel, heavy tails, multimodal, discrete latent, non-conjugate, constrained, high-dimensional. One file per difficulty, several targets in it. |
| **setting** | one choice of estimator, guide, optimiser and initialisation, with its knobs. The settings come from the registry (section 3), never from a list kept by hand. |
| **matrix** | targets against settings. `viMatrix()` measures it from the code, as `epCoverage()` does. |
| **cell** | one run of one setting on one target, with a verdict: `agrees`, `differs as declared`, `refused` (with the reason), `diverged`, `unconverged`. |
| **gap** | a known shortfall, kept as data in `vi-gaps.ts`, with the cells that show it derived from the verdicts. |

EP's atoms keep their name. Nothing is renamed in EP.

## 3. Structure

One folder, `packages/engine/src/lib/probprog/variational/`, with the parts of the audit's section 3 brought together:

```
variational/
  registry/      one table each for estimators, guides and initialisations; defineEstimator, defineGuide, defineInit
  estimators/    the ELBO family (plain, mean-field, graph, enumerated, Renyi, importance-weighted, STL, DReG, ...)
  guides/        the guide families and the automatic construction
  engines/       the loops: SVI, natural-gradient SVI, Pathfinder, Laplace (flat in omai-engine/probprog, as they were)
  methods/       the inference methods on the common convention (one wrapper, one posterior builder)
  params/        the typed parameter spec of a guide (section 4)
  diagnostics/   ELBO trace, PSIS k-hat of the guide, importance-weighted evaluation, variational SBC
  suite/         targets, settings, matrix, gaps (vi-gaps.ts)
```

Every entry of a table declares, as data: its name, a summary, a `check(analysis)` verdict, its knobs as a `Space`, what its objective
is (`bound: 'lower' | 'upper' | 'surrogate' | 'none'`, so the tape never calls a non-bound a bound), how it handles discrete latents
(`none`, `enumerate`, `score`, `relaxed`) and whether it needs reparameterisation. The methods are built from the tables, so adding
an estimator or a guide is one entry. Files that already exist move with `git mv`; the public paths (`omai-engine/probprog`) keep their
exports.

## 4. Tensor types

The audit found a guide's parameters as `Record<string, TensorLike>` keyed by strings such as `x_auto_loc`, the constrained and
unconstrained values in one type, and shapes caught only at run time. The programme replaces this by a typed spec:

- A `GuideParams` value holds, per site, a record `{ site, support, shape, loc, scale, ... }` of tensors, with the support and shape
  declared once and checked when the spec is built.
- `Tensor<'float64'>` stays the carrier. Rank is checked at the boundary of the ELBO layer, where batch, event and plate dimensions are
  known; labelled axes are used inside the estimators only.
- The optimiser state stops being `unknown`: it is the spec's pytree.
- The hand-built arrays in the VI files (144 candidate lines in the audit's section 4.2) are replaced by tensor operations, with the
  repository's rule and without exemption comments.

## 5. The order of work

Waves run in sequence; inside a wave the pieces touch different files and run in parallel. A wave ends with a merge, the VI digest
(section 6) and the tests of the touched files; the full gate runs at the end of the programme and at release.

| wave | work | gaps of the audit (section 6) |
| --- | --- | --- |
| 1 | The structure: the folder, the registry, one wrapper, one posterior builder, no change of behaviour | 12, 13, 14, 29 |
| 2a | The suite: targets, settings, the matrix, `vi-gaps.ts`, the generated status, the digest and its `make` targets | 20, 28 |
| 2b | The mathematics of the estimators: the mixture guide bound, mean-field with discrete latents, the IWAE over-dispersion, labels of the bound and the loss | 1, 2, 10, 11, 16, 18 |
| 2c | The driver and its safety: divergence detection, a stopping rule with patience, defaults that converge or say that they did not, restarts, natural-gradient guard, the `check` of `svi-natural`, minibatch index draw, clipping, warm-up, iterate averaging, initialisation knobs | 3, 4, 5, 6, 7, 15, 17, 19, 25 |
| 2d | The diagnostics: PSIS k-hat and importance-weighted evaluation for any guide, a bound estimate and `logEvidence` on the posterior, variational SBC | 8, 9 |
| 3a | Typed parameters and the tensor sweep | 21, 22 |
| 3b | New objectives and estimators as registry rows: deterministic ADVI with linear-response covariances, forward KL and wake-sleep, CUBO and f-divergences, VIMCO and relaxed discrete sites | 27 (part) |
| 3c | Variational Gaussian processes (SVGP) | 27 (part) |
| 3d | Variational layers for networks: Bayes by Backprop, local reparameterisation, flipout, Laplace for networks; the refusal of the Bayesian neural network by the plain guides | 24, 27 (part) |
| 4a | Natural-gradient VI and message-passing VI joined: SVI over a compiled factor graph, structured VMP, collapsed VI | 23, 30 |
| 4b | The rarer guides: hierarchical, semi-implicit, boosted, SVGD as a method; flows (spline, MAF) | 26, 27 (part) |
| 5 | Documents (`algorithms.md`, `inventory.md`, this file), the full gate | 28 |

## 6. How a change is proved

As for EP: `make vi-digest-check` records the cell verdicts and the numbers of a small, fast matrix (the targets of the suite against the
settings of the registry, at small budgets, fixed seeds) and compares them with a committed `vi-digest.json`. A step that must not move
a number reports at least EXACT; a deliberate change is accepted in a commit of its own, with the reason. `make vi-report` writes
[`vi-status.md`](vi-status.md) from the code (the registry counts, the targets, the matrix by difficulty and setting family, the gaps with the
cells each claims), and `make vi-report-check` fails on drift or on a failing cell that no gap claims. Neither is part of `make verify`. The
baseline is [`vi-digest.json`](vi-digest.json); `ARGS="--only <target, setting, family or difficulty>"` limits a check to what a change can reach.

## 7. Status

Kept up to date by the work that changes it. The numbers of the matrix are those of [`vi-status.md`](vi-status.md) (generated: `make vi-report`), the gaps are
the rows of `vi-gaps.ts`, and the full account of each wave is its entry under `## 0.1.14` of `CHANGELOG.md`. Dates are of the merge into `main`.

| wave | what | state | date | merge | gaps of the audit |
| --- | --- | --- | --- | --- | --- |
| 1 | the structure: `probprog/variational` with the registry, one method factory, one posterior builder; no change of behaviour | done | 2026-11-13 | `d089b1d9` | 12, 13, 14, 29 closed |
| 2a | the suite: targets, settings, matrix, gaps as data, digest, generated status | done | 2026-11-13 | `42574bf9` | 20 closed |
| 2b | the mathematics: the mixture guide is a lower bound, mean field sums out discrete latents, the IWAE over-dispersion explained, the tape says what it logs | done | 2026-11-13 | `d8a8c8c0` | 1, 2, 11, 16 closed; 10 partly |
| 2c | the driver: divergence detection, a stopping rule with patience, an honest status, restarts, minibatch draw in O(B), clipping, warm-up, averaging, initial scale | done | 2026-11-13 | `bd15e9c8` | 4, 5, 6, 17, 25 closed; 3, 7, 19 partly |
| 2d | the diagnostics: PSIS k-hat, importance-weighted bound, variational SBC, the posterior says what happened | done | 2026-11-13 | `9ad44331` | 8, 15 closed; 9 partly |
| 2e-i | the suite follows the library (this wave, with the two small fixes of the upper bounds): settings by rules for the loop knobs, every variational kind and the methods that are not programs; four new targets; the gaps brought up to date; the digest in two sizes; the documents | done, to merge | 2026-11-13 | - | 28 closed |
| 2e-ii | Laplace and Pathfinder quality, optimiser defaults | running | - | - | its four gap rows |
| 3a | typed parameters and the tensor sweep | done | 2026-11-13 | `b671fcbe` | 21, 22 closed |
| 3b-i | deterministic ADVI with linear response, forward KL, CUBO, f-divergences, tail-adaptive weights | done | 2026-11-13 | `ac5f3cc9` | 27 partly |
| 3b-ii | automatic discrete guides, exact-or-score discrete ELBO, Concrete and straight-through relaxations, VIMCO | done | 2026-11-13 | `1fc7bcee` | 18 partly |
| 3c | stochastic variational Gaussian processes (`gp/svgp`) | done | 2026-11-13 | `8455d938` | 27 partly |
| 3d | variational layers: Bayes by Backprop, local reparameterisation, flipout, last-layer Laplace | done | 2026-11-13 | `b39bda9c` | 24 partly, 27 partly |
| 4a | natural-gradient VI over factor graphs (`svi-graph`), structured VMP, collapsed VI (`svi-collapsed`), refusals that name the factor | done | 2026-11-13 | `080778af` | 23, 30 partly |
| 4b | the rarer guides: flows, semi-implicit, boosted, SVGD | running | - | - | 26 (investigating), 27 |
| 5 | the documents and the full gate | documents done (2e-i); the full gate not started | - | - | 28 closed |

**The matrix (from `vi-status.md`, the digest of wave 2e-i, not yet accepted).** 2,452 cells: 35 targets in 13 difficulties against 72 settings of the default grid (231 in the
`all` grid). 1,148 agree with the reference, 511 differ as declared, 240 are refused (with the registry's reason), 238 are unconverged, 273 are wrong and 42 diverged; every wrong or
diverged cell is claimed by a gap, none is an orphan. At the end of wave 2a the matrix had 1,056 cells (32 targets by 33 settings): 548 agree, 263 differ as declared, 42 refused, 92
unconverged, 101 wrong, 10 diverged. The committed baseline `vi-digest.json` is still that one of 2a; the main session accepts the new one after the last merge, because waves 4b
and 2e-ii change cells (wave 4a's two kinds are in the grid already, by the rule over `variationalKinds`).

### What the table means by closed

A gap of the audit is `closed` when a wave did what its row asks and either a test of the wave or the matrix shows it; `partly` when a wave did part of it and the rest is
written in the row's plan; `investigating` when a wave is running on it. Of the 30 gaps of the audit, 19 are closed (1, 2, 4, 5, 6, 8, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 25, 28, 29), 10 partly (3, 7, 9, 10, 18, 19, 23, 24, 27, 30) and 1 is being investigated (26);
with the 23 rows the waves and the suite added, 22 of 53 are closed, 10 partly, 1 is being investigated and 20 are open. The shortfalls the waves left open or found, which the audit did not know (REBAR and RELAX, the
network baseline of NVIL, the sleep phase of wake-sleep, deterministic ADVI on a subsampled plate, VOGN and Vadam, full-network and Kronecker Laplace, Bayesian convolutions, DAIS
guides, the multi-output variational GP, the second variational calibration check, the tape path of the k-hat, the silent `initParams`, the pgm mean-field arrays, the Laplace start on
a subsampled plate, deterministic ADVI on a smooth GP prior, the semi-implicit guide's blow-up on the centred GP regression), are rows of `vi-gaps-found.ts`.

### What the suite measures now (wave 2e-i)

- **Settings** (read from the registry by rules). The default grid has 72 settings: 33 pairs read from the registry (the library defaults, every estimator with the mean-field guide, every other
  automatic guide with its preferred estimator, the optimisers, the Laplace start), twelve variants that turn on a knob of the loop on one base setting per family
  (`~restarts`, `~average`, `~clip`, `~warmup` on mean-field/trace, full-rank/trace and structured/stl), a method setting for every variational kind of `variationalKinds` (25 rows for 23 kinds, among them deterministic ADVI with and without linear response, forward KL, CUBO, f-divergence, tail-adaptive weights, the discrete, VIMCO, relaxed and straight-through kinds), and two
  rows for the methods that are not programs (`svgp`, `bayes-by-backprop`). A kind added to `variationalKinds` appears in the grid without a line written for it. The mass-covering
  estimators start from a guide of scale one, as their entries say.
- **Targets.** Three were added and one extended: `linear-regression-large-data` (a new difficulty, `subsampled`: two thousand rows, batches of a hundred, the reference the exact posterior of all of them),
  `gaussian-process-fixed-kernel` (the exact GP posterior is the reference of the program fits and of `svgp`), `mixture-labels` (a small mixture whose labels have exact probabilities, the
  reference of `autoDiscrete`) and the existing `bayesian-neural-network` now carries the data of Bayes by Backprop (the stored NUTS run is its reference).
- **Non-program methods in the matrix: the minimum extension.** A target lists the kinds it carries data for (`ViTarget.external`); `viApplies(target, setting)` gives an external setting a
  cell only there; the caller of `viMatrix`/`computeViDigest` gives the fitter of each kind (`ViMatrixOptions.fitters`, `scripts/vi-fitters.ts`), a function from the target's data to normal
  marginals of the quantities it compares, because `gp` and `learn` import `probprog` and the suite may not import them back (`svgpViFitter` in `gp/`, `bayesByBackpropViFitter` in `learn/`).
  The matrix builds the posterior from the marginals and gives the verdict as for any cell. A target with `subsample` has its batches drawn by the pair settings and by the variational method kinds
  (the `subsample` knob), and the reference stays the posterior of all the data.
- **What the matrix now shows of the waves.** Averaging closes gap 19 where the last iterate wobbled (the radon model for the mean-field guide; the subsampled regression for the three
  guides); restarts bring the centred GP regression from 8.3 to 2.3 reference sds for the mean-field guide and not inside the tolerance (gap 7 stays partly); `svi-deterministic` with the
  linear-response covariance agrees on 26 of 35 targets against 21 without it and restores the sd where the mean-field one is too narrow (0.32 to 1.01 on the correlated Gaussian); the discrete guides
  agree on 16 to 18 of the targets of the matrix and on the labels of `mixture-labels` up to the straight-through bias; SVGP differs from the exact GP as declared (a sparse variance above the exact
  one); Bayes by Backprop on the network target is wrong as the plain guides are; CUBO, and in part the f-divergences, the forward KL and the tail-adaptive weights, are unstable (a new gap).
- **The digest** took 30 minutes for the 2,382 cells that were measured first (2,452 now) on a shared machine (about 0.75 s a cell; stochastic volatility 317 s, the fifty-dimensional Gaussian 146 s, the subsampled
  regression 115 s, the radon model 96 s, the tail-adaptive pair 128 s over its 35 cells). `make vi-digest-check ARGS="--fast"` runs every setting on twelve cheap targets and compares the
  registry: about a quarter of the time. `make vi-report ARGS="--digest <file>"` writes the status page from a digest that is not accepted yet.

### Decisions that still bind

- The engines stay flat in `omai-engine/probprog`; the methods are the namespace `omai-engine/probprog/variational/methods`; the amortised method is not in `methodKinds`
  (it needs the sites and the features, which are values), it is `amortisedSviMethod(model, { sites, input })`.
- `Bound` says what the loop does with a number. `lower`: the number is a lower bound and the fit raises it. `upper`: the number on the tape (`svi/elbo`) is MINUS the estimate of an
  upper bound, which the fit lowers (`svi/loss` is the estimate), and the posterior's `logEvidence` is the bound itself. `surrogate`: the loss is not the number. `none`: the number is
  not a bound (a point mass, a divergence, the Renyi estimate for a negative order, which the loop maximises as Li and Turner 2016 do: its exact bound is an upper bound that the
  posterior minimises, and it is the bias of the K-sample estimate that makes the maximum finite).
- A method that is not a program (`svgp`, `bayes-by-backprop`) is a row of the matrix through `viExternalMethods`, a list of the kinds a target carries data for (`ViTarget.external`)
  and a fitter that the caller of the matrix gives (`ViMatrixOptions.fitters`), because `gp` and `learn` import `probprog` and the suite may not import them back.
- `make vi-digest-check` is the proof that a change moved nothing. The baseline is accepted by the main session after a batch of merges, in a commit of its own. `ARGS="--fast"`
  checks every setting on the cheapest target of each difficulty and the registry; the full grid is the check before an acceptance.
