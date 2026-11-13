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

**Wave 1 is done (2026-11-13): the structure.** No behaviour changed: a baseline script ran every method kind, the plain `svi()` function with every guide
and estimator, an amortised guide and VMP on small models with fixed seeds before the move and after it, and every number, tape path and refusal sentence was
identical (117,663 compared values; the differences are the declared gains of the plain `svi` method and the new `guide` knob of `svi-natural`).

What moved (42 files, `git mv`, tests with them): `probprog/elbo*.ts` to `variational/estimators/`; `probprog/guides*.ts` to `variational/guides/`;
`probprog/engines/{svi,svi-natural,pathfinder,laplace}.ts` to `variational/engines/` (a folder of its own, not `methods/`: the engines are exported flat from
`omai-engine/probprog` as they always were, and the engine and the method of Pathfinder both export a `PathfinderPath`, so the methods cannot be flat beside them);
`probprog/inference/{svi-*,pathfinder-method,laplace-method}.ts` and `_variational.ts` (now `variational-method.ts`, public) to `variational/methods/`, which is a
namespace of `variational`, the import path `omai-engine/probprog/variational/methods`, and re-exported by `omai-engine/probprog/inference`. Everything else of
the folder is flat into `omai-engine/probprog`, and `omai-engine/probprog/variational` is an import path of its own. `diagnostics/`, `params/` and `suite/` exist
and are empty. The oracle cases and fixtures keep their paths (`oracle/cases/probprog/elbo.py`, `fixtures/probprog/engines/*.json`): the golden tests load them by name.

The registry (`variational/registry/`): `defineEstimator`, `defineGuide`, `defineInit`, `defineTable`, the tables `estimators` (`trace`, `traceMeanField`,
`importanceWeighted`, `renyi`, `traceGraph`, `traceEnum`, `stl`, `dreg`), `guides` (`autoNormal`, `autoMultivariateNormal`, `autoLowRankMultivariateNormal`,
`autoDelta`, `autoIafNormal`, `autoFlowNormal`, `autoStructured`, `autoMixtureNormal`, `autoLaplace`, `amortised`) and `inits` (`random`, `laplace`). Every entry
has `name`, `summary`, `check(analysis)`, `knobs` (a `Space`), `bound`, `discrete`, `reparameterised` and an optional `note`; an estimator has `factory` and
`make(config)`; a guide has `factory`, `groups` (with its place in each: what a method kind selects by), `needs` (the inputs beyond a program, for `amortised`),
`starts`, `naturalFamily` and `make(program, config, options)`; an init has `start(program, guide, config)`. What the tables say that the code does not hide:
`autoDelta` and `autoLaplace` have `bound: 'none'`; `autoMixtureNormal` has `bound: 'none'` with a note that it is documented as a lower bound and measured above
the log evidence (gap 1, wave 2b); `renyi` has `bound` as a function of its alpha (`upper` below 0); `traceMeanField` has `discrete: 'none'` and a `check` that
refuses a model with a discrete latent (gap 2, wave 2b), which the method kinds do not consult yet (their `check` is unchanged); `stl` and `dreg` are `surrogate`.
The method kinds read the tables: `selectGuides` gives the guides of a kind by group, `guideKnobs` is the union of the guides' knobs, `initKnob` the `inits` names.
`variationalKinds` says which entries each kind reads, and `registry.test.ts` checks that every entry is reachable from a kind and every kind reads only entries
that exist. The amortised method is not in `methodKinds` (it needs `sites` and `input`, which are values): it is `amortisedSviMethod(model, { sites, input })`, and
its guide is the `amortised` entry (`make` refuses without them).

The methods: `sviMethod` and the six others are specs given to `variationalMethod`; the natural-gradient Gaussian, Pathfinder and Laplace methods have their own
state and tape, and share the posterior builder (`variationalPosterior`, `failedPosterior`). The plain `svi` method gained the guides `autoLowRankMultivariateNormal`,
`autoIafNormal` and `autoLaplace`, the guide knobs, `schedule`, `varianceEvery`, `varianceRepeats`, `svi/gradNorm` and a hand-written guide in its options.
`SviOptions` accepts `optimiser` (`optimizer` is a deprecated alias; the algorithm's recorded config keeps the key `optimizer`); `svi-natural` accepts `guide`
(`autoNormal`, `autoMultivariateNormal`) and keeps `family`.

Not done in wave 1, by design: the mathematics of the estimators (waves 2b, 2c), the suite, the digest (wave 2a), the typed parameters and the tensor sweep (wave 3a).
The audit's measurements (666 runs at seed 0) are the starting point for the matrix; its scripts are in the author's scratchpad and are not part of the repository.

**Wave 2a is done (2026-11-13): the suite.** `variational/suite/` holds 32 targets in 12 difficulties (conjugate 3, correlated 4, funnel 4, heavy tails 3, multimodal 2,
discrete latent 3, non-conjugate 3, constrained 3, high-dimensional 3, hierarchical 1, nonparametric 2, identifiability 1), each a model with a reference that is not a
variational fit (closed forms, quadratures, analytic marginals, and two stored NUTS runs with seed, chains and draws), a named tolerance rung with its reason and the
settings declared to differ from it (a mean-field guide on a Gaussian is narrower by the exact factor `1 / sqrt(Lambda_ii)`; a point mass has no spread; a funnel and two
modes defeat every Gaussian). The settings are read from the registry by rules: the default grid has 33 (the library defaults, every estimator with the mean-field guide,
every other automatic guide with the estimator its declaration allows, the full-rank guide with sticking the landing, four more optimisers, the Laplace start and nine
method kinds) and the `all` grid 97 (every pair of an automatic guide and an estimator, refusals included). `viMatrix` runs a target against a setting at fixed budgets
(400 steps, 250 for the flows, four particles, seed 0, a target may scale the steps) and gives a verdict: `agrees`, `differs as declared`, `refused` (with the registry's
reason), `diverged`, `unconverged` (outside the tolerance with the run's own status `stopped` or the ELBO still moving) or `wrong`, with the mean error in reference sds,
the sd ratio, the ELBO gap and the drift. The matrix of the default grid has 1,056 cells: 548 agree, 263 differ as declared, 42 are refused, 92 are unconverged, 101 are
wrong and 10 diverged. Each `wrong` or `diverged` cell is claimed by a gap of `vi-gaps.ts` (the thirty gaps of the audit with their wave, and four that the suite found:
the plain optimisers' step sizes, the Laplace and MAP fits in the neck of a funnel, Pathfinder on many dependent coordinates, the fixed budget on thirty and fifty
coordinates); a test and `make vi-report-check` hold that. `make vi-digest-check` (the baseline is accepted on the merged state of waves 2b to 2d; about 13 to 16 minutes
niced on the shared machine, the serial run being the bound) repeats to the bit in another process; `ARGS="--only <target, setting, family or difficulty>"` takes a part of
it. `make vi-report` writes [`vi-status.md`](vi-status.md) from the code and the committed digest in seconds. What the matrix says about the waves already merged: the
mixture guide and the mean-field estimator now run on the ordered mixture and the clutter problem and agree with the reference or differ as declared (wave 2b; the
estimator's cells are 18 agree, 11 declared, 2 unconverged, 1 wrong); the natural-gradient step no longer reaches mean errors of 1e16 (wave 2c; the mean-field method
agrees on 18 of 32 targets and the full-rank one on 26); five flow cells are flagged `diverged` instead of ending `completed` (wave 2c); the status `stopped` is read as
`unconverged` (wave 2c). Not done here: the matrix does not turn on the knobs of wave 2c (restarts, averaging, clipping), and the suite has no subsampled target.
Waves 2b to 5: see their own entries.
