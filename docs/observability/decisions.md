# Open decisions

The decisions the observability audits left to the owner, in one place. Nothing here is applied. Updated 2026-12-17.

Answer the five questions first: they settle 30 of the 69 rows. Answer the rest by row number. Rows 1 to 35 keep their
numbers, because other documents use them. The last column names the audit and its own id for the question. Graph and
graphics both number their questions GR, so both are named.

## Answer these first

### Q1. Should a run that ends on a count say `completed`, and one that passes a test `converged`?

- Before: `runAlgorithm(sampledShapleyAlgorithm(3, v, { samples: 200 }), { maxSteps: 200 }).status` is `'converged'`.
- After: the same call gives `'completed'`. A run that meets a tolerance still gives `'converged'`.

Recommendation: yes.
- For: section 2.1 of [README.md](README.md) already says this, and `dynamics` and HDBSCAN follow it. `converged` would
  then always mean that a test passed.
- Against: many runs change status. A result that reports `converged: status === 'converged'` would read false for them.

Settles rows 1, 11, 22, 24, 26, 27, 33 and 34.

### Q2. Should bad input throw at the start, and a run that goes bad end `diverged` at once?

Bad means not a number, not finite, or outside what the method accepts. A huge finite number is not bad.
- Before: `normalFormGame([[[NaN, 0], [0, 1]], [[1, 0], [0, 1]]])` builds a game.
- After: it throws `OmaiError('value')`.

Recommendation: yes. A value that a method documents as missing, forbidden or worst stays allowed.
- For: it is already the failure convention (README F2 and F5). The error names the input, not a later symptom.
- Against: code that passes NaN today and gets an answer would get an error.

Settles rows 2, 13, 19, 25, 29, 30, 31, 35 and 37.

### Q3. Should a run that could not do its job stop saying `converged`?

It would say `failed` when there is no usable answer and `stopped` when there is one.
- Before: `findReasonableStepSizeAlgorithm` that reaches the floating-point limit ends `converged`.
- After: it ends `failed`, with the same reason: the step size reached the limit of the floating-point numbers.

Recommendation: yes.
- For: a reader looks at the status first, and today it says success.
- Against: each method needs a judgement, and some answers on degenerate data are right ones (row 46).

Settles rows 14, 15, 40, 41, 42, 43, 44 and 45.

### Q4. Should each value have one name, with the second name dropped?

- Before: `extendedKalmanAlgorithm` records `logLikelihood` and `filter/log-likelihood`, the same number.
- After: it records `filter/log-likelihood` only.

Recommendation: yes. Keep the contract's path, and for the training callbacks keep the loop's `gradNorm`. Do it before the
next release, which already breaks types.
- For: a reader of one name sees the whole run, and tapes get smaller.
- Against: every reader of a dropped name must change.

Settles rows 10, 16 and 32.

### Q5. Should the set of quantities gain `gap`, `residual`, `invariant` and `progress`?

- Before: a viewer of `fictitiousPlayAlgorithm` has to know the name `nashConv`.
- After: `metricsOfQuantity(run, 'gap')` returns `['nashConv']`.

Recommendation: yes, all four.
- For: a viewer finds the stop value, the conserved total and how far a run has got without knowing each method's names.
  The four root finders in `dynamics` would pass the stop-value check.
- Against: the set is closed on purpose, and many methods would need a tag.

Settles rows 8 and 12.

## The rest, by theme

A recommendation that ends in (Q1) to (Q5) follows from your answer to that question.

### How a run ends

| #   | Question                                                                                                                   | Recommendation                                                                                                            | Areas                                                                                                                                                                                                                                                                               |
| --- | -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Should linear runs that end on a fixed count say `completed`, not `converged`?                                             | yes (Q1). Applied: `completed` in linear, information, logic and tune, the tune patience and constant-objective stops too | linear O-F01, information IN-D1, logic LG-D2, tune TU-D2                                                                                                                                                                                                                            |
| 11  | Rejection sampling, SMC, `sampledShapley` and others say `converged` after a count; best-arm says `completed` after a test | count: `completed`; test: `converged` (Q1). Applied to the methods each audit entry names                                 | sampling SA-D1, agents AG-D1, rl RL-D2, games GA-D2, causal CAU-D1, covariance CV-D1, embedding EMB-D1, ensembles ENS-D1, explain EX-D2, kernel-methods KM-D1, graphics GR-D1, rules RUL-D1, signal SIG-D1, stats STA-D1, text TX-D2 TX-D4, trees TR-D3, vision VS-D4, worlds WO-D1 |
| 22  | NOTEARS ends `converged` at its penalty cap with the constraint unmet                                                      | `completed`, reason names the constraint (Q1). Applied                                                                    | pgm PG-D2                                                                                                                                                                                                                                                                           |
| 24  | Samplers and ratings in `pgm` end `converged` after a fixed count                                                          | `completed` (Q1). Applied                                                                                                 | pgm PG-D4                                                                                                                                                                                                                                                                           |
| 26  | A network epidemic that reaches its horizon ends `converged`                                                               | `completed` (Q1). Applied, also when no further event is possible                                                         | graph GR-D1                                                                                                                                                                                                                                                                         |
| 27  | Is the split in `graph` between `completed` and `converged` right?                                                         | apply the rule (Q1). Applied: work that is used up ends `completed`, a passed test or a settled target `converged`        | graph GR-D2                                                                                                                                                                                                                                                                         |
| 33  | Reaching a target ends the genetic algorithm `converged` and NEAT `completed`                                              | `converged`, a test was met (Q1). Applied.                                                                                | search SR-D5                                                                                                                                                                                                                                                                        |
| 34  | DPP samplers end `converged` after a fixed count                                                                           | `completed` (Q1). Applied                                                                                                 | stochastic ST-D1                                                                                                                                                                                                                                                                    |
| 7   | Should a board that stops changing, or a species that dies out, end the run?                                               | no, and change README item M5, which says it ends                                                                         | dynamics D-F06                                                                                                                                                                                                                                                                      |
| 36  | What status does a proven "no" carry (unsatisfiable, terms that do not unify)?                                             | `converged`; giving up or an error: `failed`                                                                              | logic LG-D1                                                                                                                                                                                                                                                                         |
- Row 33, applied: NEAT ends `converged` at its target, and simulated annealing ends `completed`, not `stopped`, when its
  cooling schedule runs out, which is a count and not a test.
- Row 36 today: DPLL and CDCL say `converged`, `unifyAlgorithm` says `failed`, Martelli-Montanari says `stopped`,
  SampleSAT says `failed`, SLD says `stopped` on an uncaught error.

### Bad input and runs that go bad

| #   | Question                                                                          | Recommendation                                    | Areas                                                                                                       |
| --- | --------------------------------------------------------------------------------- | ------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| 2   | Should a huge but finite loss or state count as `diverged`?                       | no, any threshold is arbitrary (Q2)               | optim and linear O-F08, probprog PP-D2, dynamics D-F01                                                      |
| 13  | Should non-finite input always throw? Several methods accept it                   | throw, unless it has a documented meaning (Q2)    | timeseries TS-D1, games GA-D3, message-passing MP-D1, vision VS-D3, text TX-D3, probprog PP-D4, optim `emd` |
| 25  | Some `pgm` methods throw on non-finite input, others end `diverged`               | throw on bad input; `diverged` for a bad run (Q2) | pgm PG-D5, fairness FA-D2, message-passing MP-D3                                                            |
| 19  | Should self-play also end on its learner's own statistics, not only its returns?  | yes, when they are not finite (Q2)                | agents AG-D3                                                                                                |
| 29  | Should a NaN score rank worst so a search carries on?                             | no, keep `diverged` (Q2)                          | search SR-D1                                                                                                |
| 30  | A NaN heuristic goes unnoticed                                                    | reject it (Q2)                                    | search SR-D2                                                                                                |
| 31  | Should the search result types gain a `diverged` status?                          | yes (Q2)                                          | search SR-D3                                                                                                |
| 35  | A NaN thinning intensity throws, a NaN path ends `diverged`                       | keep both (Q2)                                    | stochastic ST-D2                                                                                            |
| 37  | Shapley samplers and permutation importance check for bad values only at the end  | stop at the first one (Q2)                        | explain EX-D3                                                                                               |
| 38  | `tpeAlgorithm` takes an infinite loss, `bayesianOptimisationAlgorithm` refuses it | both take +Infinity as the worst value            | tune TU-D1                                                                                                  |
| 39  | Is +Infinity a legitimate score in `subsetAlgorithm`?                             | yes; judge the chosen subset, not the last tried  | linear subset selection                                                                                     |
- Row 13 covers the timeseries filters, STL, ETS, GARCH, `normalFormGame`, images, `compileGraph` observations and text
  counts. ARIMA and VECM already throw. The gradient samplers already throw, but the message should name the NaN.
- Row 13, `emd`: it now rejects a +Infinity cost, which people use to forbid a pairing. Before, it returned a plan with
  a NaN total, and a NaN cost looped for ever. Choose between keeping the refusal and supporting forbidden pairs.
  Recommended: support them (+Infinity is a pair that cannot be used; throw if no plan exists without it) and keep
  rejecting NaN and -Infinity.
- Row 39: `subsetAlgorithm` ends `diverged` when its final score is +Infinity. It also uses +Infinity to mark a subset
  it cannot score (a singular design, or AICc with too few rows). With `method: 'best'` the last size can be impossible
  to score while the chosen subset is fine. Recommended: end normally when the chosen subset has a score, and `failed`
  when no subset has one.

### Runs that get stuck

| #   | Question                                                                                 | Recommendation                                                                                                          | Areas                 |
| --- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | --------------------- |
| 14  | Nested sampling with zero likelihood everywhere runs to a million removals               | end `failed` (Q3). Applied.                                                                                             | sampling SA-D2        |
| 15  | A step-size search that hits the floating-point limit ends `converged`                   | `failed` (Q3). Applied.                                                                                                 | sampling SA-D3        |
| 40  | A BiCGSTAB breakdown ends `diverged`                                                     | `failed` (Q3). Applied.                                                                                                 | numerics NU-D1        |
| 41  | A search stalls near an optimum: `gp` says `failed`, `gam` says `stopped`                | `stopped` for both (Q3). Applied: a stall ends `stopped`, `converged` within the relative tolerance                     | gp GP-D1, gam GAM-D1  |
| 42  | NGBoost carries on with a scale of zero when its line search fails                       | end `stopped`, keep no empty rounds (Q3). Applied.                                                                      | ensembles ENS-D2      |
| 43  | A message-passing update that can never be computed is skipped; the run ends `converged` | end `failed` (Q3). Applied to factors of no mass.                                                                       | message-passing MP-D2 |
| 44  | Penalty selection records an identity precision for a graphical lasso fit that failed    | leave that penalty out; `failed` if none fits (Q3). Applied.                                                            | covariance CV-D3      |
| 45  | ABC-SMC that hits its simulation cap is documented as `stopped`, but usually tries again | do what the documentation says (Q3). Applied.                                                                           | probprog PP-D3        |
| 20  | EGARCH ends `failed` on a healthy series of 60 points                                    | give it an exact gradient, keep the tolerance. Applied, with starting values from a grid, without which it still failed | timeseries TS-D2      |
| 46  | A FastMCD support on a hyperplane ends `converged` with log-determinant minus infinity   | keep `converged`: an exact fit, and the reason says so                                                                  | covariance CV-D2      |

### Names

| #   | Question                                                                | Recommendation                                       | Areas                                                                  |
| --- | ----------------------------------------------------------------------- | ---------------------------------------------------- | ---------------------------------------------------------------------- |
| 10  | Where one value has two names (`grad_norm`, `gradNorm`), keep only one? | yes: the contract path, or `gradNorm` (Q4). Applied. | optim and linear O-F12, dynamics D-F05, nn N-F04 N-F08, fairness FA-D1 |
| 16  | The warm-ups record the step size under two names                       | keep one (Q4). Applied.                              | sampling SA-D4                                                         |
| 32  | The step beam records its score and candidate count twice               | keep one (Q4). Applied.                              | search SR-D4                                                           |
| 47  | `prune/trainError` holds the held-out error in reduced-error pruning    | give it its own path                                 | trees TR-D2                                                            |

### Quantities and objectives

| #   | Question                                                                                  | Recommendation                           | Areas                                                      |
| --- | ----------------------------------------------------------------------------------------- | ---------------------------------------- | ---------------------------------------------------------- |
| 8   | Add `residual` and `invariant` quantities, and one name for progress and simulated time?  | yes (Q5). Applied.                       | dynamics D-F08 D-F09, cluster C-F07, learn L-F10, nn N-F13 |
| 12  | NashConv, exploitability, primal-dual and the cross-entropy planner have no quantity      | add `gap` (Q5). Applied; rl has no gap.  | games GA-D1, rl RL-D3                                      |
| 9   | Does the meta-learning validation loss count as the objective?                            | no, Reptile does not minimise it         | nn N-F10                                                   |
| 21  | Do the Bethe free energy, the MPLP and AD3 dual and the LDA bound count as the objective? | yes, as the ELBO does                    | pgm PG-D1, decomposition section 4                         |
| 48  | An SVM under SMO records the dual as its objective. Record the primal instead?            | no, the primal is not monotone under SMO | svm SVM-D1                                                 |

### What gets recorded

| #   | Question                                                                             | Recommendation                            | Areas                                    |
| --- | ------------------------------------------------------------------------------------ | ----------------------------------------- | ---------------------------------------- |
| 3   | Should closed-form fits get a step-by-step session?                                  | no, they already leave a record           | linear O-F04                             |
| 49  | Four covariance closed forms leave no tape at all. Right?                            | no, give them the one-step record         | covariance CV-D4                         |
| 4   | Should all linear regressors offer residuals, leverage, degrees of freedom and rank? | yes, off by default                       | linear O-F03                             |
| 5   | Should every minimiser record its gradient and Hessian evaluation counts?            | yes                                       | optim O-F07                              |
| 6   | Should the end of a run carry the last value of each logged number?                  | yes                                       | optim and linear O-F10                   |
| 18  | TD3+BC reports the critics' gradient norm only                                       | enough                                    | agents AG-D2                             |
| 23  | Should the `-1` and `-2` placeholders go? It changes declared channels               | yes, record nothing                       | pgm PG-D3, explain EX-D1, graphics GR-D2 |
| 28  | `vf2` is a generator and takes no tracer                                             | leave it                                  | graph GR-D3                              |
| 50  | Should more helpers take a tracer?                                                   | yes, optional, inner fits as child runs   | text TX-D1, vision VS-D2, explain EX-D4  |
| 51  | Should `patchExtractor` get a session so that it can be a test case?                 | no, it is one step                        | vision VS-D5                             |
| 52  | `gridPosterior` refines in a loop of its own and leaves no tape                      | make it an `Algorithm`                    | probprog PP-D5                           |
| 53  | Should a bare `runAlgorithm` write what a session writes at its end (`conclude`)?    | yes                                       | trees TR-D1                              |
| 54  | `pruneTree` prunes in place unless a tracer is given. One code path for both?        | yes                                       | trees TR-D4                              |
| 55  | Should `trainProbe` record its own summary beside the solver's?                      | no                                        | explain EX-D5                            |
| 56  | Should the active contour compute its energy, so that it has an objective?           | yes, only when asked for                  | vision VS-D1                             |
| 57  | Log the `quad` interval table and the Riccati `H` as matrices? It changes the tape   | yes                                       | numerics NU-D2                           |
| 58  | `mcmc/position` has one axis, so ensemble walkers are read as coordinates            | log two axes (changes the typed channels) | probprog PP-D1                           |
| 59  | Four message-passing contracts declare a snapshot that only `runAnytime` writes      | mark it as written sometimes              | message-passing MP-D4                    |
| 60  | An online learner's default tape grows with the stream. Set a default budget?        | no, keep all; thin with a trace policy    | optim and linear O-F14                   |
- Row 23 is `solver/mistakes`, the best-so-far distances of `gs/distance`, `face/best` and `search/best`, and the ray
  caster's column that hits nothing.
- Row 49: `clipCorrelation`, `targetShrinkage`, `quadraticInverseShrinkage`, `poetCovariance`.
- Row 50: the similarity measures built on `dpTable`, `solvePnP` and `findHomography`, and the fits inside
  `removeAndRetrain` and `dropColumnImportance`.
- Row 58: `chainsFromTape` is the reader that goes wrong.

### Typed channels

| #   | Question                                                                              | Recommendation                              | Areas        |
| --- | ------------------------------------------------------------------------------------- | ------------------------------------------- | ------------ |
| 61  | Give the plain algorithms channel tables with `observedRun`?                          | yes, after you have looked at the first ten | channels 1.4 |
| 62  | A tensor event cannot hold NaN. Encode it, as messages do? It changes the tape format | yes                                         | channels 7.1 |
| 63  | The per-layer paths of a network are not typed. Leave them to `logs`?                 | yes, until a viewer needs them              | channels 7.2 |
| 64  | An estimator's session drops `stop` and has no `observed`                             | pass `stop` now, add `observed` when needed | channels 7.3 |
| 65  | A model read back from JSON has no fit tape. Keep it so?                              | yes, save the tape where needed             | channels 7.4 |
| 66  | A record with an extra field still compiles                                           | leave it to the conformance test            | channels 7.5 |
| 67  | Nothing limits the size of `tree/search`                                              | leave it while it is off by default         | channels 7.6 |
- Row 61: the design is tried on ten `graph` algorithms. About 678 are left, put at 6 to 11 agent hours in
  `docs/history/progress-2026-12-16.md`.

### Options and tests

| #   | Question                                                                                   | Recommendation                      | Areas                      |
| --- | ------------------------------------------------------------------------------------------ | ----------------------------------- | -------------------------- |
| 17  | `policyIteration` and `rolloutPlanner` have an option `policy` that hides the trace policy | rename theirs (breaking)            | rl RL-D1                   |
| 68  | Should the learn test table skip rules by kind of learner, not row by row?                 | no, a reason on each row is clearer | learn section 8            |
| 69  | May a test skip name an open finding, or are skips only for what a method is?              | only what a method is               | optim and linear section 8 |

## Bugs found on the way, not fixed

Fixed:
- `trimap` never returned when `n - nInliers - 1 < nOutliers`; it throws.
- `kanClassifier`, `kanRegressor` and `bayesianOnlineLinear` threw with `logs: 'all'`.
- Numeric EP ended `converged` when a factor's density is NaN; it ends `diverged`.
- Where one value has two names, a tape that asked for both got only one (isolation forests, rule estimators).
- `attributeClassifier` wrote several events of one path at one step; its inner fits are child runs now.
- `probabilisticPca`, `factorAnalysis`, `sparsePca` and `fastIca` threw with a message that named no data.
- `selectKBest`, `selectPercentile` and `selectByPValue` declared a knob that changed nothing.
- Node 24.22.1 returned wrong numbers from the reference loop of `bivariate-group.test.ts` when a 64-cell run was
  followed by a 24-cell one in the same process; with `--no-maglev` the numbers were right. It is V8's Maglev compiler,
  and Node 24.23.0 fixes it; `mise.toml` now pins Node 24.24.0. Checked on 2026-12-21 with the recorded probe (the
  test's flow in one plain process: EP, the reference at 64 cells, EP, the reference at 24; wrong when rho's sd comes
  out as tau1's) and a variant with the moments in a module-level helper (library code of that shape). Wrong runs of
  the helper variant: Node 24.22.1 (V8 13.6.233.17-node.58) 8 of 8, 24.22.2 (node.63) 7 of 8, 24.23.0 (node.66) 0 of
  8, 24.24.0 (node.66) 0 of 12; the first probe 3 of 5 on 24.22.1 and 0 of 4 on 24.24.0. `--no-maglev` on 24.22.1: 0
  of 8 (both probes); Node 22.23.2: 0 of 4. Node 24.23.0 adds three V8 backports (7d5eb1df2a72 from the Maglev team among them);
  which one fixes it was not narrowed. Node 26 (checked on 2026-12-21, 26.15.1, V8 14.6.202.34-node.59, the newest
  that mise lists): it cannot run the engine source directly (it has no `--experimental-transform-types`, which the
  Makefile's scripts use, and strip-only types refuse parameter properties), so the repository does not support it yet.
  The probe was rebuilt from this record (the reference of `bivariate-group.test.ts` with the grid size as a parameter,
  the moments in a module-level helper; local copy in `.cache/maglev/`). As a plain process with
  `--experimental-transform-types` it is wrong on 24.22.1 in 7 of 10 runs (rho's sd comes out as tau1's). Run the way
  the tests run (a Vitest test file, one worker) the positive control does not reproduce: 24.22.1 0 of 6 with the helper
  and 0 of 4 without, so the fault cannot be observed through Vitest and Vitest cannot judge Node 26 (26.15.1 gave 0 of
  10 there, which says nothing). Emitted by `tsc` to plain JavaScript and run by Node, 24.22.1 was wrong in 1 of 20 runs
  (0 of 6 with `--no-maglev`) and 26.15.1 in 0 of 28: too weak a control to call 26 safe (with a 1 in 20 rate, 28 right
  runs in a row happen about a quarter of the time). The pin stays on 24.24.0. The repository set no flag before: no `--no-maglev` in the Makefile, `package.json` or CI (and
  `NODE_OPTIONS` refuses the V8 flags), and the review probes added it by hand. On 24.24.0 the fast VI digest is
  bit-identical to the accepted baseline (926 cells).

Not fixed:
- `abcRejection` takes a tracer and records nothing.
- `targetEncoder`, `linearModel` and `sparseCoder` have a default (`'auto'`, or `null`) that their declared space
  cannot express.
- Several `Math.max(...)` spreads in `probprog` (`engines/importance.ts`, `ep/_atoms`) may overflow the stack on very large
  runs. Not reproduced.
- The example page of `apps/pocs` shows every end status but `stopped` as "finished", `diverged` and `failed` among them.

Dropped as settled or fixed: fixed-count status in `dynamics` and HDBSCAN; tag against rename; the end reason; the
`logs: 'all'` throws in `kernelRidge`, bagging and `covarianceSelectionEstimator`; PAM picking row -1; where the case
tables live; wording for approximate filter evidence.
