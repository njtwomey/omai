# New models in use, December 2026

Five examples were written in `examples/` to use some of the estimators added on 18 December the way a user would:
fit them, watch them over their run, and check them against a known answer. This note records where they were weak.
Each section gives the model, what was tried, what happened (with numbers), where in the library, and a category.
One small bug was fixed in the library (section 5); everything else is listed for a decision.

## Ranked summary

| Rank | Model                                 | Weak spot                                                                                                                                                                                                                                        | Category                  | Done                                     |
| ---- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------- | ---------------------------------------- |
| 1    | `semiSupervisedClassifier`, FixMatch  | With its default views it ends far below the supervised baseline on two moons (held-out 0.657 against 0.858) while reporting 0.92 confidence                                                                                                     | wrong result (by default) | fixed (strong view 0.3)                  |
| 2    | every estimator session               | A session keeps about 100 checkpoints of the whole state whatever its size: the BART session tape was 141 MB, a 1000-step network session 15 MB; the estimator session cannot set the interval                                                   | slow / large              | fixed (interval passed on)               |
| 3    | `bart`                                | One chain of the default length under-covers: 90% intervals hold the true function on 0.74 of fresh rows; a second chain's mean is 1.45 (rms) away, more than the posterior sd of 1.06. No multi-chain run or R-hat on the estimator             | missing observables       | fixed (four chains, R-hat)               |
| 4    | `coxRegression`, `tobit` (and others) | `solver: { kind: 'lbfgs' }` throws "outside the method's space"                                                                                                                                                                                  | crash on reasonable input | fixed in `coxRegression`; pattern listed |
| 5    | `bart`                                | The run event declares `solver/sigma`, `solver/leaves`, `solver/fitted`, `solver/splitShare`, but the tape holds `bart/sigma` and the rest; `splitShare` is declared role `state` and written `output`                                           | wrong observables         | listed                                   |
| 6    | `coxRegression`                       | `params.iterations` is the count of objective evaluations (5), `coxPh` reports solver steps (4) for the same fit                                                                                                                                 | wrong number              | listed                                   |
| 7    | `rrtAlgorithm`                        | Ends `converged` when the tree first touches the goal, with a path 13 to 43% longer than the shortest                                                                                                                                            | dishonest end status      | listed                                   |
| 8    | dataset truth                         | `truth.latents` and `truth.extra` are `Record<string, unknown>`; a series' `values` is `[n, 1]` while its latents are `[n]`, and subtracting one from the other broadcast to `[48, 48]` and gave a silently wrong error (1.717 instead of 0.404) | awkward / untyped API     | fixed (typed truth)                      |
| 9    | datasets                              | No survival generator with a truth (late entry had to be simulated in the example); no helper that keeps k labels a class for semi-supervised learning                                                                                           | missing                   | survival fixed; k labels listed          |
| 10   | example runner                        | Two runs of the same example took 11 and 4 minutes; every other run took 4 to 6 seconds. Not reproduced                                                                                                                                          | slow (unexplained)        | listed                                   |

## 1. Time series: automatic ARIMA and the stepped backtest (`examples/forecast-search`)

I took a seasonal series with known parts (`seasonalSeries`, 120 values, period 12, trend 0.05 a step, AR(1) noise with
coefficient 0.5) and ran `autoArimaForecaster` as a session with `search/model`, `search/criterion` and
`search/bestCriterion` switched on. Then I ran `backtestAlgorithm` with a recorder over four folds of a year:
automatic ARIMA, `autoEtsForecaster`, `thetaForecaster` and `seasonalNaive`, reading the running mean absolute error of
each forecaster off the tape (`backtest/meanAbsoluteError/<name>`).

The search worked well. It tried 17 models and chose ARIMA(1,0,0)(0,1,1)[12] with drift; the drift is 0.050 (true 0.05)
and the AR coefficient 0.529 (true 0.5). The backtest ranked ARIMA first (MAE 0.527), then ETS 0.692, Theta 0.715 and
the seasonal naive forecast 0.867. The noise-free signal scores 0.404 on the same rows, a sensible floor.

Weak spots:
- The seasonal MA coefficient is -0.9997, on the edge of invertibility (deterministic seasonality, seasonally
  differenced). Nothing in the params or the exposition says so. This is common to auto ARIMA tools and minor.
- The default search (`maxP`, `maxQ` 5, seasonal 2) took about 6 s for one fit of 120 values the first time in a
  process (23 models); the smaller bounds used in the example take 0.8 s. For in-browser use the defaults are heavy.
  Category: slow.
- `data.values` of a `TimeSeriesData` is `[n, 1]` while `truth.latents.trend` is `[n]`. My first version subtracted
  one from the other; the result broadcast to `[48, 48]` and reported a floor of 1.717 instead of 0.404, with no error.
  The library behaves as numpy does, but the two shapes of one series in one generator invite the slip
  (`packages/engine/src/lib/datasets/timeseries.ts:375`). The truth's `latents` are typed `unknown`
  (`packages/engine/src/lib/data/truth.ts:86`, `:94`), so every use needs a runtime guard (`isTensor`). Category:
  awkward / untyped API. **Done** (commit "data, datasets: typed truth per generator; survivalData gains late entry"):
  `Truth<Latents, Extra>` names the fields of `latents` and `extra`, `DatasetGenerator<D, T>` and `generate` carry the
  generator's truth type, `TruthOf<G>` names it, and a registry entry made by `generatorEntry` keeps it through
  `loadDataset`. `seasonalSeries` declares `SeasonalSeriesTruth` (its components typed `Tensor`, documented as `[n]`
  against the `[n, 1]` values) and `survivalData` `SurvivalTruth`; `generate(seasonalSeries).truth.latents?.trend`
  is a `Tensor` with no guard. The other generators keep the open record until they are typed one by one.
- Two runs of `make readme-examples ARGS=forecast-search` took 11 minutes and 4 minutes. The same `run()` timed in
  isolation took 3.6 to 6 s, every stage measured (search 0.8 s, backtest 2.8 s), and later runs of the runner took
  about 8 s. I could not reproduce it; the machine was under other load at the time. Listed so that it is watched for.

## 2. Semi-supervised learning: VAT and FixMatch on two moons (`examples/few-labels`)

Two moons of 300 rows (noise 0.1), three labels a class, the rest -1. The same network trained three ways with
`semiSupervisedClassifier`: `supervised` (the baseline the docs ask for), `vat` and `fixMatch`, each as a session,
with `semi/confidence` and `semi/used` recorded. The model of every 50th step was read back with `fittedAt` and scored
on 1000 fresh rows.

VAT is excellent: held-out accuracy 0.997, and all 294 hidden labels right. The supervised baseline reaches 0.858.

FixMatch with its defaults ends at 0.657 held out and 0.660 on the hidden labels, far below the baseline, while its mean
confidence on the unlabelled rows is 0.922. The curve shows it near the baseline until about step 750, then falling: the
confirmation bias the file header describes. It is not one unlucky seed: over four problems (n 300 and 500, seeds 1
and 2) FixMatch scored 0.657, 0.889, 0.874 and 0.717 against the baseline's 0.858, 0.810, 0.912 and 0.833; VAT scored
0.997 or 0.998 every time. The strong view is Gaussian noise of 0.6 column standard deviations
(`packages/engine/src/lib/networks/semi-supervised-network.ts:324`), which on two moons moves a point across to the
other moon, so the confident label of the weak view is taught on a point of the other class. The tests check mean
teacher, VAT and pseudo-labels against the baseline on two moons
(`packages/engine/src/lib/networks/semi-supervised-network.test.ts:45`) but FixMatch only runs (line 65). The
docs say these methods can do worse than the baseline; they do not say the default FixMatch does on the library's own
two moons. Category: wrong result by default (a design question: the default strong view for tabular rows, or a
documented warning and a test).

**Fixed** (commit "networks: FixMatch's default strong view keeps the class of a row"). The cause is the strong view.
Against the paper's defaults (Sohn et al. 2020: threshold 0.95, unlabelled weight 1, seven unlabelled rows to a
labelled one, no ramp-up, a strong view that keeps the label), on two moons of 300 rows over eight seeds, mean held-out
accuracy, with the baseline at 0.865: the old defaults 0.847 (six seeds); weight 1 alone 0.893; no ramp-up the same;
224 unlabelled rows a step 0.894 (weight 1); threshold 0.9 or 0.98 no better. The strong view alone moves it: noise 0.3
gives 0.906 at weight 10 and 0.920 at weight 1, 0.25 gives 0.913. Over sixteen seeds noise 0.3 beats the baseline on 15
at either weight (mean 0.904 against 0.853). The default strong view is now noise 0.3 (the weight stays 10, which the
other methods need: VAT falls from 0.998 to 0.948 at weight 1). On the example's data FixMatch now ends at 0.883 held
out (baseline 0.858) and 0.874 on the hidden labels; the test of the estimator now checks FixMatch against the baseline
(two moons of 500 rows, three seeds: 0.926 against 0.847; the old default gives 0.831 and fails it).

Also: the semi-supervised tape of one 1000-step session was 15 MB (see section 6).

## 3. Trees: Bayesian additive regression trees (`examples/bart-uncertainty`)

Friedman's first function (200 rows, noise 1, five of ten features used), `bart` with 50 trees, 100 burn-in sweeps
and 200 kept draws, run as a session with `bart/sigma`, `solver/rmse` and `bart/splitShare` recorded.

What works: the noise sd settles near the truth (mean of the kept draws 1.015, true 1); 75% of the last sweep's splits
are on the five relevant features; the error against the true function on 300 fresh rows is 1.47, against 2.21 for a
random forest of 100 trees.

Weak spots:
- Intervals that are too narrow, with nothing to warn of it. The 90% credible interval holds the true function on
  0.74 of the fresh rows (0.67 with 100 draws). A second chain from another key ends with a posterior mean 1.45 (rms)
  away from the first, more than the posterior sd of 1.06: the chain has not mixed, and its spread is the spread of one
  mode. With 500 draws coverage was 0.80, and with 200 trees and 500 draws 0.96 (40 s). `bart` has `sigmaTrace` and
  `variableCounts` but no way to run several chains and no R-hat, though `rhat` exists in
  `packages/engine/src/lib/sampling/diagnostics/convergence.ts:82`. Category: missing observables.

  **Done** (commit "ensembles: BART samples four chains and reports R-hat and the effective sample size"). `bart`
  takes `chains` (default 4, run side by side, one sweep of each a step, the first on the keys a single chain had)
  and `draws` is now per chain (default 50: 200 kept in all). `bart/rhat` and `bart/ess` are the library's `rhat`
  and `ess` of the noise over the chains' kept draws; `sigmaTrace` is `[chains, draws]`. Measured on this example's
  data (fresh rows, 90% intervals): one chain of 200 held the function on 0.81 and 0.78 (two seeds, error 1.47 and
  1.33, 3.3 s); four chains of 50 on 0.97 and 0.96 (error 1.06 and 1.19, 6.4 s); four of 200 on 0.98 (13 s). R-hat of
  the noise was 1.29 to 1.67 in every multi-chain run, so it flags the non-mixing this section describes. The example
  now runs the default chains: coverage 0.93, error 1.18, R-hat 1.30 and an effective sample size of 11 of 200 draws.
- The run event of a `bart` fit declares the metrics `solver/sigma`, `solver/rmse`, `solver/acceptance`,
  `solver/leaves` and the tensors `solver/fitted`, `solver/splitShare` (role `state`): the algorithm's schema
  (`packages/engine/src/lib/ensembles/bart.ts:476`) prefixed by the observable base. The tape holds `bart/sigma`,
  `bart/splitShare` (role `output`) and the rest, which the estimator's channel table and contract name
  (`bart.ts:619`, `:633`). A reader of the tape that trusts the run event finds four declared channels never written
  and four written undeclared. `observed` reads them correctly, so the estimator is right and the tape's header is
  wrong. Other estimators that move model quantities out of `solver/` may do the same. Category: wrong observables.
- The tape of the session with default options was 141 MB (section 6). The example turns checkpoints off.

## 4. Search: RRT and RRT* on a wall with a gap (`examples/motion-planning`)

`motionMaps.gap()`, where the shortest path for a point robot is known from the geometry: to the near corner of the
gap, along it and on to the goal, 90.12 long. RRT and RRT* (2000 samples, three seeds) run with a recorder; the tape
keeps the `solution` and `rewire` messages. Theta* and A* on a lattice of spacing 2 are references (91.30 and 98.23).

RRT* is right: its paths end at 94.14, 92.53 and 93.06, at most 4.5% above the optimum, and shorten as samples arrive;
with 5000 samples four seeds ended between 90.61 and 91.05. The rewiring count rises steadily (2304 in seed 0).

Weak spots:
- RRT's run ends `converged` when the tree first touches the goal (`packages/engine/src/lib/search/rrt.ts:423`),
  after 147, 54 and 64 samples with paths 129.09, 102.43 and 117.78: 13 to 43% above the optimum. Nothing has converged;
  the planner stopped at its first success, which `rrt()` itself calls `solved`. Category: dishonest end status (a
  design question for the end-status vocabulary).
- The default policy of a recorded run drops messages, so my first reading of `rewire` found 0 rewirings with no
  error. Selecting the kinds in the policy (`messages: ['solution', 'rewire']`) fixed it. Recording all metrics of
  three runs made 2.1 MB of tape; reading the cost from the `solution` messages brought it to 220 KB. **Done** (commit "trace: a
  run event names the messages its policy keeps, and messages refuses a kind left out"): the cause is the filter of
  `policies.minimal`, the policy of a run given none (`messages: false`). The default is kept: message channels are
  opt-in, as the typed observables they carry are (three tests hold that contract), and turning them on by default
  grew the tapes of the 208 algorithms that send any by half in total and belief propagation's by 30 times. Instead
  the run event lists the kinds its policy keeps (`recordedMessages`) and `messages(run, 'rewire')` on this run now
  throws "'rewire' was not recorded" rather than returning none.
- The obstacle maps carry no known optimum; the example works it out from the corner points. A `shortest` field on
  the maps whose optimum is easy to state would make them checkable.

## 5. Survival: Cox regression with late entry (`examples/late-entry`)

There is no survival generator with a truth in `lib/datasets`, so the data are simulated in the example: 2000
subjects, two normal covariates with log hazard ratios 0.8 and -0.5, a constant baseline hazard 0.1, entry uniform on
[0, 8], censoring up to 15 after entry, and only subjects alive at entry kept (1269, 522 events). `coxRegression`
with `solver/coefficients` and `solver/logLikelihood` recorded was fitted with `entry` and without.

The model is right. Told the entry times it finds 0.829 [0.721, 0.936] and -0.525 [-0.617, -0.433], both intervals
holding the truth, and a baseline cumulative hazard of 0.966 at t = 10 (true 1.0). Without them it finds 0.936 and
-0.584 (one interval misses) and a baseline of 0.615.

Weak spots:
- `coxRegression({ solver: { kind: 'lbfgs' } })` threw "solver = {"kind":"lbfgs"} is outside the method's space",
  though the docs say any smooth solver can be chosen. The partial option was never completed, so the session's check
  of the configuration refused it. **Fixed** (commit "survival: coxRegression takes a solver named by its kind alone"):
  the solver is completed with `smoothSolverConfig` at construction and in `with`, as `thetaForecaster` does; test
  `packages/engine/src/lib/survival/cox-regression.test.ts` (failed before, passes after). The same error comes from
  `tobit({ solver: { kind: 'lbfgs' } })` (`packages/engine/src/lib/linear/tobit.ts:487`, `:505`), and about twenty
  files declare `solver: smoothSolvers.space` in their space; those that do not complete the value will refuse a
  partial solver too. The general fix belongs in one place (the observable base or the session's `configOf` completing
  a partial union value) rather than in each estimator. Category: crash on reasonable input.
- `params.iterations` is the number of objective evaluations (`packages/engine/src/lib/survival/cox-regression.ts:329`):
  5 for this fit, whose tape holds four Newton steps after the start, and `coxPh` on the same data reports 4
  (`packages/engine/src/lib/survival/cox.ts:343`). With a line-search solver the two would differ more. The state
  does not carry the step count, so the fix is not one line. Category: wrong number.
- No survival dataset with its truth (coefficients, baseline hazard, entry and censoring); the standard says every
  generator carries its truth and registers in `lib/datasets`. Category: missing. **Done**: there was one,
  `survivalData` (`packages/engine/src/lib/datasets/predictions.ts`, registered and tagged), with censoring and the
  hazard but no late entry and no baseline hazard. It gains an `entry` knob (entries uniform on `[0, entry]`,
  subjects drawn until `n` are seen after entry, `entry` as a third target), censoring counted from entry, and in its
  typed truth every subject's entry time, the cumulative hazard and the baseline cumulative hazard; its default draws
  are unchanged, bit for bit. This example now uses it (1200 seen of 2400 drawn): told the entry times Cox finds 0.496
  and -0.294 (true 0.5, -0.354, both intervals hold them) and a baseline of 1.085 at t = 10 (true 1.0); without them
  0.659.

## 6. Across the models: session tapes

A session keeps a checkpoint every `total / 100` steps (`packages/engine/src/lib/trace/session.ts:464`), each the whole
serialised state. For a state that grows (BART keeps every draw) the tape grows with the square of the run: 141 MB for
300 sweeps on 200 rows. For a network (weights, Adam memory, teacher) it was 15 MB for 1000 steps. The tape of a plain
`fit` of the same network is 270 KB. `SessionOptions` has `checkpointEvery` (`session.ts:231`), but the estimator's
`IterativeSessionOptions` (`packages/engine/src/lib/estimator/bases/iterative.ts:133`) passes only `past`, so a
user can turn checkpoints off (then `fittedAt` replays from the start) but not space them. The examples use
`past: false` (BART, ARIMA search) or save the tape of a plain fit (semi-supervised). Category: slow / large, and
awkward API.

**Done** (commit "estimator, agents, trace: every base passes on every session option"). The default is unchanged and
nothing is thinned: what is asked for is kept, however large. The size is the caller's choice, now on every base: the
options of a session of the iterative, trainer, one-call and agent bases are trace's `SessionOptions` less `config`
and `data` (which the base sets), and the base passes the rest on, so `checkpointEvery` (documented with its cost,
the size of the state times `steps / checkpointEvery`), `past: false` (now on agents too), `start`, `seed` and
`timing` reach the session. A type test (`estimator/bases/session-options.test-d.ts`) fails when trace gains a session
option a base neither takes nor lists as its own. The iterative, trainer and agent bases no longer set the interval
from the estimator's budget: the default is the session's, over the steps the session runs (a session of 200 steps of
a 1000-step budget kept a checkpoint every 10 steps, now every 2). A sweep runs on trace's `session` itself and had them
all. Tests: seek and fork match a straight run at intervals of 1 and 7 on the three bases, `past: false` keeps none.

Smaller things met on the way: `scatter` wants indices `[k, 1]` (JAX style), which is documented; `isTensor` was
needed to read the truth; the repo's formatter joins lines up to 120 characters, so the "under about 100" style of the
shown code cannot hold where Biome reflows.

## What was searched for and reused

Searched: the estimators named in the brief (`autoArimaForecaster`, `autoEtsForecaster`, `thetaForecaster`,
`backtestAlgorithm`, `semiSupervisedClassifier`, `bart`, `rrtStarAlgorithm`, `coxRegression`), datasets with a
truth (`seasonalSeries`, `moons`, `friedman1`, `motionMaps`; none for survival), helpers for hiding labels (none),
R-hat (`sampling/diagnostics`), the trace readers (`metricSeries`, `messages`, policies). Reused: the example contract,
`Figure`/`Panel` from `examples/_shared`, `stillOf` on the `model/decision-surface` probe, `motionScene`,
`thetaStarSearch` and `aStarSearch` on `motionGrid` as references, `randomForestRegressor` as a baseline,
`routeLength`, `timeSeriesSplit`, `recorder` and `runAlgorithm`.
