# Periodic engine review, December 2026: pass 3, area 2, trees, ensembles and time series

Worktree agent-fx2-pass1 (main plus fix 2), read and probed in place on 2026-12-19. Nothing in any repository was
changed. Probes and their outputs are in /private/tmp/claude-501/s/270216840478/scratchpad/review/probes/pass3/.
Python references are scikit-learn 1.9.1, shap 0.54.1 and statsmodels from the repository's .venv (the first reference
run let uv re-sync one package of that .venv, offline; later runs used --no-sync). Paths are relative to
packages/engine/src/lib. Pass 2 is docs/code-review/findings/periodic-2026-12-pass2.md (P2-xx); the design review is
periodic-2026-12-design.md (D1 to D9).

## 1. Summary

**The scope is 43,800 lines in three domains, and most of it is sound.** trees has 11,800 lines (3,250 of them in
trees/bayesian), ensembles 10,600 and timeseries 21,400. They hold 55 indexed estimators and 41 indexed algorithms. The
CART trees, gradient boosting, histogram boosting and AdaBoost (SAMME) have scikit-learn fixtures, and those tests pass
(73 tests in the 5 golden files run). Time series is the best-referenced domain in the engine: 27 golden files against
statsmodels, scipy and stumpy.

**Parity holds where it was probed.** Soft, hard and weighted voting, and voting regression, agree with scikit-learn to
2e-15. The out-of-fold matrix of a stack equals scikit-learn's cross_val_predict to 8e-16. Tree SHAP equals shap's
TreeExplainer to 2e-15, for regression and for three classes. Input checks are the same everywhere: a NaN target and an
infinite feature are refused by every sampled estimator, with messages that name the row and column.

**Repeatability holds on every random family sampled.** These were the forests, extra trees, bagging, the balanced
ensembles, AdaBoost.R2, boosting with subsampling, feature sampling and early stopping, the random trees embedding,
BART, NGBoost, ROCKET and DTW k-means. The same key gives the same model, and another key gives another. A fit without a
key repeats. A session run to its end equals fit. Seeking equals advancing. A fork continues the straight run.

**The end-status rule of stage 6 has not reached these domains.** Gradient boosting's early stopping, AdaBoost, RUSBoost
and NGBoost end 'stopped' for their own stop tests. The rule keeps 'stopped' for a stop from outside. Eighteen
time-series algorithms end 'converged' when a count runs out. Among them are STAMP and SCRUMP after only 10% of their
rows. thetaForecaster and markovSwitchingForecaster compute params.converged themselves, so the two disagree with their
tapes. The composite helpers that fix 1 added (innerFitOptions, membersEnd) are used by no ensemble.

**Siblings share one option table, so options are accepted and then ignored.** The histogram boosters take subsample,
maxFeatures, minImpurityDecrease, minSamplesSplit and leaves, and their defaults function then overwrites them. The
same options given through `with` do take effect, so the factory and `with` build different models from the same
hyperparameters. Smaller cases of the same cause: BART's seed does nothing; voting takes the stacking options;
quantileForest takes `missing` but refuses NaN; classifiers take regression criteria.

**ETS and ARIMA, the central forecasters, are the least observable models in the scope.** They are fused to BFGS with
finite-difference gradients, and their tape holds one channel, the log-likelihood. Their siblings (theta, structural,
Prophet-like, Markov switching) take a solver from smoothSolvers and log the model's states per step.

**Four defects give wrong numbers.**
- The impurity importances of gradient boosting and of forests are not scikit-learn's. Feature 3 of friedman1 gets 0.30
  where scikit-learn gives 0.54. A forest with single-node trees gets importances that sum to 0.65.
- autoArimaForecaster forecasts 0 for a three-point series near 10.
- The explainable boosting classifier takes three classes, never predicts the third, and returns two probability
  columns.
- Early stopping in gradient boosting computes its initial prediction on the held-out rows as well.

Counts: 6 design issues; 19 defects (5 bugs, 6 risks, 8 nits), 18 CONFIRMED by probe and 1 by reading; 7 decisions.

## 2. The map

### 2.1 What the three domains hold

| Domain                  | Lines (no tests) | Indexed estimators | Indexed algorithms | Test files | Golden files | Estimators named in no golden test |
| ----------------------- | ---------------- | ------------------ | ------------------ | ---------- | ------------ | ---------------------------------- |
| trees (bayesian/ 3,254) | 11,847           | 10                 | 9                  | 35         | 2            | 8                                  |
| ensembles               | 10,565           | 28                 | 4                  | 31         | 3            | 23                                 |
| timeseries              | 21,431           | 17                 | 28                 | 51         | 27           | 8 (4 in effect)                    |

117 test files in all. The time-series forecasters etsForecaster, arimaForecaster and the two automatic ones are
covered through the functions they wrap (etsFit, arimaFit, autoArima, autoEts all have goldens). The real gaps are
these:
- trees: classic trees (ID3, C4.5, CHAID), Hoeffding, oblique and soft trees, and the extra trees.
- ensembles: voting and stacking, the forests, bagging and the balanced ensembles, AdaBoost.R2, TrAdaBoost, EBM,
  NGBoost, BART, survival boosting, the quantile forest and the embedding.
- timeseries: seasonalNaive, crostonForecaster, lagForecaster and dtwKMeans.

Bases: trees has 5 iterative estimators. ensembles has 10 iterative, 1 direct (quantileForest) and BART, which is built
through an EstimatorFactory. timeseries has 13 iterative and 4 direct; BOCPD and the state filters are built their own
way.

### 2.2 Dependencies

- trees imports estimator (29 import lines), base, tensor, trace, space, exposition, random, optim and six more.
- ensembles imports estimator (49), trees (23), base, tensor, trace, space, random, dists, exposition, learn (4), metrics
  and survival.
- timeseries imports 22 domains, led by base (55), tensor (49), trace (37), estimator (29) and numerics (19).
- What depends on them: trees is imported by ensembles (26 lines), rules (6), learn, explain, fairness, tune, causal and
  timeseries. ensembles is imported by learn, explain, causal, tune and vision. timeseries is imported by anomaly (6)
  and probprog (1).
- No file imports another domain's private (underscore) file, in either direction.
- ensembles reaches into learn for balancedBag (forest, bagging, adaboost) and crossValPredict (stacking). timeseries
  reaches into learn for lagFeatures, conformalQuantile, the splitters and aic, aicc and bic. lag-forecaster.ts imports
  the whole learn/preprocessing barrel for lagFeatures.

### 2.3 What the tape shows of each model

| Model                                             | Fit channels (beyond timing)                                                                                     | Shows the model per step?                  |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| decision trees                                    | tree/split, candidates, leaves, depth, impurity, search, bounds, refused, allowed                                | yes, node by node                          |
| forest, bagging                                   | ensemble/member, weight, train and OOB scores, OOB error, member error, bootstrap; forest also importances       | the loop's bookkeeping, not the tree added |
| AdaBoost                                          | boost/error, alpha, training error, stumps, ensemble/target                                                      | the member's weight and the reweighting    |
| gradient and histogram boosting                   | round, losses, residuals, leaf values, split features, bins, category splits, refused, clipped                   | the stage in summary, not its tree         |
| EBM                                               | round, loss, feature, shapeChange                                                                                | the shape functions in summary             |
| BART                                              | solver/sigma, rmse, acceptance, leaves, fitted, splitShare                                                       | yes, under the solver/ prefix              |
| quantileForest                                    | none                                                                                                             | no (the fit is one call)                   |
| etsForecaster, arimaForecaster                    | solver/logLikelihood                                                                                             | no: only the optimiser's value             |
| theta, structural, decomposable, Markov switching | solver channels plus the model's states (level, slope, season, trend, transition matrix, filtered probabilities) | yes                                        |
| autoArima, autoEts                                | search/model, criterion, logLikelihood, best, bestCriterion                                                      | yes, one candidate a step                  |
| Croston                                           | intermittent/size, interval, probability, forecast                                                               | yes                                        |
| state filters, BOCPD                              | filter/mean, cov, innovation; pf/ess, weights; bocpd/run-length and more                                         | yes                                        |

## 3. What works and should be kept

- **Parity with scikit-learn and shap** (ens1.mjs, ens2.mjs, ens3.mjs against ens_ref.py and ens_ref2.py):
  - votingClassifier soft (max difference 3e-16), soft with weights [1, 2, 3] (4e-16) and hard (0 of 150 labels
    differ); votingRegressor with weights (2e-15).
  - The stack's out-of-fold matrix Z equals the stacked cross_val_predict to 8e-16. The final probabilities differ by up
    to 0.018 for the classifier and the regressor's predictions differ more. In both cases the cause is the base or
    final trees breaking ties between equal splits by scikit-learn's random feature order: row 4 of the depth-4
    regression tree's out-of-fold column is 15.65 in omai and 21.43 in scikit-learn, and the rows before it agree.
  - Tree SHAP (query/contributions) equals shap.TreeExplainer on a depth-3 regressor (2e-15, same baseline 14.561) and a
    depth-3 three-class classifier (6e-17, shape [6, 5, 3]).
  - A forest of one tree without bootstrap over all features gives the tree's probabilities exactly.
  - The goldens for CART, gradient boosting, histogram boosting (with missing values, categories and constraints) and
    AdaBoost, and for ETS, ARIMA and the automatic searches pass: 5 files, 73 tests.
- **One way of checking input.** Every sampled estimator refuses a NaN target ("targets must be finite") and an infinite
  feature ("infinite value at row 3, column 0") (edges-ens.mjs). Missing values are supported where documented: by the
  CART family, the forests, bagging and all the boosters. The others refuse them with "impute first" or "do not take
  missing values": EBM, BART, the oblique and soft trees and the quantile forest (but see P3-09). All forecasters refuse
  a non-finite series except structuralForecaster, whose Kalman filter skips missing values on purpose.
- **Repeatability.** On the sampled random families (repeat.mjs, repeat2.mjs, repeat3.mjs, repeat-ts.mjs):
  - The same key gives the same parameters, and a fit without a key repeats.
  - session end = fit, seek = advance, and a fork without a seed continues the straight run.
  - A fork with a new seed changes the model wherever steps draw: forest, bagging, balanced forest, AdaBoost.R2, the
    embedding, and boosting with subsample or maxFeatures. Where only the start draws (DTW k-means, the early-stopping
    split), a fork cannot differ, and does not.
  - Extra trees, EasyEnsemble and RUSBoost gave equal predictions under two keys on separable or balanced data, but
    their parameters differ (and they do under imbalance). This is not a defect.
- **The autoEts rule of stage 6 holds.** autoEtsForecaster ends completed, "every candidate is fitted", with the chosen
  structure's verdict as params.chosenConverged. The stepwise autoArima ends converged, "no model next to the best one
  is better", which is a stop test of its own and fits the rule.
- **The solver slot where it was applied.** thetaForecaster, structuralForecaster, decomposableForecaster (with a lasso
  mode), markovSwitchingForecaster (with EM), learned shapelets, the soft-DTW barycentre, VECM, GARCH's garchFitSlot,
  the asymmetric volatility models and the soft trees take a solver from smoothSolvers or a family table.
- **Tapes that show the model.** structural, decomposable and Markov switching log their states per step. The Kalman
  and particle filters log the filter's mean, covariance, innovations and particles. Croston logs the smoothed size and
  interval. The decision tree logs each split with its candidates.
- **No banned calls and no private cross-domain imports** in the three domains.

## 4. Design issues, ranked

### 4.1 The end-status rule is not applied in ensembles and time series

**What.** The rule in estimator/index.ts says: converged when the estimator's own stop test held; completed, with a
reason, for a count, a budget or a closed form; stopped only for a stop from outside; params.converged is the fit's own
verdict. In these domains:
- **'stopped' for the estimator's own test:**
  - _boosting.ts:988, early stopping on the held-out loss.
  - adaboost.ts:589, 631 and 669: a member no better than chance, a member with an error of one half or more, a perfect
    member. RUSBoost too.
  - ngboost.ts:500: the line search found no scale.
- **'converged' for a count:**
  - matrix-profile.ts:119, 220 and 316: STUMP, STOMP and STAMP. STAMP ends converged with "10 of 100 rows are
    evaluated".
  - scrimp.ts:231, multidimensional-profile.ts:263, pan-profile.ts:160, stumpi.ts:272.
  - The filters: smoothing.ts:360 (the ETS filter) and volatility.ts:273 (the GARCH filter).
  - The detectors: online-detection.ts:148 and 308 (CUSUM, Page-Hinkley).
  - arma.ts:332 (innovations); arma-fit.ts:240 (an AR order search over every order); stl.ts:377 and 536 (a fixed
    number of passes); segmentation.ts:374 (FLOSS); shapelets.ts:261.
  - vecm.ts:267: a closed form, "one step".
- **params.converged computed apart from the run:** theta.ts:358 (gradient ≤ 1e-4) and markov-switching.ts:781
  (gradient ≤ tol), while the run ends by its own done (P3-04).
- **Composites do not fold their members.** estimator/members.ts (innerFitOptions, fittedEnd, membersEnd) is imported
  by nothing in ensembles. Bagging, AdaBoost over any base, stacking, voting and TrAdaBoost end completed whatever
  their members did. A member's error surfaces under the member's name (adaBoostClassifier on infinite input:
  "decision-tree-classifier: infinite value at row 3, column 0").

**Evidence.** misc.mjs: gradient boosting with early stopping ends "stopped: the held-out loss did not improve in 3
rounds"; STAMP and SCRUMP at fraction 0.1, STUMP, innovations and the AR order search end converged. edges-ens.mjs:
AdaBoost ends "stopped: a perfect member". ts-edges.mjs: theta on a constant series ends diverged with
params.converged true.

**Consequence.** The tape says more than happened (a 10% matrix profile "converged") or names the wrong actor (an early
stop that looks as if the user stopped it). Tools that read status, such as the run card, the conformance rule R4 and
the pages, cannot tell a finished budget from convergence. The same problem was fixed in learn by fix 1, and these
domains were left as they were.

**Options.**
(a) Apply the rule here as fix 1 did in learn. Counts and closed forms end completed with a reason. Early stopping,
the perfect member and the stalled line search end converged (they are the estimator's stop tests), and a member no
better than chance ends completed with that reason. Anytime partial runs end completed, "k of n rows". params.converged
reads the run's status. Composites use membersEnd.
(b) Add the conformance check of P2-D3(b) first, and let it list the violations.
(c) Leave it.

Recommendation: (a), with (b) as its test. For: the rule and the helper already exist, and each change is one done
function. Against: about 25 run schemas and tapes change status, and pinned examples are retaken.

### 4.2 Siblings share one hyperparameter type and copy one option table, so options are accepted and then ignored

**What.** GradientBoostingHyper is the hyperparameter type of five estimators: exact and histogram boosting, each as
classifier and regressor, and survival boosting. Each factory lists every field of it in checkOptions, so each accepts
options it has no use for. Then a defaults function decides what survives:
- histDefaults (histogram-boosting.ts:541-557) hard-codes minSamplesSplit 2, minImpurityDecrease 0, subsample 1,
  maxFeatures 'all' and leaves, and drops sigma. checkOptions accepts all of them (607-630).
- Exact boosting accepts maxBins and minHessian. Its classifier accepts sigma and alpha.
- histGradientBoostingClassifier's option table lists squared_error, poisson, quantile, cox and the AFT losses
  (673-685). They are refused later by the space or the loss.
- decision-tree.ts has four nearly identical tables (lines 481 to 650). extraTreeClassifier and randomForestClassifier
  (forest.ts:508) accept the regression criteria, which fail at fit inside growTree.
- votingClassifier and votingRegressor take STACKING_OPTIONS (stacking.ts:47, 615, 644): mode, cv, blend, final and
  passthrough are accepted and ignored. votingClassifier({ mode: 'stacking' }) stays a vote.
- quantileForest takes `missing` (forest-weights.ts:400) but its fit refuses NaN (422), and its defaults are {} (417).
- bart's `seed` (bart.ts:560, 696) becomes options.key (705), which bartAlgorithm never reads: it uses ctx.key
  (489). This is a dead hyperparameter left from D1.

**Evidence** (ignored-opts.mjs, ignored-opts2.mjs, hist-with.mjs, repeat3.mjs, edges-ens.mjs):
- histGradientBoostingRegressor({ subsample: 0.5 }).hyper.subsample is 1, and the model equals the default.
- The same estimator .with({ subsample: 0.5 }) has hyper.subsample 0.5, and the model changes.
- maxFeatures 1, minImpurityDecrease 10 and leaves 'mean' leave the histogram model unchanged.
- gradientBoostingRegressor with maxBins 2 or minHessian 100, and gradientBoostingClassifier with sigma 9 or alpha 0.1,
  are unchanged.
- bart({ seed: 3 }) and bart({ seed: 4 }) under one key give equal parameters.

**Consequence.** The factory and `with` disagree, so a search that clones with changes explores a different model
from the one a user builds with the same values. The shared hyperSpace offers subsample and leaves as dimensions of the
histogram boosters, and a tuner spends trials on them for nothing. Fix 1 made unknown names an error, but a known name in
the wrong sibling is still accepted in silence.

**Options.**
(a) One source of truth per estimator. Its defaults object lists exactly the options it reads. The option table is
derived from it (its keys and types), with the allowed values for enums declared once per family. The factory and
`with` both go through the same normaliser, and the histogram boosters get their own type (Omit of the exact-tree
knobs).
(b) Keep the shared type, and add a per-estimator list of options it refuses.
(c) Leave it.

Recommendation: (a). For: it removes the cause (copied tables, and defaults that override). The defaults objects
mostly exist, and P2-D1 (strict hyperparameters) asks for the same thing in learn. Against: about 30 factories in these
domains change. The survival and histogram variants need their own types, and the generic boostingEstimator needs a
type parameter.

### 4.3 ETS and ARIMA are fused to one solver and show only the optimiser

**What.** _ml.ts has two maximum-likelihood paths:
- likelihoodAlgorithm (_ml.ts:93) is BFGS on a finite-difference gradient, with one extra metric, the log-likelihood.
- likelihoodSlot (_ml.ts:256) is any solver of smoothSolvers.

etsFit, arimaFit, garchFit (by default) and therefore etsForecaster, arimaForecaster, autoArima and autoEts use the
first. theta, structural, the asymmetric volatility models and garchFitSlot use the second. The two forecasters
declare one fit channel (forecasters.ts:213, solver/logLikelihood). The smoothing weights, the states, the ARMA
coefficients and sigma² are not on the tape. arima's css-mle method runs a hidden CSS fit for its start (arima.ts:239-243).

**Evidence.** channels.mjs (the table in 2.3). Through the slot, a BFGS line-search stall is reported 'stopped'
(structuralForecaster, seasonal, on a constant series). Through likelihoodAlgorithm the same stall is 'converged'
(etsForecaster on the same series; ts-edges.mjs). See P3-19.

**Consequence.** "A model is an objective; the solver is a slot" holds for the minor forecasters and not for the two
that matter most. A viewer of an ETS fit sees a likelihood curve, not the level, trend and season it is about. Two code
paths do the same job and report a stall differently.

**Options.**
(a) Move ETS, ARIMA and GARCH to likelihoodSlot with a `solver` hyperparameter (BFGS by default, so the goldens hold).
Give the forecasters model channels: the parameters at the iterate, and on demand the filtered states (etsFilter and
the ARIMA state space already compute them). Retire likelihoodAlgorithm.
(b) Keep the fused path and add the model channels only.

Recommendation: (a). For: the slot exists and four siblings use it, the goldens pin the numbers, and an autodiff
gradient becomes possible later. Against: the finite-difference objective stays (the likelihoods are number-level
recursions), so the gain is in observability and consistency, not speed. autoArima and autoEts inherit the slot and
must pass it through.

### 4.4 The ensembles' tapes show the loop's bookkeeping, not the members

**What.** A forest or bagging step logs scores, OOB error, the bootstrap counts and (forest) importances. Boosting logs
losses, residuals and leaf values. No channel carries the tree a step added, which is the decision of that step. The
members are only in the state (fittedAt(t)). quantileForest is a direct estimator: its fit is one call, it declares no
fit channels, and it nests a full forest run, so it has no per-tree session although its forest has one.

**Evidence.** channels.mjs; edges-ens.mjs (quantileForest ends "completed: the fit is one call"); ignored-opts.mjs (two
runs on its tape, quantile-forest/fit and random-forest-regressor).

**Consequence.** "Show training over time" is met for the single tree, but for a forest only through the state. A page
has to rebuild what each step decided from the state, instead of reading it from the channel table, which D4 made the
one declaration of what a model reports.

**Options.** (a) An opt-in channel per step with the member's tree record (treeRecordOf already exists), for the
forests, bagging over trees and both boosters, and quantileForest made iterative over its forest's steps. (b) Leave
the members in the state, and document fittedAt(t) as the way to see them.

Recommendation: (a), behind withObservables so plain fits stay cheap. For: it completes D4 for these models. Against:
the records are large, about 1 kB per tree, which is a cost only when switched on.

### 4.5 Hidden loops: schedules, warm starts and inner solvers run outside the tape

**What.**
- softTreeAlgorithmOf (soft-tree.ts:502) runs every temperature stage but the last to the end, while it builds the
  algorithm, with no run on the tape.
- arima css-mle runs its CSS start the same way (arima.ts:242).
- learned shapelets runs a Lloyd k-means to start (learned-shapelets.ts:231).
- decomposableForecaster's lasso mode runs a coordinate descent of up to 2,000 steps in every step, and its
  convergence is not checked (decomposable.ts:305-311).
- Smaller fixed loops: Markov switching's transition fixed point (50 iterations, _markov-switching.ts:356) and the
  oblique tree's grouping of classes (20 iterations, oblique.ts:580). These are acceptable as numerics.

**Evidence.** hidden.mjs: a soft tree with temperature [1, 0.5, 0.25] has a session of 40 steps against 116 for a
single temperature, and one run on its tape.

**Consequence.** Most of a soft tree's fit is invisible, and seeking cannot reach it. An inner solver that stops at its
cap goes unnoticed.

**Options.** (a) Stages of a schedule become phases of one algorithm (the state carries the stage). Warm starts and
inner solvers run as nested runs under the step's run, with their status folded by membersEnd. (b) Only nest the inner
runs.

Recommendation: (a) for the soft tree, (b) for the others. For: one change each, and the trace already supports
nesting. Against: the soft tree's session length and its examples change.

### 4.6 Reference coverage of the ensembles

**What.** 23 of 28 ensemble estimators and 8 of 10 tree estimators are named in no golden test (2.1). Several have a
deterministic reference in the .venv:
- voting and stacking (scikit-learn; the probes here already agree);
- forests and bagging with bootstrap off (scikit-learn, up to its random tie-breaking);
- feature importances of the forests, gradient boosting and AdaBoost (scikit-learn), which would have caught P3-02;
- the balanced ensembles with a fixed sample (imbalanced-learn);
- seasonalNaive and Croston, SBA and TSB (closed forms).

Classic trees, Hoeffding trees, EBM and NGBoost have no installed reference (chefboost, river, interpret and ngboost
are absent).

**Recommendation.** Fixtures for the deterministic ones, starting with importances and voting and stacking. Planted
tests for the rest.

### Note on parked rule debt

The three domains hold 218 `new Float64Array(`, 247 `Array.from({ length` and 129 `.fill(` lines. timeseries/_matrix.ts
also keeps a second matrix representation (number[][]) for VAR, VECM, cointegration and hierarchy, over the library's
own linear algebra. As in pass 2, this is the known parked debt of the no-hand-built-arrays rule. It is not counted as
findings here.

## 5. Defects, ranked

### P3-01. Histogram boosting drops five hyperparameters given to the factory and applies them when given to `with`

- Where: ensembles/histogram-boosting.ts:541-557 (histDefaults), 607-630 and 663-698 (option tables).
- Category: correctness. Severity: bug. CONFIRMED.
- Failure: histGradientBoostingRegressor({ minSamplesLeaf: 3, nEstimators: 5, subsample: 0.5 }) has hyper.subsample 1
  and predicts exactly as without it. The same estimator built without subsample, then .with({ subsample: 0.5 }), has
  hyper.subsample 0.5 and predicts differently. maxFeatures, minImpurityDecrease, minSamplesSplit and leaves are dropped
  the same way.
- Evidence: probes/pass3/hist-with.mjs, ignored-opts2.mjs.
- Fix: refuse what histogram boosting does not support (scikit-learn's HistGradientBoosting has no subsample; it has
  max_features since 1.4), or pass it through. Make the factory and `with` share one normaliser (decision P3-D2).

### P3-02. Impurity importances of gradient boosting and of forests are not scikit-learn's

- Where: ensembles/_boosting.ts:410 and 461 (the mean of normalised per-tree importances over all trees);
  ensembles/forest.ts:227, 380 and 436 (the mean over all trees, single-node trees included, not renormalised).
- Category: correctness. Severity: bug. CONFIRMED.
- Failure:
  - gradientBoostingRegressor({ nEstimators: 15, maxDepth: 2, learningRate: 0.3 }) on friedman1 (120 rows, seed 0)
    gives [0.194, 0.196, 0.154, 0.305, 0.153]. scikit-learn gives [0.171, 0.126, 0.077, 0.536, 0.090].
  - The classifier on 3 classes gives [0.105, 0.379, 0.315, 0.151, 0.050] against [0.028, 0.450, 0.448, 0.049, 0.025].
  - A forest of 20 trees on 12 rows with one positive has 7 single-node trees, and its importances sum to 0.65.
- Reference: sklearn/ensemble/_gb.py:1044-1061 averages compute_feature_importances(normalize=False) over trees with
  more than one node and then normalises. _forest.py:650-661 averages the normalised importances of trees with more than
  one node and renormalises.
- Evidence: probes/pass3/ens1.mjs, ens_ref.py, misc.mjs.
- Fix: follow those two formulas (the unnormalised impurity decrease is already computed in treeFeatureImportances
  before it divides). Add importances to the boosting and forest fixtures.

### P3-03. autoArimaForecaster on three values chooses a zero-mean model and forecasts 0

- Where: timeseries/model-search.ts:243 (AICc is Infinity when n ≤ k + 1); timeseries/auto.ts:237 (the default
  criterion is aicc, whatever the length).
- Category: correctness. Severity: bug. CONFIRMED.
- Failure: x = [10, 10.3, 10.6]. Every model with a mean has AICc = Infinity, so ARIMA(0,0,0) without a mean wins
  (28.5). The forecast is [0, 0] with an interval of about ±21.5. With four values the same search chooses the mean
  model and forecasts 10.275.
- Reference: R's forecast::auto.arima switches to AIC for series of three or fewer values (read from its source, not
  run here). A forecast of 0 for a series at 10 is wrong on any reading.
- Evidence: probes/pass3/autoarima-short.mjs, ts-edges.mjs.
- Fix: use AIC when n ≤ 3 (as R does), or refuse series shorter than the smallest model with a mean.

### P3-04. thetaForecaster and markovSwitchingForecaster report params.converged against their own tape

- Where: timeseries/theta.ts:358 (converged: s.gradient <= 1e-4); timeseries/markov-switching.ts:373 (EM ends on the
  gain) and 781 (converged: s.gradient <= h.tol).
- Category: observability. Severity: bug. CONFIRMED.
- Failure: on a constant series of 24 values, thetaForecaster's run ends "diverged: the likelihood is not finite at the
  parameters or around them" after 0 steps, with params.converged true. markovSwitchingForecaster's run ends converged
  with no reason, and params.converged is false.
- Evidence: probes/pass3/ts-edges.mjs, autoarima-short.mjs.
- Fix: params.converged reads the run's status (the stage-6 rule). The EM mode gives its reason, "the gain fell below
  1e-12".

### P3-05. The explainable boosting classifier is binary only, but accepts any number of classes

- Where: ensembles/cyclic.ts:480-489 (labels by v > 0.5 between classes[0] and classes[1]; probabilities [1 - v, v])
  and 496-497 (the class codes 0, 1, 2 … become the targets of a logistic fit).
- Category: correctness. Severity: bug. CONFIRMED.
- Failure: on make_classification with 3 classes (150 rows), classes are [0, 1, 2]. predictProba has two columns,
  class 2 is never predicted, and training accuracy is 0.47. On one class, classes is [1] and predictProba returns
  [1, 0] in two columns (the shape of P2-02).
- Evidence: probes/pass3/ebm3.mjs, edges-ens.mjs.
- Fix: refuse more than two classes (or fit one booster per class, as interpret's EBM does for multiclass). Refuse one
  class, or return a single column.

### P3-06. Early stopping computes the initial prediction on the held-out rows too

- Where: ensembles/_boosting.ts:863 (init = loss.init() over all n rows), before the held-out rows are drawn (886-889).
- Category: correctness. Severity: risk. CONFIRMED.
- Failure: with validationFraction 0.5, params.init is 3.97156, the mean of all 60 targets. The validation loss that
  decides the stop is measured on rows whose targets set the starting point.
- Reference: scikit-learn splits off the validation rows first and fits init_ on the training rows only.
- Evidence: probes/pass3/hidden.mjs.
- Fix: compute init from the rows not held out, and keep it in the state, so params reads it rather than recomputing
  it from all the data.

### P3-07. Boosting ends 'stopped' for its own stop tests

- Where: ensembles/_boosting.ts:988; ensembles/adaboost.ts:589, 631, 669 and 692; ensembles/ngboost.ts:500.
- Category: observability. Severity: risk. CONFIRMED.
- Failure: gradient boosting with nIterNoChange 3 ends "stopped: the held-out loss did not improve in 3 rounds" after
  28 stages. AdaBoost ends "stopped: a perfect member" on separable data and "stopped: a member with an error of one
  half or more" on a constant x (adaBoostRegressor). The rule keeps stopped for a stop from outside.
- Evidence: probes/pass3/misc.mjs, edges-ens.mjs.
- Fix: decision P3-D1: converged for early stopping, the perfect member and a stalled line search; completed with the
  reason for a member no better than chance.

### P3-08. Counts, closed forms and partial anytime runs end 'converged' in time series

- Where: matrix-profile.ts:119, 220, 316; scrimp.ts:231; multidimensional-profile.ts:263; pan-profile.ts:160;
  stumpi.ts:272; smoothing.ts:360; volatility.ts:273; online-detection.ts:148, 308; arma.ts:332; arma-fit.ts:240;
  stl.ts:377, 536; segmentation.ts:374; shapelets.ts:261; vecm.ts:267.
- Category: observability. Severity: risk. CONFIRMED (STAMP, SCRUMP, STUMP, innovations and AR order by probe; the
  rest by reading).
- Failure: stampAlgorithm(s, 8, { fraction: 0.1 }) and scrumpAlgorithm with fraction 0.1 end converged. STAMP's reason
  is "k of n rows are evaluated".
- Evidence: probes/pass3/misc.mjs.
- Fix: completed with the reason, as fix 1 did for learn's row counts.

### P3-09. quantileForest accepts `missing` but refuses NaN, shows no defaults and has no per-tree session

- Where: ensembles/forest-weights.ts:400 (missing accepted), 417 (defaults: {}), 422 (matrixView without allowNaN).
- Category: design. Severity: risk. CONFIRMED.
- Failure: quantileForest({ missing: 'surrogate' }) on data with one NaN throws "quantileForest: NaN at row 2, column 0
  (impute first)", while randomForestRegressor fits it. quantileForest({ nEstimators: 3 }).hyper is { nEstimators: 3 }.
  The fit is one call, with no fit channels.
- Evidence: probes/pass3/ignored-opts.mjs, edges-ens.mjs.
- Fix: read x with allowNaN, as the forest does (the weights only need the leaves). Pass the full defaults. Make it a
  session over its forest's steps (4.4).

### P3-10. The soft tree's temperature schedule runs outside the tape

- Where: trees/soft-tree.ts:502.
- Category: observability. Severity: risk. CONFIRMED.
- Failure: softTreeClassifier({ temperature: [1, 0.5, 0.25] }) has a session of 40 steps (the last stage only) and one
  run on its tape. A single temperature has 116 steps.
- Evidence: probes/pass3/hidden.mjs.
- Fix: the schedule as phases of one algorithm (4.5).

### P3-11. BART's seed hyperparameter does nothing

- Where: ensembles/bart.ts:560, 696 and 705 (seed becomes options.key); 489 (the step reads ctx.key).
- Category: rule (D1). Severity: nit. CONFIRMED.
- Failure: bart({ seed: 3 }) and bart({ seed: 4 }) fitted with key(1) have equal parameters.
- Evidence: probes/pass3/repeat3.mjs.
- Fix: remove seed and BartOptions.key (D1: the fit's key is the one owner of randomness).

### P3-12. Voting takes the stacking options and ignores them

- Where: ensembles/stacking.ts:47 (STACKING_OPTIONS), 615 and 644.
- Category: design. Severity: nit. CONFIRMED.
- Failure: votingClassifier({ estimators, mode: 'stacking' }) fits a vote (params.mode is 'voting'). cv, blend, final
  and passthrough are accepted too.
- Evidence: probes/pass3/ens1.mjs.
- Fix: a voting option table without the stacking keys (P3-D2).

### P3-13. Options of another sibling are accepted and then fail late or are ignored

- Where: decision-tree.ts:569-616 and forest.ts:508 and 606 (regression criteria for classifiers); _boosting.ts
  through the exact boosters' tables (maxBins, minHessian; sigma and alpha for the classifier);
  histogram-boosting.ts:673-685 (regression and survival losses listed for the classifier).
- Category: design. Severity: nit. CONFIRMED.
- Failure: randomForestClassifier({ criterion: 'squared_error' }) is built, and its fit throws "growTree: criterion
  squared_error does not suit this task". gradientBoostingRegressor({ maxBins: 2 }) equals the default.
  histGradientBoostingClassifier({ loss: 'cox' }) is built, and its fit throws "a survival loss needs targets [n, 2]".
- Evidence: probes/pass3/ignored-opts.mjs, ignored-opts2.mjs.
- Fix: per-estimator option tables (P3-D2).

### P3-14. Averaging ensembles on one row throw from their exposition record

- Where: ensembles/_stages.ts:19 (a score of fewer than two rows is NaN), read by averagingStages and refused by
  ensembleStages.
- Category: correctness. Severity: nit. CONFIRMED.
- Failure: randomForestClassifier, the extra trees, bagging, the balanced ensembles and quantileForest on one row throw
  "ensembleStages: trainScores[0] is NaN, expected a finite number". scikit-learn fits a forest on one row. A single
  tree, gradient boosting and AdaBoost.R2 fit it.
- Evidence: probes/pass3/edges-ens.mjs.
- Fix: leave a NaN score out of the record (as the OOB column already is), or refuse fewer than two rows with a clear
  message at the edge.

### P3-15. AdaBoost has no featureImportances

- Where: ensembles/adaboost.ts (its verbs).
- Category: correctness (parity). Severity: nit. CONFIRMED.
- Failure: adaBoostClassifier over depth-2 trees has no featureImportances. scikit-learn's is the member importances
  weighted by estimator_weights_ (\_weight_boosting.py:298-306).
- Evidence: probes/pass3/ens1.mjs.
- Fix: add it when the members have importances.

### P3-16. Internal messages leak at the edges

- Where: the ARIMA likelihood (constant series), theta's seasonality test, AdaBoost's members.
- Category: design. Severity: nit. CONFIRMED.
- Failure: arimaForecaster() on a constant series throws "solve: matrix is singular". thetaForecaster({ period: 4 }) on
  three values throws "autocovariance: nlags must be an integer in [0, n)". adaBoostClassifier on infinite x throws
  under the member's name.
- Evidence: probes/pass3/ts-edges.mjs, edges-ens.mjs.
- Fix: check these cases at the estimator's edge, with its name: a constant series, a series shorter than two periods.

### P3-17. Model quantities are logged under the solver/ prefix

- Where: BART (solver/sigma, leaves, splitShare, fitted), DTW k-means (solver/centres, labels), seasonalNaive and
  lagForecaster (solver/residuals, with no solver).
- Category: observability. Severity: nit. CONFIRMED (channels.mjs).
- Fix: model prefixes as structural/ and markov/ use (bart/, dtw-kmeans/, forecast/residuals).

### P3-18. The stack's default final estimator is still "a depth-2 tree, until the linear estimators arrive"

- Where: ensembles/stacking.ts:67.
- Category: design. Severity: nit. CONFIRMED by reading.
- Failure: linear/ now has linearModel (lag-forecaster.ts already uses it). scikit-learn's default final estimators
  are LogisticRegression and RidgeCV.
- Fix: default to the linear model, or keep the tree and correct the comment.

### P3-19. A BFGS line-search stall is 'stopped' through the solver slot and 'converged' through likelihoodAlgorithm

- Where: optim/minimize/quasi-newton.ts:250-257 (stallStop) and the two maximum-likelihood paths in timeseries/_ml.ts.
- Category: observability. Severity: risk. CONFIRMED.
- Failure: on a constant series of 24 values, structuralForecaster (seasonal) ends "stopped: desired error not
  necessarily achieved due to precision loss" with params.converged false. etsForecaster ends "converged: gradient norm
  within the tolerance relative to the start, and no further step: desired error not necessarily achieved due to
  precision loss" with params.converged true.
- Evidence: probes/pass3/ts-edges.mjs.
- Fix: one mapping for a stall: completed with the message, unless the gradient test holds. The stopped status belongs
  to optim (area 1), and this pass shows only that it surfaces here.

## 6. Looked at, nothing found

- Voting (soft, hard, weighted, regression) and the stack's out-of-fold matrix against scikit-learn; Tree SHAP against
  shap; a one-tree forest against its tree: see 3.
- Constant targets: forest, bagging, gradient and histogram boosting, the tree and the stack all predict the constant
  and end completed.
- A constant x and a single class: every tree, forest and bagging estimator fits. The boosters refuse one class ("needs
  two classes"), as scikit-learn's GradientBoostingClassifier does.
- Labels other than 0 and 1 ({-3, 7}): every classifier keeps them as classes and predicts them.
- seasonalNaive: the interval follows Hyndman and Athanasopoulos 5.5. A period not shorter than the series is refused
  with a clear message.
- Croston, SBA and TSB: by reading, the same recursions as statsforecast (sizes and intervals smoothed from the first
  demand, SBA's factor 1 - beta/2, TSB's probability from the first period).
- The MinT shrinkage in hierarchy.ts: by reading, the same estimator as fable's shrink.estim (Schäfer and Strimmer, an
  uncentred covariance, lambda clipped to [0, 1]).
- Seasonal models on a series shorter than two seasons are refused by ETS and structural, and handled by ARIMA, the
  automatic searches and the decomposable model.
- RUSBoost and AdaBoost throwing "the first weak learner is no better than chance" match scikit-learn's ValueError.
- autoArima's stepwise status and autoEts's search status, as in 3.
- Not looked at: the Bayesian trees beyond their tape; the correctness of the classic, Hoeffding, oblique and soft
  trees, EBM, NGBoost and BART against an outside reference (none is installed); VAR, VECM, GARCH and the matrix profiles
  beyond their goldens and statuses; the refresh algorithms beyond their golden.

## 7. Decisions for the owner

**P3-D1. The end-status rule in ensembles and time series (4.1, P3-04, P3-07, P3-08, P3-19).** Recommendation:
- Counts, closed forms and partial anytime runs end completed with a reason.
- The estimators' own stop tests end converged: early stopping, a perfect member, a stalled line search when the
  gradient test holds.
- params.converged reads the run's status.
- Composites use membersEnd.
- A conformance rule (P2-D3(b)) checks all of it.

For: one rule across the engine; the helper and the learn precedent exist. Against: about 25 tapes and run schemas
change status, and examples are retaken.

**P3-D2. One source of truth for each estimator's options (4.2, P3-01, P3-09, P3-11, P3-12, P3-13).**
Recommendation: the option table derives from the estimator's defaults object. The histogram boosters, voting and the
classifiers get their own tables. The factory and `with` share one normaliser. Dead options (BART's seed) are removed.
For: it removes the cause (copied tables, and defaults that override). Against: about 30 factories change, and the
generic boostingEstimator needs a type parameter.

**P3-D3. ETS, ARIMA and GARCH on the solver slot, with model channels (4.3).** Recommendation: move them to
likelihoodSlot with `solver` (BFGS by default), log the parameters at the iterate and the filtered states on demand,
and retire likelihoodAlgorithm. For: it applies the repository's rule to the central forecasters, and the goldens pin
the numbers. Against: autoArima and autoEts must pass the slot through, and the finite-difference gradient stays.

**P3-D4. Members on the tape (4.4).** Recommendation: an opt-in per-step channel with the member's tree record for the
forests, bagging over trees and both boosters, and quantileForest made a session over its forest. For: it completes D4
for these models. Against: large records when switched on.

**P3-D5. Schedules and warm starts as phases or nested runs (4.5, P3-10).** Recommendation: the soft tree's temperature
schedule becomes phases of one algorithm. ARIMA's CSS start, the shapelets' Lloyd start and the decomposable model's
inner lasso nest under the step's run, with their status folded. For: nothing of the fit is hidden, and seek reaches
all of it. Against: session lengths and examples change.

**P3-D6. Numbers to fix now (P3-02, P3-03, P3-05, P3-06, P3-14, P3-15).** Recommendation: fix them in one lane, each
with a failing test first:
- importances as scikit-learn computes them, with fixtures;
- AIC for autoArima on three or fewer values;
- the EBM classifier refuses more than two classes;
- early stopping's init from the training rows;
- one-row averaging ensembles;
- AdaBoost importances.

For: small and local, and they give wrong numbers today. Against: none of substance.

**P3-D7. Reference fixtures for the ensembles (4.6).** Recommendation: fixtures for voting and stacking, forests and
bagging with bootstrap off, importances of the forests, boosting and AdaBoost, the balanced ensembles with a fixed
sample (imbalanced-learn), and the closed forms of seasonalNaive and Croston. For: 31 of 38 tree and ensemble
estimators have no fixture, and P3-02 would have been caught. Against: oracle work, and tree ties need data without
equal splits.

Suggested order: P3-D6 first (bugs), then P3-D1 and P3-D2 together (one pass over the factories and done functions of
these domains, alongside P2-D1 and P2-D3 if not yet done), then P3-D3, then P3-D4, P3-D5 and P3-D7.
