# Observability audit: learn

Written 2026-12-15 on branch `agent-o4a-learn` (from main at `1f468b9a0`). Audit and conformance in one pass over `packages/engine/src/lib/learn`:
the case table, its generated exemptions, the test and a few shared edits are in the branch, and this document says what they found.
The definitions (what an observable is, the checklist items, the quantities) are in [README.md](README.md); the pilot is
[optim-linear.md](optim-linear.md). Gaps here are `L-F01` to `L-F10`, bugs the harness found are `L-B1` to `L-B5` (all fixed after the round, and a sixth, `L-B6`, found by rule R10), and each gap names the pilot
finding it repeats. This round searched the library for what already exists before writing anything: `testing/learn.ts` and
`testing/supervised.ts` are fixtures for the learn tests and were not needed; the case builders, the exemption machinery and the
suite runner of the pilot were reused unchanged (the helper was not extended).

## 1. Numbers

| what                                                    | count                                                                                                                                                                                                                                                                |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| source files in the slice (no tests)                    | 98 (44,440 lines)                                                                                                                                                                                                                                                    |
| entries tagged `@index algorithm` or `@index estimator` | 135: 35 algorithms (27 in `learn/`, 7 in `model-selection/`, `sweep` in `bases/`) and 100 estimators (68 in `learn/`, 30 in `preprocessing/`, 2 in `model-selection/`)                                                                                               |
| cases                                                   | 135 (133 at the audit, then `elkanNoto` and `biasVarianceAlgorithm` as rows): 100 estimators (44 on the iterative base, 7 on the trainer base, 49 plain) and 35 algorithms (26 solver, 8 online; 6 of them run through a contract and `sweep` through its method)    |
| indexed, not covered                                    | 0 (it was 2: `elkanNoto` (L-B2) and `biasVarianceAlgorithm` (L-B3), whose sessions threw before the first step; both are fixed and are rows)                                                                                                                         |
| rows with a skip (a judgement, with its reason)         | 60: 55 skip R3, 1 skips R3.objective, 4 skip R3.stop (section 3)                                                                                                                                                                                                     |
| rows with a failure fixture                             | 2 (`dpSgdAlgorithm`, `mcDropoutAlgorithm`): both end `diverged` with a reason (L-F03, fixed)                                                                                                                                                                         |
| rows exempt today                                       | 99 of 135, 157 entries over 12 rules (section 8; it was 98 of 133, 156 entries over 12 rules at the audit)                                                                                                                                                           |
| metrics declared in the 133 runs                        | 193, all described; 81 with a direction, 0 with a unit, 46 with a quantity tag (22 cases; the imputer's `change` is a tagged metric of a plain fit and is not in the 193)                                                                                            |
| tensors declared                                        | 50, 5 with a shape                                                                                                                                                                                                                                                   |
| messages declared                                       | 70 (the iterative base's `fit/iteration/end` is 43 of them)                                                                                                                                                                                                          |
| end statuses                                            | converged 43, completed 46, failed 1 (`puClassifier` on separable toy data: "line search failed", the reason is on the tape), no end event 43 (the plain fits)                                                                                                       |
| ends that carry a reason                                | 6 of 90                                                                                                                                                                                                                                                              |
| runs with child runs                                    | 4: `rfecv`, `sequentialFeatureSelector`, `evaluateCandidatesAlgorithm`, `nestedCrossValidationAlgorithm` attach the inner fits; the other studies (cross-conformal, bootstrap, learning curve, deep ensemble) fit their inner estimators and leave them off the tape |
| runtime                                                 | the learn test runs in 2.0 s of tests (3.4 s with the imports) at one worker; slowest rows `kanClassifier` 460 ms, `dpSgdAlgorithm` 320 ms, `bayesByBackpropClassifier` 250 ms, `progressiveKan` 160 ms                                                              |

## 2. How the methods run, and what the bases give

The bases were read once; every estimator inherits what its base gives, so a base fix reaches all of them.

| base                                          | estimators                                                                                                                                                                                                                              | what a session or fit gives                                                                                                                                                                                                                                                                                                                                   | what is missing                                                                                                                                                                                                                                                                         |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| iterative (`bases/iterative.ts`)              | 43                                                                                                                                                                                                                                      | `.method`, `.session`, `.fit`; the `solver/<name>` aliases of the algorithm's channels (with its quantity tags since this round, `:273`), the `fit/iteration/end` event (described since this round, `:293`), `model/params`, the kind probes of `bases/kinds.ts` (dear, computed only when subscribed: R6 passes), the end event with the algorithm's reason | 13 are lifted by `stagedAlgorithm` (one binary problem per step, metric `problems`) and 10 by `rowsAlgorithm` (one step absorbs the rows, metric `rows`): their tape is a counter, with no objective by design. The other 20 own an algorithm with real channels                        |
| trainer (`bases/trainer.ts`)                  | 7: `mlpClassifier`, `mlpRegressor`, `kanClassifier`, `kanRegressor`, `bayesByBackpropClassifier`, `bayesByBackpropRegressor`, `sequenceModelTrainer`                                                                                    | `train/loss`, `train/gradNorm`, `train/lr`, `eval/*`, `readout/*`, `layer/<i>/*`, `model/params`, the events `train/step/end` and `train/epoch/end`                                                                                                                                                                                                           | `train/loss` and `train/gradNorm` had no quantity (tagged this round); the two events have no description (`:433-434`, L-F07); the layer tensors have no shape (`:451-461`, L-F08); `gradNorm` has no direction (L-F09); a finished run ends `completed` with no reason (`:397`, L-F02) |
| sweep (`bases/sweep.ts`)                      | 1 algorithm: `sweep`                                                                                                                                                                                                                    | `trial/*`, `config/<metric>/mean` and `/std`, the best so far                                                                                                                                                                                                                                                                                                 | ends `completed` with no reason                                                                                                                                                                                                                                                         |
| agent (`bases/agent.ts`)                      | none indexed                                                                                                                                                                                                                            | nothing to run                                                                                                                                                                                                                                                                                                                                                |                                                                                                                                                                                                                                                                                         |
| plain (`defineEstimator`, `estimator.ts:230`) | 49: 23 transformers, 7 resamplers (their verb is `fitResample`), 5 selectors, the thresholds, calibration, composition, `prototypeClassifier`, `dummyClassifier`, `dummyRegressor`, and six that build their own algorithm inside `fit` | 6 leave a tape (`pipeline`, `makePipeline`, `sequentialFeatureSelector`, `stabilitySelection`, `attributeClassifier`, `iterativeImputer`)                                                                                                                                                                                                                     | 43 leave no event at all with a tracer given (L-F01)                                                                                                                                                                                                                                    |

Of the 35 algorithms, 8 are streams or per-observation methods (the drift detectors, adaptive conformal, the ladder, thresholdout, stream active learning), 6 declare a contract and no schema
(`crossConformalAlgorithm`, `crossValPredictAlgorithm`, `domainAdaptationAlgorithm`, `dpSgdAlgorithm`, `modelInversionAlgorithm`, `gradientLeakageAlgorithm`),
and the rest have a native schema read by `observe`.

## 3. Judgements: where R3 does not apply

A skip is a permanent judgement with its reason in the row. R3 (an objective and a stop value) is skipped for 55 rows and in part for 5:
the lazy learners (13: kNN, radius neighbours, centroid, discriminants, the naive Bayes family, ML-kNN, the two Laplacian RLS: one pass absorbs the rows),
the staged ensembles (13: one binary problem per step), the self-labelling wrappers (5), the studies that fit again and again (11), the greedy selections (4),
the sampled estimates (2: relief, lasso stability), the wrapper searches (3), the compositions (2: `pipeline`, `makePipeline`), `pavaAlgorithm`
(one pass of exact pooling), `streamActiveLearningAlgorithm`, and in part the fixed-step runs without a stop test (R3.stop: domain adaptation, DP-SGD,
model inversion, gradient leakage) and `iterativeImputer` (R3.objective: a round of regressions that minimises nothing as a whole).
72 of the 133 rows are held to R3 and pass it.

## 4. Quantities: tagged, left alone, and the names

Tags this round (additive; the names and the logged values are unchanged): 46 declared metrics in 22 cases (objective 19, stationarity 12, step 6, change 7, evaluations 2) and the change of the imputer, a plain fit that declares its schema inside `fit`.
- **Through the trainer base:** `train/loss` is the objective and `train/gradNorm` the stationarity of 7 estimators.
- **Through the iterative base:** the base now copies the quantity of the algorithm channel it aliases, so `puClassifier`, `labelProportionClassifier` (the L-BFGS channels),
  and linear's 31 estimators are tagged where their algorithm is (the effect on linear is in section 8).
- **At the algorithm:** the objective of NCA, LMNN and the label model; the log-likelihood of Dawid-Skene and of the EM prior adjustment; the loss of `progressiveKan`, of domain adaptation and of DP-SGD; the total of the knockoff scales; the gradient match of the leakage attack.
  The change of label propagation and spreading, Dawid-Skene, the label model, the EM prior adjustment, the knockoff scales, Monte Carlo dropout and the iterative imputer.
- **Left untagged, because not exactly the quantity:** parts of an objective (`labelledError`, `smoothness`, the S3VM slacks and weight, `adapt/sourceLoss`, the alignment term);
  scores of a selection (`rfe/score`, `mean`, `best`, `score`, `train`, `test`, `outOfBag`, the ladder's `reported` and `loss`); the co-teaching losses and the tri-training errors;
  `coreset/radius`, `coreset/mmd`, `coreset/residual` (qualities of the selection, not what the greedy rule minimises); `pava`'s `error` (the error so far of one pass);
  `inversion/confidence` (a probability, where the method ascends the log probability minus a penalty); validation `eval/*` of the trainers; counters (`rows`, `problems`, `labelled`, `added`).

Name variants new against the pilot's table (section 5 of optim-linear.md), mapped onto the quantities. Counts are cases.

| quantity                              | names in learn                                                                                                                                                                                                                                                                                                  | new against the pilot                                                                                                                                                                                                                         |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| objective                             | `train/loss` 7, `solver/loss` 3, `solver/objective` 3, `solver/logLikelihood` 1, `em/logLikelihood` 1, `adapt/loss` 1, `training/loss` 1, `total` 1, `leak/match` 1                                                                                                                                             | `train/loss`, `logLikelihood` (as a bare objective; the pilot has `loss`, `objective`, `cost`, `error`...), `adapt/loss`, `training/loss`, `total`, `leak/match`. A direction is higher for the log-likelihoods and NCA, lower for the losses |
| stationarity                          | `solver/gradNorm` 5, `train/gradNorm` 7                                                                                                                                                                                                                                                                         | none: `gradNorm` is the pilot's name; the trainer's is the norm of the minibatch gradient and is stochastic                                                                                                                                   |
| change                                | `solver/change` 4, `em/change` 1, `change` 3 (knockoffs, imputer), `predictive/convergence` 1                                                                                                                                                                                                                   | `predictive/convergence`. The norms differ: total absolute change (label propagation), largest change (EM priors, knockoff scales, label-model accuracies), a log-likelihood gain (Dawid-Skene)                                               |
| step                                  | `solver/step` 4, `solver/alpha` 2                                                                                                                                                                                                                                                                               | none                                                                                                                                                                                                                                          |
| evaluations                           | `solver/nfev` 2                                                                                                                                                                                                                                                                                                 | none                                                                                                                                                                                                                                          |
| position in the work (not a quantity) | `cross/fold`, `cv/fold`, `curve/fold`, `rfecv/fold`, `nested/outer`, `trial/config` and `trial/repeat`, `member/index`, `pass/index`, `bootstrap/replicate`, `em/iteration`, `solver/stage`, `stream/row`, `leak/step`, `inversion/step`, and the lifted counters `solver/rows` (10) and `solver/problems` (13) | all of them (L-F10)                                                                                                                                                                                                                           |

## 5. Ranked gaps

Ranked by value, then cost. Cost: S under an hour a method, M a day for a family, L days or a core change.

### L-F01. Plain estimators and transformers leave no tape (O-F04, O-F05; R4.end, 43 rows)

- **Value** high. **Cost** M (one helper, then S per kind). **Size** 43 of 133 rows, a third of the estimators.
- **Evidence.** The 23 transformers, 7 resamplers, 5 selectors, thresholds, calibration, composition, `prototypeClassifier` and the two dummies are `defineEstimator`
  fits (`lib/learn/estimator.ts:230`). The case runs `fit` with a recorder and every channel on and the recorder receives no event: no run, no rows, no end.
  The resamplers (`preprocessing/oversampling.ts`, `undersampling.ts`, `resampling.ts`, `combined.ts:36`) take the tracer in `fitResample` and do the same.
- **Fix.** One wrapper in `defineEstimator`: when a tracer is given, `fit` opens a one-step run, logs the shape of the data (rows, columns, classes) and ends it; `fitResample` the same with the rows kept.
  The six plain fits that already build an algorithm keep theirs.
- **Same as the pilot.** O-F04 (the 10 plain linear fits); one helper fixes both.

### L-F02. A run that completes by its own rule ends with no reason (O-F01; R4.reason 43 rows, R7.budget 4)

- **Value** high. **Cost** S per algorithm, S for the trainer base. **Size** 47 entries.
- **Evidence.** `Algorithm.reason?` (`trace/algorithm.ts:176`) is the hook, and no learn algorithm that returns `'completed'` from `done` supplies one: the four detectors
  (`drift.ts:178,359,602,772`), adaptive conformal and cross-conformal (`conformal.ts:315,875`), the coresets (`coresets.ts:153,322`), the studies, the attacks, and the trainer base
  (`bases/trainer.ts:397`, which ends every run of the seven trainers the same way). Only 6 of the 90 ends carry a reason: three from the algorithm (the tolerance stops of NCA and of the label-proportion classifier, the line-search failure of `puClassifier`) and three that ran into the runner's own budget (Dawid-Skene, LMNN, lasso stability).
  `thresholdoutAlgorithm`, `mrmrAlgorithm`, `evaluateCandidatesAlgorithm` and `nestedCrossValidationAlgorithm` also run out of a budget of two steps with no reason (R7.budget).
- **Fix.** A one-line `reason` ("all folds fitted", "k centres chosen", "stream consumed", "epochs done").
- **Same as the pilot.** O-F01; its hook is already in the runner.

### L-F03. Divergence ends `completed` (O-F08; R7.failure 2 rows; bugs L-B4, L-B5)

- **Status.** Fixed in "nn, learn, linear: a non-finite loss ends the run diverged, and GPTQ and AWQ refuse non-finite input" (`divergedIfNotFinite` in `trace/algorithm.ts`; an empty Poisson batch in `dpSgdAlgorithm` has a NaN loss by design and is not divergence).

- **Value** high (silent wrong results). **Cost** S each. **Size** 2 methods found by 2 fixtures.
- **Evidence.** `dpSgdAlgorithm` with a learning rate of 1e3 logs a loss of 3.7, 4.5e8, 5.5e16, ... 3.5e89 over twelve steps and ends `completed` with no reason; with 1e200 the loss overflows and it still ends `completed`
  (`dp-sgd.ts:499` logs the loss; `done` is a step count). `mcDropoutAlgorithm` with a model that returns NaN logs `predictive/convergence` NaN from the third pass and ends `completed` (`uncertainty.ts:524`).
- **Fix.** `done` returns `diverged` when the loss or the running mean is not finite (the vocabulary of `findings/failure-convention.md`).
- **Same as the pilot.** O-F08, the `sgdAlgorithm` finding. The other learn fixtures that could be written (NaN input) throw at construction, which is the right outcome and is not a tape.

### L-F04. Declared twice under two name sets, or not at all (O-F12; R1.undeclared 7 rows, R1.schema 2)

- **Value** medium. **Cost** S per method. **Size** 9 methods.
- **Evidence.** Seven algorithms have a native `schema` that their `observe` fills and also `ctx.log` the paths of an exported contract that the algorithm does not carry:
  `adaptiveConformalAlgorithm` (schema `alpha`, `coverage`; `aciContract` `aci/*` at `conformal.ts:754`, logged at `:868`), `bootstrap632Algorithm` (schema `outOfBag` at `criteria.ts:274`, `bootstrapContract` at `:254`, logged at `:323`),
  `evaluateCandidatesAlgorithm` (`searchContract`, `search.ts:159`), `learningCurveAlgorithm` (`learningCurveContract`, `cross-validation.ts:529`), `nestedCrossValidationAlgorithm` (`nestedContract`, `search.ts:510`),
  `pavaAlgorithm` (schema `blocks`, `error` at `pava.ts:148`; `pava/*` logged at `:179-183`), and `streamActiveLearningAlgorithm` (schema `uncertainty`, `labeled`; `streamContract` `stream/*` at `stream-active-learning.ts:52`).
  The same value is logged twice under two names (`outOfBag` and `bootstrap/outOfBag`), and a viewer subscribed to one sees half. `positionBasedAlgorithm` and `dbnAlgorithm` log `logLikelihood` and `change` through `observe`
  (`click-models.ts:181,504`) and declare no schema and no contract.
- **Fix.** One name set per method; the contract is the richer one, so put its paths in the schema or derive the schema from the contract; declare the click models' two metrics.
- **Same as the pilot.** O-F12 (`minimizer(sgd)`, `maximiseEvidenceAlgorithm`).
- **Status.** Fixed later: the schema of each of the seven takes in the paths of its contract, as do cross-validation, out-of-fold prediction, cross-conformal and the permutation test, and the click models declare their metrics. The names the
  observation and the step write are both still on the tape.

### L-F05. No objective or stop value on the tape for six methods (O-F02; R3.objective 6, R3.stop 3)

- **Value** medium. **Cost** S each. **Size** 6 methods.
- **Evidence.** `s3vm` logs the slacks, the weight and the switches, not the objective and not a change (`semi-supervised.ts:1862`); `labelPropagation` and `labelSpreading` log the change (tagged this round) and no energy (`:1075`);
  the click models declare nothing (L-F04); `modelInversionAlgorithm` logs the confidence (`privacy-attacks.ts:471,536`) while it ascends the log probability minus an l2 penalty.
- **Fix.** Log the value each already computes and tag it.
- **Same as the pilot.** O-F02, whose tag does the work.

### L-F06. Declared and never emitted (O-F06; R1.never-emitted 3 rows)

- **Value** low. **Cost** S. **Size** 3 methods.
- **Evidence.** `rfe` declares `rfe/score` (`feature-selection-wrappers.ts:109`) and emits it only with evaluation data (`:226`); only `rfecv` supplies that data (`:445`) and `rfe`'s options have none, so a plain `rfe` can never emit it.
  `labelPowerset` is a one-problem fit that ends at `init` with zero steps, so the base's `fit/iteration/end` never fires. `streamActiveLearningAlgorithm` declares `uncertainty` and logs `stream/uncertainty` (L-F04).
  A fit that starts at its optimum does the same: NCA and the label-proportion classifier did on the first draft of their rows, which the table now avoids with noisy labels and non-uniform proportions.
- **Fix.** Declare the channel only where it can be emitted (give `rfe` an `evaluation` option or drop the path from its contract); for zero-step runs, emit the iteration event once at the end or do not declare it.

### L-F07. Events without a description (O-F09; R2.description 8 rows)

- **Value** low. **Cost** S, one place. **Size** 8 estimators.
- **Evidence.** `train/step/end` and `train/epoch/end` (`bases/trainer.ts:433-434`) carry a context and no description: 7 estimators. `progressiveKan`'s `kan/grid-update`, `kan/prune` and `kan/refine` build their text into the context only
  (`kan-progressive.ts:463-464`). The iterative base's `fit/iteration/end` was the same on 43 estimators and is fixed this round.
- **Fix.** A `description` at the three sites.

### L-F08. Tensors without a declared shape (O-F09; R2.shape 22 rows)

- **Value** low. **Cost** S each, M together. **Size** 22 rows.
- **Evidence.** The trainer's `layer/<i>/weights`, `activations`, `params` (`bases/trainer.ts:451-461`, 7 rows), the L-BFGS `solver/x` and `solver/grad` that `puClassifier` and `labelProportionClassifier` alias (the optim gap, 83 rows there),
  `attributeClassifier`, the two pipelines, and the study and attack algorithms (`kCenterGreedy`, `herding`, `mrmr`, `relief`, `lassoStability`, `mcDropout`, `knockoffScale`, `dpSgd`, `modelInversion`, `gradientLeakage`).
- **Fix.** Shapes where known, as the pilot's O-F09 asks.

### L-F09. Objective and stationarity scalars without a direction (O-F09; R2.direction 13 rows)

- **Value** low. **Cost** S, a word each. **Size** 13 rows.
- **Evidence.** `train/gradNorm` (7 trainers and `progressiveKan`), the aliased L-BFGS `gradNorm` (2), the knockoff `total`, DP-SGD `training/loss` and the leakage `leak/match`.
  Tagging made them visible to R2.direction: a tag without a direction is a half-described quantity.
- **Fix.** Add the direction.

### L-F10. The position in the work has seventeen names (O-F07; no exemption)

- **Value** medium. **Cost** S per method, plus an owner decision. **Size** 17 names in 37 methods (the 14 studies, EM and attacks, and the 23 lifted learners).
- **Evidence.** Section 4 lists them: a fold, a trial, a replicate, a pass, a stage, a row, a step of an attack. A viewer that wants a progress bar or "step 3 of 10" has to know each one.
- **Fix.** The owner decides whether a `progress` quantity joins the closed set (units of work done, and the total in the description); then tag, as for the others.
- **Status.** Applied (decision 8): `progress` tags the folds, the outer fold, the trial and its repeat, the member, the pass, the replicate, the EM iteration, the stage, the row, the attack steps, `rows` and `problems`; the names stay.

## 6. Bugs the harness found

Two failed to start and two ended wrongly; all five are fixed (the status of each is on its line), and R10 found a sixth.
- **L-B1.** Fixed in "learn: three sessions that threw now run (laplacianRlsRegressor on unlabelled targets, elkanNoto at step 0, biasVarianceAlgorithm traced)". `laplacianRlsRegressor` on a target with unlabelled (NaN) rows: the session throws at step 0 (`decisionSurface: rows.targets[1] is NaN`) when the decision-surface probe is subscribed, because the probe plots the training rows with their targets
  (`bases/kinds.ts:75` calling `decisionSurfaceOf`, `explained.ts:631`). The row in the table is run on a labelled target; the semi-supervised use is the method's purpose.
- **L-B2.** Fixed in "learn: three sessions that threw now run (laplacianRlsRegressor on unlabelled targets, elkanNoto at step 0, biasVarianceAlgorithm traced)". `elkanNoto`: the session throws at step 0 (`Cannot read properties of null (reading 'classes')`) when `model/predictions` is derived: the base is revived from parameters that do not exist yet
  (`weak-supervision.ts:1626` into `naive-bayes.ts:277`). Not covered.
- **L-B3.** Fixed in "learn: three sessions that threw now run (laplacianRlsRegressor on unlabelled targets, elkanNoto at step 0, biasVarianceAlgorithm traced)". `biasVarianceAlgorithm`: `observe` calls `biasVariance` on zero predictions at the initial state and throws `expects a matrix` (`theory.ts:1329`, `:1152`, `:479`), so no traced run can start. Not covered.
- **L-B4.** Fixed in "nn, learn, linear: a non-finite loss ends the run diverged, and GPTQ and AWQ refuse non-finite input". `dpSgdAlgorithm` diverges and ends `completed` (L-F03).
- **L-B5.** Fixed in "nn, learn, linear: a non-finite loss ends the run diverged, and GPTQ and AWQ refuse non-finite input". `mcDropoutAlgorithm` accumulates NaN and ends `completed` (L-F03).
- **L-B6.** Not fixed; found by rule R10 ("trace: rule R10, no path has two events at one step and the series of one loop share their step labels"). `attributeClassifier` fits one inner estimator per attribute under the one root run, and every inner fit writes its own `objective`, `change`, `halvings` and `coef` at step 0, so a tape has several events of one path at one step (`R10.duplicate`, exempt). The intended fix is that each inner fit is a child run (as `rfecv` and the model-selection studies do), so the root tape holds only the attribute classifier's own series.

Not a bug: `puClassifier` on the separable toy data ends `failed` with "line search failed: step at alphaMin", because the logistic loss of separable data has no minimiser. It is a legitimate status with its reason.

## 7. What is the same as the pilot, and where the same fix applies

| learn                              | pilot        | where one fix serves both                                                                                       |
| ---------------------------------- | ------------ | --------------------------------------------------------------------------------------------------------------- |
| L-F01 plain fits leave no tape     | O-F04, O-F05 | a wrapper in `defineEstimator` serves the 43 here; the pilot's 10 linear plain fits use the same estimator type |
| L-F02 no reason on a completed end | O-F01        | the `reason` hook exists; learn's algorithms and the trainer base just do not use it                            |
| L-F03 divergence ends completed    | O-F08        | `done` returning `diverged` on a non-finite value, as for `sgdAlgorithm`                                        |
| L-F04 declared twice               | O-F12        | one name set per method; `minimizer(sgd)` and `maximiseEvidenceAlgorithm` of the pilot have the same shape      |
| L-F05 no objective or stop         | O-F02        | the tag; a tag applied at a base reaches every estimator on it                                                  |
| L-F06 never emitted                | O-F06        | declare only what can be emitted                                                                                |
| L-F07, L-F08, L-F09 thin metadata  | O-F09        | the L-BFGS shapes and directions are optim's, and fix 83 and 53 optim rows too                                  |
| L-F10 names of position            | O-F07        | partial counters                                                                                                |

What learn adds to the pilot: half of its estimator rows are plain fits (49 of 99), 23 estimators are lifted learners whose tape is a counter, one base is a trainer, and two sessions fail to start with every channel subscribed.

## 8. Status

**What was run.** The case table is `testing/observables-learn-cases.ts`, the generated exemptions `testing/observables-learn-exemptions.ts`, the test `lib/learn/observables.test.ts` (three lines and a spread: the suite's `exports` is
`{ ...learn, ...learn.preprocessing, ...learn.modelSelection }`, because `preprocessing` and `modelSelection` are namespaces of the barrel). The data are built with the tensor library: twenty-four rows of smooth columns
where the class shifts the columns, with the variants each family needs (three classes, a multilabel target, a target with unlabelled rows, discrete features, votes, bags, tokens, a stream with a step change).

**Exemptions by rule** (99 cases, 157 entries; R7.failure was 2 and is gone, `biasVarianceAlgorithm` is new under R2.shape and R4.reason, and R10.duplicate has one):

| rule             | cases | what it is                                     | id    |
| ---------------- | ----- | ---------------------------------------------- | ----- |
| R1.never-emitted | 3     | declared and never emitted                     | L-F06 |
| R1.schema        | 2     | emits and declares nothing (the click models)  | L-F04 |
| R1.undeclared    | 7     | emitted under a second name set                | L-F04 |
| R2.description   | 8     | the trainer's events, three kan events         | L-F07 |
| R2.direction     | 13    | tagged scalar with no direction                | L-F09 |
| R2.shape         | 22    | tensor with no shape                           | L-F08 |
| R3.objective     | 6     | no objective on the tape                       | L-F05 |
| R3.stop          | 3     | no stop value on the tape                      | L-F05 |
| R4.end           | 43    | no end event (the plain fits)                  | L-F01 |
| R4.reason        | 43    | completed with no reason                       | L-F02 |
| R7.budget        | 4     | out of budget with no reason                   | L-F02 |
| R10.duplicate    | 1     | two events at one step (`attributeClassifier`) | L-B6  |

R5, R6, R8, R9 and R10.labels pass: no algorithm calls `observe` with no tracer, no dear path is computed on a one-path subscription, every estimator with a session has a method and a probe, and every indexed method has a case or a reason.

**Shared edits.** (1) The iterative base describes `fit/iteration/end` once and forwards the quantity tag of the algorithm channel it aliases. Linear's exemptions were regenerated:
entries 106 to 45 and cases 61 to 40; R2.description 31 to 0, R3.objective 26 to 12, R3.stop 20 to 3, and one new R2.direction (`subsetRegression`: a forwarded objective that has no direction).
(2) Tags at the trainer base and in eleven algorithm files (section 4), which touch no value and no name. The API surface is unchanged (`make api-surface-check`), the agent index is regenerated and checked, and the 90 `@example`s of the touched files pass.
Optim's test passes unchanged. The helper `lib/trace/observables.ts` was not extended: the kinds in it cover every case.

**For the next domain's round.**
- Choose data on which the fit takes at least one step; a fit that starts at its optimum ends at step 0 and its per-iteration events are never emitted.
- A tag or a description added in a shared base changes the exemptions of every domain on that base: run `shrink` for each of them (learn's iterative-base change shrank linear).
- A method with a schema and an exported contract is two name sets; the case builder checks one, so the other shows as R1.undeclared. Decide per method which is the declaration.
- Check that the session starts with every channel subscribed (`logs: 'all'`) on the data of the method's purpose (unlabelled rows, no parameters yet): two sessions of this domain failed to start (fixed since), and a third (`laplacianRlsRegressor` on unlabelled targets) was run on labelled rows to avoid it (also fixed; its row now has the unlabelled targets).
- R3 does not apply to whole kinds of estimator (lazy and lifted learners, studies, greedy selections); the table can carry them by kind instead of 55 skips with a reason each, if the owner agrees.

## 9. Reproduce

```
cd packages/engine
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run src/lib/learn/observables.test.ts
# after a fix: drop what now passes, raise the floors
nice -n 15 env OMAI_TEST_WORKERS=1 OMAI_OBSERVABLES=shrink mise exec -- pnpm exec vitest run src/lib/learn/observables.test.ts
```

## Appendix: matrix (133 cases, generated from the harness runs)

Columns: **how** the case runs; **end** the status and step count; **objective**, **stop value** (stationarity or change), **step** the tagged metrics (`-` none); **m**, **t**, **msg** the declared metrics, tensors and messages;
**gaps** the L-F numbers the case is exempt under; `skip R3` marks a judgement of section 3.

| case                              | how                      | end          | objective          | stop value               | step            | m   | t   | msg | gaps                          |
| --------------------------------- | ------------------------ | ------------ | ------------------ | ------------------------ | --------------- | --- | --- | --- | ----------------------------- |
| `kNeighboursClassifier`           | iterative, lifted rows   | converged 23 | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `kNeighboursRegressor`            | iterative, lifted rows   | converged 23 | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `radiusNeighboursClassifier`      | iterative, lifted rows   | converged 23 | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `radiusNeighboursRegressor`       | iterative, lifted rows   | converged 23 | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `nearestCentroid`                 | iterative, lifted rows   | converged 23 | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `prototypeClassifier`             | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `dummyClassifier`                 | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `dummyRegressor`                  | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `discriminantAnalysis`            | iterative, lifted rows   | converged 23 | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `kernelFisherDiscriminant`        | iterative, lifted rows   | converged 23 | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `naiveBayes`                      | iterative, lifted rows   | converged 23 | -                  | -                        | -               | 3   | 0   | 1   | skip R3                       |
| `aode`                            | iterative, lifted rows   | converged 23 | -                  | -                        | -               | 3   | 0   | 1   | skip R3                       |
| `treeAugmentedNaiveBayes`         | iterative                | converged 2  | -                  | -                        | -               | 2   | 0   | 2   | skip R3                       |
| `mlKnn`                           | iterative, lifted rows   | converged 23 | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `neighbourhoodComponentsAnalysis` | iterative                | converged 9  | `objective`        | `gradNorm`               | `step`          | 3   | 1   | 1   |                               |
| `largeMarginNearestNeighbour`     | iterative                | completed 20 | `objective`        | `gradNorm`               | `step`          | 4   | 1   | 1   |                               |
| `oneVsRest`                       | iterative, lifted staged | converged 2  | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `oneVsOne`                        | iterative, lifted staged | converged 2  | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `outputCode`                      | iterative, lifted staged | converged 5  | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `nestedDichotomies`               | iterative, lifted staged | converged 3  | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `binaryRelevance`                 | iterative, lifted staged | converged 1  | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `classifierChain`                 | iterative, lifted staged | converged 1  | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `labelPowerset`                   | iterative, lifted staged | converged 0  | -                  | -                        | -               | 1   | 0   | 1   | F06; skip R3                  |
| `ensembleOfChains`                | iterative, lifted staged | converged 1  | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `rakel`                           | iterative, lifted staged | converged 2  | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `multiOutputClassifier`           | iterative, lifted staged | converged 1  | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `multiOutputRegressor`            | iterative, lifted staged | converged 1  | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `regressorChain`                  | iterative, lifted staged | converged 1  | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `independentOutputs`              | iterative, lifted staged | converged 1  | -                  | -                        | -               | 1   | 0   | 1   | skip R3                       |
| `selfTraining`                    | iterative                | converged 1  | -                  | -                        | -               | 3   | 0   | 1   | skip R3                       |
| `coTraining`                      | iterative                | converged 5  | -                  | -                        | -               | 3   | 0   | 1   | skip R3                       |
| `triTraining`                     | iterative                | converged 2  | -                  | -                        | -               | 4   | 0   | 1   | skip R3                       |
| `s3vm`                            | iterative                | converged 8  | -                  | -                        | -               | 4   | 0   | 1   | F05                           |
| `labelPropagation`                | iterative                | converged 6  | -                  | `change`                 | -               | 2   | 0   | 1   | F05                           |
| `labelSpreading`                  | iterative                | converged 4  | -                  | `change`                 | -               | 2   | 0   | 1   | F05                           |
| `laplacianRlsClassifier`          | iterative                | converged 1  | -                  | -                        | -               | 2   | 0   | 1   | skip R3                       |
| `laplacianRlsRegressor`           | iterative                | converged 1  | -                  | -                        | -               | 2   | 0   | 1   | skip R3                       |
| `dawidSkene`                      | iterative                | completed 50 | `logLikelihood`    | `change`                 | -               | 2   | 0   | 1   |                               |
| `labelModel`                      | iterative                | converged 1  | `objective`        | `change`                 | -               | 2   | 0   | 1   |                               |
| `puClassifier`                    | iterative                | failed 14    | `loss`             | `gradNorm`               | `step`, `alpha` | 6   | 2   | 3   | F08 F09                       |
| `labelProportionClassifier`       | iterative                | converged 18 | `loss`             | `gradNorm`               | `step`, `alpha` | 6   | 2   | 3   | F08 F09                       |
| `multipleInstanceSvm`             | iterative                | converged 3  | -                  | -                        | -               | 2   | 0   | 1   | skip R3                       |
| `coTeaching`                      | iterative                | completed 15 | -                  | -                        | -               | 4   | 0   | 1   | F02; skip R3                  |
| `attributeClassifier`             | plain (tape)             | converged 6  | -                  | -                        | -               | 0   | 0   | 0   | F08                           |
| `calibratedClassifierCV`          | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `fixedThresholdClassifier`        | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `tunedThresholdClassifierCV`      | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `pipeline`                        | plain (tape)             | completed 2  | -                  | -                        | -               | 0   | 0   | 0   | F02 F08; skip R3              |
| `makePipeline`                    | plain (tape)             | completed 3  | -                  | -                        | -               | 0   | 0   | 0   | F02 F08; skip R3              |
| `columnTransformer`               | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `featureUnion`                    | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `transformedTargetRegressor`      | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `varianceThreshold`               | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `selectKBest`                     | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `selectPercentile`                | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `selectByPValue`                  | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `selectFromModel`                 | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `rfe`                             | iterative                | completed 3  | -                  | -                        | -               | 4   | 1   | 1   | F02 F06; skip R3              |
| `rfecv`                           | iterative                | completed 3  | -                  | -                        | -               | 4   | 0   | 1   | F02; skip R3                  |
| `sequentialFeatureSelector`       | plain (tape)             | completed 2  | -                  | -                        | -               | 0   | 0   | 0   | F02; skip R3                  |
| `stabilitySelection`              | plain (tape)             | completed 6  | -                  | -                        | -               | 0   | 0   | 0   | F02                           |
| `mlpClassifier`                   | trainer                  | completed 6  | `train/loss`       | `train/gradNorm`         | -               | 3   | 7   | 2   | F02 F07 F08 F09               |
| `mlpRegressor`                    | trainer                  | completed 6  | `train/loss`       | `train/gradNorm`         | -               | 3   | 7   | 2   | F02 F07 F08 F09               |
| `kanClassifier`                   | trainer                  | completed 6  | `train/loss`       | `train/gradNorm`         | -               | 3   | 3   | 2   | F02 F07 F08 F09               |
| `kanRegressor`                    | trainer                  | completed 6  | `train/loss`       | `train/gradNorm`         | -               | 3   | 3   | 2   | F02 F07 F08 F09               |
| `progressiveKan`                  | iterative                | completed 12 | `loss`             | `gradNorm`               | -               | 6   | 0   | 4   | F02 F07 F09                   |
| `bayesByBackpropClassifier`       | trainer                  | completed 6  | `train/loss`       | `train/gradNorm`         | -               | 3   | 3   | 2   | F02 F07 F08 F09               |
| `bayesByBackpropRegressor`        | trainer                  | completed 6  | `train/loss`       | `train/gradNorm`         | -               | 3   | 3   | 2   | F02 F07 F08 F09               |
| `sequenceModelTrainer`            | trainer                  | completed 4  | `train/loss`       | `train/gradNorm`         | -               | 3   | 3   | 2   | F02 F07 F08 F09               |
| `standardScaler`                  | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `minMaxScaler`                    | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `maxAbsScaler`                    | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `robustScaler`                    | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `normalizer`                      | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `quantileTransformer`             | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `powerTransformer`                | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `whitening`                       | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `oneHotEncoder`                   | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `ordinalEncoder`                  | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `labelEncoder`                    | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `labelBinarizer`                  | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `targetEncoder`                   | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `polynomialFeatures`              | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `interactionFeatures`             | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `splineFeatures`                  | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `kBinsDiscretizer`                | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `binarizer`                       | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `functionTransformer`             | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `simpleImputer`                   | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `knnImputer`                      | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `iterativeImputer`                | plain (tape)             | converged 2  | -                  | `change`                 | -               | 0   | 0   | 0   | skip R3.objective             |
| `missingIndicator`                | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `smoten`                          | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `smotenc`                         | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `svmSmote`                        | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `kMeansSmote`                     | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `smoteEnn`                        | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `smoteTomek`                      | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `editedNearestNeighbours`         | plain (no tape)          | none         | -                  | -                        | -               | 0   | 0   | 0   | F01                           |
| `adwinAlgorithm`                  | algorithm, online        | completed 80 | -                  | -                        | -               | 3   | 0   | 1   | F02                           |
| `ddmAlgorithm`                    | algorithm, online        | completed 80 | -                  | -                        | -               | 3   | 0   | 1   | F02                           |
| `eddmAlgorithm`                   | algorithm, online        | completed 80 | -                  | -                        | -               | 3   | 0   | 1   | F02                           |
| `kswinAlgorithm`                  | algorithm, online        | completed 80 | -                  | -                        | -               | 3   | 0   | 1   | F02                           |
| `adaptiveConformalAlgorithm`      | algorithm, online        | completed 24 | -                  | -                        | -               | 2   | 0   | 0   | F02 F04                       |
| `ladderAlgorithm`                 | algorithm, online        | completed 24 | -                  | -                        | -               | 2   | 0   | 0   | F02                           |
| `thresholdoutAlgorithm`           | algorithm, online        | completed 2  | -                  | -                        | -               | 3   | 0   | 0   | F02                           |
| `streamActiveLearningAlgorithm`   | algorithm, online        | completed 18 | -                  | -                        | -               | 2   | 0   | 0   | F02 F04 F06; skip R3          |
| `kCenterGreedyAlgorithm`          | algorithm                | completed 5  | -                  | -                        | -               | 2   | 1   | 0   | F02 F08; skip R3              |
| `herdingAlgorithm`                | algorithm                | completed 5  | -                  | -                        | -               | 2   | 1   | 0   | F02 F08; skip R3              |
| `bayesianCoresetAlgorithm`        | algorithm                | completed 5  | -                  | -                        | -               | 2   | 1   | 0   | F02; skip R3                  |
| `mrmrAlgorithm`                   | algorithm                | completed 2  | -                  | -                        | -               | 1   | 1   | 0   | F02 F08; skip R3              |
| `reliefAlgorithm`                 | algorithm                | completed 24 | -                  | -                        | -               | 1   | 1   | 0   | F02 F08; skip R3              |
| `lassoStabilityAlgorithm`         | algorithm                | completed 30 | -                  | -                        | -               | 1   | 1   | 0   | F08; skip R3                  |
| `crossConformalAlgorithm`         | contract                 | completed 3  | -                  | -                        | -               | 4   | 0   | 0   | F02; skip R3                  |
| `deepEnsembleAlgorithm`           | algorithm                | completed 3  | -                  | -                        | -               | 2   | 0   | 0   | F02; skip R3                  |
| `degreesOfFreedomAlgorithm`       | algorithm                | completed 6  | -                  | -                        | -               | 1   | 0   | 0   | F02; skip R3                  |
| `rademacherAlgorithm`             | algorithm                | completed 6  | -                  | -                        | -               | 2   | 0   | 0   | F02; skip R3                  |
| `mcDropoutAlgorithm`              | algorithm                | completed 6  | -                  | `predictive/convergence` | -               | 2   | 3   | 0   | F02 F03 F08; skip R3          |
| `bootstrap632Algorithm`           | algorithm                | completed 6  | -                  | -                        | -               | 1   | 0   | 0   | F02 F04; skip R3              |
| `crossValPredictAlgorithm`        | contract                 | completed 3  | -                  | -                        | -               | 3   | 0   | 0   | F02; skip R3                  |
| `evaluateCandidatesAlgorithm`     | algorithm                | completed 2  | -                  | -                        | -               | 2   | 0   | 1   | F02 F04; skip R3              |
| `learningCurveAlgorithm`          | algorithm                | completed 4  | -                  | -                        | -               | 3   | 0   | 0   | F02 F04; skip R3              |
| `nestedCrossValidationAlgorithm`  | algorithm                | completed 2  | -                  | -                        | -               | 1   | 0   | 0   | F02 F04; skip R3              |
| `sweep`                           | contract                 | completed 4  | -                  | -                        | -               | 7   | 0   | 0   | F02; skip R3                  |
| `emPriorAdjustmentAlgorithm`      | algorithm                | converged 40 | `em/logLikelihood` | `em/change`              | -               | 3   | 1   | 0   |                               |
| `knockoffScaleAlgorithm`          | algorithm                | converged 2  | `total`            | `change`                 | -               | 2   | 1   | 0   | F08 F09                       |
| `pavaAlgorithm`                   | algorithm                | converged 19 | -                  | -                        | -               | 2   | 0   | 0   | F04; skip R3                  |
| `positionBasedAlgorithm`          | algorithm                | converged 13 | -                  | -                        | -               | 0   | 0   | 0   | F04 F05                       |
| `dbnAlgorithm`                    | algorithm                | converged 24 | -                  | -                        | -               | 0   | 0   | 0   | F04 F05                       |
| `domainAdaptationAlgorithm`       | contract                 | completed 6  | `adapt/loss`       | -                        | -               | 4   | 0   | 0   | F02; skip R3.stop             |
| `dpSgdAlgorithm`                  | contract                 | completed 6  | `training/loss`    | -                        | -               | 5   | 1   | 0   | F02 F03 F08 F09; skip R3.stop |
| `modelInversionAlgorithm`         | contract                 | completed 10 | -                  | -                        | -               | 2   | 1   | 0   | F02 F05 F08; skip R3.stop     |
| `gradientLeakageAlgorithm`        | contract                 | completed 6  | `leak/match`       | -                        | -               | 2   | 1   | 0   | F02 F08 F09; skip R3.stop     |
