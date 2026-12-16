# Observability audit: decomposition

Written 2026-12-16 on branch `agent-o10a-cluster` (from main at `93d6de942`), together with the audit of [cluster.md](cluster.md). Audit and conformance in one pass over `packages/engine/src/lib/decomposition`: the case table, its generated exemptions, the test and thirteen quantity tags are in the branch, and this document says what they found. The definitions are in [README.md](README.md); the pilot is [optim-linear.md](optim-linear.md) and the previous rounds [learn.md](learn.md), [nn.md](nn.md) and [dynamics.md](dynamics.md). Gaps here are `P-F01` to `P-F08`, bugs are `P-B1` to `P-B3`, and each gap names the pilot finding it repeats.
This round searched the library before writing anything (the helper and its builders, the iterative base, the earlier case tables, `divergedIfNotFinite`, the `quantity` field of the schemas, where `cdl/objective` is declared) and reused `solverCase`, `bayesianCase`, `estimatorCase`, `methodCase`, `failureFixture`, `observableSuite` and the exemption machinery. The helper is unchanged.

## 1. Numbers

As the audit found them; the fixes since are in the status lines of sections 5 and 6, and the exemptions left in section 8.

| what                                                        | count                                                                                                                                                                                                               |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| source files in the slice (no tests, no barrel)             | 18 (6,898 lines)                                                                                                                                                                                                    |
| entries tagged `@index algorithm` or `@index estimator`     | 30: 7 algorithms (`pcaSvdAlgorithm`, `powerPcaAlgorithm`, `truncatedSvdAlgorithm`, `plsAlgorithm`, `fastIcaDeflationAlgorithm`, `miniBatchNmfAlgorithm`, `ldaAlgorithm`) and 23 estimators                          |
| cases                                                       | 29, and 1 indexed method not covered. By kind: 7 solver (6 algorithms and `convolutionalDictionaryMethod`, a method), 2 Bayesian (LDA, algorithm and estimator), 20 estimator                                       |
| indexed, not covered                                        | 1: `probabilisticPca` (its session throws at the initial state: P-B1)                                                                                                                                               |
| how they run                                                | 7 natively (a schema filled by `observe`), 16 as sessions of the iterative base, 1 through an exported contract (`cdl/*`, declared in `optim/convolutional-sparse.ts`), 5 with no tape (plain estimators, P-F04)    |
| rows with a skip (a judgement, with its reason)             | 12: 11 skip R3 (the closed-form, one-batch and one-component-per-step methods), 1 skips R3.stop (`ojaPca`)                                                                                                          |
| rows with a failure fixture                                 | 12 (all on `flat`, `hugeX3`, a constant target or an overflowing positive matrix); 3 end properly (`ojaPca` `diverged`, `plsAlgorithm` and `plsRegression` `failed`), 9 do not (P-F01, P-B3)                        |
| rows exempt at the audit                                    | 27 of 29, 48 entries over 8 rules (section 8)                                                                                                                                                                       |
| metadata the ratchet holds (floors summed over the 29 rows) | 12 directions, 0 units, 31 tensor shapes, 16 message payloads                                                                                                                                                       |
| end statuses of the 23 rows read for the matrix             | completed 20, converged 3 (`factorAnalysis`, `robustPca`, `fastIca`); the 5 plain estimators have no tape                                                                                                           |
| ends that carry a reason                                    | 7 of 23, all the runner's text for a run that reached its budget; no algorithm of the folder sets `reason`. Only `ojaPca` (`oja.ts:227`) and robust PCA (`robust-pca.ts:200`) test for a non-finite state in `done` |
| quantity tags                                               | 13 declarations in 9 schemas, on 12 rows (section 4)                                                                                                                                                                |
| runtime                                                     | the test runs in 2.4 s with its imports at one worker; the 29 runs together take 161 ms, the slowest `dictionaryLearning` at 24 ms                                                                                  |

## 2. How the methods run, and what the bases give

| base                                            | methods                                                                                                                              | what it gives                                                                                                                                                  | what is missing                                                                                          |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| the iterative base (`learn/bases/iterative.ts`) | the 16 estimator rows with a session                                                                                                 | `.method`, `.session`, `.fit`; `solver/<name>` aliases (with description, direction, unit and quantity); `fit/iteration/end`; `model/params`; the runner's end | nothing of its own: every gap below is the algorithm's                                                   |
| `pcaSchema` and `observePca` (`pca.ts:58`)      | `pcaSvdAlgorithm`, `powerPcaAlgorithm`, incremental and sparse PCA (and `truncatedSvd` with a schema of its own, `truncated-svd.ts`) | `explained` and `found`, a shaped `components`; one component per step                                                                                         | the end is a count, with no reason (P-F02); the power iteration inside a step is not on the tape (P-F08) |
| `cross-decomposition.ts`                        | `plsAlgorithm` and its three estimators                                                                                              | `correlation` and the weights, one component per step (`:218`)                                                                                                 | the same as PCA                                                                                          |
| `icaSchema` (`ica.ts:66`)                       | `fastIcaAlgorithm` (parallel) and `fastIcaDeflationAlgorithm`                                                                        | `change` (tagged) and `unmixing`                                                                                                                               | no contrast value (P-F03); a shape that does not follow the tape in the deflation (P-F06)                |
| one loop each                                   | NMF, mini-batch NMF, LDA, factor analysis, robust PCA, Oja's rule, both dictionary learners                                          | each declares its own schema, with a direction on most objectives                                                                                              | stop values (P-F03), non-finite ends (P-F01)                                                             |
| a method contract                               | `convolutionalDictionaryMethod`                                                                                                      | `cdl/*` paths logged by `ctx.log`                                                                                                                              | the objective has no direction (P-F05)                                                                   |
| none                                            | `randomProjection`, `sparseCoder`, `plsSvd`, `pcr`, `reducedRankRegression`                                                          | plain `fit`: no tracer, no tape                                                                                                                                | P-F04                                                                                                    |

## 3. Judgements: where a rule does not apply

A skip is a permanent judgement with its reason in the row. R3 reaches the methods that iterate towards an optimum; a good part of this folder is closed-form linear algebra with a step per component.
- **R3, whole (11):** `pcaSvdAlgorithm`, `truncatedSvdAlgorithm`, `pca` and `truncatedSvd` are one SVD or eigen-solve, exposed a component at a time: they iterate nothing, so they have no objective and no stop test. `incrementalPca` folds one batch per step by a closed-form update. `powerPcaAlgorithm`, `sparsePca`, `plsAlgorithm`, `plsRegression`, `plsCanonical` and `cca` find one component per step, each on the residual of the last: each step is its own problem, so there is no objective across steps.
- **R3.stop (1):** `ojaPca` makes a fixed number of passes by design.
- Held to R3 in full: NMF, mini-batch NMF, LDA, factor analysis, robust PCA, both dictionary learners and FastICA. Mini-batch NMF, robust PCA and the dictionary learners pass; NMF, LDA and factor analysis are exempt for the stop value and FastICA for the objective (P-F03).

What `completed` and `converged` mean in this folder: `completed` is the end of a count (components found, batches read, passes, the budget); `converged` is the end of a tolerance test in robust PCA, factor analysis, FastICA, NMF, LDA and the dictionary learners. No method ends `converged` having tested nothing.

## 4. Quantities: tagged, left alone, and the names

Tags this round (additive; no name, description or value changes): 13 declarations in 9 schemas.
- **objective (7):** `error` of NMF (the beta divergence), `batchCost` of mini-batch NMF (a minibatch estimate, as the minibatch trainer's loss in nn), `objective` of both dictionary learners and of robust PCA, `captured` of Oja's rule (the variance the axes capture, which it maximises) and `logLikelihood` of factor analysis (which it maximises).
- **change (5):** `hChange` of mini-batch NMF, `change` of both dictionary learners, robust PCA and FastICA.
- **evidence (1):** `bound` of LDA, the variational lower bound on the log likelihood of the corpus. README 2.8 lets `evidence` be a bound on the evidence and lists `bound` among the metrics that carry no quantity when it bounds an objective; an owner decision, since this bound is also what LDA maximises (one tag per metric).
- **Left untagged, because not exactly the quantity:** `error` of dictionary learning (the residual alone, without the penalty); `batchCost` of online dictionary learning (a minibatch estimate before the atoms move; at the default monitor it equals `objective`: P-F07); `perplexity` of LDA (a transform of the bound); `rate` of Oja's rule (a learning rate, which README 2.8 leaves untagged; the step applied is also normalised by the data scale); `residual` of robust PCA (a residual of a splitting method); `explained`, `found`, `seen`, `correlation`, `rank`, `nonzero`, `mu`, `sparsity`, `coherence`, `unused` and `noImprovement` (progress measures and counts).

Name variants new against the pilot's table, mapped onto the quantities.

| quantity                              | names in decomposition                                                                                       | new against the pilot                                                                                                                                                                                                          |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| objective                             | `error` 1, `batchCost` 1, `objective` 3, `captured` 1, `logLikelihood` 1                                     | `error`, `batchCost`, `captured`; `logLikelihood` is dynamics' EM name. Factor analysis and Oja's rule maximise, the rest minimise; every one carries a direction except `captured` and robust PCA's `objective` (P-F05)       |
| stationarity                          | none                                                                                                         | no method of the folder has a first-order stop test                                                                                                                                                                            |
| change                                | `hChange` 1, `change` 4 (dictionary learning, online dictionary learning, robust PCA and the FastICA schema) | `hChange`; `change` is the pilot's. Four meanings under one name: the relative decrease of the objective, the movement of the atoms, the change of the sparse part scaled by the penalty and the rotation of the unmixing rows |
| evidence                              | `bound` 1 (both LDA rows)                                                                                    | `bound` (a variational bound, not an exact evidence)                                                                                                                                                                           |
| position in the work (not a quantity) | `found`, `seen`, `unused`, `rank`                                                                            | all of them (O-F07 again)                                                                                                                                                                                                      |

## 5. Ranked gaps

Ranked by value, then cost. Cost: S under an hour a method, M a day for a family, L days or a core change. A gap with no rule behind it has no exemption: the harness cannot see it.

### P-F01. A non-finite state ends `completed` or `converged`, not `diverged` (O-F08, L-F03, N-F03, D-F01; R7.failure 9 rows; bug P-B3)

Status: fixed in "cluster, decomposition: a state that leaves the finite numbers ends the run diverged", with incremental and sparse PCA, which did the same. A constant design is not refused: it is valid data with zero variance to a transformer in a pipeline, so the PCA family ends `diverged` on its shares of 0 over 0 (truncated SVD defines them as 0 and ends `completed`, as before). Incremental PCA is judged at its last batch, since a constant first batch is mended by the next. LDA on a corpus with no words ends `diverged` at its first step and is not refused: its property test fits any counts.
- **Value** high (a run that says it finished with NaN on the tape). **Cost** S each. **Size** 9 rows with a fixture, and LDA by reading.
- **Evidence.** On a constant design (a variance of 0 over 0) or one scaled by 1e200: `pcaSvdAlgorithm`, `powerPcaAlgorithm`, `truncatedSvdAlgorithm`, `pca` and `truncatedSvd` end `completed` with `explained` NaN (`pca.ts:223`, `:323`, `truncated-svd.ts:126`: the end is a count and nothing reads the values; the ratio is `ev / totalVariance`, `pca.ts:154`); `nmfAlgorithm` on huge rows ends `completed` with NaN error (`nmf.ts:206`); `miniBatchNmfAlgorithm` on huge rows ends `converged` with NaN `batchCost` (`minibatch-nmf.ts:459`, the worst: a NaN cost never improves, so `noImprovement` reaches its limit); factor analysis on flat data ends `completed` at its budget with NaN `logLikelihood` (`probabilistic.ts:458`: a NaN change never passes `change < tol`); LDA on zero documents has perplexity NaN (`lda.ts:398`, no fixture row). Right today: `ojaPca` ends `diverged` with "objective or state not finite" (`oja.ts:227`), robust PCA tests the residual (`robust-pca.ts:200`), `plsAlgorithm` throws on a constant target and the run ends `failed` with the message (`cross-decomposition.ts:59`), and both dictionary learners throw inside the sparse coder and end `failed` with the message.
- **Fix.** `divergedIfNotFinite` as the first clause of `done` in the two PCA loops (`pca.ts:223`, `:323`), truncated SVD, NMF, mini-batch NMF, factor analysis and LDA; for the closed-form family a constant design is better refused at construction (the failure convention) than ended `diverged`.
- **Same as the pilot.** O-F08, L-F03, N-F03 and D-F01.

### P-F02. A run ends with no reason (O-F01; R4.reason 13 rows, R7.budget 11)

Status: fixed in "cluster, decomposition: runs that end by their own rule say why", with the stop tests of factor analysis, FastICA, NMF, mini-batch NMF, LDA, robust PCA and the two dictionary learners, which ended `converged` with no reason. No status word changed.
- **Value** medium. **Cost** S. **Size** 13 rows.
- **Evidence.** The ends are counts: `completed` when `k` components are found (`pca.ts:223`, `:323`, `:649`, `truncated-svd.ts:126`, `cross-decomposition.ts:218`, `ica.ts:186`), when the batches are read (`pca.ts:514`) and when Oja's passes are done (`oja.ts:229`). None says why. R7.budget fails for 11 of them because a budget of two steps ends where the method's own count ends.
- **Fix.** The `reason` hook with "2 components found" or "3 batches read".
- **Same as the pilot.** O-F01, L-F02, N-F02, D-F03.

### P-F03. No stop value on the tape for NMF, LDA and factor analysis, and no objective for FastICA (O-F02; R3.stop 4 rows, R3.objective 2)

- **Value** medium. **Cost** S. **Size** 6 rows.
- **Evidence.** NMF stops on the relative decrease of `error` since the last check over the first error (`nmf.ts:203`) and logs only `error`; LDA stops on the change of perplexity (`lda.ts:395`) and logs the perplexity, not its change; factor analysis computes `change` (`probabilistic.ts:451`) and observes only `logLikelihood` (`:460`). Parallel and deflationary FastICA log `change` (tagged) and no contrast value, so the objective of the fixed point is not on the tape (`ica.ts:66`).
- **Fix.** Observe the `change` the stop test reads (tagged `change`) in the first three; log the mean contrast in FastICA (a negentropy proxy, tagged `objective`).
- **Same as the pilot.** O-F02, L-F05, N-F10, D-F08.

### P-F04. Five estimators fit in one call and leave no tape (O-F04, O-F05; R4.end 5 rows)

- **Value** low-medium (`sparseCoder` runs a lasso or OMP per signal, which a viewer would want). **Cost** S each. **Size** 5 rows.
- **Evidence.** `randomProjection` (`random-projection.ts:57`), `sparseCoder` (`sparse-coding.ts:245`), `plsSvd` (`cross-decomposition.ts:432`), `pcr` (`rank-regression.ts:87`) and `reducedRankRegression` (`:269`) have `fit` and no `method` or `session`.
- **Fix.** Take a tracer; log the code of each signal for `sparseCoder` and the singular values for the SVD-based three.
- **Same as the pilot.** O-F04, O-F05.

### P-F05. Objectives without a direction (O-F09; R2.direction 3 rows)

- **Value** low. **Cost** S. **Size** 3 metrics.
- **Evidence.** `captured` of Oja's rule (`oja.ts:99`, higher), `objective` of robust PCA (`robust-pca.ts:92`, lower) and `cdl/objective` of the convolutional dictionary method (`optim/convolutional-sparse.ts:478`, lower). The tags this round made R2 apply to the first two.
- **Fix.** One `direction` each.
- **Same as the pilot.** O-F09.

### P-F06. A declared shape that the tape does not follow (O-F09; R1.schema 1 row)

- **Value** low. **Cost** S. **Size** 1 row.
- **Evidence.** `icaSchema` declares `unmixing` as `[k, k]` (`ica.ts:70`); the deflationary algorithm emits `[j, k]` with `j` the components found so far (`:189`), so the tape has `[0, 2]` and `[1, 2]` before the last step.
- **Fix.** Declare `['j', 'k']` for the deflation, or emit the full matrix with zero rows.

### P-F07. Sentinel and duplicate values (no rule; checklist M1)

- **Value** low. **Cost** S. **Size** 2 rows.
- **Evidence.** `hChange` of mini-batch NMF is -1 at the first step (`minibatch-nmf.ts:466`), where FastICA omits the metric (`ica.ts:117`); in online dictionary learning `objective` and `batchCost` are one value at the default monitor (`dictionary-learning-online.ts:193`, `:98`), logged twice.

### P-F08. The work inside a step is not on the tape (no rule)

- **Value** medium. **Cost** S. **Size** 2 rows.
- **Evidence.** `powerPcaAlgorithm` finds one component per step by an inner power iteration of up to `maxIter` rounds (`pca.ts:296`) and FastICA deflation one component per step by an inner fixed point of up to 200 rounds (`ica.ts:167`): the tape shows `k` steps where the work is hundreds of rounds, and not how many each took or whether it converged.
- **Fix.** Log the inner round count and the last inner change (tagged `change`) per step.

## 6. Bugs the harness found, or found on the way

Three, found by the audit, which fixed nothing beyond tags; all fixed since.
- **P-B1.** `probabilisticPca.session(data, { logs: 'all' })` throws "solve: matrix is singular" at the initial state: the kind probes call `latentVerbs` (`probabilistic.ts:97-98`) on the empty first state (no components, a noise variance of zeros), which inverts a covariance of zeros. `fit` and `model/params` alone work. The row is in `notCovered` until it is fixed.
  Status: fixed in "decomposition: a probabilistic PCA session runs from its empty first state"; the row is in the table.
- **P-B2.** `probabilisticPca.fit(data)` at its default hyperparameters throws "the configuration is outside the method's space": `nComponents: null` (`probabilistic.ts:165`) is not in the space (`:166`). Same pattern as C-B1 and C-B2.
  Status: fixed in "cluster, decomposition, ensembles: estimators fit at their default hyperparameters".
- **P-B3.** A non-finite state ends the run `completed` or `converged` in 8 algorithms: six with a fixture (the two PCA loops, truncated SVD, NMF, mini-batch NMF, factor analysis) and sparse PCA and LDA by reading (P-F01).
  Status: fixed in "cluster, decomposition: a state that leaves the finite numbers ends the run diverged".
  Left open: on a constant design `probabilisticPca.fit`, and on an overflowing one it, `factorAnalysis.fit` and
  `sparsePca.fit`, throw from `inv` when the fitted verbs are built, with a message that names no data.

Not bugs: `robustPca` validates a NaN input at construction (an error, so no fixture); `fastIca` on constant data throws from `eigh` with a message that names no data (a rough edge, not a wrong end); `plsAlgorithm` on a constant target throws and ends `failed` with its message, which is the right shape.

## 7. The helper

Unchanged. `bayesianCase` took LDA (the bound counts as the objective for R3), `methodCase('solver', ...)` took the convolutional method (an estimator row needs an estimator subject) and `estimatorCase` with `plain` took the five estimators with no session.

## 8. Status

**What was run.** The case table is `testing/observables-decomposition-cases.ts`, the generated exemptions `testing/observables-decomposition-exemptions.ts`, the test `lib/decomposition/observables.test.ts` (the barrel namespace as `exports`). The data are built with the tensor library: twelve rows of four smooth columns, a positive 8 by 5 matrix, a corpus of six documents over eight words, a mixture of a sine and a saw, a rank-one matrix with spikes. The failure fixtures use a design of zeros, a design and a positive matrix scaled by 1e200, a constant target and a learning rate of 1e200 (Oja).

**Exemptions by rule** (30 cases, 15 entries over 5 rules, 14 cases exempt, since the fixes; at the audit 29 cases, 48 entries over 8 rules and 27 cases, with R4.reason on 13, R7.budget on 11 and R7.failure on 9. R0, R2.shape, R5, R6, R8, R9 and R10 pass).

| rule         | cases | what it is                                                             | id    |
| ------------ | ----- | ---------------------------------------------------------------------- | ----- |
| R1.schema    | 1     | the tape differs from the declared shape (`fastIcaDeflationAlgorithm`) | P-F06 |
| R2.direction | 3     | a tagged objective with no direction                                   | P-F05 |
| R3.objective | 2     | no objective on the tape (FastICA, both)                               | P-F03 |
| R3.stop      | 4     | no stop value on the tape (NMF, LDA twice, factor analysis)            | P-F03 |
| R4.end       | 5     | plain estimators leave no tape                                         | P-F04 |

**Shared edits.** Quantity tags in nine source files (section 4), which touch no value and no name. The agent index is regenerated and checked and the `@example`s of the touched files pass.

**What is the same as the pilot, and where one fix serves both.**

| decomposition                                    | pilot                      | where one fix serves both                                       |
| ------------------------------------------------ | -------------------------- | --------------------------------------------------------------- |
| P-F01 non-finite ends `completed` or `converged` | O-F08, L-F03, N-F03, D-F01 | `divergedIfNotFinite` in `done`                                 |
| P-F02 no reason on an end                        | O-F01, L-F02, N-F02, D-F03 | the `reason` hook                                               |
| P-F03 no stop value                              | O-F02, L-F05, N-F10, D-F08 | the tag; the stop values exist in the state                     |
| P-F04 plain estimators                           | O-F04, O-F05               | a tracer argument                                               |
| P-F05, P-F06 directions and shapes               | O-F09, L-F08, D-F07        | a field each                                                    |
| P-F07 sentinel values                            | C-F05                      | omit a metric that has no value                                 |
| P-F08 inner work                                 | none                       | new: log the inner rounds of a step that is itself an iteration |

**For the next domain's round.**
- Many methods here are closed-form with a step per component: skip R3 with a reason and expect R4.reason (a count is not a budget).
- A failure fixture for linear algebra is a constant or zero design (0 over 0) or an overflow; build it with `mul` on the tensor data and pass it through the algorithm-level export.
- A session that throws at the initial state under `logs: 'all'` is invisible to `fit` (P-B1): run each estimator's session before writing its row.
- Run each estimator at its default hyperparameters once (C-B1, C-B2, P-B2).

## 9. Reproduce

```
cd packages/engine
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run src/lib/decomposition/observables.test.ts
# after a fix: drop what now passes, raise the floors
nice -n 15 env OMAI_TEST_WORKERS=1 OMAI_OBSERVABLES=shrink mise exec -- pnpm exec vitest run src/lib/decomposition/observables.test.ts
```

## Appendix: matrix (29 cases, generated from the harness runs)

The matrix is as the audit found it. The ends, reasons and exemptions that the fixes changed are in the status lines of P-F01, P-F02 and section 8.

Columns: how the case runs; the end (status and steps); whether the end carries a reason (the runner's budget text; no method sets its own); the quantities tagged on the tape; metrics and tensors emitted; the gaps of section 5; the rule parts exempt.

| case                            | kind      | runs              | end          | reason | quantities                              | metrics | tensors | gaps            | exempt                                     |
| ------------------------------- | --------- | ----------------- | ------------ | ------ | --------------------------------------- | ------- | ------- | --------------- | ------------------------------------------ |
| `pcaSvdAlgorithm`               | solver    | native, schema    | completed 1  | -      | -                                       | 2       | 1       | F01 F02         | R4.reason R7.budget R7.failure             |
| `powerPcaAlgorithm`             | solver    | native, schema    | completed 2  | -      | -                                       | 2       | 1       | F01 F02 F08     | R4.reason R7.budget R7.failure             |
| `truncatedSvdAlgorithm`         | solver    | native, schema    | completed 1  | -      | -                                       | 1       | 1       | F01 F02         | R4.reason R7.budget R7.failure             |
| `plsAlgorithm`                  | solver    | native, schema    | completed 2  | -      | -                                       | 1       | 1       | F02             | R4.reason R7.budget                        |
| `fastIcaDeflationAlgorithm`     | solver    | native, schema    | completed 2  | -      | change change                           | 1       | 1       | F02 F03 F06 F08 | R1.schema R3.objective R4.reason R7.budget |
| `miniBatchNmfAlgorithm`         | solver    | native, schema    | completed 20 | budget | objective batchCost; change hChange     | 3       | 2       | F01 F07         | R7.failure                                 |
| `ldaAlgorithm`                  | bayesian  | native, schema    | completed 10 | budget | evidence bound                          | 2       | 2       | F03             | R3.stop                                    |
| `pca`                           | estimator | contract, session | completed 1  | -      | -                                       | 2       | 2       | F01 F02         | R4.reason R7.budget R7.failure             |
| `incrementalPca`                | estimator | contract, session | completed 3  | -      | -                                       | 2       | 2       | F02             | R4.reason                                  |
| `sparsePca`                     | estimator | contract, session | completed 2  | -      | -                                       | 2       | 2       | F02             | R4.reason R7.budget                        |
| `truncatedSvd`                  | estimator | contract, session | completed 1  | -      | -                                       | 1       | 2       | F01 F02         | R4.reason R7.budget R7.failure             |
| `ojaPca`                        | estimator | contract, session | completed 9  | -      | objective captured                      | 3       | 2       | F02 F05         | R2.direction R4.reason                     |
| `factorAnalysis`                | estimator | contract, session | converged 15 | -      | objective logLikelihood                 | 1       | 2       | F01 F03         | R3.stop R7.failure                         |
| `robustPca`                     | estimator | contract, session | converged 22 | -      | objective objective; change change      | 6       | 3       | F05             | R2.direction                               |
| `randomProjection`              | estimator | no tape           | -            | -      | -                                       | 0       | 0       | F04             | R4.end                                     |
| `fastIca`                       | estimator | contract, session | converged 1  | -      | change change                           | 1       | 2       | F03             | R3.objective                               |
| `nmf`                           | estimator | contract, session | completed 30 | budget | objective error                         | 1       | 3       | F01 F03         | R3.stop R7.failure                         |
| `miniBatchNmf`                  | estimator | contract, session | completed 20 | budget | objective batchCost; change hChange     | 3       | 3       | F01 F07         | R7.failure                                 |
| `latentDirichletAllocation`     | bayesian  | contract, session | completed 10 | budget | evidence bound                          | 2       | 3       | F03             | R3.stop                                    |
| `dictionaryLearning`            | estimator | contract, session | completed 10 | budget | objective objective; change change      | 6       | 3       | -               | -                                          |
| `miniBatchDictionaryLearning`   | estimator | contract, session | completed 10 | budget | objective objective; change change      | 6       | 3       | F07             | -                                          |
| `sparseCoder`                   | estimator | no tape           | -            | -      | -                                       | 0       | 0       | F04             | R4.end                                     |
| `convolutionalDictionaryMethod` | solver    | contract, session | not read     | -      | objective cdl/objective (tagged before) | -       | -       | F05             | R2.direction                               |
| `plsRegression`                 | estimator | contract, session | completed 2  | -      | -                                       | 1       | 2       | F02             | R4.reason R7.budget                        |
| `plsCanonical`                  | estimator | contract, session | completed 2  | -      | -                                       | 1       | 2       | F02             | R4.reason R7.budget                        |
| `cca`                           | estimator | contract, session | completed 2  | -      | -                                       | 1       | 2       | F02             | R4.reason R7.budget                        |
| `plsSvd`                        | estimator | no tape           | -            | -      | -                                       | 0       | 0       | F04             | R4.end                                     |
| `pcr`                           | estimator | no tape           | -            | -      | -                                       | 0       | 0       | F04             | R4.end                                     |
| `reducedRankRegression`         | estimator | no tape           | -            | -      | -                                       | 0       | 0       | F04             | R4.end                                     |
