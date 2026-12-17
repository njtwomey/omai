# Observability audit: cluster

Written 2026-12-16 on branch `agent-o10a-cluster` (from main at `93d6de942`), together with the audit of [decomposition.md](decomposition.md). Audit and conformance in one pass over `packages/engine/src/lib/cluster`: the case table, its generated exemptions, the test and eleven quantity tags are in the branch, and this document says what they found. The definitions (what an observable is, the checklist items, the quantities) are in [README.md](README.md); the pilot is [optim-linear.md](optim-linear.md) and the previous rounds [learn.md](learn.md), [nn.md](nn.md) and [dynamics.md](dynamics.md). Gaps here are `C-F01` to `C-F07`, bugs are `C-B1` to `C-B3`, and each gap names the pilot finding it repeats.
This round searched the library before writing anything: the observables helper and its builders (`lib/trace/observables.ts`), the iterative base (`lib/learn/bases/iterative.ts`), the four earlier case tables, `divergedIfNotFinite` (`trace/algorithm.ts`) and the `quantity` field of the schemas. It reused `solverCase`, `estimatorCase`, `pathCase`, `failureFixture`, `observableSuite` and the exemption machinery. The helper is unchanged.

## 1. Numbers

As the audit found them; the fixes since are in the status lines of sections 5 and 6, and the exemptions left in section 8.

| what                                                        | count                                                                                                                                                                                                                                                                    |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| source files in the slice (no tests, no barrel)             | 18 (6,319 lines)                                                                                                                                                                                                                                                         |
| entries tagged `@index algorithm` or `@index estimator`     | 25: 6 algorithms (`lloydAlgorithm`, `miniBatchKMeansAlgorithm`, `pamAlgorithm`, `claraAlgorithm`, `agglomerativeAlgorithm`, `bistochasticNormalizeAlgorithm`) and 19 estimators (`hdbscanEstimator` and `hdbscanClustering` are one estimator indexed under two exports) |
| cases                                                       | 29: the 25 indexed methods and four exported functions that take no tracer (`kmeansElbow`, `gapStatistic`, `stabilityIndex`, `clusterwiseStability`). By kind: 6 solver, 19 estimator, 4 path                                                                            |
| how they run                                                | 6 natively (a schema filled by `observe`), 19 as sessions of the iterative base (a contract of `solver/*`, `model/*` and `fit/iteration/end` paths; HDBSCAN adds its own contract), 4 with no tape (results only, C-F04)                                                 |
| indexed, not covered                                        | 0                                                                                                                                                                                                                                                                        |
| rows with a skip (a judgement, with its reason)             | 11: 7 skip R3 (`agglomerativeAlgorithm`, `agglomerativeClustering`, `birch`, `dbscan`, `optics`, both HDBSCAN rows), 2 skip R3.objective (`bistochasticNormalizeAlgorithm`, `meanShift`), 2 skip R3.stop (`claraAlgorithm`, `bisectingKMeans`)                           |
| rows with a failure fixture                                 | 11 (8 distinct algorithms, on the same points scaled by 1e200); none ends `diverged` or `failed` (C-F01, C-B3)                                                                                                                                                           |
| rows exempt at the audit                                    | 24 of 29, 31 entries over 6 rules (section 8)                                                                                                                                                                                                                            |
| metadata the ratchet holds (floors summed over the 29 rows) | 17 directions, 0 units, 45 tensor shapes, 19 message payloads                                                                                                                                                                                                            |
| end statuses of the healthy runs                            | converged 16, completed 9; no `stopped`, `failed` or `diverged` one; the 4 results-only functions have none                                                                                                                                                              |
| ends that carry a reason                                    | 3 of 25, all the runner's text for a run that reached its budget (`miniBatchKMeansAlgorithm`, `miniBatchKMeans`, `claraAlgorithm`); no algorithm of the folder sets `reason` and none calls `divergedIfNotFinite`                                                        |
| quantity tags                                               | 11 declarations in 8 schemas, on 15 of the 25 indexed rows (section 4)                                                                                                                                                                                                   |
| runtime                                                     | the test runs in 1.5 s with its imports at one worker; the 29 runs together take 70 ms, the slowest `spectralBiclustering` at 13 ms                                                                                                                                      |

## 2. How the methods run, and what the bases give

| base                                                         | methods                                                                                                                                                                                                                                           | what it gives                                                                                                                                                                                                                     | what is missing                                                                                                                       |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| the iterative base (`learn/bases/iterative.ts`)              | the 19 estimator rows                                                                                                                                                                                                                             | `.method`, `.session`, `.fit`; `solver/<name>` aliases of the algorithm's metrics (carrying description, direction, unit and quantity); `fit/iteration/end` (described); `model/params` and `model/assignments`; the runner's end | nothing of its own: every gap below is the algorithm's, so one fix serves the algorithm row and its estimator row                     |
| `kmeansSchema` and `lloydAlgorithm` (`kmeans.ts:33`, `:166`) | Lloyd, mini-batch (its own step, the same schema, `:276`), spectral clustering (`spectral.ts:130`) and spectral co-clustering (`bicluster-algorithms.ts:133`)                                                                                     | `inertia` with a direction, `moved`, shaped `centres` and `labels`                                                                                                                                                                | a sentinel in `moved` (C-F05)                                                                                                         |
| `medoidSchema` (`medoids.ts`)                                | PAM, CLARA, k-medoids                                                                                                                                                                                                                             | `cost` with a direction; `medoids` and `labels`                                                                                                                                                                                   | no stop value: PAM stops on a flag (`medoids.ts:209`, C-F02)                                                                          |
| the HDBSCAN contract (`density.ts:915-930`)                  | both HDBSCAN rows                                                                                                                                                                                                                                 | 15 described paths, one per phase of the pipeline (tree, condense, select, label)                                                                                                                                                 | no objective or stop value by design (section 3); a sentinel in `condense/lambda` (C-F05); ends `converged` at the last phase (C-F06) |
| one loop each                                                | elkan, bisecting, kernel, COP and fuzzy c-means; DBSCAN, OPTICS, agglomerative, BIRCH, mean shift, affinity propagation, bistochastic scaling; spectral biclustering (two Lloyd stages behind a schema of its own, `bicluster-algorithms.ts:256`) | each declares its own schema, with directions on the objectives and a shape on every tensor                                                                                                                                       | stop values and reasons as in section 5                                                                                               |

## 3. Judgements: where a rule does not apply

A skip is a permanent judgement with its reason in the row. R3 reaches the methods that iterate to an optimum; the folder also has methods that build a structure and end when it is built.
- **R3, whole (7):** agglomerative clustering (twice: the algorithm and the estimator), BIRCH, DBSCAN, OPTICS and both HDBSCAN rows build a hierarchy, a tree or a reachability order one merge, insertion or point at a time. None minimises anything and none has a stop test: they end when every row is placed.
- **R3.objective (2):** the bistochastic scaling (it rescales a matrix to equal row and column sums) and mean shift (the seeds climb a density that is never evaluated).
- **R3.stop (2):** CLARA runs a fixed number of samples by design; bisecting k-means splits until the requested number of clusters exists.
- Held to R3 in full, and exempt for it today: affinity propagation and spectral biclustering (section 5, C-F02). Held to the stop only: PAM, kernel k-means, COP k-means, k-medoids and mean shift (C-F02).

What `converged` and `completed` mean in this folder: `converged` is the end of a tolerance test (centre shift, label change, a swap round with no improvement, stable exemplars, no seed moving) in most methods and of the last phase of a pipeline in HDBSCAN (C-F06); `completed` is the end of a count (every row placed, `k` clusters, the budget).

## 4. Quantities: tagged, left alone, and the names

Tags this round (additive; no name, description or value changes): 11 declarations in 8 schemas.
- **objective (7):** `inertia` of the Lloyd schema (so of Lloyd, mini-batch and the spectral rows), of Elkan, bisecting, kernel and COP k-means; `objective` of fuzzy c-means; `cost` of the medoid schema. CLARA's `cost` is the cost of the medoids it holds (the best sample so far), the incumbent of optim's tagging.
- **change (4):** `moved` (the squared distance the centres moved; the stop test reads it) in the Lloyd and Elkan schemas, `shift` of fuzzy c-means (the largest distance a centre moved) and `distance` of the bistochastic scaling (the Frobenius norm of the change of the last scaling).
- **Left untagged, because not exactly the quantity:** `rowInertia` and `columnInertia` of spectral biclustering (two stage objectives, one at a time); `relaxed` (COP), `computed` and `skipped` (Elkan), `exemplars`, `moving`, `clusters`, `unlabelled`, `subclusters`, `height` and `stage` (counts and positions in the work: O-F07); `reachability` (a state tensor); every contract scalar of HDBSCAN; no quantity of the set (step, evaluations, evidence, stationarity) applies to the folder.

Name variants new against the pilot's table, mapped onto the quantities.

| quantity                              | names in cluster                                                                                                                                           | new against the pilot                                                                                                                                                                             |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| objective                             | `inertia` 5 (Lloyd schema, Elkan, bisecting, kernel, COP; also as `solver/inertia` on the estimator rows), `objective` 1 (fuzzy), `cost` 1 (medoid schema) | `inertia`; `cost` and `objective` are the pilot's. All minimise and all carry a direction                                                                                                         |
| stationarity                          | none                                                                                                                                                       | no method of the folder has a first-order stop test                                                                                                                                               |
| change                                | `moved` 2, `shift` 1, `distance` 1                                                                                                                         | all three: a squared centre shift, the largest centre shift and a distance between scalings. The names do not say which, the descriptions do (C-F02 asks for a fourth, a count of labels changed) |
| position in the work (not a quantity) | `clusters`, `subclusters`, `unlabelled`, `exemplars`, `moving`, `height`, `stage`, `hdbscan/phase`                                                         | all of them (O-F07 again, C-F07)                                                                                                                                                                  |

## 5. Ranked gaps

Ranked by value, then cost. Cost: S under an hour a method, M a day for a family, L days or a core change. A gap with no rule behind it has no exemption: the harness cannot see it.

### C-F01. A non-finite objective ends `completed` or `converged`, not `diverged` (O-F08, L-F03, N-F03, D-F01; R7.failure 11 rows; bug C-B3)

Status: fixed in "cluster, decomposition: a state that leaves the finite numbers ends the run diverged". The loops named below and bisecting k-means end `diverged`, and HDBSCAN has its failure row. PAM is judged once every medoid is placed; CLARA keeps a first sample with a non-finite cost, so that `done` and the tape see it (Infinity is never below its starting `Number.MAX_VALUE`); the two trees are judged when complete, so a diverged run still has every row's label, and an Infinity in a precomputed matrix (rows not joined) does not count. Healthy tapes are unchanged.
- **Value** high (a run that says it finished with an infinite or NaN inertia on the tape). **Cost** S each. **Size** 11 rows with a fixture, plus HDBSCAN by reading.
- **Evidence.** On the points scaled by 1e200 (every squared distance overflows): Lloyd and Elkan end `converged` at step 0 with inertia Infinity (`kmeans.ts:201` and `kmeans-variants.ts:197` read only `shift <= tol`); COP ends `converged` at step 1 with inertia Infinity or NaN (`constrained.ts:183`); PAM ends `converged` with cost Infinity (`medoids.ts:209`); fuzzy c-means ends `completed` at its budget with a NaN objective (`fuzzy.ts:128`, a NaN shift never passes `shift < tol`); mini-batch k-means ends `completed` with Infinity (no `done` at all); CLARA ends `completed` with cost Number.MAX_VALUE that never improves (`medoids.ts:261`: Infinity is never less than the starting cost); Ward agglomeration ends `completed` with height Infinity (`hierarchical.ts:253`); HDBSCAN ends `converged` with Infinity heights and every row noise (`density.ts:1053`, read from a run, no fixture row).
- **Fix.** `divergedIfNotFinite` as the first clause of `done` in the Lloyd loop (it serves Lloyd, mini-batch, the spectral rows), Elkan, kernel, COP, fuzzy, PAM, CLARA, agglomerative and HDBSCAN; the mini-batch and CLARA loops need a `done` for it.
- **Same as the pilot.** O-F08, L-F03, N-F03 and D-F01: the helper exists and no method of this folder uses it.

### C-F02. No stop value on the tape for seven methods and no objective for two (O-F02; R3.stop 7 rows, R3.objective 2)

Status: fixed. Kernel and COP k-means log `moved` (rows that changed cluster), PAM `improvement` (the fall in cost of the last round of exchanges), mean shift `shift`, affinity propagation `netSimilarity` and `change`, spectral biclustering `inertia` and `shift` of the side being clustered; all are typed channels. No row of the domain is exempt from R3 now.
- **Value** medium-high (a viewer cannot see how far a run is from stopping). **Cost** S for the label-change methods, M for affinity propagation. **Size** 7 rows.
- **Evidence.** PAM and k-medoids stop on a flag, a swap round with no improvement (`medoids.ts:209`); kernel k-means and COP stop on `changed`, a boolean (`kmeans-variants.ts:534`, `constrained.ts:183`); affinity propagation stops on `stable` (`exemplar.ts:162`) and logs only the exemplar count, no net similarity and no message change; mean shift stops when no seed moves (`density.ts:1329`) and logs the count of moving seeds (`:1290`), not a shift; spectral biclustering logs two inertias and a stage (`bicluster-algorithms.ts:256`) and its stop is the column stage's. Lloyd's `moved` is a squared centre shift, not a count of rows that changed label, so the label-change methods have no number the Lloyd family has.
- **Fix.** Log `moved` as the count of rows that changed label in kernel and COP (tag `change`), the number of improving swaps in PAM, the largest seed displacement in mean shift, the net similarity (objective) and the largest message change (change) in affinity propagation; in biclustering tag the active stage's inertia, or log one `inertia` and the stage.
- **Same as the pilot.** O-F02 and L-F05, D-F08.

### C-F03. A run ends with no reason (O-F01; R4.reason 6 rows, R7.budget 1)

Status: fixed in "cluster, decomposition: runs that end by their own rule say why". The stop tests that ended `converged` with no reason say one too (the centres' shift against the tolerance, "no point changed cluster", "the exemplars were stable for 5 iterations"). No status word changed.
- **Value** medium. **Cost** S. **Size** 6 rows.
- **Evidence.** `completed` with no reason: agglomerative (`hierarchical.ts:253`), BIRCH (`:723`), DBSCAN (`density.ts:130`), OPTICS (`:330`), bisecting k-means (`kmeans-variants.ts:330`). Bisecting k-means with `k = 3` needs two splits, so a budget of two steps ends where its own count ends, and fails R7.budget as well.
- **Fix.** The `reason` hook with what ended it ("every row placed", "3 clusters found"); the runner's text already covers a run that reached its budget.
- **Same as the pilot.** O-F01, L-F02, N-F02, D-F03.

### C-F04. Four exported functions run k-means many times and leave no tape (O-F04, O-F05; R4.end 4 rows)

Status: fixed. The four take `tracer`, `policy` and `parent` and write one step per point through `traceGrid`.
- **Value** medium (a sweep over `k` cannot be played or inspected). **Cost** M (a path kind: one step per `k`, per reference dataset or per pair of subsamples). **Size** 4 functions.
- **Evidence.** `kmeansElbow` (`validity.ts:83`), `gapStatistic` (`:131`), `stabilityIndex` (`:221`) and `clusterwiseStability` (`stability.ts:68`) take no tracer. `gapStatistic` and `clusterwiseStability` are indexed as functions; `kmeansElbow` and `stabilityIndex` are not indexed.
- **Fix.** Take a tracer and log one step per candidate `k` (the inertia, the gap, the stability), as a regularisation path does.
- **Same as the pilot.** O-F04 and O-F05 (results-only functions).

### C-F05. A sentinel value inside a numeric series (no rule; checklist M1)

Status: fixed. A series has no value where there is none; OPTICS `reachability` the same (the tensor keeps -1).
- **Value** low-medium. **Cost** S. **Size** 5 schemas.
- **Evidence.** `moved` is -1 before the first step in the Lloyd schema (`kmeans.ts:203`, `:317`) and in Elkan (`kmeans-variants.ts:201`); `shift` of fuzzy c-means (`fuzzy.ts:99`); `distance` of the bistochastic scaling when it is not finite (`bicluster-normalise.ts:131`); `condense/lambda` of HDBSCAN when the distance is 0 (`density.ts:1030`). The descriptions say so, but a plot of the series draws a drop to -1 where there is no value.
- **Fix.** Do not emit the metric where it has no value, as FastICA does (`decomposition/ica.ts:117`).

### C-F06. `converged` is the end of a pipeline, not of a test (D-F02; no rule)

Status: fixed, by the decision taken for dynamics (D-F02): HDBSCAN ends `completed`, with the same reason.
- **Value** low. **Cost** S. **Size** 2 rows (both HDBSCAN rows).
- **Evidence.** HDBSCAN returns `converged` when its last phase finishes (`density.ts:1053`), after a fixed number of phases, with no tolerance. Every other `converged` in the folder is a tolerance test. The status word is the owner's decision (D-F02).

### C-F07. Position in the work has eight names (O-F07; no rule)

Status: applied (decision 8): one quantity, `progress`, and the names stay. It tags `clusters` (agglomerative), `unlabelled` (DBSCAN), `stage` (biclustering) and `hdbscan/phase`. `clusters` of DBSCAN and HDBSCAN, `subclusters`, `exemplars` and `height` are results, not positions, and have none.
- **Value** low. **Cost** S. **Size** 8 names.
- **Evidence.** `clusters` (agglomerative, DBSCAN, HDBSCAN), `subclusters` (BIRCH), `unlabelled` (DBSCAN), `exemplars` (affinity propagation), `height` (agglomerative), `stage` and `hdbscan/phase` (biclustering, HDBSCAN). Each is the natural x-axis of its method and none is a quantity of README 2.8.
- **Status (2026-12-17).** Applied (decision 8).

## 6. Bugs the harness found, or found on the way

Three, found by the audit, which fixed nothing beyond tags; all fixed since.
- **C-B1.** `kernelKMeans.fit(data)` at its default hyperparameters throws "the configuration is outside the method's space": the default `gamma` is `null` (`kmeans-variants.ts:645`) and the space of `gamma` does not contain `null` (`:646`). The example passes `gamma`. HDBSCAN and dictionary learning guard the same pattern with a conditional space.
  Status: fixed in "cluster, decomposition, ensembles: estimators fit at their default hyperparameters".
- **C-B2.** `meanShift.fit(data)` throws the same for `bandwidth: null` (`density.ts:1399`, space at `:1400`).
  Status: fixed in "cluster, decomposition, ensembles: estimators fit at their default hyperparameters".
- **C-B3.** A non-finite objective ends the run `completed` or `converged` in 9 algorithms (the 8 with a fixture and HDBSCAN: C-F01).
  Status: fixed in "cluster, decomposition: a state that leaves the finite numbers ends the run diverged".
  Found while fixing it and left open: when every candidate medoid has an infinite cost, PAM's BUILD picks row -1
  (`bestAddition` in `medoids.ts`), so the fitted medoids of such a diverged run are [-1, -1] and its centres zeros.

Not bugs: `spectralBiclustering` at its defaults on a small matrix throws a legitimate input error ("7 singular vectors are needed but the matrix is 8 x 6"); `nClusters` greater than the rows throws `OmaiError('value')` before the run; `elkanKMeans` takes `init` as `'random'` or `'k-means++'` only (a type, not a bug).

## 7. The helper

Unchanged. The folder needed `solverCase` (6), `estimatorCase` (19) and `pathCase` (4); the four path rows fail R4.end until they take a tracer (C-F04).

## 8. Status

**What was run.** The case table is `testing/observables-cluster-cases.ts`, the generated exemptions `testing/observables-cluster-exemptions.ts`, the test `lib/cluster/observables.test.ts` (the barrel namespace as `exports`). The data are 12 points in three blobs built with the tensor library, three starting centres all in one blob (so every fit takes steps), an 8 by 6 checker matrix for the biclusterings and a 4 by 3 positive matrix for the scaling; the failure fixtures scale the blobs by 1e200. A row that needs more than the defaults says why in its options: `kernelKMeans` and `meanShift` pass `gamma` and `bandwidth` (C-B1, C-B2), `elkanKMeans` takes `init: 'random'`.

**Exemptions by rule**: none left (29 cases; only the metadata floors remain). At the audit there were 31 entries over 6 rules and 24 cases: R3.objective, R3.stop, R4.end, R4.reason, R7.budget and R7.failure, closed by C-F01 to C-F04.

**Shared edits.** Quantity tags in six source files (section 4), which touch no value and no name. The agent index is regenerated and checked and the `@example`s of the touched files pass.

**What is the same as the pilot, and where one fix serves both.**

| cluster                                          | pilot                      | where one fix serves both                                        |
| ------------------------------------------------ | -------------------------- | ---------------------------------------------------------------- |
| C-F01 non-finite ends `completed` or `converged` | O-F08, L-F03, N-F03, D-F01 | `divergedIfNotFinite` in `done`; the Lloyd loop serves four rows |
| C-F02 no stop value                              | O-F02, L-F05, N-F10, D-F08 | the tag; a count of changed labels is new                        |
| C-F03 no reason on an end                        | O-F01, L-F02, N-F02, D-F03 | the `reason` hook                                                |
| C-F04 results-only functions                     | O-F04, O-F05               | a tracer argument                                                |
| C-F06 `converged` for a pipeline                 | D-F02                      | the owner's status word                                          |
| C-F07 position in the work                       | O-F07                      | the owner's decision                                             |
| C-F05 sentinel values                            | none                       | new: omit a metric that has no value                             |

**For the next domain's round.**
- An estimator row runs through the iterative base, so read the algorithm's schema once: a tag or a missing stop value there serves both rows. Count the declarations, not the rows.
- A failure fixture that is data scaled by 1e200 reaches the infinity branch of a distance loop without a NaN input (a validated NaN throws at construction and gives no fixture). Build it with the tensor ops and pass it through the algorithm-level export, since the estimator takes data from the row.
- Run each estimator at its default hyperparameters once: three of the 25 throw (C-B1, C-B2 and P-B2).
- Check what `converged` means before reading the end statuses.

## 9. Reproduce

```
cd packages/engine
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run src/lib/cluster/observables.test.ts
# after a fix: drop what now passes, raise the floors
nice -n 15 env OMAI_TEST_WORKERS=1 OMAI_OBSERVABLES=shrink mise exec -- pnpm exec vitest run src/lib/cluster/observables.test.ts
```

## Appendix: matrix (29 cases, generated from the harness runs)

The matrix is as the audit found it. The ends, reasons and exemptions that the fixes changed are in the status lines of C-F01, C-F03 and section 8.

Columns: how the case runs; the end (status and steps); whether the end carries a reason (the runner's budget text; no method sets its own); the quantities tagged on the tape; metrics and tensors emitted; the gaps of section 5; the rule parts exempt.

| case                             | kind      | runs              | end          | reason | quantities                        | metrics | tensors | gaps        | exempt               |
| -------------------------------- | --------- | ----------------- | ------------ | ------ | --------------------------------- | ------- | ------- | ----------- | -------------------- |
| `lloydAlgorithm`                 | solver    | native, schema    | converged 3  | -      | objective inertia; change moved   | 2       | 2       | F01 F05     | R7.failure           |
| `miniBatchKMeansAlgorithm`       | solver    | native, schema    | completed 10 | budget | objective inertia; change moved   | 2       | 2       | F01 F05     | R7.failure           |
| `pamAlgorithm`                   | solver    | native, schema    | converged 3  | -      | objective cost                    | 1       | 2       | F01 F02     | R3.stop R7.failure   |
| `claraAlgorithm`                 | solver    | native, schema    | completed 5  | budget | objective cost                    | 1       | 2       | F01         | R7.failure           |
| `agglomerativeAlgorithm`         | solver    | native, schema    | completed 11 | -      | -                                 | 2       | 2       | F01 F03 F07 | R4.reason R7.failure |
| `bistochasticNormalizeAlgorithm` | solver    | native, schema    | converged 20 | -      | change distance                   | 1       | 1       | F05         | -                    |
| `kMeans`                         | estimator | contract, session | converged 3  | -      | objective inertia; change moved   | 2       | 3       | F01 F05     | R7.failure           |
| `miniBatchKMeans`                | estimator | contract, session | completed 10 | budget | objective inertia; change moved   | 2       | 3       | F01 F05     | R7.failure           |
| `elkanKMeans`                    | estimator | contract, session | converged 2  | -      | objective inertia; change moved   | 4       | 4       | F01 F05     | R7.failure           |
| `bisectingKMeans`                | estimator | contract, session | completed 2  | -      | objective inertia                 | 1       | 3       | F03         | R4.reason R7.budget  |
| `kernelKMeans`                   | estimator | contract, session | converged 1  | -      | objective inertia                 | 1       | 2       | F02         | R3.stop              |
| `copKMeans`                      | estimator | contract, session | converged 1  | -      | objective inertia                 | 2       | 3       | F01 F02     | R3.stop R7.failure   |
| `fuzzyCMeans`                    | estimator | contract, session | converged 5  | -      | objective objective; change shift | 2       | 3       | F01 F05     | R7.failure           |
| `kMedoids`                       | estimator | contract, session | converged 3  | -      | objective cost                    | 1       | 3       | F01 F02     | R3.stop R7.failure   |
| `dbscan`                         | estimator | contract, session | completed 3  | -      | -                                 | 2       | 2       | F03 F07     | R4.reason            |
| `optics`                         | estimator | contract, session | completed 12 | -      | -                                 | 0       | 3       | F03 F07     | R4.reason            |
| `hdbscanEstimator`               | estimator | contract, session | converged 25 | -      | -                                 | 15      | 3       | F05 F06 F07 | -                    |
| `hdbscanClustering`              | estimator | contract, session | converged 25 | -      | -                                 | 15      | 3       | F05 F06 F07 | -                    |
| `meanShift`                      | estimator | contract, session | converged 2  | -      | -                                 | 1       | 2       | F02         | R3.stop              |
| `agglomerativeClustering`        | estimator | contract, session | completed 11 | -      | -                                 | 2       | 3       | F03 F07     | R4.reason            |
| `birch`                          | estimator | contract, session | completed 12 | -      | -                                 | 1       | 2       | F03 F07     | R4.reason            |
| `affinityPropagation`            | estimator | contract, session | converged 12 | -      | -                                 | 1       | 2       | F02         | R3.objective R3.stop |
| `spectralClustering`             | estimator | contract, session | converged 1  | -      | objective inertia; change moved   | 2       | 3       | F05         | -                    |
| `spectralCoclustering`           | estimator | contract, session | converged 2  | -      | objective inertia; change moved   | 2       | 2       | F05         | -                    |
| `spectralBiclustering`           | estimator | contract, session | converged 4  | -      | -                                 | 3       | 2       | F02         | R3.objective R3.stop |
| `kmeansElbow`                    | path      | no tape           | -            | -      | -                                 | 0       | 0       | F04         | R4.end               |
| `gapStatistic`                   | path      | no tape           | -            | -      | -                                 | 0       | 0       | F04         | R4.end               |
| `stabilityIndex`                 | path      | no tape           | -            | -      | -                                 | 0       | 0       | F04         | R4.end               |
| `clusterwiseStability`           | path      | no tape           | -            | -      | -                                 | 0       | 0       | F04         | R4.end               |
