# omai's answer to the ml-concepts engine gaps

For the agent migrating the AI Field Notes from aifn to omai. It answers `ml-concepts/OMAI_ENGINE_GAPS.md` item by item, in the
same IDs. The reasoning behind each verdict is `docs/aifn/gaps-review.md` in this repository; this file says what was built and
what to use. Please check each blocked figure against it and report back in the same IDs.

## How to try it

The work is on omai's `main` after 0.1.13 and is not released. ml-concepts installs the 0.1.13 tarballs from GitHub, so it does
not have any of this yet. To test locally: in `/Users/nialltwomey/workspace/whitebox-js` run `make pack` (the tarballs go to
`tarballs/`), (they are already built from `main` on 2026-11-28 and keep the 0.1.13 name although they hold the new code), then point the three `omai-*` entries of ml-concepts' `package.json` at those files (`file:` paths) and install.
Do not commit that change in ml-concepts; the owner will cut a release (0.1.14) when the migration is checked.

## What changes for the site

1. **Figure code lives in the site** (decision D1 of the review). A simulator with the truths one caption quotes, a study built
   from cross-validation calls, a training run of one model, the memory of one LLM, an illustration helper: these are composed
   in the site's `_shared/` compute modules (run in the worker) from engine calls. ml-concepts' rule that "the engine owns the
   maths" and that an agent waits for the engine needs to change to match; that is the owner's call in that repository.
2. **No parity with aifn** (D2). Seeded numbers quoted in the prose are re-run on omai and re-quoted. Pixel-for-pixel fonts,
   aifn's tables, its random streams and its event counts are not reproduced.
3. **Renames and changed behaviour to apply in the site**:
   - The rule-quality measure `'accuracy'` is now `'precision'` (it was p / (p + n)); `'rule-accuracy'` is the rule accuracy
     (p + N - n) / (P + N). No alias is kept.
   - `norm` of a tensor of rank above 2 with no `ord` is the flat 2-norm (numpy); the per-matrix form needs `axis: [-2, -1]`.
   - `kstest` and `ks2samp` return `KsResult` (a `TestResult` plus `statisticLocation` and `statisticSign`).
   - The binomial `linearModel` reports `classes: [0, 1]` and has `predictProba`.
   - `cubicSpline` is solved banded; its values differ from 0.1.13 in the last bits.
4. **Use the training primitives instead of waiting for a trainer per model.** `fit` (omai-engine/nn) now takes
   `objective(params, batch, scope)` in place of `loss(prediction, target)`, `readouts` (functions of the parameters kept at
   chosen steps, on the tape as `readout/<name>` and in `FitResult.readouts`) and `phases` (a gradient phase, then an L-BFGS
   phase). `alternatingAlgorithm` trains players against one another (GANs). TR-1 to TR-7 are built from these in the site.

## Status by item

Status: **done** (in the engine now), **partly**, **have** (was already in omai), **site** (compose it from the engine calls
named), **not yet** (engine, when a note needs it), **dropped**.

### Bugs and speed

| ID       | Status  | Use                                                                                                                                                                                                                                 |
| -------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| B-1      | done    | `groupDelay` (order-10 Chebyshev II at 0.05 pi: 22.54)                                                                                                                                                                              |
| B-2      | done    | `dirichletEnergy` (edge sum), `normalisation: 'gcn'` on a graph                                                                                                                                                                     |
| B-3      | done    | `splineFeatures` with constant extrapolation at every degree                                                                                                                                                                        |
| B-4      | done    | `versionSpaceMembers` includes the empty hypothesis; remove the site's workaround                                                                                                                                                   |
| B-5      | done    | `pca` and `incrementalPca` with their `null` defaults                                                                                                                                                                               |
| B-6      | done    | `norm(x, ord?, axis?)`; see the renames above                                                                                                                                                                                       |
| B-7      | done    | `basisPursuit(D, y, { method: 'linprog' })`; ADMM says what is unconverged in `message`                                                                                                                                             |
| B-8      | done    | `'precision'` and `'rule-accuracy'`; see the renames above                                                                                                                                                                          |
| P-1      | partly  | Small-tensor overhead lowered, but a tensor-valued logistic map is still about 45x a plain loop and `lyapunovExponents` about 360x. Keep the closed-form loops in the site for now; a scalar path is an open question for the owner |
| P-2      | done    | `cubicSpline` 1,024 knots: 3.1 s to 2.9 ms; `vmdAlgorithm` 297 to 52 ms                                                                                                                                                             |
| P-3      | partly  | `rademacherAlgorithm` 20,000 draws: 797 to 92 ms; small LPs cheaper (Cholesky 5x), but an infeasible program still runs the interior point (open question)                                                                          |
| P-4, P-5 | not yet | Measure again on the new build first                                                                                                                                                                                                |
| P-6      | done    | Use ST-8 (`stagedDecisionFunction`) instead of revive                                                                                                                                                                               |
| P-7      | partly  | Call the vector forms once per grid (`dists.beta(a, b).prob(grid)`); array conversion is 10x faster and arithmetic with a number about 3x                                                                                           |
| P-8      | partly  | `enetPath` with `precompute` (four diabetes paths 327 to 15 ms); `groupLassoPath` warm-starts but is still slow on correlated data such as diabetes; the other rows: measure again                                                  |

### Datasets

| ID             | Status  | Use                                                                                                                                                                                     |
| -------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| DS-1           | site    | Compose from `random` and `dists`                                                                                                                                                       |
| DS-2           | done    | `makeBlobs(key, { centers, counts, sd, layout: 'polygon', separation })`; `blobs` gains the knobs, cap 1,000                                                                            |
| DS-3           | partly  | `forrester({ fidelity: 'low', a, b, c })`; the SVM tables are site data                                                                                                                 |
| DS-4           | partly  | `digitFont()` is public; the rest is site                                                                                                                                               |
| DS-5           | done    | `gaussianClasses(key, { means, covariances, sd, n, separation, prevalence, classWeights })`: posterior, `truth.extra.score`, exact Bayes error for two classes with a shared covariance |
| DS-6           | done    | `moons` `spacing: 'random'`                                                                                                                                                             |
| DS-7           | done    | `makeContextualSbm(key, { sizes, pIn, pOut, order, meanDirection })`, `blockModelProbabilities`                                                                                         |
| DS-8           | done    | `pinwheel` (arm = class), `gaussianRing` (centres in `truth.latents.centers`)                                                                                                           |
| DS-9           | not yet |                                                                                                                                                                                         |
| DS-10          | partly  | `checkerboard` has its posterior, Bayes error and `truth.extra.score`; the rest is site                                                                                                 |
| DS-11          | done    | `curve(key, { fn, range, design, n, noise })`; the named curves take `design: 'gapped'`                                                                                                 |
| DS-12          | partly  | `shuffleRows` and `withPrevalence` (have); `withLabelNoise` on any dataset (done); jitter and dropout copies are site                                                                   |
| DS-13 to DS-15 | not yet |                                                                                                                                                                                         |

### Stepped algorithms

| ID         | Status  | Use                                                                                                                                                                                                                                                                                                                        |
| ---------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ST-1, ST-2 | not yet | The engine now has sub-step events (`subSteps`, `docs/design/sub-step-events.md`); the ILP and rule-learner traces will use them                                                                                                                                                                                           |
| ST-3       | done    | `bayesianOptimisationAlgorithm(objective, box, options)` (tune): posterior mean and sd, acquisition, next point and best in every state; EI, PI, LCB with the Srinivas schedule, Thompson, MES; batches by kriging believer, constant liars or Thompson. Constraints, a forest surrogate, cost and multi-fidelity: not yet |
| ST-4       | partly  | `hmcKernel(..., { recordTrajectory: true })`; beam search `recordTree`, decoding `recordDistributions`, speculative `round`; the clutter problem has `clutterProblem`, `clutterGraph` and `clutterPosterior` (message-passing); the scan and flash-attention steppers are site                                             |
| ST-5       | not yet |                                                                                                                                                                                                                                                                                                                            |
| ST-6       | partly  | `tpeAlgorithm`, `simulateSchedule` (successive halving, Hyperband, ASHA; one or several workers); BOHB and PBT not yet                                                                                                                                                                                                     |
| ST-7       | partly  | `unificationAlgorithm` / `martelliMontanari` with `occursCheck`; SLD steps and the least Herbrand model not yet                                                                                                                                                                                                            |
| ST-8       | done    | AdaBoost `stagedDecisionFunction`, `stagedPredict`                                                                                                                                                                                                                                                                         |
| ST-9       | done    | CMA-ES state `population`, `populationValues`                                                                                                                                                                                                                                                                              |

### Neural networks and training

| ID           | Status  | Use                                                                                                                                                                                                                                                                                                          |
| ------------ | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| NF-1         | partly  | `layerCost`, `networkCost` (nn): parameters, multiply-adds, output shapes and receptive fields of conv (with `groups`), pool, dense, norm, activation, dropout, flatten and sequences, from a description (VGG-16 138,357,544 parameters). Attention, KV-cache, serving and fine-tuning calculators are site |
| NF-2         | partly  | `gatConv` `variant: 'v2'` and `GATv2Conv`, `pairNorm` / `PairNorm`, `dropEdge`, `quantise` with stochastic rounding and `quantisationError` `clipped`; the rest not yet or site                                                                                                                              |
| NF-3         | not yet |                                                                                                                                                                                                                                                                                                              |
| NF-4         | partly  | `sparseAttentionMask` (sliding, dilated, strided, global, BigBird, causal), `attentionReach`, `maskDensity`, `linearAttention(..., { returnStates: true })`; the rest not yet                                                                                                                                |
| TR-1         | partly  | `mlpClassifier` (learn, scikit-learn defaults); dual encoder, grokking, low-rank and graph autoencoder runs are site on `fit`                                                                                                                                                                                |
| TR-2 to TR-7 | site    | `fit` with an objective, readouts and phases; `alternatingAlgorithm`; `pdeResidualLoss`, `vectorQuantise`, `ODEBlock`, the preference losses                                                                                                                                                                 |

### Semi-supervised, statistics and learning

| ID           | Status  | Use                                                                                                                                                                   |
| ------------ | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SS-1         | partly  | Self-training `criterion: 'k_best_per_class'` and per-round `confidence`, `proposed`, `proposedPerClass`; student, augment and diagnostics not yet                    |
| SS-2         | done    | Binomial `linearModel` `predictProba` ([n, 2])                                                                                                                        |
| SS-3         | done    | `harmonicLabels`, `spreadLabels` (learn); affinities from `cluster.affinityMatrix`, `kernels.pairwiseKernels`, `kNeighboursGraph` (have)                              |
| SS-4 to SS-7 | not yet |                                                                                                                                                                       |
| SP-1, SP-3   | site    | Short formulas                                                                                                                                                        |
| SP-2         | done    | `ps({ range })`; `bs` has `boundaryKnots`; edf and GCV from the GAM fit                                                                                               |
| SP-4         | done    | `dists.kstwo(n)`; `statisticLocation`, `statisticSign`                                                                                                                |
| SP-5         | done    | `probprog.dic`, `pseudoBmaPlusWeights` (WAIC, LOO, stacking and pseudo-BMA were there)                                                                                |
| SP-6         | not yet | Build the null in the site                                                                                                                                            |
| SP-7         | partly  | `random.scrambledHalton`, `random.starDiscrepancy` (`sobol` was there); the random shift and the max gap are site                                                     |
| LM-1         | partly  | `nestedCrossValidation` returns `folds`, `innerFolds`, `innerBestScores`; the studies are site                                                                        |
| LM-2         | partly  | `whitening` (learn/preprocessing; ZCA, PCA, Cholesky); `Resampled.synthetic` for the SMOTE family; the transformed-target regressor and Dirichlet calibration not yet |
| LM-3         | done    | `linear.ridgeLoo(x, y, lambdas, { fitIntercept })`                                                                                                                    |
| LM-4, LM-5   | not yet |                                                                                                                                                                       |

### Dynamics, tuning, ratings, graphs and the long tail

| ID                       | Status  | Use                                                                                                                                                                                                                                                                                 |
| ------------------------ | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| DY-1, DY-2, DY-6         | site    |                                                                                                                                                                                                                                                                                     |
| DY-3, DY-5               | not yet |                                                                                                                                                                                                                                                                                     |
| DY-4                     | partly  | DTW `cost: 'squared'`; LB_Keogh and the BOCPD regression segments not yet                                                                                                                                                                                                           |
| TU-1                     | done    | `maxValueEntropySearch`, `maxValueSamples`, `multiPointExpectedImprovement`, `expectedHypervolumeImprovement`, `ucbBeta`                                                                                                                                                            |
| TU-2, TU-3               | not yet |                                                                                                                                                                                                                                                                                     |
| RP-1                     | partly  | `trueskillThroughTime`, `trueskillThroughTimeAlgorithm`, `trueskillThroughTimeGraph` (message-passing; teams, draws, multi-team; one update per step); anchored players not yet; the chess-site ladders are site on `eloUpdate`, `glickoUpdate`, `glicko2Update`, `trueskillUpdate` |
| RP-2                     | have    | `makeGridWorld({ map })` from ASCII rows (walls, starts, goals, pits, traps, slip), with `hazard: 'start'` new; the named maps are site                                                                                                                                             |
| RP-3                     | not yet |                                                                                                                                                                                                                                                                                     |
| GR-1                     | partly  | `linkPredictionScores`, `splitEdges`; rewiring, temporal graphs and first-kind Chebyshev nodes not yet                                                                                                                                                                              |
| GR-2                     | partly  | `weisfeilerLehmanJoint` (canonical colours across graphs, histograms, the round each pair separates); 2-FWL and subgraph bags not yet                                                                                                                                               |
| LT-5                     | done    | `proxScad`, `proxMcp`, `proxHardThreshold`, `scadPenalty`, `mcpPenalty`                                                                                                                                                                                                             |
| LT-1 to LT-4, LT-6, LT-7 | not yet |                                                                                                                                                                                                                                                                                     |
| LT-8                     | site    |                                                                                                                                                                                                                                                                                     |

## What to send back

For each figure file of `gaps-full.txt` that is still blocked on the new build: the ID, whether the engine lacks something or
the site has to compose it, and for an engine gap the smallest general function that would serve (not the figure's helper).
The open questions for the owner (scalar paths for the dynamics maps, the LP verdict, the group lasso solver) are in the
merge notes of this repository; a figure that waits on one of them should say which.
