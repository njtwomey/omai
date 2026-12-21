# Changelog

Versions are released in lockstep for omai-engine, omai-render and omai-meta. Up to 0.1.3 the packages were published as
mdml-engine, mdml-render and mdml-meta.

## 0.1.20

The last open items of the December review: the parked loose ends and weak spots, typed truth for every generator,
session options passed through every base, a headless check of every site page, and reference fixtures or a recorded
check for every estimator.
- Changed in omai-engine: every base's session options are the trace session's options less what the base owns, so
  `checkpointEvery`, `start` and `past` reach every model's `.session`; the checkpoint interval follows the steps
  asked for. A type test fails when the trace session gains an option a base neither passes nor owns.
- Added in omai-engine: typed truth for all 167 dataset generators (`<Name>Truth`, `BareTruth`, `DataOf`);
  `generate` takes the generator as its type parameter. `survivalData` has late entry.
- Added in omai-engine: BART runs four chains and logs `bart/rhat` and `bart/ess`; agent methods take `channels` and
  `withObservables`; typed probes for SVMs, GPs, trees and forests; a run records which message kinds it kept and
  `messages(run, kind)` refuses one it did not.
- Added in omai-engine: `resizeShorterSide` (matches torchvision), `cutTiles` with `edge: 'pad'`, `tileCoverage`;
  option tables for Canny, label propagation, the causal forest and exponentiated gradient.
- Changed behaviour in omai-engine: `svi-cubo` scales its step by its weights and ends `diverged` when its guide is
  narrower than the posterior; matching pursuit and grid EP at their node budget end `completed`; Leiden reports the
  communities and refines in edge weight; FixMatch's strong view is gentler by default.
- Fixed in omai-engine: the simplex on near-tied ratio tests (largest pivot, no false "infeasible"); SGD's "optimal"
  learning rate matches scikit-learn; the grid EP operators' cache key rounds to 12 digits (about 30% faster on the
  slow cases, posteriors unchanged).
- Fixed in omai-render: log-axis titles stay inside the figure; heatmaps fill their box; exported text is measured as it
  is laid out; strip and contingency-table values fit their cells; `optionSize` gives a built chart's size.
- Changed in the worlds drawing: a path is drawn in `tab1`, not the accent the walls share in dark mode.
- Site: `make site-smoke` visits every page in headless Chrome; example controls start from their defaults; the Guide
  frames figures and scenes at their own size; a live example that fails says so; nine new examples.
- Tests: 32 more reference fixtures; the other 161 estimators are listed with the reason no reference exists and the
  test that checks them. The full VI digest has a new baseline, every move traced to its commit.
- Tooling: Node 24.24.0, which no longer gives the Maglev wrong numbers of 24.22.

## 0.1.19

Composites that keep their members' observables, a typed probe table, the open defects of the December review, and a
site with a Guide, examples by domain and the gallery as a render reference.
- Added in omai-engine: composites (cross-validation, the searches, pipelines, ensembles, calibration, conformal) keep
  the observables their members' estimators ask for with `withObservables`; `members: 'off'` turns them off. Results
  have `masks`, `fit(i)` and `series(path)` (one tensor, padded with `NaN`, with the lengths beside it); searches add
  `select` and `fit(candidate, fold)`.
- Added in omai-engine: `validateOnHeldOut` on cross-validation and the searches hands each fold's held-out rows to a
  trainer as its validation set, for watching. It is refused together with early stopping on that set.
- Added in omai-engine: a typed probe table. Probe arguments are spaces with defaults and ranges, results are typed, and
  `estimator.probes` lists them beside the channels.
- Changed in omai-engine: `predict` returns a `Tensor`, `score` is present on every classifier and regressor, an
  estimator's option table is registered under its own name, and `EstimatorOf<{...}>` names an estimator's type.
- Changed behaviour in omai-engine: a run that stalls ends `completed` with the reason `stalled` instead of
  `converged` or `stopped` (the minimisers, `linearSvc`, message passing). Partly given options are completed in one
  place.
- Fixed in omai-engine: sequential NPE (TSNPE) keeps the simulations of every round, so later rounds no longer lose their
  spread at small budgets; the channel of `crossValidate` named `neg_mean_squared_error` whatever the scorer;
  `deepEnsemble` attached its members' runs to the wrong run; the Cox estimator's step count; BART's run header.
- Examples: grouped by engine domain (`examples/svm/{classification,regression,anomaly}`, `examples/search/maze`, ...),
  with new examples for cross-validation fold by fold, a model written from scratch, forecast search, few labels, BART's
  uncertainty, motion planning and late entry.
- Site: a 45-page Guide from tensors to fields, an Examples section (the still, then live with controls from the
  model's option table, and the render parts each figure uses), and the gallery regrouped into the eleven parts of
  omai-render. The proof-of-concept app is out of the test runs, and four of its pages are removed.

## 0.1.18

Inline maths and layout fixes for the ml-concepts site, what a run says about itself in omai-engine (an observability audit of optim, linear, learn, nn, dynamics, cluster and decomposition), and typed, opt-in observables, with timing, for the neighbour learners, decision trees, linear models, clustering and decompositions.
- Changed behaviour in omai-engine, every area (`docs/observability/`): a run that hits a number that is not finite ends
  `diverged`, or `failed` where there is no usable answer, where it used to end `completed` or `converged`. Ends say why.
  Placeholder first values (`-1`, infinity) are no longer recorded, so some series start one step later. Fitted results on
  finite inputs are unchanged.
- Changed behaviour in omai-engine: other statuses that were wrong. A smooth solver under `svm` that failed or hit its cap
  no longer ends `converged`; some Gaussian-process searches end `failed` or `completed`; the HDBSCAN estimators and
  `glsar` end `completed`; `rusBoostClassifier` ends `stopped`; a search that finds nothing ends `completed`.
- Changed behaviour in omai-engine: these now throw on input they cannot use: `emd` (a cost that is not finite, infinity
  included), `minCostFlow`, `neighbourhoodSelection`, `massFunction`, `stackingWeights`, `clutterEp`, `eigsh` and `trimap`
  (too few points for its outliers).
- Added in omai-engine: most one-call functions take a tracer; runs declare the paths they write; `observedRun` and
  channel tables give typed channels to a plain algorithm, tried on ten `graph` algorithms.
- Fixed in omai-engine: LSQR returned `NaN` after an exact solve; one `NaN` score froze the best of the discrete particle
  swarm; MPLP gave a `NaN` dual on models with deterministic factors; Pathfinder failed when its approximation was exact;
  `trimap` could loop for ever; LOF, COF, kNN anomaly, UMAP and some games overflowed the stack on large inputs; the knobs
  of `selectKBest`, `selectPercentile` and `selectByPValue` did nothing; several estimators threw with `logs: 'all'`.
- Added in omai-engine: a `timing` channel on every converted model, on both phases (`{ timing: { clock } }`, or `session(method, { timing })`): a label, a start and a duration in milliseconds for `init`, each step, `conclude`, the whole fit, each step of a query and the whole query. The library reads no clock, so it cannot be switched on without one, and nothing is measured when it is off. `ctx.span`, `report.span` and `step.span` time a finer part.
- Added in omai-engine: typed observables for all 40 estimators of `linear`: their fit channels, and for a query `query/score` and the per-feature `query/contributions` (with what each family adds: `query/std`, `query/random`, `query/support`, the two parts of a zero-inflated count). `observableEstimator` and `observableExplained` give estimators fitted in one call the same surface, the solver slot has typed channels (`solverChannels`, `solverStepChannels`), and `onlyWhen` marks a channel only some configurations write. The `gradient` solver now reports `solver/lr`.
- Changed behaviour in omai-engine for the `linear` estimators: a fit or session with nothing switched on logs none of their channels (each used to log its method's paths); switch them on with `withObservables`, or pass `logs`. `logs` on them names only their paths. `bayesianOnlineLinear` logs `blr/covariance` as the `[p, p]` matrix its contract declares, where it logged `p * p` numbers.
- Changed in omai-engine (types only): the `linear` estimators are typed as observable estimators, and `LogContext` and `StepContext` carry `span`, so code that builds one by hand adds it.
- Added in omai-engine: compiled gradients, off by default. `compileValueAndGrad` (`omai-engine/autodiff`) records
  the array operations of one value-and-gradient call and replays them; `target` and `potentialEnergy` take `compile`,
  and the NUTS method has a `compile` setting. The HMC method has the setting too. Every
  benchmark model with a continuous latent compiles: one gradient is 4 to 23 times faster and a NUTS run 2 to 12 times
  faster, with the same draws to the bit; on logistic regression and radon at 1,000 to 100,000 rows a gradient is 1.3 to 2.3
  times faster and about 2 MB more is held. Off, nothing changes. The numbers and the limits are in `docs/design/compiled-gradients.md`.
- Added in omai-engine: typed observables for the 19 estimators of `cluster` and 22 of the 23 of `decomposition` (`convolutionalDictionaryMethod` is a demonstration method with nothing to fit or ask). Their fit channels are the paths they already logged. `query(x)` answers what the verbs answer (`predicted`, `proba`, `transformed`, `logDensity`, `lowRank`, `sparsePart`) and reports what lies behind it: the distances, kernel values or reference point behind a label; the centred or standardised row, what each feature added, the codes, reconstruction, Dirichlet parameters or Mahalanobis distance behind a score. The biclusterers have fit channels only.
- Changed in omai-engine (types only, breaking) for those estimators: they are typed as observable estimators, not `IterativeEstimator` or `Estimator`, and `logs` on the iterative ones names only their paths, where it took any string. Code that passes one on as an `IterativeEstimator` with its paths left open, or builds one by hand, is updated. Nothing they log by default changes, and no answer does.
- Added in omai-engine: the estimators of `decomposition` fitted in one call (`sparseCoder`, `randomProjection`, `plsSvd`, `pcr`, `reducedRankRegression`) give a fitted value with `run`, `observed`, `query` and `withObservables`. `stepChannels` in `trace` builds the per-step channels a table declares, and `learn` exports `ClustererAnswers`, `TransformerAnswers`, `NoAnswers` and `NO_CHANNELS`.
- Added in omai-engine: typed observables for the classic (ID3, C4.5, CHAID), Hoeffding, oblique and soft trees, so every estimator of `trees` has them. A query gives the tests each row passed and where it stopped (`query/path`, `query/leaf`), and for a soft tree `query/gates` and `query/reach`.
- Changed behaviour in omai-engine for those trees: nothing is logged unless switched on, and CHAID's `tree/merge` holds its category groups as `offsets` and `categories` tensors, where it held a list of lists.
- Added in omai-engine: typed observables for the estimators of `ensembles`. Their fit channels are the paths they already logged. A query reports what each member says (`query/members`), the leaf each tree puts a row in (`query/leaves`, `query/weights`), the raw score of boosting after each stage (`query/score`, `query/stages`), NGBoost's distribution parameters, what each term of a glass box adds (`query/contributions`), and what the bases of a stack or vote predict (`query/meta`, `query/predictions`).
- Changed behaviour in omai-engine for those estimators: nothing is logged unless switched on. The stage records of a fit (`ensembleStages`) are built from the fitted state, so they are there without any log. The classifier factories are typed as their own classifier estimator types.
- Added in omai-engine: typed observables for the estimators of `kernel-methods`, with nothing logged unless switched on. A query reports the kernel values with the rows the model keeps (`query/kernel`), what each of them adds (`query/support`) and their sum (`query/score`); kernel PLS adds the centred kernel, and the feature-map ridge what each feature adds (`query/contributions`).
- Added in omai-engine: typed observables for the support vector machines (`svm`). A query reports the kernel values with the support vectors (`query/kernel`), what each adds (`query/support`) and the decision values (`query/score`), for a classifier the pairs' votes and probabilities, and for the linear machines what each feature adds (`query/contributions`). `kernel-methods` exports `expansionSteps`, the steps of a query of a kernel expansion.
- Changed behaviour in omai-engine for the support vector machines: nothing is logged unless switched on (a kernel machine used to log `solver/dual` and `solver/gap`).
- Added in omai-engine: typed observables for the estimators of `covariance`, with nothing logged unless switched on. A query answers `mahalanobis` (for the elliptic envelope also `predicted` and `scores`) and reports the centred row (`query/centred`) and the part of the squared distance each feature accounts for (`query/contributions`). `learn` exports `OutlierAnswers`.
- Added in omai-engine: typed observables for the outlier detectors of `anomaly`, with nothing logged unless switched on. A query answers `predicted` and `scores` and reports what lies behind the score: the path length in each tree (`query/paths`), the neighbourhood with its densities or chaining distances, the tail terms of each feature, or the projection, reconstruction and the two statistics of the principal-component detector.
- Added in omai-engine: typed observables for the embeddings of `manifold`. A query answers `transformed` and reports the neighbourhood that places each row (`query/neighbours`, `query/distances`, `query/weights`); a self-organising map answers `predicted` and `transformed` and reports the distance to every node.
- Added in omai-engine: typed observables for the rule learners of `rules`, with nothing logged unless switched on. A query answers `predicted` and `proba` and reports which rules fire (`query/matches`), the one that decides (`query/rule`) and the class counts read (`query/counts`). The `rule/literal` record of CN2 and PRISM now holds the literals as one text joined by `AND` and the trail as a tensor.
- Added in omai-engine: typed observables for `crf` and `graphCrfEstimator`, with nothing logged unless switched on (`crf` used to record its solver's curves by default). `query` answers `predicted` and `marginals` for sequences or graphs and reports the marginals and log partition function of each, with the state scores and path score of `crf` and whether the inference of a graph was exact.
- Added in omai-engine: typed observables for the Gaussian-process estimators of `gp`, with nothing logged unless switched on. A query reports the kernel values with the training rows, relevance vectors or inducing points (`query/kernel`), what each row adds (`query/contributions`), the standard deviation (`query/std`), and for the classifier and the variational model the latent mean and variance (`query/score`, `query/variance`).
- Added in omai-engine: typed observables for the additive models of `gam`, with nothing logged unless switched on (an additive network is the exception: a fit still records its training curves, `train/loss` and `eval/`, so the `curves` record is in its exposition as before; `train/gradNorm` and `train/lr`, recorded by default before, are now channels to switch on, and switching channels on adds to the curves). A query reports what each term adds (`query/contributions`), the linear predictor (`query/score`), for `gam` its standard error (`query/std`) and for `additiveDistribution` the parameters (`query/parameters`). `learn` adds `observableTrainer`, the observable form of the trainer base, with `TRAINER_FIT` and its forms by kind; a trainer can now be timed.
- Added in omai-engine: typed observables for the four search estimators of `tune` (`gridSearchCv`, `randomizedSearchCv`, `halvingGridSearchCv`, `halvingRandomSearchCv`): a fit reports each candidate's mean score, spread and fold scores (and for halving its iteration and resource), and a query which candidate answers (`query/candidate`). The studies are still traced to the tracer a fit is given.
- Added in omai-engine: typed observables for `bocpdDetector`, `nonlinearFilter` and `particleFilter`, with nothing logged unless switched on (before, each logged its main paths by default). Every path of their contracts is a channel, one value per observation.
- Added in omai-engine: typed observables for `gaussianMixture` and `bayesianGaussianMixture`: a fit reports the likelihood or the bound, the parameters and the responsibilities of every step, and a query the log joint of each component (`query/logJoint`). `mixture` adds `variationalLogJoint`.
- Added in omai-engine: typed observables for `patchExtractor`: a query reports the corner of every patch (`query/corners`).
- Added in omai-engine: typed observables for `randomSurvivalForest`: a fit reports each tree's size, a query the leaf each row reaches in each tree and each tree's mortality (`query/leaves`, `query/members`). The fitted forest now also has `params` and `revive`, and the estimator `with`.
- Added in omai-engine: typed observables for the transformers of `learn/preprocessing`. A query answers `transformed` and reports what lies behind it: the centred, unclipped, uniform or power-transformed value of the scalers, the row norm, the category codes of the encoders, the bin, whether a value lies within a spline's knots, the missing entries and, for `knnImputer`, the donor rows. `iterativeImputer` has the fit channel `change`. They give a fitted value with `run`, `observed`, `query` and `withObservables`; no transform changes.
- Added in omai-engine: typed observables for `rfe`, `rfecv` (their elimination paths as fit channels, and `query/selected`, the columns the final model is asked about) and `sequentialFeatureSelector` (the fit channel `score`). Like the other converted estimators, a fit of `rfe` or `rfecv` with nothing switched on records none of them.
- Added in omai-engine: typed observables for `pipeline`, `makePipeline` (fit channels `step` and `output`; `query/outputs`, what each step makes of the rows), `transformedTargetRegressor`, `fixedThresholdClassifier`, `tunedThresholdClassifierCV` (`query/score`) and `calibratedClassifierCV` (`query/score` and `query/members`, each member's scores and calibrated probabilities). `observableComposite` builds the surface for an estimator made of others. A pipeline's tracer events are as before; with `logs` set it now also records `step` and `output` on its own run.
- Added in omai-engine: typed observables for the multiclass, multilabel and multi-output reductions and `mlKnn`. A fit reports the problems solved; a query reports what each binary model says (`query/problems`) and what is made of it (`query/votes`, `query/distances`, `query/combination`, `query/members`), or for `mlKnn` the neighbours and the label counts. Like the other converted estimators, a fit with nothing switched on records nothing.
- Added in omai-engine: typed observables for `discriminantAnalysis`, `kernelFisherDiscriminant`, `naiveBayes`, `treeAugmentedNaiveBayes`, `aode`, `nearestCentroid`, `prototypeClassifier`, `attributeClassifier`, `largeMarginNearestNeighbour` and `neighbourhoodComponentsAnalysis`. A query reports the score of each class and what it is made of (`query/contributions`, `query/distances`, `query/kernel`, `query/terms`, `query/attributes`). `attributeClassifier`'s `query` takes the classes to choose among.
- Fixed in omai-engine: `prototypeClassifier().with({ metric, scale })` and `attributeClassifier(...).with({ attributes, clip })` now apply to the answers; before, the answers kept the values the estimator was first made with.
- Added in omai-engine: typed observables for the network estimators of `learn`: `mlpClassifier`, `mlpRegressor`, `kanClassifier`, `kanRegressor`, `bayesByBackpropClassifier`, `bayesByBackpropRegressor`, `sequenceModelTrainer`, `progressiveKan` and `coTeaching`. A query reports what lies behind the answer: the raw output and the hidden activations (`query/activations`), the value on every edge of a KAN (`query/edges`), the spread over draws from a posterior (`query/predictive`), the hidden representation behind a sequence model's logits (`query/hidden`) and what `coTeaching`'s second model says (`query/peer`). The KAN and Bayesian fits can also report their penalties and bounds at every step. As for the other networks, a fit records only its loss and validation curves by default: `train/gradNorm` and `train/lr` are now switched on by name. `progressiveKan` records the curves it did before; `coTeaching`, like the other estimators on the iterative base, records nothing until a channel is switched on.
- Fixed in omai-engine: `nonlinearFilter` and `particleFilter` declared `filter/*` and `pf/*` but, with every path logged, wrote `solver/filter/*` and `solver/pf/*`. Each quantity now has the one path, `filter/*` or `pf/*`, written under that name with the role it declares; the `solver/filter/*` and `solver/pf/*` paths are gone. The same holds for any estimator on the iterative base that names one of its solver's quantities as its own.
- Added in omai-engine: typed observables for the semi-supervised estimators `selfTraining`, `coTraining`, `triTraining`, `labelPropagation`, `labelSpreading`, `laplacianRlsClassifier`, `laplacianRlsRegressor` and `s3vm`. A fit reports its rounds; a query reports what lies behind the answer (`query/confidence`, the two views, the three votes, the graph weights, the kernel and the value of the expansion). Like the other converted estimators, a fit with nothing switched on records nothing.
- Added in omai-engine: typed observables for the models over weak labels `dawidSkene`, `labelModel`, `puClassifier`, `elkanNoto`, `labelProportionClassifier` and `multipleInstanceSvm`. A fit reports its steps; a query reports what lies behind the answer (what each source or feature adds to each class, the score, the base model's value). Like the other converted estimators, a fit with nothing switched on records nothing.
- Added in omai-engine: typed observables for the inference methods of `probprog`: the kernel methods (`rwmMethod`, `malaMethod`, `barkerMethod`, `hmcMethod`, `sliceMethod`, `ellipticalSliceMethod`, `sgldMethod`, `sghmcMethod`, `mclmcMethod`, `aiesMethod`, `ensembleSliceMethod`, `cheesMethod`, `temperingMethod`, `nutsMethod`), `gibbsMethod`, `hybridMethod`, `emMethod`, the importance, sequential Monte Carlo, particle MCMC, ABC, nested sampling, evidence and exact methods, message passing (`epSpecMethod`, `vmpSpecMethod`, `bpSpecMethod`), `epGridMethod`, `epMultiStartMethod` and the variational methods (`sviMethod` and the other `svi*` methods, `deterministicSviMethod`, `boostedSviMethod`, `svgdMethod`, `pathfinderMethod`, `laplaceMethod`), `sbcMethod`, and `bayesianGamMethod`, which lists the channels of the kind it wraps. `method.channels.fit` lists what a run can report, `method.withObservables({ fit })` records the chosen channels beside the method's defaults, and `method.observed(run)` reads them back with their types. A method records by default what it did before. `observableMethod` adds the same to any `Method`. A channel may hold a plain list (`valueTypes.list`), a tensor of any shape, a value under each of several names (`valueTypes.map`, read from a pattern path such as `gibbs/value/*`) or plain data (`valueTypes.json`).
- Changed in omai-engine (types only, breaking) for the inference methods: their return types are observable methods (`EpSpecMethod`, `VmpSpecMethod`, `VariationalMethod`, `OneShotMethod` and the like), `bayesianGamMethod` returns `ObservableKindMethod`, and a list that mixes methods of different paths is typed as `AnyInferenceMethod[]`, since the specific types no longer cast to one `InferenceMethod` directly.
- Fixed in omai-engine: `ensembleSliceMethod` declared `ensemble/scale` as a number but wrote one value per ensemble, so the tape held a metric whose value was an array. It is now a tensor `[chains]`, under the same path.
- Changed in omai-engine (types only, breaking) for the estimators of the fourteen domains above: they are typed as observable estimators, not `IterativeEstimator` or `Estimator`, and `logs` on the iterative ones names only their paths. Code that passes one on with its paths left open, or builds one by hand, is updated. No answer changes.
- Added in omai-engine: typed, opt-in observables (`docs/observability/channels.md`). `withObservables({ fit, predict })` switches named channels on; `model.observed` and `query(x)` give them with their types; `estimator.channels.fit` and `.predict` list them by name, `FitKey<typeof estimator>` and `PredictKey<typeof estimator>` are their names as types, and `logs` on these estimators names only their paths. `query(x)` also gives every answer (`predicted`, `proba`) computed once. Converted: the k-nearest and radius neighbour learners and the CART and extra trees, with `tree/search` (the score of every cut at every node) among the tree's. An `Algorithm` can report once as a run ends (`conclude`).
- Changed behaviour in omai-engine for those estimators: a fit or session with nothing switched on logs none of their channels (it used to log `solver/rows`, or `tree/split`, `tree/leaves`, `tree/impurity` and the training score); switch them on with `withObservables`, or pass `logs`. `neighbours(x)` returns tensors (`{ indices, distances }`, with `offsets` for the radius learners) where it returned one `{ indices, distances }` of plain arrays per query, and a tree's `decisionPath(x)` returns `{ offsets, nodes }` where it returned a list per row.
- Added in omai-engine: the `end` event of a run says why it ended (`reason`, optional; tapes recorded earlier have none), with the stop test's value and tolerance in the summary as `stopValue` and `stopTolerance`. An `Algorithm` supplies it with `reason(state, t, status)` (a string or a `StopReason`; `toleranceStop` words one), a hook's `stop(reason)` reaches it, and the runner words a run that ran out of budget and one that diverged. The minimisers, line searches, LP, QP and conic solvers, pursuits and online learners give one, and the run event's `config` for the minimiser family holds the tolerances in force.
- Added in omai-engine: a scalar metric can declare a `quantity` (`MetricQuantity`: `objective`, `stationarity`, `step`, `change`, `evaluations`, `evidence`), and `metricsOfQuantity(schema | run event | trace, quantity)` finds the metrics that carry it whatever the method calls them. About 170 metrics in optim, linear, learn and nn are tagged; nothing was renamed.
- Changed behaviour in omai-engine: a smooth solver whose line search can go no further ends `converged` when its gradient is within `gradTol` times the larger of 1 and the starting gradient, `stopped` when it moved but is outside that, and `failed` only when it never moved (it used to end `failed`). Where it stops and the weights do not change. Conjugate gradient takes a shorter first step on unscaled features.
- Changed behaviour in omai-engine: runs that could not do their job no longer end `converged`: nested sampling with no likelihood anywhere, a step-size search at the floating-point limit, a BiCGSTAB breakdown and a factor of no mass end `failed`; NGBoost ends `stopped` when its line search fails and keeps no empty round; penalty selection leaves out a penalty the graphical lasso cannot fit; ABC-SMC ends `stopped` at its simulation cap.
- Changed behaviour in omai-engine: `stl` and `mstl` throw on a series with a gap, naming where it is.
- Fixed in omai-engine: one lost MCMC chain ended all chains; a forbidden action (a payoff of -Infinity) ended fictitious play, best responses, PSRO and CFR; power and sparse PCA of constant data returned too few components; SLIC stopped at a pixel that was not finite; min-sum LDPC decoding was wrong with certain bits; infinite weights filled edit and dynamic-programming tables with `NaN`; tabular IQL stopped on a reward of -Infinity; CLARA and PAM could not handle infinite distances between components; replicator dynamics returned too few rows after blowing up; LOF, COF and kNN ended `diverged` on one huge row; the state-space filter's posterior and session gave two statuses; long lists overflowed the call stack. `claraAlgorithm` gains `samples` (default 5).
- Added in omai-engine: `checkObservables` and the case builders (`solverCase`, `trainerCase`, `estimatorCase`, `onlineCase`, `bayesianCase`, `methodCase`, `contractCase`, `pathCase`, `failureFixture`), a conformance check of a method's tape (declared against emitted, metadata, a quantity for solvers, an end reason, no cost when unwatched, failure fixtures, no two events of a path at one step). `divergedIfNotFinite` is the `done` verdict for a non-finite loss. The audit is in `docs/observability/`.
- Fixed in omai-engine: a run whose loss turned NaN or infinite ended `completed` in the GAN, critic, CycleGAN, meta-learning, truncated BPTT, neural-process, PGD, Carlini-Wagner, Square, DeepFool and SWAG loops and in `sgdAlgorithm`, `dpSgdAlgorithm` and `mcDropoutAlgorithm`; it now ends `diverged`. `gptqAlgorithm` and `awqAlgorithm` throw on non-finite weights or inputs.
- Fixed in omai-engine: `gradientPenalty` had a NaN gradient with respect to the critic wherever the critic's input gradient is zero; `new Identity()` type-checks; the sessions of `laplacianRlsRegressor` (unlabelled targets with the decision-surface probe), `elkanNoto` (step 0) and `biasVarianceAlgorithm` (traced) no longer throw.
- Added in omai-engine and omai-render: a model-run series (`ModelRunSeries`) carries the `quantity` its metric is tagged with, and `modelRunFromTape` admits any metric tagged objective, stationarity, change or evidence; `modelRunConvergence` draws one panel per quantity (objective, stationarity, change, evidence; the six old names remain the fallback for tapes without tags), so a run whose objective is called `loss`, `cost` or `deviance` shows its curve. `runTable` adds a `reason` column when a run has one, `endReasonOf(run)` reads it, and `SessionPlayer` shows it beside the status once the run has ended.
- Added in omai-engine: a run whose `init`, step, observation or `done` throws ends its tape `failed` with the error's message as the reason, in `runAlgorithm` and in a session, and the error is thrown on unchanged (the tape used to stop with no `end` event; with no tracer nothing changes). A non-finite state ends `diverged` in the flow base (and `kuramoto`, the three-body problem, MRAC), n-body, RLS, the light ray, finite elements, the PID loop, both particle filters, PELT and binary segmentation, and `pelt` and `binarySegmentation` throw `OmaiError('value')` on a series with a NaN or infinite value. The flow base, n-body, RLS, finite volume, the light ray and `solveIvp` (its own message, also when failed) say why they ended. A new `simulation` kind of observable case covers systems that run forward with no objective.
- Fixed in omai-engine: the singular values and vectors of Golub-Kahan (`svdvals` with `method: 'golub-kahan'`, and so `norm(x, 2)` of a matrix and `lipschitzNormalise`) were NaN for a matrix with a subnormal entry beside ordinary ones; they are the same bits as before at ordinary scale.
- Changed results to note: `fit` labels everything a step records with the step after it (its per-layer `gradNorm/<path>`, `paramNorm/<path>`, `lr` and activations, and what callbacks log inside the step such as `grad_norm/<path>`, were one step early against `loss` and `gradNorm`), and writes `params.<path>` once per step.
- Changed in omai-engine (types only): the element type of `tensor`, `zeros`, `ones`, `full`, `arange`, `linspace`, `logspace`, `geomspace`, `eye`, `tri`, `meshgrid` and `indices` comes from the `dtype` option or the default, and is no longer inferred from where the result goes. `const i: Tensor<'int32'> = tensor([0.5])` compiled and held float64; it is now a compile error.
- Changed results to note: a dynamics run that can only end by its own count (simulations, filters, rollouts, changepoint detection) ends `completed` with a reason, not `converged`. `converged` is kept for a stop test that fired.
- Fixed in omai-engine: `kernelKMeans`, `meanShift`, `probabilisticPca` and both explainable boosting estimators threw at their default hyperparameters; a `probabilisticPca` session threw.
- Fixed in omai-engine: cluster and decomposition runs whose state left the finite numbers ended `completed` or `converged`, and Bayesian online changepoint detection did with a non-finite evidence; they end `diverged`. Cluster and decomposition runs that end by their own rule say why.
- Fixed in omai-render: the `$…$` of labels expands TeX macros, the shared registry (`\xvec`, `\reals`, `\expect`, ...) and those of an enclosing `MathProvider`, as `Tex` does (it showed them as raw TeX). Outside React, `mathRuns`, `plainText`, `mathSpans` and `mathTspans` take extra macros, as do `typesetOption`, `typesetSvg`, `chartToSvg` and `sceneToSvg` (`macros`).
- Fixed in omai-render: a `Select` showed a Greek or capital subscript as `γ_I`, since a native list draws plain text only; with such labels it now opens the library's own list (`appearance="native"` keeps the native one). New: `writesPlainly`.
- Fixed in omai-render: the text of a `SceneView` typesets `$…$` as `sceneToSvg` does.
- Fixed in omai-render: `|` in `$…$` drew as a short stroke in fonts such as Geist (it was written as the 'divides' sign); `\abs{x}` and `\lvert x\rvert` were spaced like a relation; `\not=` was not spaced.
- Fixed in omai-render: a chart reserved rows for a legend that ECharts draws on fewer (untitled legends measured TeX as written and too wide), taking height from the plot.
- Changed behaviour in omai-engine, `optim` and `linear`: a run whose state is not finite ends `diverged`, where it ended `converged` or `completed` (the solver slot, the pursuits and coordinate-descent lasso, K-SVD, MOD and online dictionary learning, total variation, Chambolle-Pock, differential evolution, the minimiser, box QP, Brent and golden section, the free-support barycentre, consensus ADMM, group lasso, IRLS, subset selection, LMS, LTS, the S, MM and M estimators, Theil-Sen, Huber, GLSAR, FGLS, SUR, evidence maximisation and ARD). `glsarAlgorithm` ends `completed` when `maxIter` is reached, where it said `converged` beside a result of `converged: false`. `emdAlgorithm` refuses a cost that is not finite (it looped until memory ran out). Ends that stopped on a test now say which, and by how much.
- Added in omai-engine: the `converged` ends that had no reason say which test fired (Poisson, shooting, the boundary-value solver, Pontryagin, pole placement, H-infinity bisection, Kepler, the epidemic and IFS simulations, interior-point QP and convolutional dictionary learning).
- Added in omai-engine: a one-call fit of `linear` or `decomposition` given a tracer leaves a `<name>/fit` run with its end when it records nothing else; `glmPath`, `cvGlmPath` and `larsPath` take `tracer`, `policy` and `parent` and record one step per point of the path; `traceFit` and `traceGrid` in `trace` are the two helpers.
- Added in omai-engine, `cluster` and `decomposition`: the value each stop test reads, and the missing objectives, are on the tape (on typed estimators as opt-in channels): `moved` (rows that changed cluster) for kernel and COP k-means, `improvement` for PAM, `shift` for mean shift, `netSimilarity` and `change` for affinity propagation, `inertia` and `shift` for spectral biclustering, `change` for NMF, LDA and factor analysis, `negentropy` and (deflation) `rounds` for FastICA, `rounds` and `change` for power-iteration PCA. `kmeansElbow`, `gapStatistic`, `stabilityIndex` and `clusterwiseStability` take `tracer`, `policy` and `parent` (`kmeansElbow` as a fifth argument) and record one step per point.
- Changed behaviour in omai-engine, `cluster` and `decomposition`: HDBSCAN ends `completed` where it said `converged` (its phases are a fixed pipeline, nothing is tested); affinity propagation on similarities that overflow and BIRCH on sums of squares that do end `diverged`; PAM given only infinite costs still picks its medoids. A series has no value where there is none, where it had a `-1`: `moved` of the Lloyd family and `shift` of fuzzy c-means before the first step, `reachability` of OPTICS at a point with none, `condense/lambda` of HDBSCAN at a zero distance, `distance` of the bistochastic scaling and `hChange` of mini-batch NMF at the first step. The deflationary FastICA schema declares its unmixing matrix `[j, k]`, the rows found so far.
- Added in omai-engine, `dynamics`: `flowAlgorithm` with no `observe` records the time `t` and the state `y`; iLQR and the Kalman EM log `change`, the value their stop tests read; the integrators, PDE steppers, filters and controllers declare in their schema the contract paths they log, and every tensor a shape (`withContract` in `trace` builds such a schema); four events are described; `poissonAlgorithm`, `heatAlgorithm`, `symplecticAlgorithm`, `orbitAlgorithm` and `continuationAlgorithm` are in the agent index.
- Changed behaviour in omai-engine, `dynamics`: `kalmanFilterAlgorithm`, `symplecticAlgorithm`, `orbitAlgorithm` and `continuationAlgorithm` end `completed` after their own number of steps, where a larger budget ran them on (the filter predicting past its last observation). The Kalman filter and the symplectic integrator end `diverged` on a state that is not finite, so `symplecticIntegrate` and `kalmanFilter` return what they had up to there; so do iLQR (on its cost) and the Kalman EM (on its log likelihood). `bodies/positions` and `bodies/momenta` are logged `[n, dim]` and `place/poles` `[poles, 2]`, as their contracts declared, where they were flat. `nis` and the EM's `logLikelihood` have no value where there is none (they were 0, NaN and -Infinity).
- Added in omai-engine, stop values and objectives: `objective` for `tv2dAlgorithm`, GLSAR, FGLS, SUR and the robust M and MM estimators; `optimality` for the simplex method and `emdAlgorithm`; `direction` for the QP active set; `change` for SGD regression; `evidence/change` for evidence maximisation. The estimators have them as typed channels (`solver/objective`, `solver/change`), off unless switched on. `robustRho` is the loss behind `robustWeight`, and `bracketContract` holds only what `bracketAlgorithm` logs.
- Changed in omai-engine, what `optim` and `linear` declare: metrics carry their quantity and direction and tensors their shape; derivative-free and splitting methods no longer declare a gradient they never have; the minimiser declares one `params` and `grad` tensor per leaf.
- Added in omai-engine, `nn`: every layer's output is a tap, so `fit` records and `activationLogger` reads the activations of any model (`Module.tapNames()` lists them, `tapOutput` taps one, `tapContext` takes `{ outputs: true }`), and `activationLogger` can report the share of exact zeros (`zeros`, `activation_zeros/<tap>`). A new `updateLogger` logs the size of each parameter update, its ratio to the parameter and whether the gradient was clipped (`updateNorm/…`, `updateRatio/…`, `clipped`). A callback says what it writes with `declares`. GPTQ logs `quant/loss`, the damped squared output error of the columns quantised so far, and both Hopfield recalls `recall/change`. `esnFit` and `lastLayerLaplace` take `tracer`, `policy` and `parent`. `fitAlgorithm` and `beamSearchAlgorithm` are in the agent index.
- Changed in omai-engine, what `nn` declares: `fit` names every parameter's norm, gradient and tensor with its shape, the hand-written training loops, attacks, decoders, smoothing, ring attention, pruning and quantisation declare a schema, and a declared tensor shape may end in `'...'` for any further axes. Metrics only some settings write (GAN penalties, CycleGAN identity losses, the RBM's gap and partition function) are declared only then.
- Changed behaviour in omai-engine, `nn`: a run whose state is not finite ends `diverged`, where it ended `completed` or `converged` (iterative magnitude pruning, ring attention, contrastive divergence, both Hopfield recalls, greedy and sampled decoding and beam search on a NaN log-probability); `smoothingAlgorithm` throws `OmaiError('value')` when the model gives a NaN at the input, where it certified a class. Every `nn` loop says why it ended. Contrastive divergence has no `reconstructionError` or `freeEnergy` at step 0, where it had NaN, and meta-learning logs `meta/epsilon` for Reptile only, where it logged NaN for the others.
- Fixed in omai-engine, runs that wrongly ended `diverged` or stopped early: an infinity that means something (a forbidden action or pair, a hard constraint, a reward, score or bound without limit) no longer ends a run in tree search, rollout planning, policy evaluation and training, point-based value iteration, fitted Q, the bandits, self-play, DAgger, iterated elimination, multiplicative weights, sampled Shapley and SAGE, permutation importance, data Shapley, anchors, FACE, growing spheres, the contrastive searches, soft-NMS, region growing, Hough peaks, edit-distance tables, affinity propagation, the dual coordinate-descent SVMs at `C = Infinity` and hinge-loss MRF inference. A beam search goes on past one NaN score, a stepped attack past one lost input, the diffusion sampler past one lost sample and a multiclass linear SVM past one failed line search. `linearSvc` and `linearSvr` report `converged: false` when one of their problems diverged, and `hingeMrfObjective` gives a satisfied hard constraint 0, where it gave NaN. The same holds for the lasso, group, multi-task, Huber and graphical lasso at an infinite penalty, Hopfield recall at a very large or zero `beta`, ring attention with a key of -Infinity, and `sbcMethod` when a fit fails on some datasets.
- Added in omai-engine: typed channel tables for the plain algorithms (708 of them, beside the algorithm, used with `observedRun`), so a wrong channel name does not compile. No algorithm computes or records anything different. Some `message-passing` return types named `mp/...` paths the engine does not write and now name what it does.
- Changed behaviour in omai-engine, `timeseries`: `stl`, `mstl` and their algorithms throw `OmaiError('value')` on a series with a value that is not finite, naming it, where they returned components full of NaN.
- Changed in omai-engine (breaking): typed channels are required of every model. An `Estimator` has `channels` and `withObservables`; one made with `defineEstimator` or `defineExplainedEstimator` declares `channels: NOTHING_TO_OBSERVE`, and one with something to report uses `observableEstimator`, `observableExplained`, `observable` or `observableTrainer`. `iterative` and `defineTrainer` are no longer exported. `defineInferenceMethod` takes its table of channels as the second argument. Wrappers keep the channel types of the models they fit, and a model without channels is not accepted by one.
- Changed in omai-engine (breaking): `preferenceRewardModel` is an estimator that fits `{ x: differences, y: preferred }`, and its `prior()` is now `preferencePrior(dimension)`.
- Added in omai-engine: the estimators `dynamicsEnsemble`, `tylerScatterEstimator`, `mEstimatorScatterEstimator`, `node2vec`, `hyperbolicEmbedding`, `echoStateNetwork`, `lastLayerLaplaceEstimator`, `nceEstimator` and `rankingNceEstimator`, with typed channels. The plain functions beside them are unchanged.
- Changed in omai-engine (breaking): a value has one name on the tape, its contract path. Where a method logged a contract path and repeated the value under an `observe` name (PDE solvers, the PID, relay and MPC loops, the Kalman and particle filters, sampler warm-ups, the step beam, the fairness reductions, attacks, certification, pruning, ring attention, the player algorithms, meta-learning, neural processes, convolutional dictionaries, evidence maximisation), the second name and its channel are gone. A series under a contract path starts at step 1, and the end event's summary does not repeat these values.
- Changed in omai-engine (breaking): the logging callbacks write `gradNorm/<parameter>` and `paramNorm/<parameter>` (they wrote `grad_norm/` and `param_norm/`); the global gradient norm is `fit`'s own `gradNorm`, so `grad_norm/total` is gone, and `gradNormLogger` takes only `every`. Where one name was written as two kinds, each now has its own: `lastBeta`, `stratumRound`, `depthLimit`, `workingSetChange`, `currentValue` (the annealings and basin hopping wrote `current`), `stepOutcome`, `stepKind`, `backup`, `emittedReachability`, `rejectedAttempt` and `stepFitted`.
- Added in omai-engine: `MetricQuantity` gains `gap`, `residual`, `invariant` and `progress`; the LP, conic, MILP and graphical lasso gaps are tagged `gap` where they were `stationarity`.
- Added in omai-engine: typed channels for plain growers (`observedRun`, `tree/search` included), training runs (`fitChannels`; a logging callback carries its own), slotted models (`slotChannels`), studies (`sweepChannels`), and families of paths (`params.*`). A wrapper's model reads as the given type on its hyperparameters.
- Changed in omai-engine (breaking): `slotAlgorithm` and `slotted` take `channels` where they took `schema`. A session of a study records a knob listed in `configs` as a plain run does.
- Changed in omai-engine (types): what `observe` reports is checked against the channel table. A flag written at each step is declared `FlagSteps` (`stepChannels.flag`) and reads back as a boolean tensor.
- Fixed in omai-engine: the pursuit `select` channel read back as an empty series; it is now a metric where it was a message.
- Changed behaviour in omai-engine: a search passes over a candidate whose value is `NaN` (a search for a goal ranks it last), counts it in `tally` (`{ succeeded, nan }`), says so in the end reason and ends `diverged` only when no candidate gave a number. This holds for the local, evolutionary, novelty, quality-diversity, swarm, beam, refinement, tree, rollout, CEM, MPPI and decoding searches, the global minimisers, studies, TPE and Bayesian optimisation (the last two used to throw). `Algorithm` gains `tally`.
- Changed behaviour in omai-engine: a run that ends on a count says `completed` and one that passed a test says `converged`, across linear, information, logic, tune, pgm, graph, stochastic, sampling, agents, rl, games, causal, covariance, embedding, ensembles, explain, kernel-methods, graphics, rules, signal, stats, text, trees, vision and worlds. NEAT ends `converged` at its target, and simulated annealing ends `completed`, not `stopped`, when its schedule runs out. In probprog, the posteriors of tempered SMC (`temperedSmc`, `temperedSmcMethod`) and of the stepping-stone and thermodynamic-integration methods say `completed` at temperature 1, as their runs now do.
- Changed behaviour in omai-engine: a stop on a stall ends `converged` only when no component of the gradient above the tolerance is still far from flat (`linearSvc` on features scaled by 1e6 now ends `stopped`). A randomised search fits each candidate with the solver it drew, where it used to drop it, and a dotted name that no step takes throws, in the searches and in `validationCurve`.
- Changed behaviour in omai-engine: these now throw on settings that made a run hang or answer with nothing: `gridReduction` with a single group; `cheesKernel` with an infinite trajectory length; `ensembleSliceKernel` with an infinite scale; the adaptation algorithms with a target acceptance outside (0, 1); the resampling tests and their batches with a count that is zero, negative or not finite (an infinite `nResamples` of `permutationTest` still asks for the exact test); `lilliefors`, `simulatePower`, `switchbackAnalysis`, `distanceCorrelation` and `bayesianAbTest` with a count that is not a positive integer; `ransac` with a `stopProbability` outside [0, 1].
- Fixed in omai-engine: L-BFGS could end before its first step on parameters far from unit scale; Newton ended `stopped` where the objective could not show its decrease; EGARCH now converges on healthy series; the mixed model converges where a variance is zero; `fit` of a network whose training diverged threw from its loss curve; a wrapper over a diverged base estimator ended `converged` or `completed`; a CRF with a tag no transition reaches had a `NaN` gradient; the spaces of `targetEncoder`, `linearModel`, the GLM solvers and `sparseCoder` now hold their defaults; Laplace and deterministic ADVI say why they ended above the gradient tolerance.
- Added in omai-engine: rejection ABC, importance, conjugate and Gaussian inference record their runs; `conjugateInference` takes the trace target as a fourth argument.
- Added in omai-engine: typed, opt-in learn and act channels for agents (`observableAgent`; 78 of the 81 agents of the index). `trainAgent`, `runBandit` and `selfPlay` give them back as `observed`, `agent.query` says what lies behind one action, and `PlanResult` gains `returns`. With nothing switched on, actions, states and tapes are unchanged.
- Added in omai-engine, from the join of 22 branches (traces, bases, networks, tables, series, text, graphs, planning, Bayes checking, survival, recommenders, generators and reference fixtures). What a person can now do, by area; the changes in behaviour follow in their own list.
  - Runs and the tape. A run event carries the seed and the key the run drew from, and a data card (the shape, columns and targets of what it was given). `fork(t, { seed, config, logs, inner, edit })` takes one set of options on every session (`SessionForkOptions` is `ForkOptions`); `edit` changes the state a fork starts from. `zoom(session, from, to)` re-runs a window of a session with everything recorded, and `firstDifference` finds the step and path where two traces part. A tape holding NaN or an infinity is saved and read back, a run that drops events past its budget says how many, and a message channel without a contract is recorded as one. Runs inside runs keep their record: sessions of estimators and agents take `inner`, `race` logs the observations of each variant, and readers take the outer run.
  - Estimator and trainer sessions. Estimators that iterate in one call run as sessions (`learn/stepped.ts`: the Tyler and M-estimator scatters, node2vec, hyperbolic embedding, sequential and stability feature selection, the iterative imputer, the zero-shot attribute classifier, the survival forest, noise-contrastive estimation and the policy tree), every one-call fit leaves an end status on a traced tape, and a composite fit (`columnTransformer`, `featureUnion`, `transformedTargetRegressor`) is one root run. A trainer records at the sites asked for by name, the model at step t of a session answers with `observed`, and a session can be stopped. A trainer query answers `transformed` for the autoencoders, VAEs, VQ-VAEs, conditional VAEs, SimCLR and BYOL.
  - What a run says about itself. The ELBO site by site, the repairs and the evidence by factor in message passing, why a NUTS tree stopped and where it diverged, forward-backward and Viterbi position by position, the Baum-Welch state posteriors, the Kalman filter's moments and gain and the smoother's backward steps, solver state in search, games and rl (root visits and values, populations, MAP-Elites cells, the current CFR policy, alpha vectors, CSP domains), why a logic answer is no (CDCL reasons and core, `Derivation.cut`), the observation and action of each agent step (`agentSession`), and a scene for each of the 62 environments. The states a fit used to compute and drop are channels in DBSCAN, OPTICS, affinity propagation, t-SNE, UMAP, the kernel SVMs and the robust scatters.
  - Networks. Layers by name (`NamedSequential`, `namedModules`, `layerActivations`); image networks (`leNet`, `vgg`, `resNet`, `visionTransformer`, `gMlp`, `uNet`, the `imageNetworks` table) and `imageClassifier`; `HyperNetwork`, `activationPatterns` and `linearRegions`; taps in recurrent and graph layers and the gradient by position; `locateNonFinite` and `divergenceLocator` for where a training first goes non-finite; per-row loss, gradient noise and sharpness of a training on request; `learningRateRangeTest`; the noise-level loss of diffusion and the mode coverage of a GAN; `neuralOdeClassifier`, `lowRankFit` (LoRA, PiSSA), score distillation, and a physics-informed network on PDE problems (`physicsInformedNetwork`).
  - Learning with few or no labels. SimCLR, BYOL and SimSiam encoders with views of rows and pictures; semi-supervised networks (pseudo-labels, mean teacher, FixMatch, VAT, entropy minimisation); metric learning (miners, proxy losses, `metricEncoder`), `fewShotNetwork`, `dualEncoder` over frozen towers and `contrastiveDualEncoder` (CLIP and SigLIP); `autoencoder`, `variationalAutoencoder`, `vectorQuantisedAutoencoder` and `conditionalVariationalAutoencoder`; federated averaging and FedProx, continual learning (EWC, rehearsal), `gcnClassifier`, `dirichletProcessMixture`, self-paced learning, cluster-then-label, the semi-supervised mixture, mean-map classifiers and relevant component analysis.
  - Tables and linear models. Weight-of-evidence, leave-one-out and quantile encoders, date parts and cyclical features; monotone and interaction constraints and categorical features in boosting; residuals, leverage and Cook's distance of a linear fit as channels; `readTable`; an imputer that takes a regressor of a column; `coordinateDescent` as a mode of `glmSolvers`; forward stagewise regression, adjacent-category ordinal models, rCCA, expectile GAMs and the P-spline one-call fit.
  - Trees and explanations. What each feature adds to one row of a tree, forest or boosted ensemble (`query/contributions`, `query/baseline`; tree SHAP now in `trees/shap.ts`), the gaps to flip a tree path, a tree's leaf neighbours, `refitTree` and `refitForest` to refresh leaves from new rows, BART, Grad-CAM++ and class activation maps.
  - Time series. The backtest as an observable, structural, decomposable, Theta, Croston, Markov-switching and ETS and ARIMA forecasters (`autoArima`, `autoEts`), `lagForecaster`, soft-DTW, DBA, DTW neighbours and k-means, ROCKET, and line decimation (`lttb`).
  - Anomalies and data. Deep SVDD, an autoencoder-score detector, half-space trees, detectors on forecast residuals, the matrix profile and change points, a kernel-density detector, and `compareDetectors`; the `dataCheck` report of leaks, drift, label errors, near duplicates, gaps, outliers and imbalance; augmentation (`withJitter` with `sd` and `columns`, `withRandomAffine`, `withRandAugment`, `augmentImage`, `withTrivialAugment`, boxes and masks that move with the picture), `letterbox`, stitching, resampling and the zone plate.
  - Graphs and clusters. `graphClassifier` and `graphRegressor` with the poolings, graph and variational graph autoencoders, a neighbourhood link predictor, folklore 2-WL and subgraph WL, random-walk visit counts; oblique rotations, k-prototypes and k-modes, consensus clustering, mixture discriminant analysis, sparse subspace clustering, OPTICS xi extraction and deep embedded clustering.
  - Text. Word taggers (part of speech and named entities, with HMM and CRF) and a tagged English corpus, IBM Models 1 and 2 with `wordAligner` and the alignment error rate, `preferencePolicy` (DPO, GRPO) and `replyPreferences`.
  - Planning, agents and tuning. RRT, RRT*, PRM, Theta*, D* Lite, LRTA* and AND-OR search; maskable and recurrent PPO with the T-maze; the Gittins index (`gittinsIndex`, `gittinsBernoulli`); forest, constrained, multi-fidelity (`multiFidelityGp`) and batch Bayesian optimisation; population-based training and BOHB; `fanovaTable`, `portfolio` and power-law fits; the LQG loop.
  - Bayes checking. `neuralPosterior` for simulation-based inference with its calibration checks, LOO-PIT, leave-future-out, Bayesian R2, `powerScaleSensitivity`; 43 new distributions and the multivariate t by ECME; exact-answer checks of every inference kind.
  - Survival, causal and graphical models. Late entry, start-stop rows and Cox regression as an estimator; exact policy trees and checks of effect estimates on held-out data; the textbook Bayesian networks, BIF files and structure learning measured against the truth.
  - Recommenders and science. User kNN, EASE, SLIM, SVD++ and LightGCN recommenders; the Hodgkin-Huxley, Izhikevich, FitzHugh-Nagumo and leaky integrate-and-fire neuron models; total correlation, dual total correlation, O-information, variation of information and partial information decomposition.
  - Generators. Tuning surfaces, `syntheticEcg`, series with gaps and delayed pairs, classification tasks, number sets and shape clouds, molecule graphs and count fingerprints, stroke glyphs, `cocktailParty`, `nestedClusters`, `fontVectors`, `renderShapes`, `noisyDigits`, `arRegimes`, `motifSeries`, `quantileModelOutputs`, graph generators, and the modifiers `withLinearTransform`, `withInputJitter` and `withFeatureDropout`.
  - Reference fixtures. About 100 more estimators are checked against scikit-learn, scipy, statsmodels, stumpy, ruptures, filterpy, hmmlearn, gpytorch and the papers' recursions: svm, kernel-methods, decomposition, cluster, gam, manifold (six of nine), covariance, timeseries, anomaly, gp, mixture and survival. Three HDBSCAN results differ from scikit-learn's and are listed in `oracle/cases/cluster/hdbscan.py`.
- Behaviour changes in the join (omai-engine), by branch.
  - Traces. A run event has a `seed` and a `key`; a run id ends in `session.seed`. A reader called without a `runId` returns only the outer run when runs are nested. A fork whose seed is not the session's own root key branches over what the session built (so a fork of a trainer on another seed has another run id and seed, and the same weights, because its batch keys come from `make`). `seek` starts from the outer run's checkpoints.
  - Bases and trainers. A trainer that steps by epoch logs its per-site records once per step, as the mean of the minibatches. `layer/<i>` numbers the whole module tree, so a model's layers and their paths shift (the `gam-neural` example declares `layer/1`).
  - Inside. `RtsSmootherState` no longer holds the means, covariances and gains; `diagnoseGuide` and `diagnoseFit` give the site terms only with `bySite`; a CDCL run that stopped on its conflict budget writes no core.
  - Tables. A named smooth solver with an L1 penalty is refused, and the message names L-BFGS (OWL-QN) and coordinate descent; the solver asked for in `linear` is the one that runs (an unknown name is refused). The bin edges, the missing-value rule and the leaf percentile of histogram gradient boosting follow scikit-learn, so its predictions differ from earlier versions. `coordinateDescent` runs in `glmSolvers`, where it used to resolve to `irls`.
  - Losses. The regression, margin, cross-entropy, focal and KL losses refuse arguments of different shapes where they used to broadcast (a single number is still allowed).
  - Requests. `Barycentric.derivative`; `GaussianMixtureSpec` accepts tensors; `binomTest`, `signTest`, `mcnemar` and `fisherExact` return an `ExactTestResult`; `pseudoBmaPlusWeights` returns the elpd; `rotateLoadings` moved to `decomposition/rotation.ts` (the import path is the same); the states and inputs of the sparse subspace, mixture discriminant, semi-supervised mixture, k-prototypes, self-paced, stagewise and oblique methods are tensors.
  - Classic models. `treeShap` moved to `trees/shap.ts` (`explain` re-exports it); a composite fit under a tracer is one root run, not several.
  - Series, anomaly and data. `scalarKalmanFilter`, `softAlign` and `softDtwGradients` take tensors and return them, and the series inputs of `autoArima`, `autoEts`, `arimaDifferences` and the intermittent and Markov-switching functions take tensors; `kalmanFilterAlgorithm` records the covariance, prediction, innovation and gain and `rtsSmoother` runs `rtsSmootherAlgorithm`; the near-copy search of `dataCheck` leaves out a column the other split lacks; `miscalibratedPredictions` can give logits; `betaNegativeBinomial.cdf` is computed by quadrature (it used to sum to `x` and never ended at infinity).
  - Integration. The autoencoder family answers `transformed` in a query. Where two branches built the same thing, one kept its name and the other moved: the two-tower contrastive trainer is `learn/contrastive-dual-encoder.ts` (`contrastiveDualEncoder`, `contrastiveDualEncoderAlgorithm`; `dualEncoder` is the projection heads over frozen towers), the PDE network is `learn/physics-informed-network.ts` (`physicsInformedNetwork`; `physicsInformedOscillator` stays in `physics-informed.ts`), the picture augmentations of the requests are `withMovedAffine`, `withMovedRandAugment` and `augmentMovedImage` (`withRandomAffine`, `withRandAugment` and `augmentImage` are the data-check branch's), and `agents/gittins.ts` holds the one Gittins index the agents use (`rl/gittins.ts` has a second, redundant one).
  - After the join. A composite fit (`columnTransformer`, `featureUnion`, `transformedTargetRegressor`) ends its run `completed` with a reason (`traceCall` takes a `reason` option); `weightOfEvidenceEncoder`, `leaveOneOutEncoder`, `quantileEncoder`, `datePartsEncoder` and `cyclicalEncoder` end their run on a traced tape; `invCal` records `solver/rho`; the span of `contrastiveDualEncoder`'s query answer is `transformed`; an `ODEBlock` lists no taps for its field (the field runs inside the solver, many times for one output), so a neural ODE classifier no longer declares `layer/<i>/activations` for the layers of its field; a layer of a network that is not a plain chain has its `layer/<i>/activations` declared when that network taps the layer's own output by its path (the image classifier on a `NamedSequential` no longer declares paths it cannot write); `perplexityCalibrationAlgorithm`'s `error` is tagged a residual. The observability tests have cases and rows for the estimators and algorithms the join added.

Behaviour changes from the design review of December 2026 (D2, D7, D8):
- omai-engine `trace`: an algorithm with no `serialise` is checkpointed by the generic state codec, so `seek`, `stateAt`,
  `fork` and probes of past steps work for every session under the default `past: true`. A session with a past now fails
  when it opens, naming the algorithm, if its first state holds what the codec refuses (a map, a set, a class instance, a
  function), where it used to fail at the first `stateAt` or `fork`; give the algorithm `serialise` and `deserialise`, or
  open the session with `past: false`. A run on its own keeps no checkpoint of such a state, as before.
- omai-engine `trace`: the `persistent` option of `Algorithm` is removed (nothing used it). Arrays in a state keep their
  empty places through a checkpoint (`[undefined, x]` used to come back as `[null, x]`).
- omai-engine `losses`: these losses now throw a shape error naming the loss where they used to broadcast mismatched
  shapes into a wrong number: `categoricalFocal`, `multiLabelSoftMargin`, `crossEntropy`, `nllLoss`,
  `generalisedCrossEntropy`, `truncatedCrossEntropy`, `symmetricCrossEntropy`, `probabilityMae`, `bootstrapped`, `forwardCorrected`, `backwardCorrected`, `biTemperedLogistic`,
  `crammerSinger`, `westonWatkins`, `evidentialNll`, `dice`, `tversky`, `focalTversky`, `lovaszHinge`,
  `lovaszSoftmax`, `rankNet`, `pairwiseHinge`, `lambdaRank`, `listNet`, `softmaxRanking`, `listMle`, `approxNdcg`,
  `bpr` (broadcasting kept within one rank), `sequenceLogProb`, `bradleyTerry`, `orpo`, `simpo`,
  `bernoulliLogLikelihood`, `gaussianLogLikelihood`, `gaussianKl`, `negativeElbo`, `alignment`, `hingeEmbedding`,
  `ntXent`, `supervisedContrastive`, `klDivergence`, `jensenShannon`, `mmd`, `sinkhorn`, `coral`.
- omai-engine: MCTS keeps its tree once, under `root`; the Krylov solvers, `emAlgorithm` and `gibbsAlgorithm` continue
  exactly from a checkpoint (a fork or a resumed run of them used to lose the residual history, throw, or skip every block).
- Tests: the observability conformance has four new rules, R11 to R14 (the same seed gives the same tape, a sought step is
  exact, a fork continues exactly, a fork on another seed draws anew where the steps are random), and an exemption may name
  a base (`docs/observability/README.md`, section 5).

Behaviour changes from the design review of December 2026 (D1, one owner of randomness):
- omai-engine: a missing key is resolved once, where a call or a run starts. A call uses `resolveKey` (`omai-engine/context`):
  the key given, else `key(seed)` of a seed given, else the key the context (the default one if none is given) derives for
  the function's name. A run (`runAlgorithm`, a session) uses the key given, else `key(seed)`, seed 0. About 190
  functions that fell back to `key(0)` when no key was given now draw from the default context, so **a call with no key
  gives other numbers than before**; pass `key(0)` to get the old ones. Results with an explicit key are unaffected by the
  default context. `rfecvAlgorithm` and `trainState` require their key.
- omai-engine: a step draws only from the key the run gives it, never from a key captured when the model or the algorithm
  was made. **Trainer trajectories move for the same seed**: `fitAlgorithm` takes no key; its first state comes from the
  run's init key, and dropout, an objective's noise and each epoch's minibatch order come from step keys. The same holds
  for the samplers, filters and simulators that drew from a construction key (rejection and ratio-of-uniforms sampling,
  AIS, EEMD, the DPP sampler, the KLL sketch, the ensemble Kalman and particle filters, likelihood weighting, NUTS on
  discrete sites, the importance, evidence and PMCMC methods, SBC, the BiLSTM-CRF tagger, the factorial HMM), the bandit
  runner (it loses its own seed rule), the Bayesian tree sampler and BART, deep and consensus clustering, the square attack
  and decoding, RandAugment, the fairness reductions, the few-shot, metric, dual-encoder, semi-supervised and graph
  trainers, stability selection, deep ensembles, MC dropout, the permutation, Shapley and SAGE estimates. Their factories
  lose the `key` option the run now gives. A fork on another seed draws anew from the fork on.
- omai-engine `nn`: a module built without a key inside a fit or a session takes its key from the run's build key
  (`withBuildKey`, `buildKeyOf` in `trace`), so a fit's weights depend on its key alone and two fits on one key agree
  whatever ran before them in the process. The default context's counter serves only modules built at top level.
- omai-engine `trace`: a session on a key that is no seed's reports `seed` undefined and a run id `name:k<hex>`;
  `runAlgorithm` given `key(n)` reports seed n. The agent base resolves its key with `resolveKey`.
- Tests: R14 also holds a case marked `startOnly` (its randomness is at the start only) to a fork on another seed that
  continues exactly; the exemptions for randomness with more than one owner are gone.

Behaviour changes from the design review of December 2026 (D3, one way to record):
- omai-engine `learn`: `FitOptions` loses `tracer` and `policy`. A fit records to its own run, `fitted.run` (or the
  session's tape on the iterative, trainer, agent and sweep bases), whatever its base; `logs` says which channels it
  keeps, `inner` what the runs inside it (a solver, a member) keep, and `parent` nests it under the caller's run. Calls
  that are not fits (explanations, model selection, conformal, drift, active learning and the like) take `CallOptions`,
  which keeps `tracer`, `policy` and `parent`. Before:
  `const rec = recorder(); linearModel().fit(data, { tracer: rec, policy: policies.all }); rec.events`. After:
  `linearModel().fit(data, { logs: 'all', inner: policies.all }).run.events`, or `fit(data, { parent: run })` to nest
  it in a run of your own. 113 estimators that recorded nothing on a tracer they were given (k-means, SVC, the MLP
  classifier, PCA, naive Bayes among them) now record their fit.
- omai-engine: every composite (pipelines, searches, cross-validation, ensembles, calibration wrappers) nests the runs of
  its parts under its own run, so a composite fit is one tree of runs with one root. Run ids of the parts change:
  a part's run is `<parent run id>/<name>#k`, and a solver run inside a fit is `<fit run id>/<solver>#k`.
- omai-engine: the end of a fit's own run carries its solver's verdict: `converged` when the solver converged,
  `completed` with the reason it stopped when it did not (a fit stopped at its budget used to end `completed` with no
  reason while its parameters said `converged: false`), `diverged` when a run inside it diverged, `completed` for a
  fit of one call. These end `converged` where they ended `completed`: `linearModel` (OLS, ridge, lasso, elastic
  net, logistic by IRLS, L-BFGS and Newton, Poisson), `negativeBinomialRegression`, `mEstimatorScatterEstimator`,
  `tylerScatterEstimator`, `nceEstimator`, `rankingNceEstimator` and `graphCrfEstimator`.
- omai-engine: a query's tape is written through the channel table's writer, as a fit's is: a family channel is one path
  per name and reads back with `readChannel` (it was one summarised tensor that could not be read back).
- omai-engine `trace`: `openRun` opens the run of a call (under the caller's run, else on a tracer) and `channelRun`
  the run of a fit or a query on a channel table; the runs that `sampleChains`, `infer`, the chain inference of
  `pgm`, the scatter estimators, `poincareEmbedding`, `progressiveRender`, `dynamicsEnsemble`, the sweeping
  planner, the replays of `rl` and `tune` and the stepped base opened by hand go through `openRun`. Given both a
  parent and a policy, such a run now takes the policy (it used to take the parent's).
- Tests: the observability conformance judges an estimator with no session on `fitted.run`; its floors moved up.

Behaviour changes from the design review of December 2026 (D4, one declaration per channel):
- omai-engine `trace`: a typed channel table is the one declaration of what a model reports. `channelSchema(table, {
  omit })` derives an algorithm's schema from its table (through `channelSources` and `contractSchema`), and
  `prefixChannels('solver', table)` (type `PrefixedChannels<'solver', V>`) puts a solver's table under `solver/` in an
  estimator's fit table. A channel declaration can carry what the schema said: `stepChannels.real(description,
  direction, quantity)`, `withRole(role, decl)` and `withUnit(unit, decl)`. Before: an algorithm wrote
  `schema: channels({ metrics: { cost: { description: pamChannels.cost.description, direction: 'lower', quantity:
  'objective' } }, tensors: { ... } })` beside `pamChannels`, and `MEDOID_FIT` restated `'solver/cost'` and the rest.
  After: `schema: channelSchema(pamChannels)` and `MEDOID_FIT = { ...prefixChannels('solver', pamChannels), ... }`;
  a slot model passes `channels: table` to `slotAlgorithm`.
- omai-engine, every area with typed observables (svm, gam, trees, pgm/structured, mixture, survival, gp, rules,
  anomaly, kernel-methods, manifold, covariance, decomposition, cluster, linear, learn): about 180 algorithm schemas are
  derived from their tables and 816 restated `solver/...` lines are gone from the `channels.ts` files (943 to 127; the
  rest are channels only the estimator writes, conditions with `onlyWhen`, and tables of solvers with no typed table).
  Algorithm tables that estimators inherit moved into their folder's `channels.ts`; the import paths
  (`omai-engine/<area>`) are the same. Removed exports: `structuredTrainMetrics` (use `structuredTrainChannels`),
  `dualMetrics` (use the svm solver tables) and `AtomFitChannels`. Some counts are now integers (the MM estimator's
  `active`, decomposition's `unused` and deflation `rounds`); the perceptron's table lists `votes` and
  `pocketErrors`, written by their variants only.
- omai-engine: the run event's schema is unchanged for 1741 of the 1869 conformance cases. In the other 128, tensor shapes
  are the table's axis names (`['rows']` for `[40]` or `['n']`), some tensors that had no shape gain one, estimator
  paths that only the fit table declared take the algorithm's description and role, message payloads gain their field
  descriptions, and two SMO-only `solver/pair` paths are listed under a smooth solver too. No path was lost and no
  direction or quantity changed. `packages/engine/src/testing/run-schemas.test.ts` holds every case to its digest.
- omai-engine `learn` bases: the iterative base derives a method's `solver/` contract from its algorithm's schema; a
  `solver/` metric that only the fit table declares no longer carries a quantity.
- `defineContract` stays: it declares what a table cannot (derived, event, frame and tap sources) and the paths of
  methods with no table; `channelSources(table)` is the contract a table gives.

Behaviour changes from the design review of December 2026 (D5, the estimator contract out of `learn`):
- omai-engine: a new entry point, `omai-engine/estimator`, holds the estimator protocol: `Estimator`, `Fitted`,
  `FitOptions`, `LearnData`, `Verbs`, `FittedFacts`, `cloneEstimator`, `can`, `requireVerb`, `serialiseFitted`,
  `revive` (`estimator.ts`), the input checks and views (`matrixView`, `targetVector`, `encodeLabels` and the rest of
  `validation.ts`), the explained fits (`explained.ts`), `steppedEstimator` (`stepped.ts`) and the bases
  (`observable`, `observableEstimator`, `observableExplained`, `observableComposite`, `defineEstimator`,
  `NOTHING_TO_OBSERVE`, the iterative base and `kindProbes`). It imports nothing from `learn`. Before:
  `import { type LearnData, matrixView, observable } from 'omai-engine/learn'`. After:
  `import { type LearnData, matrixView, observable } from 'omai-engine/estimator'`.
- omai-engine: the trainer base moved to `omai-engine/nn` and the agent base to `omai-engine/agents`. Before:
  `import { observableTrainer, TRAINER_FIT } from 'omai-engine/learn'` and
  `import { agentSession, defineAgentMethod } from 'omai-engine/learn'`. After:
  `import { observableTrainer, TRAINER_FIT } from 'omai-engine/nn'` and
  `import { agentSession, defineAgentMethod } from 'omai-engine/agents'`. The sweep base (`sweep`, `sweepMethod`,
  `race`) stays in `omai-engine/learn`; the entry point `omai-engine/learn/bases` is gone.
- `omai-engine/learn` no longer exports the moved names, and keeps no re-exports: nothing in the repository outside the
  engine imports them from `learn` (the proofs of concept import only `kanRegressor` from it). The models, preprocessing,
  model selection and the rest of `learn` keep their import paths. Inside the engine, the domains that need only the
  contract (cluster, trees, gp, kernel-methods, rules, fairness, embedding, vision, gam, agents, pgm, nn) no longer import
  `learn`, and those that need one of its models import its file, so k-means loads 864 files instead of 1,529 and svm,
  linear, trees, ensembles and rules no longer load `nn`. No numbers, tapes or schemas change.

Behaviour changes from the design review of December 2026 (D6, one estimator contract):
- omai-engine: every estimator opens a session. The 73 indexed estimators that had only `fit` (the preprocessing
  transformers, the dummies, `linearModel`, `gls`, `isomap`, `pcaDetector`, `seasonalNaive`, `rocket` and the rest), the
  composites, the resamplers, `hmmTagger` and `graphCrfEstimator` now have `method(data)` and `session(data, options)`: a
  session of one step whose step is the fit (`method.oneCall` is true). `session(data, { key }).advance()` gives the
  model `fit(data, { key })` gives; `fittedAt(0)` throws (there is no model before the fit), and seeking or forking at
  step 0 refits. The tape of the session is the fit's, so run digests do not change.
- omai-engine: one end-status rule for every estimator, written in the summary of `omai-engine/estimator`. A fit that
  ends by its own rule without converging ends `completed` with the reason; `dawidSkene`, `multipleInstance`,
  `coTeaching`, `rfe`, `rfecv` and `progressiveKan` now give one. `autoEtsForecaster` ends as its search does
  (`completed`): its params no longer carry `converged`, the chosen candidate's verdict, which is now
  `chosenConverged`. Before: `fitted.params.converged`. After: `fitted.params.chosenConverged`.
- omai-engine: labels are predicted as `float64` by every classifier, clusterer and outlier detector (`LABEL_DTYPE`,
  `labelTensor` in `omai-engine/estimator`; `outlierFlags` in `omai-engine/anomaly`). The 31 that returned `int32`
  (the outlier detectors of `anomaly`, `dbscan`, `optics`, the HDBSCAN estimators, `meanShift`,
  `affinityPropagation`, `spectralClustering`, `sparseSubspaceClustering`, `ellipticEnvelope`,
  `dirichletProcessMixture`, `dtwKMeans`, `attributeClassifier`, `bayesByBackpropClassifier`) return the same values as
  `float64`. 120 of the 151 already did.
- omai-engine: one way to make an estimator: its factory called with the hyperparameters to change, and `with` on what
  it returns. The 91 estimators that were values (`kMeans`, `pca`, `svc`, `gam`, `gaussianMixture`, `tsne`,
  `gpRegression` and the rest of `cluster`, `decomposition`, `gam`, `gp`, `manifold`, `mixture`, `svm`, the KANs and
  others) are factories. Before: `kMeans.with({ nClusters: 3 }).fit(data)`, `pca.fit(data)`. After:
  `kMeans({ nClusters: 3 }).fit(data)`, `pca().fit(data)`. `kMeans.with(...)` and `kMeans.withObservables(...)` still
  work, deprecated. `with` of every estimator takes its changes through `estimatorOptions` and throws for anything but
  an object of names and values; before, a number was ignored and an array merged as keys `'0'`, `'1'`, ...
- omai-engine: the parts of the observable bases are public in `omai-engine/estimator` (`withStandardChannels`,
  `channelListing`, `fitChoice`, `fitTape`, `fitEnd`, `modelQuery`, `answeringFitted`, `answeringSession`,
  `tapeUpTo`, `cachedByParams`, `fitLogs`, `partOptions`, `EMPTY_RUN`), and so are the layers and rows of the trainer base
  in `omai-engine/nn` (`Layer`, `layersOf`, `layerTree`, `sideBySideLayers`, `heldOutRows`, `trainerRows`). No numbers
  change.

Behaviour changes from the code review of December 2026 (pass 2, `learn`):
- omai-engine: the trainer base (`omai-engine/nn`, under `mlpClassifier`, `kanClassifier`,
  `bayesByBackpropClassifier`, `neuralOdeClassifier`, `imageClassifier` and the other network estimators) checks
  what it is fitted to as the classical models do (`trainerClasses`, `checkTrainerFeatures`). Before: a NaN or
  infinite target became a class of its own, NaN in the features was trained on, and targets of one class gave a
  two-column `predictProba`. After: each throws an `OmaiError` ("targets must be finite", "NaN at row i, column j",
  "needs targets of at least two classes").
- omai-engine: the end status says what happened (the end-status rule of `omai-engine/estimator`). A fit that
  ends by counting ends `completed` with its reason, where it ended `converged` with none: the neighbour learners,
  discriminant analysis and the other row-streamed fits ("every row is read (n)"), `naiveBayes` and `aode` ("every
  row is counted (n)"), the TAN tree ("the tree spans every feature"), `laplacianRls*` ("the linear system is solved
  (closed form)"), and self-, co- and tri-training when every row is labelled ("every row is labelled").
  `hartCondensing` at its pass limit ends `completed` where it ended `stopped`. The staged wrappers (`oneVsRest`,
  `oneVsOne`, `outputCode`, `nestedDichotomies`, `binaryRelevance`, `classifierChain`, `labelPowerset`,
  `ensembleOfChains`, `rakel`, the multi-output wrappers) and `elkanNoto` fit their members under their own run, so
  the members' runs nest in the tape, and end as the worst of their members (`membersEnd`): before, `converged`
  whatever the members did; after, `completed` with a member's reason when one stopped short. New in
  `omai-engine/estimator`: `innerFitOptions`, `fittedEnd`, `membersEnd`. `Algorithm.init` is given the run being
  recorded as a third argument. The observability check has a new part, `R4.converged`: a run that counts and declares
  no stop quantity must not end `converged` without a reason.
- omai-engine (breaking): one name for an iteration budget in `learn`, `maxIterations` (optim's convention). Before:
  `labelSpreading({ maxIter })`, `labelPropagation`, `selfTraining`, `entropyMinimisation`, `puClassifier`,
  `labelProportionClassifier`, `meanMapClassifier`, `labelModel`, `dawidSkene`, `multipleInstanceSvm`,
  `neighbourhoodComponentsAnalysis`, `largeMarginNearestNeighbour`, `iterativeImputer`, the click models,
  `pairwiseCoupling` and `repeatedEditedNearestNeighbours` took `maxIter`, and `s3vm` `maxSteps`. After: `maxIterations`.
  `randomizedSearchCV`'s `nIter` (a number of candidates) keeps its name. The neighbour count is `nNeighbors`
  everywhere.
- One construction shape (P2-D2, P2-07). Before: `oneVsRest(est)`, `oneVsOne(est, hyper)`, `selfTraining(est, hyper)`, `coTraining`, `triTraining`, `s3vm`, `coTeaching`, `selfPacedLearning`, `elkanNoto`, `multipleInstanceSvm`, `binaryRelevance`, `classifierChain`, `labelPowerset`, `multiOutputClassifier`, `multiOutputRegressor`, `regressorChain`, `ensembleOfChains`, `rakel`, `outputCode` and `nestedDichotomies` took the base model as a positional first argument, and the semi-supervised, noisy-label, self-paced, weak-supervision and RANSAC wrappers held it as `hyper.base`; `transformedTargetRegressor` held it as `regressor` and `stabilitySelection` as `selector`. After: every one is `factory({ estimator, ...knobs })` and holds the model as `hyper.estimator` (`oneVsRest({ estimator: est })`). `varianceThreshold(0.1)` is now `varianceThreshold({ threshold: 0.1 })`, with a hyperparameter space and `with`. The resamplers (smote, nearMiss, the undersamplers, smoteEnn, smoteTomek and the rest) now carry `hyper` and `with` (`configurableResampler`, new in `omai-engine/estimator`). No app or proof of concept used the old forms, so there are no deprecated aliases.
- Strict options (P2-D1: P2-05, P2-06, P2-08, P2-18). Before: an unknown option was kept or dropped without a word (`kNeighboursClassifier({ nNeighbours: 1 })` used k = 5, `standardScaler({ withMeen: false })` centred, `mlpClassifier({ epoch: 3 })` trained 200 epochs), a value of the wrong kind passed (`standardScaler({ withMean: 'no' })` centred), `dummyClassifier({ strategy: 'nope' })` fitted and returned rows of zeros, and a value outside the space said only "the configuration is outside the method's space". After: 355 estimator factories (every factory callable with options alone, across the engine) declare their options with `checkOptions` (or `estimatorFactory(prototype, spec)`), and the factory and `with` throw `value` for an unknown name ("k-neighbours-classifier: unknown option 'nNeighbours' (did you mean 'nNeighbors'?); its options are ..."), for a boolean option given anything but a boolean, a number option given a non-number and a word option given a word it does not take; `null` and `undefined` still mean the default. A value outside the space names the option and its range ("nNeighbors = 0 is outside the method's space (an integer in [1, 50])"). `dummyClassifier` builds its probabilities with tensor ops and throws for an unknown strategy in revived parameters. `labelEncoder`, `maxAbsScaler` and `popularityRecommender` take an empty options object, so an option given to them throws too. Dotted `step.param` names in `with` are left to the composite.
- The unlabelled marker (P2-D7, P2-10). Before: the semi-supervised estimators of `learn` read -1 as unlabelled with no way to change it, so fully labelled data with y in {-1, 1} silently became one class (labelSpreading and selfTraining predicted 1 everywhere), and `laplacianRlsRegressor` read a regression target of -1 as unlabelled. After: selfTraining, coTraining, triTraining, labelPropagation, labelSpreading, laplacianRlsClassifier, s3vm and entropyMinimisation take `unlabelled` (default -1; NaN always marks a row), so `unlabelled: NaN` makes -1 a class; with the default marker, targets of -1 beside a single other class throw a `value` error that says so and names the option; laplacianRlsRegressor reads only NaN as unlabelled. `isUnlabelled(y, marker?)` takes the marker. The fitted `transduction` and `labels` still show the caller's marker for rows that stayed unlabelled.
- P2-D6, P2-11, P2-14 (model = objective, solver = slot): `puClassifier`, `labelProportionClassifier`, `meanMapClassifier`, `entropyMinimisation` and `entropyMinimisationPath` take `solver` (a configuration of `smoothSolvers`, default L-BFGS) and list it in their spaces; before, each was fused to L-BFGS and `solver` was refused as an unknown option. Their fits run for `maxIterations` steps of the solver and a fit stopped by the budget says "maximum number of iterations (maxIterations) reached"; before, they ran for `maxIterations + 2` steps and the reason named that number. Platt scaling and beta calibration minimise their weighted mean log-loss with the `newton` mode of `smoothSolvers` run as an algorithm (at most 100 steps, gradient tolerance 1e-12), and their `params` carry `status`, `reason` and `iterations`; before, a hand-written Newton loop stopped silently after 100 steps and the params held only the coefficients. The coefficients agree with the old ones and with scikit-learn to the fixtures' tolerances.
- P2-04: `kBinsDiscretizer` with `strategy: 'kmeans'` moves a bin that no value chooses to the value farthest from its centre, as scikit-learn's KMeans does (`kmeansCodebook` gains `empty: 'keep' | 'relocate'`, default `'keep'` so its other users are unchanged). On [0, 0, 0, 0, 1, 2, 3, 3, 10] with 3 bins the edges were [0, 3.0625, 7.5, 10] with the middle bin empty; they are now scikit-learn's [0, 1.433, 6.333, 10].
- P2-13: `kNeighboursClassifier` and `kNeighboursRegressor` throw at the end of a fit when `nNeighbors` is more than the rows ("nNeighbors = 10 is more than the 5 rows fitted"), as scikit-learn does; before, they used every row without a word. While a session is still reading rows, a query still uses all it has.
- P2-12: `labelModel` estimates the class balance inside `labelModelAlgorithm`. Once the accuracies settle (or use up `maxIterations`), an EM phase runs until no prior moves by `tol`, again within `maxIterations` steps. It is logged as `solver/priorChange`, the state carries `priors`, `phase`, `settled`, `priorChange` and `priorIter`, and the run is `converged` only when both phases met the tolerance ("accuracies and class balance settled"). Before, 25 EM steps ran inside `params` after the run whatever their change, and nothing reported them. The priors and posteriors now sit at the EM fixed point, so they can differ from the old ones in the digits the 25 steps left.
- P2-15: `calibratedClassifierCV` and `calibrateFitted` take `response` (`'auto'` by default, `'decision'` or `'proba'`), which says what the calibrators are fitted to; the TSDoc says that `naiveBayes` has a decision function where scikit-learn's GaussianNB has none, so `response: 'proba'` reproduces scikit-learn over naive Bayes. Before, the decision function was always taken when present. `calibratedClassifierCV` now also refuses unknown options by name.
- P2-17: `discriminantAnalysis` with a pooled covariance reports `featureImportances`, the sum over classes of the absolute class coefficients centred by the priors (`|coef_1 - coef_0|` for two classes, scikit-learn's `coef_`), so `rfe` can wrap it as scikit-learn's RFE wraps LDA. Before, `rfe` threw "discriminant-analysis reports no featureImportances". `rfe`, `rfecv`, `sequentialFeatureSelector` and `stabilitySelection` now refuse unknown options by name; before, a misspelt option such as `nFeatures` was ignored.
- P2-D5, first step: the contract-level helpers that other domains reached in private files of `learn` are public in `omai-engine/estimator`: `estimator/scored.ts` (`classifierFromScores`, `scoredAnswers`, `labelsFromScores`, `probaFromScores`, `accuracyOf`, `r2Of`, `ScoreClassifierVerbs`, `ClassScores`, from `learn/_classify.ts`), `estimator/candidate.ts` (`candidateOf`, `withCandidate`, from `learn/model-selection/_candidate.ts`) and `brokenFit` and `BROKEN_BASE` in `estimator/members.ts` (from `learn/_staged.ts`). `learn/_shared.ts` no longer has `runOptionsFor` (it was `fitRunOptions` under another name) or the re-export of `innerFitOptions`. explain, mixture, ensembles and tune now import these from estimator; before, they made 11 imports of private files of learn. Nothing changes in behaviour.
- P2-D5, second step (breaking imports): the networks trained as estimators move from `omai-engine/learn` to a new entry point, `omai-engine/networks` (MLPs, image and sequence classifiers, progressive KAN, Bayes by backprop and its VI fitter, last-layer Laplace, echo state networks, autoencoders and VAEs, dual, contrastive, metric and few-shot encoders, graph networks, neural ODEs, physics-informed networks, self- and semi-supervised networks with `viewMakers`, continual, federated, DP-SGD, domain adaptation and the privacy attacks), and the recommenders to `omai-engine/recommenders` (popularity, item and user kNN, implicit ALS, EASE, SLIM, SVD++, LightGCN, `evaluateRecommenders`, `leaveLastOut`). Before: `import { mlpClassifier } from 'omai-engine/learn'`; after: `from 'omai-engine/networks'`. `kanRegressor` and `kanClassifier` stay in `learn` for now, because a proof-of-concept page imports `kanRegressor` from there; that file is the one part of `learn` that still loads `nn`, and it moves once the page does. The estimators that carried a `learn/` name now carry their domain's (`learn/dual-encoder` is `networks/dual-encoder`, `learn/physics-informed` is `networks/physics-informed`, `learn/ease-recommender` and the seven other recommenders are `recommenders/...`), and so do the messages of their option checks. The fixtures and oracle cases of the moved estimators move with them (`networks/dual_encoder`, `networks/graph_autoencoder`, `networks/graph_classification`, `recommenders/recommender`). The summary of `learn` no longer claims the estimator protocol (P2-16).
- P2-D8: reference fixtures for closed-form estimators that had none. `prototypeClassifier` is checked against scipy's `cdist` and `softmax` (weighted and unweighted means, squared Euclidean and cosine, scales). `kernelFisherDiscriminant` is checked against the generalised eigenproblem of `scipy.linalg.eigh` and scikit-learn's `LinearDiscriminantAnalysis` on the projections (class probabilities, which do not depend on the basis of the axes). `laplacianRlsClassifier` and `laplacianRlsRegressor` are checked against their closed form over scikit-learn's `NearestNeighbors` and `rbf_kernel` and scipy's `laplacian` (two and three classes, plain and normalised Laplacians, gammaI 0). `echoStateNetwork`'s readout is checked against scikit-learn's `Ridge` on the reservoir states. `popularityRecommender` and `itemKnnRecommender` are checked against numpy. All matched at the first run, so no behaviour changes. New planted-structure tests: the echo state network forecasts a sine wave one step ahead on steps it was not fitted on, and last-layer Laplace is less sure of a row far from the data.
- F16: the derived paths `model/predictions`, `model/assignments` and `model/scores`, which predict every training row, are marked dear, as `model/decision-surface` and `model/embedding` were. Before: `logs: 'all'` computed them at every step and a session that subscribed one scalar could compute them; after: `'all'` records them on log-spaced steps (0, 1, 2, 4, 8, ...) and rule R6 holds a one-scalar subscription to computing none. Rule R10's step-label check leaves dear paths out (their steps are log-spaced, not per step).
- F18: the Laplace approximation (`laplaceFit`, `laplaceAt` given the gradient, and the `laplace` method) reads a run whose line search stalled above the gradient tolerance as converged when a Newton step from the point would raise the log density by less than 100 rounding units of it (the mode to double precision); the reason says no step lowers the objective any further. Before: the non-centred eight schools from seed 0's start stopped at the mode with gradient 3.8e-8 (tolerance 1e-10) and ended `completed`; after: `converged`, with the same mode and covariance. `laplaceAt`'s `run` takes an optional `grad`.
- F10: `hmcMethod` draws each transition's step size from the tuned size times (1 - jitter, 1 + jitter), `jitter` default 0.5 (a new knob; 0 is the old fixed trajectory), and `hmcKernel` takes `stepSizeJitter` (default 0, Stan's `stepsize_jitter`). Before: a fixed trajectory could resonate with a Gaussian target; on mu ~ N(0, 1), y = 1 (posterior N(0.5, 0.707)) the draws' sd was 0.26 at 7 steps on seed 2 and 0.47 at the default 10 steps on seed 2. After: every number of steps from 2 to 16 on seeds 0 to 2 is within 7% of the posterior's mean and sd. HMC draws change for the same seed.
- F5: `betainc` with both shape parameters above 1e4 and x near the mean (|a - (a + b) x| at most 0.03 min(a, b)) uses the uniform asymptotic expansion (Temme; BASYM of TOMS 708), with lambda formed by exact products. Before: the continued fraction was cut off by its iteration cap, so I_0.5(a, a) was 0.50013 at a = 1e14, 0.556 at 1e15 and 0.79 at 1e16 (error 1e-11 from a = 1e8, 1e-10 at 1e12). After: agreement with the beta density integrated at 40 digits to 1e-15 on a grid of a from 1e3 to 1e15 (new fixture `betainc/large-shapes`; its reference is that quadrature, since scipy.special.betainc is itself off by up to 3e-2 there). The beta, Student t, F and binomial distributions that call it change in that region only.
- F12, F13 (special functions): `omai-engine/numerics/special` has scalar forms of its kernels for code that works one number at a time, `lgammaOf`, `digammaOf`, `trigammaOf`, `erfOf`, `ndtrOf` and `logNdtrOf`. The message-passing rules, `nn`'s GELU, `explain`'s valuation and the probprog references use them instead of reaching into the private `_kernels.ts`; the four identical `normCdf` wrappers (model comparison, causal, stats, survival) are `ndtrOf`; the Hoeffding tree's normal CDF (Abramowitz and Stegun, error up to 7.5e-8) is `ndtrOf`; the unigram tokeniser's digamma (Hugging Face's asymptotic series) is the library's; the local log-sum-exps of the multiclass sites, the Gaussian-mixture HMM and EP multistart are `logSumExpOf`. EP digests of the multiclass and gamma-pair items are bit for bit unchanged; the Hoeffding split bounds and unigram piece scores can move in the last digits.
- F13: no domain imports another domain's private files any more (24 imports before). Made public with TSDoc and checked examples: `omai-engine/numerics/special` scalar kernels (above), `labelValues`, `sortLabels` and `Label` in `omai-engine/metrics` (`metrics/labels.ts`, read by `fairness`), the libsvm SMO solvers `smoCore`, `nuSmoCore`, `smoSourceOf`, `smoNuSourceOf`, `checkLabels` and the six dual statements `svcSource`, `svrSource`, `oneClassSource`, `svddSource`, `nuSvcSource`, `nuSvrSource` and `denseSource` in `omai-engine/optim` (`optim/smo-core.ts`, `optim/smo-sources.ts`, read by `svm`), the Gauss rules as arrays (`legendreRule`, `hermiteRule`, `hermiteUnitRule`, `laguerreRule`, `jacobiRule`, `numerics/quadrature/rule-arrays.ts`), `tableRow` and `nestedTable` in `omai-engine/rl`, and `tracingOf` with `TracingOptions` in `omai-engine/trace`. Changed imports: `kernel-methods` takes its slot helpers from `optim`, probprog's SVI monitor its median from `stats`. Nothing changes in behaviour.
- F12: one Gittins index. `agents/gittins.ts` (a second bisection over the same recursion) is gone; `omai-engine/rl` has `gittinsIndices` and `gittinsIndicesAlgorithm` for many arms at once beside `gittinsIndex` and `gittinsAlgorithm`, all on one backward recursion. Before: `agents.gittinsIndex(alpha, beta, { tolerance })` and `agents.gittinsAlgorithm` (bracket from 0, default tolerance 1e-5, look-ahead to 1e-5). After: `rl.gittinsIndices(alpha, beta, { tol })` (bracket from the posterior mean, default tol 1e-6, look-ahead to 1e-6); `gittinsBernoulli` reads it with the same options as before.
- F12: one jitter. `withInputJitter` (the errors-in-variables modifier) draws its noise through `withJitter` with an absolute deviation (`sd: scale`) instead of its own copy. Before and after: the same noise law, options and truth; the draws for a given key differ when only some columns are jittered (one draw over the whole matrix, the others' deviation 0).
- F12: the identical copies go. `dynamics/control` steps and rolls out through `trajectoryDerivatives` and `rolloutModel` of `omai-engine/environments` (which now take any model with sizes, a step and costs, `ModelSteps`); the NUTS method reads the statistics columns, `statsOf`, the empty chain and `flatten` of the shared MCMC driver; the three small network estimators (metric encoder, semi-supervised and few-shot networks) build their perceptron through one `networkOf`; `dists` uses `swapaxes` where two files had a local `transposeLast`. The agents' `reservoirSample` (a draw with replacement from a buffer, not reservoir sampling) is renamed `reservoirDraws` (internal). Nothing changes in behaviour.
- One name for the iteration cap: every option, hyperparameter and knob called `maxIter` outside `learn` (about 140 source files: linear, cluster, manifold, decomposition, mixture, signal, losses, optim, pgm, timeseries, ...) is now `maxIterations`, as `learn` has since 0.1.18's pass 2. Before: `tsne({ maxIter: 500 })`, `sinkhorn(x, y, { maxIter })`. After: `tsne({ maxIterations: 500 })`, `sinkhorn(x, y, { maxIterations })`. No deprecated alias: nothing in `apps/pocs` uses the old name (the gallery's toy space control and render's own `forceLayout` option keep theirs). `sinkhorn`'s second name for the cap (it took both) goes.
- The semi-supervised estimators outside `learn` take the same `unlabelled` option as `learn`'s (the target value that marks an unlabelled row, default -1, NaN always marking one), read through the new `unlabelledMask` of `omai-engine/learn`: `semiSupervisedMixture` and `semiSupervisedEmAlgorithm`, `clusterThenLabel` and `clusterThenLabelClassifier` (mixture), `semiSupervisedClassifier` and `gcnClassifier` (networks). Before: only -1 marked an unlabelled row, so -1 could not be a class, and `semiSupervisedMixture` refused NaN targets although its documentation allowed them. After: `{ unlabelled: Number.NaN }` (or any value) lets -1 be a class; with the default marker the network estimators refuse another negative target (before, `gcnClassifier` read -2 as unlabelled without a word).
- The member fits of self-training, co-training, tri-training, S3VM and self-paced learning nest under the wrapper's run (`innerFitOptions` of `estimator/members.ts`, as the staged wrappers do since pass 2). Before: each round's member fit ran on its own, off the tape. After: its run is a child of the wrapper's on the tape (still with `explain: false`, so no member steps are recorded). The run-schemas digests of those five cases and `selfPacedAlgorithm` change accordingly.
- `featureUnion`, `selectByPValue` and `classicTreeClassifier` take their former positional argument as an option. Before: `featureUnion(transformers, { weights })`, `selectByPValue('fwe', { scoreFunc })`, `classicTreeClassifier('c45', { prune })`. After: `featureUnion({ transformers, weights })`, `selectByPValue({ control: 'fwe', scoreFunc })`, `classicTreeClassifier({ mode: 'c45', prune })`.
- The composites made from arguments declare their options: `pipeline` and `columnTransformer` (their options object), `featureUnion`, the voting and stacking ensembles and the fixed and tuned threshold classifiers. Before: an unknown option name was ignored. After: it throws `value`, naming the option and the nearest known one.
- The inference methods of the probabilistic programs (every `defineInferenceMethod`) refuse a configuration name they do not know (`estimator/options.ts` `checkOptionNames`, new). Before: `session(nutsMethod(m), { config: { numChain: 1 } })` ran with the default number of chains. After: it throws `value` ("nuts: unknown option 'numChain' (did you mean 'numChains'?)"). Tempering and hybrid sampling, which take no `compile` knob, refuse it where they ignored it.
- `tuneRaps` takes `rows`, the calibration rows to tune on, and `elkanNoto` takes `holdoutRows`, the rows held out to estimate the label frequency, so a reference can see the same split. Before: both drew their split from the key only. After: the default is unchanged; given rows are used as they are.
- New reference fixtures: RAPS and adaptive conformal inference against MAPIE 1.6 (`SplitConformalClassifier` with `RAPSConformityScore`, `TimeSeriesRegressor` with `method='aci'` and absolute scores), weighted split conformal against numpy's weighted quantile, and Elkan-Noto against scikit-learn's GaussianNB composed by hand on the same held-out rows. All four match at first run (RAPS: kReg tuned and sets; MAPIE's chosen lambda is passed on, because its lambda search builds trial sets with `k_star = lambda`).
- `keyFromPath`'s TSDoc says that names are hashed to 32 bits (FNV-1a), so a name and its numeric hash give the same key (F17). No behaviour change.
- `bayesByBackpropClassifier` and `bayesByBackpropRegressor`: the predictive with no key given draws with a fixed key, the one the query `query/predictive` already used. Before: `predictProba`, `predict` (classifier) and `predictive` read the default context's key, so a keyed fit's predictions and fit-time exposition changed with the default context's seed. After: they do not; pass `predictive(x, { key })` for other draws.
- `gamlssAlgorithm` in `rs` mode on a model that lists no linear predictors updates the coefficients as one block, as `cg` does. Before: it ran no cycles and reported converged at its start (log-likelihood -213.1 against CG's -163.7 on the test model). After: it reaches the CG fit.
- HDBSCAN (`hdbscan`, `hdbscanEstimator`, `hdbscanClustering`, `selectClusters`): membership strengths are scaled by the selected cluster's death (the largest lambda among its own children), and a lone root under `allowSingleCluster` keeps only the rows at least as deep as its deepest child, both as scikit-learn does. Before: the rows of a selected cluster with sub-clusters had fractional strengths (0.98 where scikit-learn gives 1 on the moons), and a lone root labelled every row. After: both match scikit-learn (new fixture cases moons/eom with strengths and single/eom). Left as a documented difference: leaf selection where a tie in the mutual reachability tree decides a row's leaf (scikit-learn breaks it by numpy's unstable sort), and leaf selection with `allowSingleCluster` on a tree with no cluster but the root (scikit-learn returns all noise).
- `svi-cubo` (`cuboSviMethod`, `cuboSpec`): the guide starts broad, `initScale` 1 by default (a new `initScale` field of `VariationalSpec` sets a method's default). Before: at the loop's 0.1 start the fit collapsed to a point on the normal-mean model (a mean of -79 or 16 against 0.44, sd 0). After: at its defaults it meets the closed form on five seeds out of five (mean within 0.1, sd within 0.1) and joins the ledger of kinds; the gap `mass-covering-fits-unstable` stays open for the other targets.
- Changed in omai-engine (types, widened): 649 public functions that took a native vector or matrix (`readonly number[]`, `number[]`, `ArrayLike<number>`, `readonly (readonly number[])[]`, `number[][]`) take a `TensorLike`, in 52 domains (learn 42, information 39, fairness 35, dynamics 33, signal 29, explain 27, rl 27, and the rest; the list is in `docs/probprog/tensor-everywhere.md`). Before: `quantileThreshold(scores: readonly number[], q)`; after: `quantileThreshold(scores: TensorLike, q)`. A list is still accepted and read without a copy, so every caller that passed one compiles and gets the same answer; an `ArrayLike<number>` that is neither a list nor one of the library's typed arrays is no longer accepted. Return types are unchanged. Functions called per step inside the library's own loops, and kernels on `Float64Array` buffers, stay native for speed (timings in the same note).
- Added in omai-engine: `toMatrix` (`omai-engine/tensor`), the rows of a matrix tensor-like as plain numbers, read once at a function's boundary (the matrix counterpart of `toVector`).
- Added: `make lint` runs a per-domain ratchet on hand-built arrays in the engine (`scripts/array-ratchet.ts`, baseline `scripts/array-ratchet.json`): a domain's count may go down, never up; `make array-ratchet` records a lower count.

Behaviour changes from the code review of December 2026 (pass 3, `trees`, `ensembles` and `timeseries`):
- P3-02: the impurity importances of the forests (`randomForest*`, `extraTrees*`, the balanced forest, `model/importances`, `ensemble/importances`) and of gradient and histogram boosting are scikit-learn's (`ensembleFeatureImportances`, new in `omai-engine/trees`; `treeFeatureImportances` takes `normalise`). A forest leaves out the trees that are a single leaf and renormalises; boosting averages the trees' unnormalised decreases (each divided by its root's weight) and normalises the mean. Before: `gradientBoostingRegressor({ nEstimators: 15, maxDepth: 2, learningRate: 0.3 })` on friedman1 gave [0.194, 0.196, 0.154, 0.305, 0.153]; a forest with single-leaf trees had importances summing to 0.65. After: [0.171, 0.126, 0.077, 0.536, 0.090], scikit-learn's to 6e-16, and a forest's sum to one. New fixture cases (importances in `ensembles/gradient_boosting` and `ensembles/adaboost`, and `ensembles/forest`: forests and bagging with nothing drawn).
- P3-15: `adaBoostClassifier` and `adaBoostRegressor` have `featureImportances` when their members do: the members' importances weighted by the members' weights (scikit-learn's). Before: none.
- P3-03: `autoArima` and `autoArimaForecaster` compare by AIC on a series of three values or fewer when the criterion is AICc (the default), as R's `auto.arima` does, and refuse a series of fewer than three values. Before: on [10, 10.3, 10.6] every model with a mean had AICc infinity, so ARIMA(0,0,0) without a mean won and the forecast was 0; on two values it threw "no model could be fitted". After: ARIMA(0,0,0) with mean, forecast 10.3; two values throw the same error, saying that a model with a mean needs three.
- P3-05: `explainableBoostingClassifier` refuses targets with other than two classes. Before: three classes were accepted, the third never predicted, `predictProba` had two columns; one class gave two columns. After: it throws `value` ("needs exactly two classes, got 3").
- P3-06: gradient boosting with early stopping (`nIterNoChange`, `validationFraction`) computes its initial prediction from the rows not held out, as scikit-learn does, and keeps it in the state (`BoostingState.init`); `params.init` reads it. Before: the mean (or prior) over all rows, the held-out ones included. Without early stopping nothing changes.
- P3-14: the averaging ensembles (forests, extra trees, bagging, the balanced ensembles, `quantileForest`) fit one row. Before: they threw "ensembleStages: trainScores[0] is NaN". After: they fit, and their `ensemble/stages` record is absent (a score needs two rows); a validation column with a score that is not a number is left out of the record.
- P3-D1 (P3-04, P3-07, P3-08): the end-status rule in `ensembles` and `timeseries`. Gradient boosting's early stopping (all five boosters), AdaBoost's and RUSBoost's perfect member and NGBoost's line search that finds no scale end `converged`, with the reason; before, `stopped`. AdaBoost's member no better than chance (or with an error of one half or more) ends `completed` with that reason; before, `stopped`. Counts, closed forms and partial anytime runs end `completed` with the reason; before, `converged`: STUMP, STOMP, STAMP (`10 of 100 rows are evaluated`), SCRUMP, the multidimensional and pan profiles, STUMPI, FLOSS, the ETS and GARCH filters, CUSUM, Page-Hinkley, the innovations algorithm, the AR order search, STL and MSTL, the shapelet search and VECM's closed form. `thetaForecaster` and `markovSwitchingForecaster` read `params.converged` from the run's own verdict (before, a gradient test of their own: a theta fit that diverged on a constant series said `converged: true`); Markov switching's EM gives its reason ("the gain of an EM step fell below 1e-12"). The composites nest and fold their members (`innerFitOptions`, `fittedEnd`): voting, stacking and bagging end as the worst of their members (`membersEnd`; before, `completed` whatever the members did); AdaBoost and TrAdaBoost end by their own test or count unless a member diverged or failed (`membersFault`, new in `omai-engine/estimator`). The averaging core takes `fitMember` for members that are estimators' fits and keeps `ends` in its state; `StackingState` keeps `ends`. Conformance: rule R4 gains the part `R4.stopped` (a run the checker did not stop ends `stopped`), and the ensembles' table has cases for early stopping and a perfect member.
- P3-D2 (P3-01, P3-09, P3-11, P3-12, P3-13): each estimator takes its own options, and its factory and `with` go through one normaliser. Before, `histGradientBoostingRegressor({ subsample: 0.5 })` kept `subsample: 1` while `.with({ subsample: 0.5 })` applied it; now the histogram boosters have their own type (`HistGradientBoostingHyper`: no `subsample`, `maxFeatures`, `minSamplesSplit`, `minImpurityDecrease`, `leaves` or `sigma`) and both refuse those options by name. The exact boosters refuse `maxBins` and `minHessian`; `alpha` is the regressors' only and `sigma` the survival booster's; the classifiers list only their losses. Classification trees and forests (`decisionTreeClassifier`, `extraTreeClassifier`, `randomForestClassifier`, `extraTreesClassifier`, `balancedRandomForestClassifier`) take only classification criteria (before, a regression criterion was accepted and the fit threw), and the regression ones only regression criteria. Voting ensembles take `estimators`, `voting` and `weights` (`VotingHyper`; before, `mode`, `cv`, `final`, `blend` and `passthrough` were accepted and ignored, and `votingClassifier({ mode: 'stacking' })` stayed a vote); stacking ensembles take `estimators`, `final`, `cv`, `blend` and `passthrough` (`StackHyper`). `bart` has no `seed` and `BartOptions` no `key` (the fit's key was already the one source of randomness). `quantileForest` shows its defaults in `hyper` and fits rows with missing values as the forest does (before, it refused NaN). The option tables derive from the defaults (`optionTable`, new in `omai-engine/estimator`); `CLASSIFICATION_CRITERIA` and `REGRESSION_CRITERIA` are new in `omai-engine/trees`. P3-18: the stack's default final estimator stays a tree of depth 2, now said to be because `linearModel`'s binomial family takes two classes.
- P3-D3, P3-19: ETS, ARIMA and GARCH are fitted through the solver slot (`likelihoodSlot`, as the structural, Theta and EGARCH/APARCH fits already were); `likelihoodAlgorithm`, `LikelihoodOptions` and `finiteDifferenceObjective` are removed (the fused finite-difference BFGS). `etsFit`, `etsFitAlgorithm`, `arimaFit`, `arimaFitAlgorithm`, `garchFit`, `autoArima` and `autoEts` take `solver` (a value of `smoothSolvers.space`; BFGS to a gradient of 1e-6 by default, so every fit and fixture is unchanged), and `etsForecaster`, `arimaForecaster`, `autoArimaForecaster` and `autoEtsForecaster` have a `solver` hyperparameter. The states of these algorithms are `LikelihoodState` (`u`, `objective`, `gradient`; before, `BfgsState` with `x`, `value`, `grad`). The forecasters' channel tables are `ETS_FIT` (the smoothing parameters, the level, trend, one-step forecasts and errors at each iterate) and `ARIMA_FIT` (the coefficients, the innovation variance and the one-step errors at each iterate); `ArimaProblem.modelAt` and `EtsProblem.paramsAt` give them. A likelihood fit logs the gradient tensor `grad` beside `parameters`. A line search that can make no further step short of the gradient test now ends every likelihood fit `completed` with the solver's message (before: `stopped` through the slot, and `converged` through the BFGS path whenever the gradient was small relative to the start). An ETS fit of a series with no finite likelihood at its start (a constant series) ends `failed` with `params.converged` false (before: `converged`, true).
- P3-D4: the tree each step of an ensemble adds is on the tape when asked for: `ensemble/tree` (a tree record per step) for the forests, the balanced forest, the quantile forest and bagging when its members are trees, and `boost/trees` (the stage's trees, one per output) for gradient and histogram boosting. They are declared on request only, so a run that does not ask for them has the header it had. New: `fittedTreeRecord` and `isFittedTree` (`omai-engine/trees`), `TREE_RECORD_TYPE` (the value type of a tree record), `MEMBER_TREE`, `baggingChannels`, `BaggingFitChannels` and `forestFit` (`omai-engine/ensembles`). `quantileForest` is a session over its forest, one tree a step, with the forest's fit channels (before, a direct estimator whose fit was one call and declared no fit channels); its type is `ObservableEstimator` over `QuantileForestSettings`.
- P3-D5: schedules and warm starts are phases or nested runs. A soft tree's cooling schedule is one algorithm in phases (before: the stages before the last ran outside the session, which held the last stage only; after: the session steps through every stage, the state carrying `stage`, and `maxSteps` is `maxIterations` per stage). ARIMA's css-mle start and learned shapelets' Lloyd start are child runs of the first step through the new `warmStarted` (estimator/members.ts), their end kept in the state's `warm` (before: run out of sight before the run began); a warm start that diverged or failed makes the fit end so. The step counts are unchanged (`arimaFit` and `fitLearnedShapelets` add the warm start's step to their budget). The decomposable model's inner lasso is a child run of each step, and an outer stop over a lasso cut short at its 2000 sweeps now ends completed with the reason (before: converged, unchecked).
- P3-16: messages at the edges. ARIMA on a constant series (after differencing) is refused with "ARIMA: the series is constant ..., and a likelihood needs some variation" (before: "solve: matrix is singular"); the automatic searches skip such candidates as before. thetaForecaster on a series of two periods or less finds no season, as R's thetaf (before: "autocovariance: nlags must be an integer in [0, n)"), and `thetaSeason(..., 'always')` refuses it with its reason. AdaBoost (and RUSBoost) refuse infinite features under their own name (before: under the decision tree's).
- P3-17: model quantities leave the solver/ prefix. BART logs `bart/sigma`, `bart/leaves`, `bart/fitted` and `bart/splitShare` (before: `solver/...`; the sampler's `solver/rmse` and `solver/acceptance` stay); DTW k-means logs `dtw-kmeans/centres` and `dtw-kmeans/labels` (before: `solver/centres`, `solver/labels`); seasonalNaive and lagForecaster log `forecast/residuals` (before: `solver/residuals`).
- F12 (RandAugment pair): vision/random-augment.ts is removed; vision/rand-augment.ts (the stepped algorithm with the tape, torchvision's `_apply_op` conventions) keeps RandAugment and gains TrivialAugment: `magnitude: 'random'` (a level per image and operation), `space: 'wide'` (`trivialAugmentOperations`, torchvision's TrivialAugmentWide strengths, checked against torchvision in the vision/augmentation fixture) and `withTrivialAugment`. Gone: `withMovedAffine` (use `withRandomAffine`), `withRandomRotation` (use `withRandomAffine({ degrees })`), `withMovedRandAugment` (use `withRandAugment`, whose `operations` is the old `n`), `augmentMovedImage` and `AUGMENT_OPS` (use `augmentImage` and `augmentOperations`; the operation names are `color`, `autoContrast`), the fixture vision/augment and its oracle case. Before: TrivialAugment returned the draws as `augmentOps`/`augmentValues` latents and sheared about the centre; after: `operations`/`magnitudes` latents and torchvision's shear about the corner.
- F12 (dual encoders): networks/dual-encoder.ts (`dualEncoder`, `dualLosses`, `DUAL_ENCODER_DEFAULTS`) is removed; `contrastiveDualEncoder` (the traced algorithm, checked against torch, with frozen and started towers) is the one dual encoder and gains what mattered of the other: `activation` (relu, tanh), `optimiser` (an `optimisers` slot, default Adam; before, Adam was fixed), `bias` (the sigmoid loss's starting bias, default -10 as before) and the verbs `similarity`, `recall` and `score`. Linear heads over frozen features are `hidden: []`. Moving: `dualEncoder({ code, loss: { kind: 'clip' } })` is `contrastiveDualEncoder({ hidden: [], dim: code, loss: 'softmax' })`; `encodeRight(y)` is `embed(y, 'b')`; `retrieve(x, gallery, k)` is `retrieve(x, 'a', gallery, k)`; the `dual/...` channels are the `solver/...` ones (`dual/matched` is `solver/alignment`, the recall both ways is `solver/retrieval`). The torch fixture networks/dual_encoder is unchanged and passes.
- F12 (physics-informed networks): networks/physics-informed.ts (`physicsInformedOscillator`, `OSCILLATOR_PINN_DEFAULTS`, the `pinn/...` channels, and `dampedOscillation` from `omai-engine/networks`) is removed. `physicsInformedNetwork` (the traced algorithm over any `PdeProblem`) is the one PINN: the oscillator is `oscillatorProblem({ frequency, damping, initialValue, initialVelocity, horizon })` in `dynamics/pde` (with `dampedOscillation`, now imported from `omai-engine/dynamics/pde`), and `PdeProblem` gains optional `slopes` (a known first derivative, here the starting velocity), which the soft constraint adds to the data loss and the hard constraint builds in (lift `u0 + v0 t`, envelope `t^2`). The gradient steps take an `optimiser` slot from `optimisers` (before, Adam was fixed; the default is still Adam). Moving: `physicsInformedOscillator({ physicsWeight: 10 })` is `physicsInformedNetwork({ problem: oscillatorProblem(), dataWeight: 0.1 })` fitted on `problem.conditions()` and any measurements; the ReLU activation of the oscillator is not carried over (its second derivative is zero, so the equation cannot be enforced).
- svdppRecommender (fix 2's leftover): the model is its objective and the solver a slot. `svdppProblem` states SVD++'s regularised squared error as a `SmoothProblem` (the mean over the entries, the negatives drawn once; over batches for the stochastic `gradient` solver), and `solver` takes `svdppSolvers`: SVD++'s own SGD (`svdppSgd`, the default, `svdppAlgorithm` as before) beside every solver of `smoothSolvers`; `tol` (default 1e-8) stops any solver converged on the gradient of the mean objective. Before and after with the default solver: the fitted parameters are identical (checked on two settings). What changed: the fit now ends `completed` with the reason "every epoch done (n)" (it ended by the step budget), the `objective` and `rmse` channels are read from the problem (the same entries throughout; with `negatives > 0` they no longer use each epoch's fresh negatives), the solver's `gradNorm`, `step` and `lr` channels are offered, the factor channels have the role `output` of their table, and `epochs` is also the iteration budget of another solver. `factorChannels.objective` carries the quantity `objective`.

Behaviour changes from the code review of December 2026 (pass 4, agents, search, reinforcement learning, environments and anomaly detection):
- `Session.fork` at the step the session has reached starts from a copy of the state (P4-01). Before: the fork and its parent shared the live state, so an algorithm that changes its state in place (`banditAlgorithm`, search's `mctsAlgorithm`, local search, CSP backtracking) corrupted the parent: a Thompson bandit session of 60 pulls forked at 30 ended with 90 pulls on both, and an MCTS root forked at 40 visits and advanced 20 left the parent with 60. After: the parent is unchanged and continues its straight run. A fork from a past step was already right.
- `banditAlgorithm`'s histories (`actions`, `rewards`, `regret`) are journals, so every state it hands out is immutable. Before: they grew in place, and a state kept from step 30 had 60 pulls after the run went on. After: it keeps its 30. The journals of `rl` are public as `omai-engine/rl` `journal.ts` (`Journal`, `withHeads`, `headOf`, `pushHead`, `emptyHead`, `journalStats`, `divergedReturn`), where they were the private `_history.ts`.
- PPO and MaskablePPO run in the agent base (`agentSession`, `defineAgentMethod`) (P4-03). Before: their first update threw "the contract has no path 'agent/earlyStop'" (the update reported a statistic the agent did not declare; KL-penalised PPO also reported an undeclared `kl`). After: `earlyStop` and `kl` are declared metrics, and the base refuses a statistic an agent does not declare with a message that names the agent and the statistic.
- `logs: 'all'` works for every agent in the agent base, and the planners have value maps (P4-04). Before: `agent/value-map` and `agent/action-map` were declared for every agent and threw "only tabular agents have value and action maps" for the 23 of 31 sampled agents that are not tabular (bandits, DQN variants, policy gradients, SAC, TD3, DDPG) and for the planners. After: the paths are declared only for an agent whose state has maps; `gridMaps` reads a planner's values and greedy policy (`V`, `policy`) as well as a Q table, of any array type.
- Environments keep their truth through `make` and the wrappers (P4-02). Before: `make` wrapped every environment in `timeLimit`, which dropped `model` and `oracle`, so `valueIterationAgent(make(frozenLake))` threw "has no model", `mctsAgent` on a made FrozenLake threw "transitionModel: state undefined", `runBandit(make(bernoulliBandit))` threw "has no oracle", and no planner could run in the agent base. After: `timeLimit` and `episodeStatistics` keep the model (over their wrapped states; truncation changes no transition) and the oracle (read on the inner state); `transformReward` and `clipReward` keep the model with its rewards mapped (the oracle is still dropped). The planners and `mctsAgent` read the model state of an observation through `modelStateOf` (new in `rl`), so they plan on a made environment as on a bare one.
- The environment registry tags `model` and `oracle` on every entry, and `whereEnvironments` selects by them. New in `rl`: `suboptimality(env, policy, { gamma })`, the optimal value of the start less a policy's exact value. The agent base declares `eval/optimality-gap` (a dear derived path) for every environment with a model: the gap of the agent's greedy policy at its discount.
- The MDP solvers refuse a policy they cannot follow, with one check shared by `policyEvaluation`, `policyIteration(Algorithm)` and `modifiedPolicyIterationAlgorithm` (P4-07). Before: on FrozenLake `policyEvaluation` with a 2-entry policy returned 16 zeros, `policyIteration` with `{ policy: [0] }` returned `[0]` for 16 states, and a start policy of all 7s in a 4-action MDP wrote each state's mass into the next state's row; only modified policy iteration checked the length. After: a policy of the wrong length throws a `shape` error, an action outside `[0, nActions)` or a probability row that is not a distribution a `value` error.
- `tabularMdp`, `mdpFromModel` and the solvers refuse an MDP they cannot solve (P4-09). Before: an MDP with no actions gave `V = [-Infinity, ...]` and policy `[-1, ...]`, a discount of 1.5 ran 1749 sweeps to Infinity, a discount of -1 and an initial distribution of `[0.3]` were accepted. After: no states or actions, a discount outside `[0, 1]` (also as a solver's `gamma` option) and an initial distribution that is not one probability per state summing to one throw. `MdpSolveOptions.tol` documents that value iteration's tolerance bounds a sweep's change, the values being within `tol gamma / (1 - gamma)` of the optimum (P4-12).
- `graphProblem` refuses a negative or missing edge weight (P4-10). Before: on edges 0→1 (1), 1→2 (-5), 0→2 (0), uniform-cost search returned solved, cost 0, path [0, 2], while 0→1→2 costs -4 (the negative edge was never generated, so `childNode`'s check never saw it). After: the problem cannot be built, and the message points to `bellmanFord`.
- `recursiveBestFirstSearch` skips a successor already on the current path, as IDA* does (P4-11; option `cycleCheck`, default true). Before: on a 40-node random digraph three targets at depth 6 and 7 ended `budget` after 100,000 expansions where IDA* and UCS solve them; on aima-python's Romania and eight-puzzle cases it expanded up to 30 times more nodes. After: those targets are solved, and the aima-python cases give the same paths and costs with fewer expansions (`cycleCheck: false` keeps aima-python's tree search). `policyIteration`'s options no longer take the run's trace `policy`, which collided with the start `policy` (the start policy could not be passed in TypeScript).
- The Gittins agent's index horizon is capped at 2000 pulls, as `gittinsIndex` caps its own, and the bandit strategy table offers a discount up to 0.99, not 0.999 (P4-06). Before: at discount 0.999 the first 15 pulls of a 3-arm bandit took 11 s (a horizon of 6905 and a cost quadratic in it). After: the table no longer offers 0.999; at 0.99 the same 15 pulls take 1.7 s. A discount set directly on `gittinsBernoulli` above 0.99 runs with the capped horizon.
- The Gittins bisection's end reason is the bracket's width against the tolerance only when it converged (P4-15). Before: a run cut by its budget said the bracket was 'at most tol'. After: the budget's own reason is kept (`maximum number of iterations (n) reached`).
- One contamination rule, scikit-learn's (0, 0.5], for every detector (P4-13): `checkContamination` and `contaminationSpace` in anomaly/combine.ts. Before: the hyperparameter spaces offered [0.01, 0.5], `contaminationThreshold` and the fitted detectors accepted (0, 0.5], and the kernel density and PCA detectors accepted (0, 1). After: all are (0, 0.5]; `kernelDensityDetector({ contamination: 0.7 })` and `pcaDetector({ contamination: 0.7 })` throw, and a space offers 0.005.
- The outlier verb `scoreSamples` (higher is more anomalous, the opposite sign to scikit-learn's method of that name) is renamed `anomalyScores` on every anomaly detector and the elliptic envelope (P4-14). The mixture and density estimators keep `scoreSamples`, the log density, as scikit-learn has it.
- `graphProblem` carries the goal and each node's predecessors (its in-edges), so `bidirectionalSearch` runs on it. Before: bidirectional search on a graph problem had no goal state and ended in failure. After: it reaches Dijkstra's cost.
- Fixtures and golden tests (4.7): path search on three random digraphs against NetworkX (oracle/cases/search/problem.py: UCS, A*, IDA*, recursive best-first and bidirectional search reach Dijkstra's costs, breadth-first search NetworkX's hop counts); modified policy iteration and the value- and policy-iteration agents (their values and greedy actions) against the gymnasium tables of rl/mdp; `gittinsIndices` on the Gittins grid. LOF and kNN already had scikit-learn fixtures (anomaly/lof, anomaly/neighbours).
- The end-status rule in search, games and best-arm identification (P4-D6, P4-08): an algorithm's own outcome ends converged (a goal, a plan, a local optimum, an equilibrium) or completed with the reason (an exhausted space, a depth cutoff, an infeasible CSP or planning problem, best responses that cycle, the expansion, node, visit, trial, sample or pull budget); 'stopped' is left for a run stopped from outside. Before: A* to an unreachable node ended 'stopped: the search space is exhausted and no goal was found', hill climbing at its optimum 'stopped', an infeasible CSP 'stopped', LUCB at its pull budget 'stopped'. After: completed with the same reasons, and converged ('no move improves on the current state') for the local optimum. Simulated annealing whose temperature is not a number ends diverged ('the temperature is not a number'), not stopped. The search observables' failure fixtures now expect completed. Run schemas are unchanged (search, games, agents, rl).
- Agents check their options (P4-05). Every exported agent factory refuses an option it does not know (`checkOptions`, as the estimators do), and the tabular, deep value-based, policy-gradient and off-policy bases refuse a number out of its range: `gamma` in [0, 1], `alpha` in (0, 1] (a schedule is still taken), `epsilon` in [0, 1], `tau` in (0, 1], learning rates at least 0, `maxGradNorm` above 0. Before: `qLearning(env, { alpah: 0.9 })` ran with alpha 0.1, `ppo(env, { hiden: [4] })` with [64, 64], `qLearning` took alpha -1, and gamma 2 trained to a maximum Q of 2720. After: each throws an `OmaiError` naming the option. Wrappers that build one agent from another pass on only the inner agent's options: `gail` hands PPO its own (not the discriminator's), neural fictitious self-play hands DQN its own (not the average policy's), and the one-call offline fits (`behaviourCloning`, `cql`, `bcq`, `offlineDqn`, `iql`, `td3bc`, `decisionTransformer`) hand their learner (and the decision transformer its agent) all but the schedule and the run's options (`learnerOptionsOf`). A call that passed options meant for something else now throws: `alphaZeroAgent` with the training's `iterations`, a learner with `steps` or `batchSize`, `behaviourCloning` with `gamma`.
- The agent base's tape holds every part of an agent (P4-D4, P4-16). `reward` (each environment step's reward, in step units) and `return` (the return of the episode so far) are paths of its contract, declared from `trainingChannels`. Before: `logs: 'all'` had no per-step reward. After: the rewards of an episode add up to its `episode/return`. The loops inside an agent run under the step as runs of their own, kept by the session's `inner` policy: PPO's epochs (`ppoEpochs`, one inner step per minibatch with its policy loss, value loss, entropy, approximate KL and clip fraction; MaskablePPO, RecurrentPPO and the Lagrangian PPO share it), TRPO's line search (`trpoLineSearch`, one inner step per trial), the solve of `valueIterationAgent` and `policyIterationAgent` (under the session's run, at its first state) and the sweeps of `sweepingPlannerAgent` (under the step that ends a block of episodes; before, they ran on a private run recorded nowhere). Before: only the means of an update reached the tape. After: each update and plan can be played; the agents train to the same weights (a test compares a session with `trainAgent`). New in trace: `withParentRun`, `parentRun` and `innerRunOptions` (`trace/inner-runs.ts`), the parent of a loop that runs inside a step but is handed no step context.
- Agents on the estimator contract (P4-D1). New `agents/agent-tables.ts`: the agents as option tables by family, like `banditStrategies` (`tabularAgents`, `valueBasedAgents`, `policyGradientAgents`, `actorCriticAgents`, `plannerAgents`, 26 entries, and `agentTable` over them all under the tag `agent`), each entry with a space of its knobs at the factory's defaults (step size, discount and exploration; the width and depth of the networks, the learning rate and an on-policy agent's rollout; a planner's discount and budget) and properties of what it needs (its actions, discrete observations, a model). `agentMethod({ environment, agent, episodes | steps, ... })` runs any entry on any registry environment as a method of the agent base: its options are checked by name, `with` rebuilds it with the change checked, its space starts at the agent and knobs given, and an agent the environment does not fit is refused with the reason (q-learning on cart-pole: it needs discrete observations). Before: no agent could be chosen as a slot, and no agent but a tabular one ever ran through the base's checks. After: the observables table of agents runs all 26 through it (R1 to R14, every path of the contract recorded). What those checks found, fixed: the base's `rl/episode/end` event had no description and its episode records were undeclared (a contract's event can now say it ends an episode, `event({ episodes: true })`, and the schema declares the records with it); REINFORCE and A2C declared `approxKl` and `earlyStop`, and TRPO `earlyStop`, which they never report (the policy-gradient metric tables are now per agent: `KL_METRICS` for TRPO and PPO, the epochs' `earlyStop` and `clipFraction` for the PPO family).
- One Monte Carlo tree search (P4-D5). Before: three implementations, `rl`'s `mctsAlgorithm` over environments, `rl`'s `gameMcts` over turn-based games (a hidden loop, not an `Algorithm`, mutating its tree) and `search`'s `mctsAlgorithm` over AIMA games (statistics in the child nodes, its own channels, its own random stream), with three selection rules that differed in small ways. After: one `Algorithm`, `treeSearch` in the new `rl/mcts.ts`, over a `Simulator` (who moves, the legal actions, a step paying each player, an optional state key for stochastic steps); `envSimulator`, `aecSimulator` and `search`'s `gameSimulator` adapt the three models, and `mctsAlgorithm`, `mcts`, `gameMcts`, the new `gameMctsAlgorithm`, `search.mctsAlgorithm` and `search.mcts` are that one search (`mctsAgent`, `gameMctsAgent`, AlphaZero and MuZero use it through them). Each mover's discounted return is backed up for that mover (negamax in a zero-sum game, plain return for one agent); a node's visits are the sum of its actions' tries, as AlphaZero counts them (`search.mcts` used to count the expansion visit too); the tree is persistent and checkpoints with the generic codec. The tape: one channel table for all (`simulations`, `rootValue`, `best`, the `simulation` path, `visits` and `values` of the root actions), so `gameMcts` is now on the tape simulation by simulation and the three schemas are one. Changes a caller can see: `MctsState` is `TreeSearchState<S, A>` in both domains (`root.n`, `root.w` and `root.skipped` per action, children keyed by the state reached; `search`'s `root.children[i].visits` is now `root.n[i]`), `mctsChannels` of both domains are `treeSearchChannels` (float64 `visits`), `search.mcts` draws its rollouts from per-simulation keys (the same seed gives other, equally valid rollouts), and an `rl` prior is asked once per node instead of at every selection.

Behaviour changes from the code review of December 2026 (pass 5, probprog: simulation-based inference, validation and the new distributions):
- `betaNegativeBinomial`'s log pmf and entropy are exact at any count (P5-01): the log of the binomial coefficient is `-lbeta(n, k + 1) - log(n + k)`. Before: `betaNegativeBinomial(0.5, 0.5, 2).logProb(1e20)` was -46.91 (truth -69.94) and its entropy 113,119.65 (truth 3.34643). After: -69.9376 and 3.34643.
- The `zipf` sampler follows its law near a = 1 (P5-02): Devroye's acceptance test is taken in `expm1`/`log1p` form, so draws past 2^53 are no longer all accepted. Before: `zipf(1.05)` with 4,000 draws had a Kolmogorov statistic of 8.5 to 10.1 (times sqrt n). After: below 1.95 (the 0.001 level) on the same keys.
- `sbcMethod` leaves the ranks of a lost replication (a true value or posterior draw that is not a finite number) out of its state, and `result(state)` reports `lost` and needs ten replications that gave numbers (P5-03). Before: with 5 of 30 fits failing, `state.ranks` held 30 ranks, 6 of them zeros from the NaN comparisons, the status was `diverged` and `result(state).passes` was true. After: 25 ranks, `result(state).lost` is 5 and `replications` 25.
- Exact leave-future-out no longer warns (P5-04): `warning` is raised only by the approximation, when Pareto k forced a refit at more than half of the origins, as ArviZ's `lfo_cv`. Before: `method: 'exact'` always gave `warning: true`. `LfoState` carries `method`.
- Leave-future-out draws each refit from the key of the step that makes it (P5-16): the first fits from `init`'s key, a refit at an origin from that step's key. Before: every refit drew from the key `make` received, so `fork(t, { seed })` gave the parent's elpd exactly. After: a fork on a new seed refits anew; the same seed repeats. The one-call `key` option's doc no longer says `key(0)`.
- Four numeric entropies are right at extreme shapes (P5-05): `burr`, `burr12` and `exponentiallyModifiedNormal` integrate over the probabilities (the lower half through the quantile function, the upper through the inverse survival function, new `quantileEntropy` in dists/_numeric.ts), and `rice` integrates a bell of unit width around b when b >= 5. Before (ours, mpmath): rice(30) 1.42074 (1.41866), burr(0.5, 0.3) -2.48612 (-2.54547), burr12(0.5, 0.3) 9.06896 (9.15576), exponentiallyModifiedNormal(50) 4.95371 (4.93001); rice(300) was 5.08. After: within 1e-6 of mpmath; rice(300) 1.41894.
- `tukeyLambda` keeps its precision as lambda nears 0 (P5-06): the quantile is `(expm1(lambda log q) - expm1(lambda log1p(-q))) / lambda`, and the variance below |lambda| = 0.01 integrates Q(q)^2. Before: at lambda 1e-15, `logProb(-3)` -3.103772 and `cdf(0.3)` 0.584144 (logistic: -3.097175, 0.574443), and the variance was 4.4e14 at 1e-15 and 0 at 1e-8. After: the logistic's to 1e-12, variance pi^2/3.
- Parameters at a closed bound are refused where the law has no density there (P5-08): `logSeries(1)`, `wrappedCauchy(1)`, `continuousBernoulli(1)` (as `continuousBernoulli(0)` already was) and `generalisedGamma(a, 0)` throw `value` (new constraint `nonZero` and the open unit interval). Before: they built and gave NaN. `wrappedCauchy(0)` (the uniform) is kept.
- `normalInverseGamma` declares its support as a (real, positive) pair (P5-09): a new `product` support kind (coordinate j in `parts[j]`), with `inSupport` and the `coordinatewise` bijector (`bijectorForSupport` maps a product coordinate by coordinate). Before: `support: { kind: 'real' }`, so a probprog latent with this law got the identity bijector and HMC proposed negative variances. After: the variance moves on its log.
- `zipfian` samples by one running sum and a binary search per exponent, and `multivariateHypergeometric` colour by colour with hypergeometric draws (P5-17). Before: the running sum was rebuilt for every draw, and every draw permuted all the balls of the urn. Draws for a seed change; the laws do not.
- `rice` and `exponentiallyModifiedNormal` polish their inverse survival function by Newton steps on the survival function (`polishIsf`, P5-18). Before: `rice(30).isf(1e-12)` had sf 1.0012e-12; after, within 1e-13 relative. The entropy of a power-tailed count law stretches its tail integral by the tail's rate (`entropyWithTail`). The review's yuleSimon(0.1) entropy reference (12.8080) was itself truncated: mpmath with the tail integrated in log k gives 12.8124481, which ours matched already.
- One sampler for each of three laws (P5-D5): `randomOrthogonal`, `randomRotation` and `randomCorrelation` draw through `haarOrthogonal` of `numerics/linalg` (the same matrices for a key as before), `stableSample` of `stochastic` is the reparameterised draw of `levyStable` (draws for a seed change: the uniform is now the open one), and the collapsed mixture engine reads the `poissonBinomial` distribution instead of its own copy.
- `randomUnitary(key, d, shape)` and `randomCorrelation(key, eigenvalues, shape)` take a sample shape as the other random matrices do (P5-14). Before: one matrix only.
- A session refuses a configuration name outside its method's space, with the nearest name for a slip (P5-D1, P5-07; closes P4-05 for methods): `session(neuralPosteriorMethod(p), { config: { simulatons: 100 } })` throws "unknown option 'simulatons' (did you mean 'simulations'?)". Before: only the methods of `defineInferenceMethod` checked their names; `neuralPosteriorMethod`, `leaveFutureOutMethod` (`horizn`), `sbcMethod` and every other `defineMethod` ran a slip at the default and said nothing. A method whose `make` reads names of its own declares `freeConfig: true`. The check of `defineInferenceMethod` is gone (the session's covers it).
- `levenshtein` lives in `base` (new `base/edit-distance.ts`, with `nearestName` and `unknownOption`); `omai-engine/text` re-exports it as before.
- `neuralPosteriorMethod` puts a thinned bank on the tape at step 0 (`npe/bank/theta`, `npe/bank/x`: the first 256 simulated pairs, a uniform subset), and turns on `npe/observed/mean` and `npe/observed/sd` by default whenever `observed` is given (P5-D2, P5-13). Before: a default tape held the two losses only, and the posterior at the observation only when asked for.
- A fitted neural posterior's `at(x)` reports the status of the run that made it (P5-12): `neuralPosteriorOf(problem, state, summary, status)`, and `neuralPosterior` passes its run's. Before: `'completed'` whatever the run did (a diverged run's posterior said completed).
- NPE's defaults are 4,000 simulations (was 2,000) and patience 40 (was 20), and `neuralPosterior` runs at most 3,000 steps (was 1,500) (P5-10). On the five-observation Gaussian mean, seeds 0 to 2: before, runs stopped at 675 to 800 steps with sd ratios 0.82 to 1.32 and mean errors up to 0.37 posterior sd; after, they stop at 1,300 to 1,875 steps with sd ratios 0.90 to 1.14 and mean errors up to 0.25 posterior sd (about 1.5 to 2 s a fit).
- `sbcMethod` puts each replication's ranks (`sbc/rank`) and the replications lost (`sbc/lost`) on the tape by default, and takes an optional `share` (the posterior mass denser than the truth) from which `method.coverage(state, levels)` reads the expected coverage of the same replications (new `coverageOf`) (P5-D3). Before: one channel (`sbc/replications`) and no defaults, so a default tape was empty.
- `expectedCoverage` is a reading of an `sbcMethod` run over `sbcOfPosterior` (which now returns `share` too); its own simulate-fit loop is gone (P5-D3). Its coverages for a key change (each replication draws from its step's key), and a replication whose draws or densities are not numbers is left out of `replications`. The `Coverage` type moves to `probprog/validation` (re-exported from `probprog/sbi`).
- An `svi-cubo` run whose guide collapses onto a point ends `diverged` with its reason (P5-D6, P5-11): a new `runaway` test of a variational spec, read at every step; for CUBO a `_scale` of the guide below 1e-3 of `initScale`. Before (normal mean, 1,000 steps): `initScale: 0.1` ended `completed` with mean -15.4, sd 0.000 and a bound of -272; `learningRate: 0.05` ended `completed` with mean 25.2 or 79.8 and a bound of -628 or -6409. After: those runs end `diverged` ("the guide's mu_auto_scale fell to ... the guide collapsed onto a point and the CUBO estimate ran off below the log evidence it bounds"), and their posterior says `diverged`; the default runs are unchanged. The gap `mass-covering-fits-unstable` stays open.
- `looPit` refuses a log-likelihood, replication or observation that is not a finite number, and no observations, with errors that say so (P5-15). Before: a NaN threw "all tail values are the same" from the Pareto fit, and n = 0 threw "concat: need at least one value".
- The oracle checks the distributions at the edge of their parameters against mpmath (P5-D4): the beta-negative-binomial log pmf out to 1e30, the entropies of yuleSimon(0.1), zipf(1.05) and logSeries(0.999) with half their mass far out, rice(30) entropy and its isf at 1e-12, burr and burr12 with tails of index 0.15, exponentiallyModifiedNormal(50) and tukeyLambda at lambda = 1e-12. Before, the fixtures sampled only moderate shapes; the engine meets all of them (1e-8 entropies, 1e-10 to 1e-12 densities).
- New: truncated sequential neural posterior estimation (P5-D2, part b), `sequentialNeuralPosteriorMethod` and `sequentialNeuralPosteriorOf` in `probprog/sbi`. Each step is a round: a neural posterior session on parameters drawn from the prior truncated to the last posterior's highest-density region at the observation. On five N(theta, 1) observations at 7 under a N(0, 9) prior (seeds 0 to 2), four rounds of 1,000 give posterior sd 0.42 to 0.53 against the exact 0.44, where one round of 4,000 gives 0.60 to 0.83.

Behaviour changes from the code review of December 2026 (fix 6: the end-status rule where fix 3 did not reach):
- Dynamics (fix 6): a run's own end is `completed` with its reason, never `stopped` (the end-status rule; `stopped` is for a stop from outside). Before: `solveIvpAlgorithm` ended `stopped` at a terminal event ('A termination event occurred.'), `lightRayAlgorithm` `stopped` when the ray was captured, `continuationAlgorithm` `stopped` when the parameter left `pRange`, and `ilqrAlgorithm` `stopped` when its regularisation reached `muMax`. After: each ends `completed` with the same reason. `runStatusOf('event')` is now `completed` (was `stopped`), and the table of `RunStatus` in `omai-engine/trace` says `stopped` is a stop from outside (a hook, a pruner, the caller). The single-shooting doc no longer says it ends `stopped` at its iteration cap (it ended `completed` already).
- Optim (fix 6): a minimiser run as a model's fit ends `completed`, with the solver's message, when its line search stalls short of the gradient test; before, `stopped`, which the end-status rule keeps for a stop from outside. New `stallCompletes(algorithm)` in `omai-engine/optim`; `slotAlgorithm` and `loggedSolverOf` (so `loggedSolver` and `declaredSolver`) end this way, and the timeseries likelihood fits use it in place of their own mapping (no change there). The minimisers themselves (`minimize`, `bfgsAlgorithm` and the rest, `MinimizeResult.status`) still say `stopped` for a stall: multi-start and basin-hopping read it as a failed local run.
- Learn (fix 6): the models whose objective is minimised by `smoothFit` (`puClassifier` and the other weak-supervision, semi-supervised and calibration fits on the slot) end `completed` with the solver's message when the line search stalls; before, `stopped`. Found by the observables table (`puClassifier`, R4.stopped).
- Gaussian processes (fix 6): a hyperparameter search whose best run's line search stalled ends `completed` with the solver's message ('abnormal termination in line search ...'); before, `stopped`. `gpRegression({ gradTol: 1e-12 })` on noise-free data: before `stopped`, after `completed`, at the same point.
- Logic (fix 6): each procedure ends by the end-status rule, never `stopped` by its own hand. Budgets end `completed` with the reason: DPLL's decisions, CDCL's conflicts, WalkSAT's flips, the given-clause prover's clauses, Datalog's facts, the hypotheses of learning from failures. A learner that can go no further ends `completed` with the reason: FOIL stuck ('no literal improves the clause', or its clause budget spent), Metagol and learning from failures with no program in their hypothesis space. SLD resolution ends `failed` on an error no goal caught (was `stopped`) and `completed` when it has the answers asked for by `maxSolutions` ('1 answer found, as many as asked for'; was `converged`); exploring every branch is still `converged`. Martelli-Montanari unification ends `failed` on a clash or a failed occurs check (was `stopped`), as `unifyAlgorithm` already did. `ntpAlgorithm` ends `completed` on a stalled line search (through `loggedSolver`). The result records (`solve`, `cdcl`, `walksat`, `foil` and the rest) are unchanged.
- GAMs (fix 6): the outer smoothing-parameter search and the extended-family fit end `completed`, with the reason ('no step lowers the criterion, with a largest gradient of ...'), when no step lowers the criterion although its gradient is not small; before, `stopped`.
- Sampling (fix 6): the rejection samplers (`rejectionAlgorithm`, the adaptive and squeezed ones) end `completed` with the reason when the proposal budget runs out before the draws asked for ('the budget of 50 proposals ran out with 3 of 100 draws'); before, `stopped`.
- Quadrature (fix 6): `quadAlgorithm` (and `quad`'s `status`) ends `completed` with the reason ('the worst subinterval cannot be split any further') when bisecting reaches the roundoff floor; before, `stopped`. The subinterval limit is still `completed` with its own reason.
- Rule lists (fix 6): CORELS ends `completed` with the reason when its prefix budget runs out before the list is certified ('the budget of 3 prefixes ran out before the list was certified'); before, `stopped`.
- ABC-SMC (fix 6): `abcSmcAlgorithm` ends `completed` with the reason when a generation hits its simulation cap ('the generation hit its cap of 110 simulations with k of 100 particles accepted'); before, `stopped`. `abcSmc`'s posterior follows the run (was `stopped`). The posterior of `abcSmcMethod` still says `stopped` for a capped population, as the other probprog posteriors of a partial run do.
- SVMs (fix 6): `linearSvc`/`linearSvr` and the pairwise `svc` (and the one-class duals) whose smooth solver stalls short of its test end `completed` with the solver's words; before, `stopped`. A stalled problem still ranks below a converged one and above a failed one when the run keeps the worst.

## 0.1.17

Layout faults in omai-render found by a visual review of the ml-concepts site, inline maths in chart text, and two engine
items.
- Fixed in omai-engine: an unpenalised GLM on separable classes (`alpha: 0`) no longer throws from the Wald table (`pinv: input has a non-finite entry`): it returns its estimates without standard errors and `converged: false`, and `glmCovariance` is all NaN for non-finite weights.
- Added in omai-engine: `plattScaling(scores, labels, { targets: 'labels' })` fits the plain maximum likelihood of the 0/1 labels (the default, `'platt'`, keeps Platt's smoothed targets).
- Inline maths in omai-render: `$…$` TeX in any drawn string (chart and panel titles, legend and series names, axis titles, reference-line, drag-handle and point labels, player stamps, control and option labels, figure titles and captions) is typeset: italic variables, subscripts, superscripts, Greek and symbols, fractions as `a/b`. Live charts draw it as rich text and exported SVG as `tspan`s; text without `$` is unchanged, and `\$` is a dollar sign. New: `mathRuns`, `plainText`, `mathSpans`, `mathTspans`, `hasMaths` (`omai-render/maths`), `typesetOption` (for an ECharts instance of your own), `typesetSvg` and the `MathText` component.
- Changed in omai-render controls: `Choice` draws buttons only when every label is at most 10 characters and the labels, counting 2 characters of padding each, total at most 24, and otherwise a `Select` with arrows; a `Select` widens to its content for labels over 10 characters and takes the whole row over 40 (a given `width` wins). `SpaceControls` picks by the same rule. New: `fitsSideBySide`, `dropdownWidth`.
- Fixed in omai-render: a chart title is no longer drawn under its legend (a legend that does not fit beside the title goes on rows below it); `ticks.interval` on a value axis puts ticks at multiples of the step, not at the axis minimum plus multiples; a `DraggableLine` is drawn on a log axis; a named `rug` has a legend swatch in its own colour; the ends of a log axis are labelled only where they do not collide with the decades, and whole numbers there are written in full.
- Changed layout to note: `referenceLines` labels sit inside the plot (`labelPosition: 'end'` gives the old place); a vertical `DraggableLine`'s handle sits inside the plotting box; a chart whose legend moves below its title has a shorter plot.

## 0.1.16

Fixes, options, a few missing methods and some speed for the ml-concepts site (the open items after its switch to 0.1.15).
- Fixed: `sparsePca` reports its components in the order each explains most of what the earlier ones leave, with their variances measured again in that order; `projectSimplex` keeps exactly the k largest entries, so it sums to z when an entry ties with the threshold; `robustPca` stops only when the dual residual is small as well as the primal one (it could stop at a feasible point short of the minimiser, and new `dualTol` and `adaptiveRho` options control this); `ecod` sets its threshold from in-sample scores (`scoreSamples(x, { inSample: true })` scores the training rows the same way); `coralTransform` maps a single row; a zero-inflated EM fit with no features returns the weighted mean, and takes a `start`; `svgp` halves a natural-gradient step that would lower the bound under a non-Gaussian likelihood.
- Changed results to note: the `sparsePca`, `robustPca` and `ecod` fixes above change outputs; `pcaDetector` now signs its axes as `pca` does; the cosine distance from a zero vector to a prototype is 1 (it was NaN).
- Options: `weights: 'bootstrap' | 'leaf'` for quantile forests; `reweight.scale` for least trimmed squares; `average` and `l1` for `sgd`; `leaves: 'mean'` for survival boosting; `includeInit` for staged decisions; CG iterations per column; smoothing-spline `influence`; `recordRevisits` for Hart condensing; `grid: 'knots'` for the adaptive lasso path; Oja's rule in its textbook form (`start`, `normalise`, `centre`, `update`); `gapStatistic` takes a clustering built once per set; `ensembleRuleLists`; batch greedy actions, `predictorOf` and the iteration in the fitted-Q `fit` callback; nearest rounding and a custom confidence for mask sampling; a data sampler for the few-step trainers; `compareGradientMethods` reports a method that fails and runs the rest; hyperbolic geodesics spaced by Euclidean arc length; `positive` and `centre` (shrink towards a centre) in `linearModel`; `normalise` and `returnDetails` in `rotateLoadings`; `optimistic` multiplicative weights; `disconnected: 'infinity'` for geodesic distances; `affinity: 'heat'` for spectral embedding; `nNeighbors` for diffusion maps, which now return `eigenvalues` and `psi`; per-order detail in the BLEU, chrF and ROUGE breakdowns.
- Added: `multistepCoefficients` and `multistepStabilityRegion`; `coRankingCurves` (and a much faster `rnxCurve`); `histogramCvScore`; `newtonGain` and `newtonLeaf`; `survivalForestFromState`; `editOperations`; `maximalMarginalRelevance`; `temperatureWeights`, `unimaxWeights` and `epochsPerSource`; `hotellingChiSquareLimit` and `boxLimit`; `randomMasks`; `sineMap` and `withKernel`.
- omai-render: `fitRange` takes `includeZero` and `nice`; `TrainControls` takes `trained`, `stale` and `actions`; `useSettled` takes `immediateWhen`; `Readouts` takes titled `groups` with notes, in `columns`.
- Faster, with the same results: the built-in iterated maps run on plain numbers (a 30,000-point Hénon orbit 101 ms to 7 ms, a bifurcation diagram of 600 parameters 14 ms, 5,000 Lyapunov iterates of the logistic map 46 ms to 2 ms); exact t-SNE 1.6 s to 1.2 s on 240 points in 3-D.
- For agents reading the packages (`llms.txt` and `index/`): the entry points of every area are now listed (omai-engine 3,815, omai-render 513); the engine's `llms.txt` has a map by task and a program from data to figures, the render one a table of what to use to show something; a large area's page is now a contents page, with a page per folder under `index/<area>/`.

## 0.1.15

Fixes and speed for the ml-concepts site, after 0.1.14 (the requests and the reports of `OMAI_ENGINE_GAPS.md`).
- Fixed: the Box-Cox Cole-Green density is smooth in `nu` through `nu = 0` (a series for `expm1(nu r) / nu` where `|nu r|` is small, and no truncation term where it is far out), so the score and curvature in `nu` are the true ones there and a GAMLSS fit started at `nu = 0` moves `nu`; `steerCoefficients` steers one coefficient vector to any number of angles (it threw a concat shape error for more than one); `poincareDistance` is 2 asinh of |u - v| over the root of the factored denominator, so points within 1e-12 of the boundary keep their distance (a floor of 1e-15 gave 0.0096 for two deep siblings of Sarkar's construction at tau 12, where the points' own distance is 23.7), and `geodesic` is computed on the hyperboloid and is finite and on the arc there (the Mobius form gave NaN and points outside the ball within 4e-14 of the boundary), with its endpoints exactly u and v; `maskTokens` draws its random replacements without the mask id (and any other id in the new `exclude` option; `[]` is the old whole-vocabulary draw), where it took the mask id one time in V; `anisotropy` returns NaN for a representation with a zero row and `procrustesSimilarity` returns 0 for one with no variance (both threw); `reciprocalRankFusion` treats a non-finite score as a document the retriever did not return (it added 1 / (k + rank) for minus infinity too, and ranked the others with it); `intrinsicDimension` with `'mleCorrected'` averages the per-point inverse estimates over their k - 1 terms (MacKay and Ghahramani), where it divided by k - 2 as well, so a plane read half its dimension at k = 3 and now reads 2 (the Swiss roll: 2.006 and 2.007); the classical GAMLSS `cg` and `rs` algorithms keep the smoothing parameters of a cycle whose chosen ones raise the Laplace criterion (a working model far from the optimum chose wild ones for the Box-Cox power, and on two of six draws of the growth-chart data the fit fell off a cliff, a deviance of 4123 against 3498, and stayed there).
- Faster, with the same results: `expectile` is one pass over plain buffers (1.4 us on a small sample, was 16 us; a table along an axis in one call); `tabularIql` backs up on the dataset's transitions directly (80 backups on a 45-cell grid 1.2 ms, was 5.1 ms); `eulerMaruyamaLogLikelihood` takes `autonomous: true` for coefficients that do not read the time and evaluates them once on all the transitions (a network SDE on 16 paths of 100 steps 0.24 ms, was 2.9 ms; the gradient 0.35 ms, was 4.1 ms; a coefficient that reads `t` then fails with an error); `poincareEmbedding` in the ball and on the hyperboloid takes each batch as one closed-form step on plain buffers (4.5 us a step at batch 1 in the ball and 3.3 us on the hyperboloid, were 103 us and 120 us; 200 epochs on a 63-node tree about 0.25 s, was 3.4 s), with the loss and table after each step equal to the autodiff form to 1e-10; the derivatives of the Box-Cox Cole-Green family in its three predictors are written out (0.3 ms for 1000 observations, was 6.3 ms by automatic differentiation; a growth-chart GAMLSS fit of 600 points takes 0.5 s in Newton mode, was 3.9 s), and equal to the tensor route's to 1e-8 over powers from -3 to 2.5 and through zero; the Student-t family's derivatives are written out too (0.5 ms for 1000 observations, was 3.0 ms); `linprog` factors the basis once for the right-hand-side ranges instead of once per row (a 20-variable, 30-row program 3.1 ms, now 1.0 ms; 8 by 12 0.45 ms, now 0.28 ms).

### Added since 0.1.14 (survival, density, covariance, clustering)

- **Survival:** `coxLoss`, `coxLossPlan`, `coxLossObjective`, `breslowBaseline`, `coxScoreDerivatives`, `aftLocationDerivatives` (the Cox and accelerated-failure-time losses on risk scores), `unoConcordance`, `personPeriod`, `discreteHazardProblem`, `discreteHazard`, `hazardAndSurvival`, `cumulativeIncidence` (Aalen-Johansen), `coxPath`, `cvCoxPath`, `randomSurvivalForest`, `survivalForestAlgorithm`, and `gradientBoostingSurvival` in `ensembles`.
- **Density estimation:** `knnDensity`, `variableKde`, `kde` (bandwidth number or matrix, Gaussian, Epanechnikov or top-hat kernel), `bandwidthSheatherJones`, `bandwidthImprovedSheatherJones`, `densityFunctional`, `bandwidthMatrix`, `noiseContrastiveEstimation`, `rankingNce`; `gaussianKde` takes `bandwidth: 'sheather-jones' | 'isj'` and a `bandwidthMatrix`; `histogramBinEdges` has a `'cv'` rule and `{ quantiles }` equal-count bins.
- **Covariance:** `regulariseCovariance` (hard, soft, adaptive, SCAD, band, taper), `selectThreshold`, `poetCovariance`, `poetAlgorithm`, `poetEstimator`, `tylerScatter`, `mEstimatorScatter`, `studentTWeight`, `huberWeight`, `minimumVarianceWeights`, `portfolioRisk`; `covarianceEstimator({ method: 'empirical' })` on 400 by 200 takes 55 ms, was 250 ms.
- **Clustering:** `hopkinsStatistic`, `clusterwiseStability`, and a `cluster` option (type `Clusterer`) on `gapStatistic` and `stabilityIndex`.

### Added since 0.1.14 (robust and linear models, GLMs, kernels, multilabel, trees, online optimisation)

- **Robust and quantile regression:** `robustLinearModel` (Huber, Tukey, Hampel, Andrews and Cauchy norms), `leastTrimmedSquares` (FAST-LTS), `forestWeights`, `forestProximity`, `oobCurve` and the quantile regression forest.
- **Linear models:** per-feature penalty factors, adaptive and relaxed lasso, `sgdRegressor`, the normal-means posterior.
- **GLMs:** `offset` on `LearnData`; negative binomial regression with estimated dispersion and an overdispersion test; GLM residuals and influence; the glmnet path and its cross-validation for any GLM family; zero-inflated and hurdle models (EM solver) and a `hurdle` law. Fixed: `truncatedDiscrete` with non-integer bounds.
- **Kernel methods:** Nystroem landmarks by exact or recursive ridge-leverage scores or k-means centroids; SMO with a lowest-index tie-break option and the threshold recorded after every step.
- **Multilabel:** propensity-scored precision at k, `labelTree` (Parabel tree and beam search), `mlKnn`, `ensembleOfChains`, `rakel`, the pruned label powerset.
- **Trees and ensembles:** staged boosting verbs in time linear in the stages (400 stumps on 100 rows 1.15 ms, was 173 ms); second-order split search (`newtonSplitScan`, `gradientHistogram`, `histogramSplits`, `lossDerivatives`); surrogate splits (`missing: 'surrogate'`); `ngboost` (normal, Laplace, log-normal, Poisson); ordered target statistics and the `scheme` option of `targetEncoder`.
- **Online optimisation:** `coinBetting` (it throws when a gradient exceeds `gradientBound`, default 1), `coinBettingRegretBound`, `banditGradientDescent`, `runBandit`; a `start` option on `onlineGradientDescent`, `OnlineLoss` with optional `coefficients`, a `ball` option on `hindsightComparator`.

### Added since 0.1.14 (reinforcement learning, games, isotonic regression)

- **Constrained and successor methods:** `solveConstrainedMdp`, `lagrangeStep`, `primalDualPolicyGradientAlgorithm`, `episodeCurve`, `successorMatrix`, `successorFeatures`, `actionSuccessorFeatures`, `gpi`, `successorTd`, `actionSuccessorTd`.
- **Hierarchical and goal-conditioned:** `bitFlipping` (environment, registered) with `bitFlippingFeatures`, `twoLevelAgent`, `timeLimitedOption`.
- **Exploration:** `finiteHorizonValueIteration`, `evaluateNonStationaryPolicy`, `mdpFromCounts`, `rmaxMdp`, `samplePosteriorMdp`, `rmaxAgent`, `ucbviAgent`, `psrlAgent`.
- **Off-policy and model-based:** `perDecisionIs`, `weightedPerDecisionIs`, `sequentialDoublyRobust`, `fitDynamicsEnsemble`, `controlModelFromNetworks`; `ensembleSample` runs each member on its own rows only (PETS planning of 30 steps 3.0 s, was 9.2 s).
- **Others:** `psroAlgorithm`, `psro`, `matrixGame` with `observation: 'none'`, `isotonicRegression2d`, the `maximisationBias` environment, random ties and a `legal` set in `epsilonGreedy`, `legalActions` on the tabular agents, `quantileTd`, `categoricalTd`, `exactReturnDistribution`, `shortCorridor`, `tabularAdversarialImitation`, `mirrorDescentPolicyStep`, `kernelConditionalMixture`, `modifiedPolicyIterationAlgorithm`.

### Added since 0.1.14 (transformers, reasoning, decoding, scaling)

- **Interpreting transformers:** `headReadouts`, `plantedInductionCircuit`, `steeringVector`, `steer`, `ablateDirection`, `composeHooks`, transcoders and cross-layer transcoders (`transcoderAlgorithm`, `crossLayerTranscoderAlgorithm`), `attributionGraph` and `pruneAttributionGraph`, the superposition toy (`superpositionAlgorithm`, `featureDimensionality`); the SAE top-k path is faster, and `residualModel` goes through `GroupedQueryAttention` so it follows its options.
- **Reasoning and test-time compute:** majority vote and verifier accuracy, `bestOfNCurve`, `rolloutValues`, `groupAdvantages`, `grpoAlgorithm`, `stepBeamSearch`, `passAtK`, `passAtKExact`, `partialMean`, `limitedMean`.
- **Decoding and serving:** `ngramLanguageModel`, `sequenceLogProbs`, `chunkSpans`, `chunkTokens`, `jsonSchemaAutomaton`, `validateJsonSchema`, `pagedKvCache`, `contiguousKvCache`, `kvCacheBytes`, `decodeAttentionIntensity`, online softmax and ring attention.
- **Attention and positions:** `MultiHeadLatentAttention` (`attention: 'mla'` on `TransformerBlock` and `TransformerLM`), attention sinks, `rotaryFrequencies` with linear, NTK, YaRN and Llama 3 scaling, ALiBi and `ropeScaling` in `GroupedQueryAttention`, and `TransformerLM` `positions: 'rope' | 'learned' | 'sinusoidal' | 'alibi' | 'none'`. Fixed: `maskedSoftmax` gave NaN gradients for fully masked rows.
- **Sequence-to-sequence, scaling, multimodal:** `attentionScore`, `attentionWeights` (Luong's local window), `pointerGeneratorMixture`, `extendedVocabulary`, `scalingLawLoss`, `fitScalingLaw`, `computeOptimal`, `tokensForLoss`, `inferenceOptimal`, `effectiveTokens`, `dataConstrainedLoss`, `packSequences`, `packingCosts`, `documentAttentionMask`, `attentionMask`, `anyResolutionGrid`; `kBinsDiscretizer` takes `range` and `clip`.

### Added since 0.1.14 (generative models, training, alignment)

- **Diffusion:** dynamic thresholding, masked and absorbing-state discrete diffusion, RePaint inpainting with the exact conditional of a mixture, `lossWeightDensity`, `diffusionElbo`, the Tweedie posterior mean and covariance, `attentionCost` and `layerLinearCost`.
- **Flow matching and few-step sampling:** flow paths, a flow-matching trainer with minibatch optimal transport and reflow, the exact mixture flow, per-sample DDIM and Heun, consistency models, progressive distillation, mean-flow and shortcut targets.
- **GANs:** R1 and R2 penalties, conditional GANs, CycleGAN, critic fits, the Dirac GAN.
- **Autoregressive:** MADE masks with orderings and degrees, gated PixelCNN kernels, parallel decoding by unmasking (`maskSchedule`, `maskedDecode`).
- **Autoencoders and generative metrics:** free-bits and per-dimension KL, `modeCoverage`.
- **Training:** `muon` and Newton-Schulz orthogonalisation, `mixupBatch`, `fitBezierCurve`, `transformerCost`, `transformerFlops`, `roofline`, `warmupStableDecay`, `zLoss`, `scaleByTree`, `mupScales` and `coordinateCheck`, QK-norm.
- **Recurrent:** truncated BPTT with `gradientByLag` and `lagProfile`, `echoStateNetwork`, the memory blocks (`ntm*`).
- **Alignment:** the `slic` preference loss (also in the `preferenceLosses` table), `bestOfN`, `tilted`, `bestOfNRankWeights`, `bestOfNKlBound`, and `mergeModels` (average, task arithmetic, TIES, DARE, slerp, Fisher) with `taskVector` and `slerp`.

### Added since 0.1.14 (meta-learning, domain adaptation, rules, architectures, leftovers)

- **Meta-learning and multi-task:** `metaLearn` and `adapt` (MAML, first-order MAML, ANIL, Reptile) with the sine task distribution; `pcGrad`, `mgdaDirection`, `cagrad`, `combineGradients`, `multiTaskGradient`, `uncertaintyWeights`, `gradNormWeights`; `LinearSelfAttention` with its gradient-descent construction and in-context regression prompts; episodes, `prototypeClassifier`, `scoreEpisode`, zero-shot; `multiTaskRidge`; conditional, attentive and latent neural processes with Gaussian-process function tasks.
- **Domain adaptation:** `gradientReversal`, `groupDro`, `coralTransform`, `trAdaBoostClassifier`, `adaptDomains` (in `learn`).
- **Rules and architectures:** inTrees rule lists, leaf boxes, SUBSET rules, TREPAN; adaptive halting and adaptive depth, the Perceiver block, masked-LM training, algorithmic sequence tasks, weight-tied and looped transformers; expert routing with capacity and priority, soft-mixture and hash routing, shared experts.
- **Leftovers of earlier blocks:** `gaic` and `centiles` for GAMLSS, `e2KernelBasis`, `TensorFieldLayer` and `rotateIrreps`, `sigmoidContrastiveRing`, `MechanicalLagrangian` as an option of `LagrangianNet`, `graceLoss`, `graphMaeLoss`, `bgrlLoss`, `emaUpdate`, `maskFeatures`, and the `privateA`, `privateB`, `privateScale` and `mixing` knobs of `datasets.twoViews`.
- **Others:** image augmentations (`withRandomResizedCrop`, `withColourJitter`, `withRandomGreyscale`, `withGaussianBlur`, `withSolarize`, `augmentedViews`), `binaryCodes` with Hamming rescoring, `windowPairs` and `oscillatorRegimes`, `adaptPretrained`, `latentFactors`, `theilslopes`, `siegelslopes`, `grubbsTest`, `generalisedEsd`, `hbos`, `ecod` (`copod`). `theilslopes` and `siegelslopes` take x before y; the slot helpers `slotted` and `problemOf` moved to `optim/slot.ts`.

### Added since 0.1.14 (sweep: decomposition, Gaussian processes, trees, robust and survival regression)

- `subspaceAngles`, `robustPca`, `ojaPca`; `coregionalisationKernel`, `lmcKernel`, `multiOutputInputs`, `maternStateSpace`, `stateSpaceGp`, `gpConjugateGradient` (with `batchedCg`, `slqLogdet`) and structured kernel interpolation (`skiWeights`, `skiKernel`, `skiOperator`); the per-trial state of `ransacAlgorithm` and `ransacRegressor`; `bayesianLogistic`; `pcaDetector`; oblique and soft decision trees; `hartCondensing`; `fineGray`; `leastMedianOfSquares`, `sEstimator`, `mmEstimator`, `mScale`.

### From the site's catalogue: fixes and omai-render helpers

- **omai-render, new:** `segments` (separate line segments as one layer) and `columns` (bars of precomputed heights at numeric positions) in `charts`; `fitRange` in `figure`; `useHeldRange` and `heldRange` (an axis that holds still, reset by a key), `TrainControls`, `ResponsiveChart`'s `height`, and a `colour` dot and titled `group` on readouts in `react`. `useSettled` (already exported) now defaults to 200 ms.
- **New methods:** `fittedQIteration` and `fittedQIterationAlgorithm` in `rl`; `smootherWeights` (the weights of any linear smoother) in `stats/smoothing`; `rbfSpectralDensity`, `maternSpectralDensity` and `spectralMixtureDensity` in `kernels`; `rotationCriterion` and `rotateLoadings(..., { algorithm: 'pairwise' })`; `tippingRvm`; the `bayesErrorSamples` option of `gaussianClasses`.
- **Fixed:** `sparsePca` reports its components in order of explained variance; `fit` and `fitAlgorithm` throw on a dataset they count no rows in (they trained nothing and reported `completed`), and a run whose loss is NaN now stops as `diverged`.
- **Fixed (changes extended isolation forest scores):** an extended isolation tree stopped at a hyperplane that missed every row. It now keeps the split, with an empty leaf on one side, as Hariri's reference code does. New option: `extensionLevel` on `isolationTree`, `isolationForest` and their algorithm.
- **Documented:** what `returnLevel` measures from; how fixed share's rate converts to Cesa-Bianchi and Lugosi's.

## 0.1.14

The variational inference build-up: the programme is `docs/probprog/svi.md`, the survey `docs/probprog/svi-survey.md` and
the audit of what omai had `docs/probprog/svi-audit.md`. Each wave of the programme adds its entries here.
- Added, for the ml-concepts site (the requests of `OMAI_ENGINE_GAPS.md`), in five blocks:
  - Reinforcement learning: the episode lists of a training run are shared journals, so `trainingAlgorithm` is linear in the episodes (`recentEpisodes`); `nStepTd`, the traces of the last step of an episode, `init` for `policyEvaluation`; `empiricalMdp`, `tabularIql` and `tabularBehaviourCloning`; tabular POMDPs (`pomdp`, `tigerPomdp`, `beliefUpdate`, exact and point-based value iteration); `trpoLineSearch`; `aecGame`; `daggerPolicy`; `transformTransition` and `potentialShaping`; `preferenceRewardModel`, `preferenceProblem` and `selectQuery`; `eulerMaruyamaLogLikelihood`.
  - Statistics and models: `expectile`; the Box-Cox Cole-Green distribution `boxCoxColeGreen` and the families `gamlssBccg` and `gamlssExtended('bccg' | 'bccgLog')`; the cluster count of `kMeans` and its relatives is no longer capped at 20 (`clusterCount`); `LagrangianNet` evaluates a batch in one pass (`lagrangianAccelerations`, `lagrangianEnergies`), the decision transformer trains about 40% faster, the multinomial probe about 10 times faster (its `params.covariance` is now read lazily).
  - Losses and samplers: `infoNce` takes `extraNegatives`; `sigmoidContrastive`, `matryoshkaLoss`, `selfDistillationLoss`, `updateCentre`, `dgiLoss`; `patchMask`, `maskToPixels`, `visibleIndices`, `maskTokens`, `spanMask`; `reciprocalRankFusion`.
  - Geometry and metrics: `canonicalCorrelations`, `meanCca`, `svcca`, `pwcca`, `procrustesSimilarity`, `anisotropy`, `purity`, `intrinsicDimension`, the disentanglement scores (`mutualInformationGap`, `modularity`, `sapScore`, `dciScores`, `betaVaeScore`, `factorVaeScore`), `prequentialCodelength` and probing (`trainProbe`, `onlineCodelength`), the Poincare and Lorentz operations, `riemannianSgd` and `riemannianAdam`, spherical harmonics with Wigner D and Clebsch-Gordan (`sphericalHarmonics`, `wignerD`, `clebschGordan`, `tensorProduct`), `circularHarmonicBasis` and `steerCoefficients`, PCA frames (`pcaFrames`, `canonicalPose`, `frameAverage`).
  - Graphs, knowledge graphs and logic: `walkMatrix` and `netmf`, `node2vecEmbedding`, `walkCooccurrence`; TransH, TransR, RESCAL, CP, SimplE and TuckER in `trainKg` with the margin, negative-sampling and cross-entropy losses; `sarkarEmbedding`, `poincareEmbedding`; `weightedModelCount`, `semanticLoss`, `compileDdnnf`; annotated disjunctions and `compileProblogQuery` in ProbLog; `hingeMrfMap`, `groundSoftLogic`, `learnSoftLogicWeights`; aggregate parents (mean, max, mode, count, noisy-OR) in plate models.
- Fixed: `logNdtr` has a derivative that does not overflow for large positive arguments; the quantisers clip only what falls outside the integer range, as `torch` does; the classical GAMLSS algorithms (`cg`, `rs`) start at the model's start, with a damped retry of the Newton step; the Fokker-Planck generator is the Ito form with the Sharfetter-Gummel flux; `tensor(values, shape)` throws a clear error instead of reading the shape as options; the derivative of `elu`, `selu`, `celu` and `leakyRelu` at 0; the nucleolus no longer stops at a vertex that is not optimal when a settled coalition and its complement are both in the program.
- Tests: the bit-for-bit hash pins of the engine and their helper `testing/pins.ts` are gone. Each was brittle: a hash cannot say how far a number moved, and the last bits of `Math.sin`, `exp`, `log` and `pow` differ between arm64 and x64. Their files are now `*.references.test.ts`, which hold the code to the definition written out by brute force (a scan, a table, a recurrence, a pair-by-pair sum), to closed forms and published test vectors, to planted truth, and to invariants (agreement of two routes, orderings, tilings, stationarity of a fit), all with tolerances that hold on either architecture.
- The suite of the variational programme (wave 2a): `probprog/variational/suite` with 32 targets in 12 difficulties (conjugate, correlated,
  funnel, heavy tails, multimodal, discrete latent, non-conjugate, constrained, high-dimensional, hierarchical, nonparametric,
  identifiability), each a model with a reference that is not a variational fit (closed forms, quadratures, analytic marginals, two stored
  NUTS runs with their provenance), a named tolerance rung with its reason and the settings declared to differ from it (`defineViTarget`,
  `viTargets`, `viTolerance`); settings read from the registry by rules (`viSettings`: the default grid of 33 and the `all` grid of 97, every
  guide and estimator pair); the matrix `viMatrix` and `viCoverage` (a verdict per cell: agrees, differs as declared, refused with the
  registry's reason, diverged, unconverged, wrong, and the mean error, sd ratio, ELBO gap and drift behind it); `vi-gaps.ts` (the thirty
  gaps of the audit and four found by the suite, each with the cells it claims, `viGapsRefusing`, `unclaimedFailures`); `make vi-digest` and
  `make vi-digest-check` against `docs/probprog/vi-digest.json` (1,056 cells, bit-identical across processes), `make vi-report` and `make vi-report-check` for the generated
  `docs/probprog/vi-status.md`; `scripts/digest-common.ts` holds what the EP digest and the VI digest share.
- Wave 2b, gap 1: the objective of `autoMixtureNormal` is now the ELBO of the mixture. The guide scored the joint density of
  component and latent, log pi_c + log q_c(z), which leaves out the entropy of the component given the latent, so with K
  components the ELBO ended above the log evidence by about ln K on a unimodal posterior (normal-normal: +0.670, +1.075, +1.363
  for K = 2, 3, 4, with the components lying on each other). The latent now scores log q(z) = log sum_c pi_c q_c(z), through
  the component site, so the objective is an unbiased estimate of E_q[log p(z, x) - log q(z)] with the same enumeration and
  gradients: at the optimum it is below the evidence for every K (-0.022 at K = 2, 3, 4) and a skewed two-mode target still gets
  its weights and modes. The registry declares `bound: 'lower'` for the guide, without the note. Values of every other
  guide and estimator are unchanged; the mixture guide's numbers change by design. The guide's own log density is now the marginal
  one, so `guideRatios` (the diagnostics of wave 2d) reads it directly and no longer sums the component out itself, and the
  diagnostics find the bound of the mixture guide valid where they found it violated.
- Wave 2b, gap 2: `traceMeanFieldElbo` sums out the model's finite discrete latents. It traced the model without enumeration, so
  the assignments of a mixture were drawn from the prior and the objective was wrong (ordered mixture: mean error 8.04 reference
  sd, ELBO gap -87.3; clutter problem gap -22.6). It now runs the particle of `traceElbo` (the model under enumeration, its joint
  contracted) and keeps the closed-form KL for each continuous site whose model density does not vary with a discrete latent:
  ordered mixture 0.09 and -0.6, clutter -1.3, the numbers of the plain estimator. A model with no discrete latent takes the old
  code path and its values are bit-identical. The registry declares `discrete: 'enumerate'` and `reparameterised: true` for the
  entry (the gradient is pathwise only), and its `check` no longer refuses a model with a discrete latent.
- Wave 2b, gap 10: the over-dispersion of `importanceWeightedElbo` is explained and documented, not changed (no defect in the
  bound or its gradient). Two causes, measured: the pathwise gradient keeps a score term with mean zero and a signal-to-noise
  ratio that falls with K, so a constant-step fit is wider than the optimum of its own bound (normal-normal, whose optimum is the
  posterior: sd ratio 1.12 at K = 5, 1.26 at 20, 1.94 at 50, against 1.013 for `dregElbo` at 5 and 20 and for sticking the
  landing; logistic regression 1.09 to 1.48 against 0.98 to 1.03), and the guide that maximises the K-sample bound is wider than the
  ELBO's where the posterior is not Gaussian (ordered mixture: up to 2.2 at K = 5 with DReG too; Bayesian network 3.0). The
  TSDoc of the estimator, the registry notes of `importanceWeighted`, `renyi` and `dreg`, and the description of the `numParticles`
  knob of `svi` say that the number is the K-sample bound (tighter than the ELBO of the same guide), and that `dregElbo` (the
  `svi-stl` method with `estimator: 'dreg'`) is the way to the tight gradient of the same bound.
- Wave 2b, gaps 11 and 16: the tape of the variational methods says what its numbers are. The description of `svi/elbo` is built
  from the `bound` of the registry entries the configuration is made of: for `autoDelta` and `autoLaplace` it is the log joint at the
  mode and not a bound on the log evidence (it was +25.5 nats on the centred eight schools, +18.9 on radon), otherwise the estimator's
  own bound with its note (the K-sample bound for `importanceWeighted`, `renyi` and `dreg`). `svi/loss` is declared as minus `svi/elbo`,
  which is what it always logged, and no longer as the surrogate; the surrogate's own value is a new path, `svi/surrogate` (logged
  when asked for: it equals `svi/loss` for the plain estimators and sticking the landing, and differs for `dreg`, and for the graph
  and enumerating estimators with a guide site that is sampled). No existing path or series changed.
- Diagnostics of a fitted guide (programme wave 2d; gaps 8, 9 and 15 of the audit; omai-engine, `probprog/variational/diagnostics` and the posterior
  builder of `variational/methods`): `psisKhat` (the Pareto k-hat of the importance ratios p(x, z) / q(z) at draws of the guide, Yao et al. 2018, with the
  importance ESS and the importance-corrected means and standard deviations next to the guide's), `importanceBound` (the importance-weighted log evidence
  with its standard error, the ELBO from the same draws and the gap between them), `diagnoseGuide` (both from one set of draws, with a one-line verdict
  in plain language, `flagged` for k-hat above 0.7 and `warned` for the band between and for a guide the correction finds too narrow, too wide or off in a mean),
  `guideRatios` (the draws and the ratios, with q the marginal over the mixture guide's enumerated component) and `variationalSbc` (variational SBC after
  Yao et al.: the ranks of the truth among draws of the guide fitted to each simulated data set, tested for uniformity by `sbc` of `probprog/validation` and for
  symmetry by a randomisation test, with a verdict per marginal: calibrated, biased, too narrow, too wide). Checked against the closed-form posterior and
  evidence of a normal model (exact guide: k-hat 0, no gap; ELBO below the evidence by the closed-form KL; corrected moments recover N(1, 1/2) from a wide
  guide), against `paretoSmoothedWeights` on the same ratios, against Pareto-tailed ratios of known shape, and against the closed-form mixture density.
  The posterior of every variational method now says what happened: `status` is the run's (`converged` when the tolerance is met, `diverged` on a
  non-finite bound or parameter, `completed` at the budget; `fitStatus` is the one mapping, and takes the driver's own signals where it gives them),
  `diagnostics.finalElbo`, `diagnostics.bound` (what the number is, from the registry: `lower`, `upper`, `surrogate`, `none`) and `diagnostics.statusReason`,
  and `logEvidence` is the averaged bound for an objective that is a bound, its kind stated in its `method` (never for a point mass or the mixture guide).
  New knobs `diagnose` (default off: nothing else changes) and `diagnoseDraws` run the importance checks on the posterior (`diagnostics.fit`: k-hat, ESS,
  evidence, gap, the verdict, and whether the reported bound exceeds the importance-weighted evidence, which it does for the mixture guide, audit gap 1),
  and set `logEvidence` to the importance-weighted estimate; `diagnoseFit(posterior)` does the same for a posterior already built. Existing runs are
  unchanged: the baseline of 205 method runs and 68 `svi()` runs differs only in the new fields, the two new knobs and one status (`converged` for a run whose
  `tol` was met).
- Variational Bayesian neural networks (programme wave 3d, built early): `nn/variational` with `BayesLinear` (mean-field Gaussian
  weights and biases, a Gaussian prior, KL to the prior in closed form), the three forward estimators of its pass (weight
  sampling, local reparameterisation, flipout; the `bayesEstimators` table), `bayesianMlp`, `networkKl`, `GaussianNoiseHead`, the
  ELBO of Bayes by Backprop (`bayesianElbo`, `meanNll`, `klPenalty`, `klWarmup`, Gaussian and categorical likelihoods), the Monte
  Carlo predictive (`mcPredictive`) and a last-layer Laplace approximation of a trained network (`lastLayerLaplace`); the
  estimators `bayesByBackpropRegressor` and `bayesByBackpropClassifier` on the trainer base; the `penalty` of `fit` and of the
  trainer base now receives the training step. Verified against Bayesian linear regression (exact posterior mean and diagonal
  precision standard deviations, exact Laplace predictive and evidence), with gradient checks and sampling checks of the
  three estimators.

Stochastic variational Gaussian processes (omai-engine, `gp`, wave 3c of the programme built ahead of the restructuring; gap 27 of the audit): `svgp`
(an estimator on the iterative base) and `svgpAlgorithm` fit q(u) = N(m, S) over the values at M inducing inputs, whitened or not, by minibatches of
the bound scaled by N / B, with the optimiser slot (`optimisers`, `schedules`; Adam by default) on the inducing inputs, the kernel's hyperparameters,
the likelihood's parameters and the Cholesky factor of S, or with natural-gradient steps on (m, S) (Salimbeni et al. 2018; the step is
`naturalStepFullRank`). `svgpLikelihoods` is the table of likelihoods: Gaussian (closed-form expectation), Bernoulli (probit or logit), Poisson,
Student-t and ordinal probit, the others by Gauss-Hermite quadrature over each point's marginal. `svgpElbo`, `svgpTerms`, `svgpFullBound`,
`svgpMarginals` and `svgpOptimalQ` (Titsias's closed-form optimum) expose the bound; the tape logs `svgp/elbo`, `svgp/expectedLogLik`, `svgp/kl`,
`svgp/hyper`, `svgp/likelihood` and `svgp/inducing`. Checked against the exact GP (the bound at the optimal q is the exact log marginal likelihood to
1e-8 for Z = X, the predictions agree to 1e-6), the sparse VFE bound, the unbiasedness of the minibatch bound, EP and NUTS on a Bernoulli problem, and
finite differences of the bound in every parameter.

Wave 1, the structure (omai-engine, `probprog/variational`, new; no change of behaviour, proved by a baseline of 205 method runs, 68 runs of `svi()`, an
amortised guide, VMP and the check verdicts of every kind on the 27 benchmark models, identical to the last bit before and after): the variational code is one
folder, `omai-engine/probprog/variational` (`registry/`, `estimators/`, `guides/`, `engines/`, `methods/`, and `diagnostics/`, `params/`, `suite/` empty for
the next waves), moved with `git mv`; `omai-engine/probprog` and `omai-engine/probprog/inference` export every name they exported. New: a registry of three
tables, `estimators` (8 entries), `guides` (10) and `inits` (2), built with `defineEstimator`, `defineGuide` and `defineInit`, each entry declaring its summary,
a `check` verdict, its knobs as a `Space`, `bound` (`lower`, `upper`, `surrogate`, `none`), `discrete` and `reparameterised`; the guide choice, the guide knobs,
the estimator choice and the Laplace start of every method are reads of the tables, not of lists kept in five places. One factory, `variationalMethod`, builds
`svi`, `svi-trace-graph`, `svi-trace-enum`, `svi-stl`, `svi-renyi`, `svi-structured`, `svi-mixture` and the amortised method from a `VariationalSpec`, with one
posterior builder (`variationalPosterior`); `variationalMethod`, `guideMakers`, `guideKnobs` and `optimiserKnobs` are public. The plain `svi` method gains
what the family has (the low-rank, flow and Laplace guides, `schedule`, the gradient variance, `svi/gradNorm`, a hand-written guide through its options)
with defaults that reproduce its old runs; `autoLaplace` is reachable from a method; `optimiser` is accepted by `SviOptions` (`optimizer` stays as an alias) and
`svi-natural` takes `guide` as well as `family`.

Wave 2c, the driver and its safety (omai-engine, `probprog/variational/engines` and `methods`; gaps 3, 4, 5, 6, 7, 17, 19 and 25 of the audit; every number
it quotes was measured before and after, the audit's 666 runs being the starting point). A run of `svi` that goes wrong now ends `diverged`, with the state rolled
back to the last parameters whose ELBO estimate was healthy, instead of ending `completed` or throwing from a distribution constructor: a non-finite estimate
or gradient, an estimate far below the running median of the last 31 (`blowUp`, default 100 scales), a step that would take a parameter beyond `maxParam` (1e6
on the unconstrained scale), and an estimator that throws once the run has started (five runs of the audit threw "scale must be positive"; the RealNVP flow that
reached an ELBO of -2.4e17, an sd ratio of 9e29 and a mean error of 9e9 is flagged at step 384 to 977 with its reason). The `tol` rule reads a moving average of the
ELBO (time scale `window`, 50 steps), checks every `window` steps, needs `patience` quiet checks (3) and `minSteps` (100): it stopped at step 2 with sd ratios of 0.007
and mean errors up to 7.7 before, and stops at 350 to 450 steps with errors up to 0.3 at `tol` 1e-2. A run that used its budget is judged by a trend test on block
means of the whole ELBO trace: `completed` when it is no longer rising significantly, `stopped` (reason `budget`) when it was (Poisson regression at the default
learning rate, mean error 1.42, and the Gaussian process at 9.5 and 8.4 now say so; `svi()` of 25 to 40 steps says `stopped`). `restarts` runs independent starts for a
pilot of `restartSteps` and continues the best by the median of its last 31 estimates (the Gaussian-process regression at seed 3, 244 nats under the evidence from one
start, is within 8 with eight; the tape logs `svi/start`). `clipNorm`, `warmup`, `average` (a running average of the parameters read by the posterior), `initScale`
and an `init` strategy (`median`, `mean`, `prior` beside `random` and `laplace`) are knobs, all defaulting to the old behaviour. `sviSignals` and `sviParams` give
a state's status, reason, whether it settled, the restarts, the winning start and the final smoothed ELBO. `svi-natural` takes its step by a line search on the
sampled ELBO (`lineSearch`, 8 halvings) and no longer diverges silently on models that are not conjugate to a Gaussian guide (mean errors of 1e16 on gamma-Poisson,
3e5 on the ordered mixture, 253 on Poisson regression, 2.5e4 on radon, 4e6 on the network and 1.5e7 on the Gaussian process became 0.02, 0.03, 2.0, 0.31, 1.4 and 3.1 at
400 steps); its check is unchanged. The index draw of a subsampled plate is `random.subsample`, in time proportional to the batch (0.97 ms per step at n = 20,000
with batches of 200 became 0.14 ms; seeded runs of subsampled plates draw other batches), and `subsample` is a knob of the variational methods. `svi()` refuses a model
with no continuous latent site with the method's sentence.
- Wave 3b, forward-KL family (gap 27, part): four estimators in the `estimators` table and four method kinds. `forwardKl` (`forwardKlElbo`,
  kind `svi-forward-kl`) is the wake-phi step of reweighted wake-sleep (Bornschein and Bengio 2015): the guide is fitted to the forward KL
  by self-normalised importance weighting of its own held draws, so it needs no reparameterised sampler and works for discrete guide sites;
  `bound: 'none'`, and the reported number is the importance estimate of the log evidence; `modelStep: 'wake'` adds the wake-theta gradient of
  the model's own parameters. A Gaussian guide fitted this way matches the posterior moments (conjugate normal: mean 0.9955 and sd 0.7043
  against 1 and 0.7071), and on a bimodal posterior it covers both modes (mean -0.006, sd 1.99, the grid's moments 0 and about 2.0) where the
  ELBO fit from the same start picks one (mean 1.91, sd 0.17). `cubo` (`cuboElbo`, `svi-cubo`) is the chi upper bound of Dieng et al. 2017 in
  the log-sum-exp form, `bound: 'upper'` (`svi/elbo` is minus the estimate, so `svi/loss` is the bound); `chiUpperBound` evaluates it on the draws
  of a fitted guide, next to `importanceBound`'s lower estimate. `fDivergence` (`fDivergenceElbo`, `svi-f-divergence`) is the f-VI objective of
  Wan, Li and Hovakimyan 2020 with the generator table `fDivergences` (reverse and forward KL, Hellinger, chi-square, Jensen-Shannon, total
  variation, alpha): the reverse-KL generator has the gradient of `traceElbo` at a fixed key to 1e-10, the forward-KL generator the closed-form
  gradient of KL(posterior || q) in expectation; `bound: 'none'`. `tailAdaptive` (`tailAdaptiveElbo`, `svi-tail-adaptive`) is the tail-adaptive
  gradient of Wang, Liu and Liu 2018 with the paper's rank weights or Pareto-smoothed weights of a tail-limited power (k-hat from
  `paretoSmoothedWeights`); `bound: 'surrogate'`. The mass-covering objectives are estimated from the guide's own draws and have no signal where
  the guide has no mass: from a narrow start far from the posterior the f-divergence and CUBO fits ran away, from a broad one (`initScale` 1)
  they recover the posterior, and the entries and the methods say so. No existing number changed.
- Wave 3b, deterministic ADVI and linear-response covariances (gap 27, part): `dadvi` (kind `svi-deterministic`, `deterministicSviMethod`) fits
  a mean-field or full-rank Gaussian on the unconstrained scale by maximising the sample-average ELBO over S base draws held fixed
  (Giordano, Ingram and Broderick 2024) with the library's L-BFGS: a smooth deterministic objective, no step size, a gradient at rounding
  level at the end (a correlated Gaussian: 13 to 18 iterations, 0.1 s). The knobs are `guide` (the Gaussian guides of the registry), `draws`
  (S, default 30), `matchMoments` (centre and whiten the draws, which makes the objective exact for a Gaussian target), `seed`, `optimiser`
  (`lbfgs`), `maxIterations`, `gradTol`, `initScale`, `init`, `checkDraws` and `linearResponse`. The fit record reports the objective at the
  solution, its standard error (sd / sqrt(S) of the S terms), the ELBO of the same Gaussian on fresh draws and the finite-S bias, the
  optimism of the optimum on its own draws (Poisson-normal target against a quadrature ELBO: 0.13 nats on average at S = 6, 0.02 at S = 100).
  Against closed forms: the mean-field sd of a correlated Gaussian is sqrt(1 - rho^2) and the full-rank factor the Cholesky factor of the target, to
  1e-8. `linearResponseCovariance(model, fit)` (Giordano, Broderick and Jordan 2018, and its deterministic-ADVI form) corrects the covariance
  by the mean block of the inverse of minus the Hessian of the objective over all variational parameters: the exact covariance of a Gaussian
  target to 1e-6 (rho = 0.95 and a three-dimensional case with unequal variances, for both families, even from the parameters of a stochastic
  `svi` fit through `gaussianFitOf`), and on the logistic regression benchmark standard deviations within 1.5% of the grid quadrature
  (0.3423, 0.3729, 0.3114 against 0.3454, 0.3723, 0.3157; the mean-field fit has 0.3298, 0.3786, 0.3076). A point that is not a
  maximum of the objective is refused with the reason. `svi/elbo` of the method is the sample-average ELBO, described on the contract as not a
  bound; the paths of its own are `dadvi/*`. No existing number changed.
- Wave 3a, gaps 21 and 22: typed parameters of a guide and the tensor sweep of the variational files; no number moves. The wave-1 baseline
  script (205 method runs, 68 plain `svi()` runs, the amortised guide and VMP; 143,708 values) and an extra baseline for what it does not reach
  (the loop's knobs, restarts, averaging, a serialised and resumed state, the natural-gradient algorithm, a simplex point mass, a subsampled
  plate, the structured guide's 25 structures, the learned baseline with a parent; 8,790 values) give the same numbers, tape paths and
  refusal sentences before and after, compared with `Object.is`; the plain `svi` runs take within -1.6 to +2.8 percent of the time (minimum of
  three runs of 31, six cases). New: `omai-engine/probprog/variational/params` (`GuideSpec`, `GuideParams`, `guideSpec`, `fromRecord`,
  `toRecord`, `constrain`, `unconstrain`, `OptimiserState`, `typedOptimiser`, `checkDraw`, `Constrained` and `Unconstrained`). A guide's parameters
  are declared once as a spec (a family per site: `meanField`, `delta`, `fullRank`, `lowRank`, `laplace`, `structured`, `flow`, `mixture`,
  `encoder`, `discrete`, `count`, or `free`; its support, its shape, the key of each tensor) and held as one typed record per site; a tensor that is not floating
  point, or whose shape disagrees with its family or with the site the guide declares, is an `OmaiError` with code `shape` that names the site
  when the run starts (`initParams` of the wrong shape included), where it used to surface in an operation or not at all. `SviState.params`,
  `.good` and `.averaged` are `GuideParams<'unconstrained'>` and `GaussianNaturalState.params` is `GuideParams<'constrained'>`; `SviState.optState`
  is `OptimiserState`; `SviResult.params`, `sviParams`, the tape (`svi/params/*`) and the serialised state keep the string-keyed form, so a stored
  state restores; `sviGuideParams` and `guideSpecOf` are new. The guides declare `paramsKind` and the registry entries `params`. `particle`
  checks each draw of the guide against the event shape and the plates of the model site that takes it, and when the model fails on a draw it
  names the draw that does not fit. The methods read the constrained parameters of a state from the spec, not from a second run of the guide.
  The sweep: the hand-built numeric arrays of the variational files became tensor operations where they were data (the diagonal natural step,
  the digits of an enumerated cell, the learned baseline's recursive least squares, the masks and initial parameters of the structured guide,
  the marginals of the Laplace fit, the draws of a hand-written guide, the Pathfinder weights, the argmax of the mixture guide) and the rest is
  classified in the report of the wave. API: `naturalStepDiagonal`, `laplaceFit`, `laplaceAt`, `renyiBound` and the Gaussian of
  `structuredInitialParams` take tensor-likes; `GaussianStep` and the `mean` and `variance` of `gradientMoments` are tensors, not typed arrays.

- Wave 3b-ii, gap 18: an automatic guide for discrete latents, and the ways to fit it. `autoDiscrete` (registry guide, group `discrete`,
  `discrete: 'score'`, `bound: 'lower'`) is mean field over every latent site: a normal on the unconstrained scale for each continuous
  site, and for each discrete one a Bernoulli, a categorical (any finite integer range, shifted to its lowest value), a one-hot
  categorical or a Poisson (the integers from some value up, which `guideSites` refused) with learned logits or rate per element of the
  site's plates, so a subsampled plate subsamples them. `traceDiscrete` (`discreteElbo`) sums over the joint states of the guide's discrete
  sites when they fit in `maxCells` and otherwise scores them with the Rao-Blackwellised score function and a baseline, the choice made once
  from the cells of the guide (`svi/diag/enumerated`). `relaxed` (`relaxedElbo`) is the Concrete / Gumbel-softmax relaxation (Maddison et
  al. and Jang et al. 2017) of the Bernoulli and one-hot sites of the guide and of the model, with a temperature and an annealing schedule
  (`temperature`, `temperatureEnd`, `annealSteps`, `anneal`): the model is evaluated on the relaxed values, its prior at the site replaced by
  the Concrete one, and the objective is the ELBO of the relaxed model, so the entry declares `discrete: 'relaxed'` and `bound: 'none'`.
  `straightThrough` (`straightThroughElbo`) draws exactly hard values and passes the gradient of the relaxed draw, the model scoring the
  hard value under its own discrete density, so its number is the ELBO of the discrete guide (`bound: 'lower'`, with a biased gradient).
  Validity: a relaxed value stands for a discrete one only where the model reads it through a smooth function (a `oneHotCategorical`
  contracted with a matrix, a `bernoulli` used as a number). `relaxationReport` runs the program with a tagged interior value at each site
  and records the operations that read it as an index (`take`, a cast to an integer) or through a step (a comparison): the methods
  `svi-relaxed` and `svi-straight-through` refuse an integer `categorical` site, an index use (both) and a step use (the Concrete one), naming the
  site and the operation, where the straight-through form evaluates only the hard values and accepts the step. The kinds are `svi-discrete`
  (`estimator`: `auto`, `score`, `enumerate`), `svi-relaxed` and `svi-straight-through`, on a `VariationalSpec.check` hook (a method for
  discrete latents has no use for a continuous one: the other SVI methods still refuse a model with none), and `svi()` accepts `autoDiscrete`
  on a model with only discrete latents. Verified against references that do not use the code: on a mixture of three rows and three components
  (27 joint states) the exact ELBO and its gradient by enumeration, which the score-function estimators match (the plain one, the
  Rao-Blackwellised one with each baseline: every coordinate within 2 standard errors), and the fit by enumeration recovers the exact
  posterior marginals to 0.02 with an ELBO within 0.01 of the log evidence; a coupled model whose mean-field optimum, from coordinate ascent
  written in plain numbers, is reached to 0.01 with an ELBO 0.026 below the evidence; the best Poisson on an unbounded site found by search; the
  Concrete ELBO of one binary site by quadrature (its estimates average to the integral, its fit reaches the integral's optimum, whose
  logit error against the exact posterior falls 0.395, 0.275, 0.215, 0.175 over temperatures 2, 1, 0.5, 0.25) and the reparameterised
  gradient against finite differences (1.3e-9); the straight-through value is the exact ELBO in expectation. On the ordered mixture benchmark
  `svi-discrete` gives the means -1.83 and 2.28 of `svi` (-1.86 and 2.29). The suite's `viFamilyOfGuide` has
  `autoDiscrete: 'mean-field'` (the one line of the suite this change needed), and the default grid has five settings more (33 to 38:
  `autoNormal/traceDiscrete`, `autoNormal/vimco`, `autoNormal/relaxed`, `autoNormal/straightThrough`, `autoDiscrete/trace`), so
  `make vi-digest-check` lists their cells as new until the digest is accepted.
- Wave 3b-ii: VIMCO (Mnih and Rezende 2016). `vimcoElbo` (registry `vimco`, `bound: 'lower'`, `discrete: 'score'`; method `svi-vimco`) is the
  importance-weighted bound of K draws with the score function for the guide's non-reparameterised sites and, for each draw, the bound
  recomputed with that draw's weight replaced by the geometric mean of the others' as its baseline (`vimcoBaselines`), the reparameterised sites
  keeping their pathwise gradient. Against the exact bound of the 27-state guide (the sum over all 27^K tuples of states) its gradient is
  unbiased at K = 2 and 3, with and without the baseline; the baseline cuts the total variance 13.9-fold at K = 3 (34.7 against 481.5), and
  it is below the plain score-function ELBO averaging the same three draws (124). The same point measured for the library's other control
  variates (total variance of the gradient, one draw): plain 370, moving average 72, Rao-Blackwellised 50, with a moving average 16, learned
  linear 16. REBAR and RELAX are not built, nor the input-dependent network baseline of NVIL; the learned linear baseline of `traceGraphElbo`
  regresses on the site's parents only.
- Wave 2e, gap `laplace-degenerate-mode`: the Laplace method says when there is no mode. The log density of a centred hierarchy grows without
  bound as a scale goes to 0 (into a spike of vanishing width for Neal's funnel), so MAP and Laplace are ill-posed there, and the method
  ended `completed` with a normal of covariance 1e-30. It now reads `diagnoseMode` at the Hessian and ends `diverged` with a posterior that has
  no draws, the reason (`degenerateReason`: the density is unbounded towards a scale of 0, use the non-centred parameterisation or a sampler),
  the findings and the mode it reached (`degeneratePosterior`, exported with the reason); the one-call `laplaceApproximation` keeps its report
  in the diagnostics. The suite's targets declare it with a new expectation field, `ends: 'diverged'` (the centred eight schools, Neal's funnel
  and radon under Laplace, the point-mass guide on the centred eight schools), and the matrix gives the cell the library's reason; the
  non-centred forms are unchanged. The Laplace setting's budget was 50 steps, which left fifty coordinates and the volatility model with the
  point estimate of an optimiser still climbing (sd 0): it is now 1002 (the method's own cap and the Hessian; it ends when the optimiser
  converges), and a partial posterior is read as `stopped`, so such a run is `unconverged`. The six cells that are a mode against a mean (a
  joint mode is not the mode of a marginal, a hump is not the posterior) are declared by their targets with the reason.
- Wave 2e, gap `optimiser-sensitivity`: decided, not defaulted. Plain SGD at 0.01, 0.003, 0.001, 3e-4 and 1e-4 on the Poisson regression, the
  network, the ordered mixture and the Gaussian process: 0.01 is flagged diverged within two to four steps where the gradient is large, 3e-4
  converges on the Poisson regression only, and none of the rates settles the others, so a per-optimiser default would diverge on one target
  or not settle on another (and Adam's numbers must not move). The `learningRate` knob's description says so, and the four SGD cells are
  declared by their targets (`optimisers` is a new field of a setting selector). RMSprop, Adagrad and ADVI at fixed rates stay open.
- Wave 2e, gap `pathfinder-quality`: the default history of Pathfinder's L-BFGS paths is the larger of 10 and the number of coordinates (at
  most 100; `memory: 0` is that rule, in `pathfinderAlgorithm` and the method). A history of 10 cannot describe the dependence of fifty
  coordinates: the sds of the fifty-dimensional correlated Gaussian were 0.30 to 0.85 of the target's after 150 iterations, and are 0.89 to 1.19
  with the new default (mean error 0.22 against 0.29). With at most 10 coordinates the draws are bit for bit what they were.
- Wave 2e, gap `high-dimension-budget`: the budget of the thirty- and fifty-coordinate targets from measurement. Three times the steps of the
  default grid gives the thirty-feature logistic regression five agreeing cells more (`budget: 3`), twice the steps gives the volatility model the
  low-rank and structured guides (`budget: 2`), and the fifty-dimensional Gaussian gains none (the full-rank and structured fits with sticking the
  landing get wider as they run, on all three targets). The digest of the default grid (1,344 cells) takes 1,261 s against 1,101 s before. Over the grid the four gaps moved 88 cells and left 1,256
  identical: wrong 123 to 107, diverged 13 to 10, unconverged 142 to 135, agrees 639 to 649, differs as declared 323 to 339, refused 104 to 104; the
  moved cells are the gaps' own, the budget of the two targets (57 cells with the same verdict and different numbers) and the new history of
  Pathfinder on the 12-coordinate state-space target (one cell, sd ratio 1.02 to 1.03) and the reason of Laplace on the centred eight schools
  (one cell, same verdict). The digest baseline is not accepted.
- Wave 4b, gap 26 and the flow findings of the audit: two flow guides built on the library's bijectors, both numerically safe, as entries
  of the `guides` table (group `structured`, `bound: 'lower'`, reparameterised, parameters of family `flow`) and so offered by `svi-structured`.
  `autoMafNormal` is the masked autoregressive flow (Papamakarios, Pavlakou and Murray 2017): a standard normal pushed through layers
  z_i = u_i exp(s_i(z_<i)) + m_i(z_<i) with a MADE conditioner, the coordinates reversed between layers; a draw takes D passes of the
  conditioner and the log-determinant is read from the last of them (`mafLayer`, half the cost of `bijectors.autoregressive`).
  `autoSplineFlowNormal` is the neural spline flow (Durkan et al. 2019): rational-quadratic spline coupling layers
  (`bijectors.rationalQuadraticCoupling`) on [-bound, bound] with identity tails, an unconditional spline for a one-dimensional latent. What
  makes them safe where the RealNVP `coupling` flow of `autoFlowNormal` was not (ELBO -2.4e17 on the non-centred funnel): every layer
  starts at the identity (zero output weights; the spline's output bias at equal bins and slope one), the log-scale of a MAF layer is
  `bound tanh(raw / bound)` so a layer scales a coordinate by at most exp(3), a spline layer maps its interval onto itself with floors on
  bin sizes and slopes so its output cannot grow, the conditioner's output is divided by its width (without it a width of 32 at learning
  rate 0.02 sent the scale of a spline guide to 0.005 in 200 steps), and the log-determinant is a sum of the logarithms of bounded or
  positive quantities. Checked against the Jacobian of the forward map: the log-determinant of every layer (random parameters, random
  inputs, inside and beyond the spline's interval) equals the log absolute determinant of the autodiff Jacobian to 1e-11 and of a
  five-point finite-difference Jacobian to 1e-8, and the inverse recovers the input to 1e-8; at parameters a thousand times too large both
  stay finite while an affine coupling layer overflows. On Haario's banana (a normalised density, log evidence 0, 3,000 steps, 4,000 fresh
  draws for the bound): full-rank Gaussian -0.568 nats, MAF -0.336, spline flow -0.182 (seeds 2 and 3: -0.142 and -0.247), and the
  correlation of x0^2 with x1, 0.943 by quadrature, is -0.01 for the Gaussian, 0.71 for MAF and 0.70 for the spline flow. The spline flow
  is slow (about eight times an inverse autoregressive flow per step) and needs a few thousand steps on a curved ridge.
- Wave 4b, gap 27 (the semi-implicit family): `autoSemiImplicit`, semi-implicit variational inference (Yin and Zhou 2018, arXiv:1805.11183), a
  guide whose density is q(z) = E over psi ~ q(psi) of N(z; mu(psi), Sigma) with psi a learned map of noise (`mixing`: `mlp`, one tanh hidden
  layer, or `linear`, which makes q a Gaussian with a full-rank covariance), as an entry of the `guides` table (group `semiImplicit`,
  `bound: 'lower'`, reparameterised, family `flow`) and the method kind `svi-semi-implicit` (the guide, the plain `trace` estimator, not
  sticking the landing, whose dropped term is not zero in mean for a mixture). The guide scores the K-sample surrogate: the draw z comes from
  psi_0 and its log density is the log of the mean of the Gaussian densities of psi_0 and `inner` (K) further draws, so the objective
  E[log p - log q_K] is below the ELBO of the guide for every K, rises with K and reaches it as K grows (stated in the registry note and
  on the tape). Checked against closed forms with the linear map, where q is a Gaussian: E log q_K at K = 0, 1, 4, 16, 64, 400 is -1.786, -2.270,
  -2.710, -3.055, -3.178, -3.230, between minus the entropy of the conditional Gaussian (-1.788, K = 0) and of the whole Gaussian (-3.240,
  K -> infinity), and the bound is below the closed-form ELBO at every K. On an even mixture of two Gaussians at -3 and 3 (K = 50, 6,000 steps)
  the guide puts 0.506 of its mass above zero where the grid says 0.5, and a mean-field normal puts 0.000 on one side. Measured limit: on
  a 0.3 / 0.7 mixture the fit also finds both modes but splits the mass about 0.5 / 0.5 (0.506 and 0.509 at two seeds and K = 50 and 300; the
  ELBO of the equal split is 0.09 nats below the exact one, less than the bias of the surrogate); with 20 inner draws, 8 particles and no
  iterate averaging a start of the mixing map at 0.3 (`mixingScale`) ended in one mode, with 50 inner draws and 16 particles it did not.
- Wave 4b (boosted variational inference): `boostedAlgorithm` (`probprog/variational/engines/boosted.ts`) and the method kind `svi-boosted`
  (`boostedSviMethod`; knobs `components`, `stepSchedule`, `inner`, `weight`, `numParticles`, `learningRate`, `candidates`, `elboDraws`; tape
  `boost/elbo`, `boost/weight`, `boost/components`): a mixture of Gaussians over the unconstrained latent vector grown one component per step
  after Guo et al. 2016 (arXiv:1611.05559), Miller, Foti and Adams 2016 (arXiv:1611.06585) and Locatello et al. 2018 (arXiv:1806.02185).
  Each stage is the plain `svi` on the `autoMixtureNormal` guide of t components with the components found so far held fixed (an optimiser
  wrapper zeroes their gradient rows), the components summed out exactly by `traceEnumElbo`, so it fits the new component, and with the
  `learned` schedule its weight, to the ELBO of the grown mixture, whose gradient is the residual log p - log q_{t-1}; `frankWolfe` fixes the
  weight at 2 / (t + 2) and `constant` at a given value. The new component starts at the candidate with the largest residual among those
  plausible under p (the residual alone is largest in the far tail, where q falls faster than p). The ELBO of the mixture after each component
  is estimated at fresh draws and is a lower bound on the log evidence. Checked on an even mixture of N(-3, 0.5^2) and N(3, 0.5^2) (the
  log evidence is 0): ELBO -0.708, -0.014, -0.004 for one, two and three components (the third has nothing to add, and does not lower
  it beyond the noise); two components sit at -3.02 and 2.95 with weights 0.455 and 0.498 against 0.5 and 0.5 from a grid; on a 0.3 / 0.7
  mixture the weights are 0.282 and 0.718 (seed 1) and 0.302 and 0.698 (seed 2) against 0.3 and 0.7; Frank-Wolfe gives weights 1/3 and 2/3 and
  an ELBO of -0.062 against -0.014 for the learned weight; on a Gaussian posterior with a closed-form evidence (-1.949) one component
  is at -1.976 and two more do not change it (-1.979, -1.971).
- Wave 4b (SVGD as a method on programs): `svgdProgramAlgorithm` and `svgdPosterior` (`probprog/variational/engines/svgd.ts`) and the method kind
  `svgd` (`svgdMethod`; knobs `particles`, `kernel`, `bandwidth`, `spread`, `optimiser`, `schedule`, `learningRate`, `tol`; tape `svgd/logDensity`,
  `svgd/bandwidth`, `svgd/change`, `svgd/particles`): Stein variational gradient descent (Liu and Wang 2016, arXiv:1608.04471) with the particles in
  the unconstrained space of the program's continuous latent sites, the Stein direction on tensors (`svgdTensorDirection`, for any stationary
  kernel of `omai-engine/kernels`, here `rbfKernel` and `rationalQuadraticKernel`; the repulsion is the gradient of the Gram matrix's column sums,
  which equals the gradient of the kernel in the sending particle for a stationary kernel) with the median heuristic for the length scale
  (`medianBandwidth` of `omai-engine/sampling`), the step taken by an optimiser of the `optimisers` table (Adam by default, Adagrad as in the paper) and
  the posterior the particles mapped back to the sites' supports as equally weighted draws (form `samples`, no density, no evidence:
  `bound: none`). Checked: the tensor direction equals `svgdDirection` of the sampling domain to 2e-16 (RBF, three bandwidths) and a hand-written
  direction to 1e-12 (rational quadratic); one particle is MAP (1.2 to 1e-5 on the conjugate normal); fifty particles on that posterior (N(1.2, 0.8))
  give mean 1.20 and variance 0.75 (the usual under-dispersion of a finite particle set); on a Gaussian with correlation 0.9 the particles have
  correlation 0.899 and variances 0.906 and 0.907 (exact 1) where the mean-field SVI fit has correlation 0 (asserted below 0.1) and a standard deviation below 0.6 (sqrt(1 - rho^2) = 0.44 in theory); on an
  even mixture at -3 and 3 the particles sit on both modes (62 % on the right one at seed 1, asserted between 30 and 70 %, and at least 95 % within 1.5 of a mode).
- Wave 4b (hierarchical guide): what `autoStructured` already covers of a hierarchy, and `autoHierarchical` for what it does not. On the centred
  eight schools `autoStructured` has the blocks mu, tau (depending on mu, a co-parent of theta) and theta (diagonal, depending on mu and tau), so
  each local mean is a learned linear function of the globals; its conditionals have a constant variance, so it cannot follow a funnel,
  where the spread of the local effects shrinks with the global scale. `autoHierarchical` (`guides/guides-hierarchical.ts`, an entry of the
  `guides` table in the `structured` group with its own verdict, `no hierarchy` for a model without a latent site outside every plate and
  one inside) is a full-rank Gaussian over the global latents (the sites outside every plate) and, for each local coordinate, a Gaussian
  whose mean and log-scale are both learned linear functions of the global deviations, u_i = loc_i + sum_j B_ij z_j + exp(sum_j C_ij z_j) l_i e_i
  (hierarchical variational models, Ranganath, Tran and Blei 2016, arXiv:1511.02386; the conditional guides of Pyro's
  `AutoHierarchicalNormalMessenger` and ASVI, arXiv:2002.00643). The density is exact (a triangular map: `hierarchicalNormal` integrates to one on a
  grid to 1e-3 and its mean log density is minus its closed-form entropy to 0.02), the bound is a lower bound, and the parameters are the
  structured family (`auto_loc`, `auto_dep`, `auto_scale_tril`) plus the free `auto_scale_dep`. Measured on the centred eight schools against the exact
  grid (2,500 steps, sticking the landing, iterate average 300), the sd ratio of tau at seeds 0, 1 and 2: `autoHierarchical` 0.67, 0.68, 0.77;
  `autoStructured` 0.16, 0.32, 0.33; full-rank 0.11, 0.26, 0.37; mean-field 0.43, 0.45, 0.43; on the radon counties the guide is no worse than the structured one (tau
  sd ratio 0.75 against 0.71, mean error 0.01 against 0.11 reference sd). The sd ratios of the eight effects are 0.76 to 0.87 against 0.65 to 0.76.
- Wave 4a, gap 30: the refusal of `svi-conjugate-natural` names its cause. `conjugateNaturalVerdict` (`svi-conjugate-verdict.ts`) is its `check`: it applies
  where every latent is a conjugate prior of observed nodes (the three conjugate benchmark models, as before) and otherwise starts
  "no usable conjugate structure for <the latents>" and goes on with the first one in the model and what breaks it: a likelihood that
  reads it in no conjugate pair ("'y' (bernoulli) reads 'w' (normal) in no conjugate pair of the library" on the logistic regression), a latent built on
  it (a hierarchy: "the latent 'theta' (normal) is built on 'mu' (normal): two levels of latents have no single conjugate step"), a derived node
  (the non-centred eight schools), a recurrence (the state-space models), or, where a pair exists, the condition that fails (a scale
  that depends on a latent, a prior with a latent parameter); the hint says `use svi-natural (any differentiable model, a Gaussian guide) or
svi`. The models with no observed node say so ("observed nodes have no likelihood: ..."). 24 of the 27 benchmark models are refused as before,
  with these sentences; `conjugateMethod`'s own sentence is unchanged.
- Wave 4a, gap 23, structured variational message passing: `structuredVmpAlgorithm` (`omai-engine/message-passing`) keeps groups of Gaussian
  variables together in a mean-field run. The groups are name lists or the blocks of `gaussian-joint` factors (`gaussianBlocks`); each sweep
  sends the variational messages outside the groups and then updates each group at once from the expected logs of its factors, whose cross
  precisions are read from the operators' variational rules by probing (the message to a port is affine in the means of the group's other
  ports, with slope minus the cross precision, checked at three points), so the Gaussian operators need no new rule. A factor that ties two
  variables of a group and reads another random variable outside it is refused by name (its message there needs their covariance). On a
  correlated bivariate Gaussian mean-field message passing has the exact means and sds of `sqrt(1 - rho^2)` times the true ones (rho 0.3, 0.8, -0.95: to
  1e-8), one group recovers the covariance to 1e-8, and on a chain of three the grouping of the first two has the closed-form block variances
  (the inverse of the top-left block of the precision matrix, between the mean-field and the exact ones). There is no bound on its tape: the
  expected log of an operator assumes independent ports.
- Wave 4a, gap 23, stochastic natural-gradient VI over a factor graph: `stochasticVmpAlgorithm` and the method kind `svi-graph` (`graphSviMethod`).
  The variables of a compiled graph are split into globals (the sites without the chosen plate's dimension) and rows (the connected components
  of the rest; with every latent global, the observations are the rows); each step updates the local messages of a minibatch of rows by their
  variational rules and takes a natural-gradient step of the globals, `lambda <- (1 - rho) lambda + rho (prior messages + N / B row messages)`,
  `rho = (t + tau)^(-kappa)` (Hoffman et al. 2013). Knobs `plate`, `batch`, `tau`, `kappa`, `schedule`, `localSweeps`, `start`, `elboEvery`, `tol`.
  With the whole data as the batch, rate one and one local sweep a step equals one sweep of batch `vmpAlgorithm` in the same order bit for bit
  (a Gaussian hierarchy, tested with `toEqual`). Against batch variational message passing: the hierarchy's global mean (12 groups) is within 1.1%
  in its information vector and exact in its precision on minibatches of 3 after 4,000 steps at kappa 0.75 (0.3% at kappa 1); a Dirichlet,
  categorical, Gaussian mixture of 60 points from the same random start reaches the batch coordinate-ascent fixed point within 0.9% in every global
  natural parameter (minibatches of 12, kappa 0.8, 3,000 steps; 0.4% at kappa 1); on LDA-lite whole-data steps equal batch VB to 1e-6 in the topics,
  the mixtures and the labels, and minibatches of one document are within 0.009 in the topic and mixture means with the bound -25.170 against batch
  -25.167 (the exact log evidence is -22.653). `check` accepts 11 of the 27 benchmark models (the three conjugate ones, the logistic and probit
  regressions, the Gaussian mixture, TrueSkill, LDA-lite, item response, stick-breaking and clutter) and refuses the rest by name: a factor with only a numeric variational
  rule ("the factor factor:tau#0 (prior-site) has only a numeric variational rule ..."), with none (`greater-than`), a graph that does not compile, a
  recurrence, or no observed node. Mixtures need the random start (`start: 'random'`, `randomLocalStart`): from flat messages they stay on the symmetric point.
- Wave 4a, gap 23, collapsed variational inference: `collapsedMixtureAlgorithm` (CVB0, Teh, Newman and Welling 2006; Asuncion et al. 2009) and
  `meanFieldMixtureAlgorithm` (the uncollapsed reference) for a Dirichlet-categorical latent (a mixture, a topic model) with a categorical
  or a known-variance Gaussian emission, `mixtureBounds` (the mean-field, weights-collapsed and fully collapsed bounds of one set of label
  probabilities, with exact expectations: the counts are Poisson-binomial, checked against the sum over all 2^15 labellings to 1e-9),
  `mixtureExactPosterior` (the labels by enumeration, with the probability that two tokens share a component) and `mixtureLogJoint`, and the method
  kind `svi-collapsed` (`collapsedSviMethod`), which reads a spec's compiled graph for the structure and accepts LDA-lite alone of the 27 models.
  On LDA-lite (15 tokens, 2^15 labellings) the mean absolute error of the probability of topic 1 against the exact posterior is 0.230 for
  coordinate-ascent VB, 0.190 with the weights collapsed and 0.113 with everything collapsed, and of the probability that two tokens share
  a topic 0.312, 0.229 and 0.104; on a Gaussian mixture of ten points the last is 0.088, 0.070 and 0.028. The bounds are ordered for every label
  probability tried, mean field <= weights collapsed <= collapsed <= the log evidence (-22.653 on LDA-lite): at the VB labels -25.167 <= -25.097 <= -24.822,
  and at the CVB0 labels the collapsed bound is -23.675. The spec method's posterior has the labels, the Dirichlet posteriors of the weights
  and of the topics in the spec's shapes, and the collapsed bound as its log evidence.
- The sign of the upper bounds (found by the waves of 3b, checked against closed forms). `Bound: 'upper'` now means what the loop does with it:
  the fit LOWERS an upper bound, `svi/loss` is the estimate and `svi/elbo` is minus it; the description of `svi/elbo` says so for every
  estimator with it, and the posterior of `svi-cubo` carries as `logEvidence` the bound itself (minus the averaged `svi/elbo`; it was the
  averaged `svi/elbo` with the sign it has on the tape, about +7.6 against an evidence of -7.6 on the normal-mean model). `renyi` for a negative
  alpha is declared `none` instead of `upper`: against the closed form of the exact bound of a normal guide on the normal-mean model, the
  exact L_alpha is an upper bound that the posterior minimises (alpha = -1: -7.5276 at a guide 1.4 times as wide and 0.3 sds off, against the
  evidence -7.6116; infinite at 0.7 times as wide), the library's loss is minus the K-sample estimate for every alpha as in Li and Turner 2016
  and NumPyro, which maximises it, and the estimate is below the evidence at small K (K = 2: -7.6954, 0.08 nats below, where the exact bound is
  infinite) and rises towards the exact bound as K grows (K = 50: -7.5282 against -7.5276); its maximum is near the posterior at K = 2 and moves
  to wider guides at K = 20. So the loss is not inverted (it follows the paper), but the number is not a bound; the doc of `renyiElbo` says so
  and `cuboElbo` is the upper bound that is minimised. New test `estimators/elbo-renyi.test.ts`.
- Wave 2e-i, the suite follows the library (gaps 19, 7, 18, 24, 28 and the gap table). **Settings** by rules from the registry: the default grid
  is 72 settings (the `all` grid 231): 33 pairs, twelve variants that turn on a knob of the loop (`~restarts` four more starts of 40 steps,
  `~average` over 100 steps, `~clip` at 10, `~warmup` over 50) on mean-field/trace, full-rank/trace and structured/stl, 25 method rows (one
  for every variational kind of `variationalKinds`, so a kind added to it appears without a line, as `svi-graph` and `svi-collapsed` of wave 4a did; deterministic ADVI with and without linear
  response, forward KL, CUBO, f-divergence, tail-adaptive, discrete, VIMCO, relaxed and straight-through among them) and two rows for the methods
  that are not programs (`svgp`, `bayes-by-backprop`, `viExternalMethods`). The mass-covering estimators (`forwardKl`, `cubo`, `fDivergence`,
  `viBroadStart`) start from a guide of scale one, as their entries say. **Targets**: 35 in 13 difficulties (a new one, `subsampled`):
  `linear-regression-large-data` (two thousand rows, batches of a hundred by `ViTarget.subsample`, the reference the exact posterior of all of
  them), `gaussian-process-fixed-kernel` (the exact GP posterior is the reference of the program fits and of `svgp`), `mixture-labels` (six
  observations, the label probabilities by quadrature are the reference of `autoDiscrete`) and `bayesian-neural-network` now carries the data of
  Bayes by Backprop. **The minimum extension for methods that are not programs**: `ViTarget.external` (the kinds a target carries data for),
  `viApplies` (an external setting has a cell only there) and `ViMatrixOptions.fitters`, the function of each kind from the target's data to normal
  marginals (`svgpViFitter` in `gp`, `bayesByBackpropViFitter` in `learn`, `scripts/vi-fitters.ts`), because `gp` and `learn` import `probprog`; the
  matrix builds the posterior and gives the verdict as for any cell. **What the matrix shows**: 2,452 cells (from 1,056): 1,148 agree, 511 differ as
  declared, 240 refused, 238 unconverged, 273 wrong, 42 diverged, none unclaimed. Averaging brings the radon model for the mean-field guide (mean
  error 0.6 to 0.3 reference sds) and the subsampled regression for all three guides (1.1 to 1.2 to 0.1 to 0.3) inside the tolerance, restarts bring the
  centred GP regression from 8.3 to 2.3 (not inside it), clipping and warm-up gain nothing; `svi-deterministic` with the linear-response covariance
  agrees on 26 of 35 targets (21 without it); CUBO, and in part the f-divergences, the forward KL and the tail-adaptive weights, are unstable (the
  CUBO fit collapses on 31 of 35 targets through the method kind). **The gaps**: `ViGapStatus` has `partly`; of the 30 of the audit 19 are closed,
  10 partly and 1 being investigated; 18 rows of `vi-gaps-found.ts` record what the waves left (REBAR and RELAX, the NVIL baseline, the sleep phase
  of wake-sleep, deterministic ADVI on a subsampled plate and on a smooth GP prior, VOGN and Vadam, full-network and Kronecker Laplace, Bayesian
  convolutions, DAIS guides, the multi-output variational GP, the second variational calibration check, the tape path of the k-hat, the silent
  `initParams`, the pgm mean-field arrays, the Laplace start on a subsampled plate, the mass-covering objectives, `svi-graph` on a model with no local edge, no target for collapsed VI). `algorithms.md` section C,
  `inventory.md` and `svi.md` section 7 (now a status table) are brought up to date.
- The VI digest in two sizes. `make vi-digest-check ARGS="--fast"` runs every setting on twelve cheap targets (`fastTargetNames`: one of almost every
  difficulty, the batch and the two external methods) and compares the registry, a quarter of the time of the full grid (the 2,382 cells measured first took 30 minutes
  on a shared machine; stochastic volatility 317 s, the fifty-dimensional Gaussian 146 s, the subsampled regression 115 s); `make vi-report
ARGS="--digest <file>"` writes the status page from a digest that is not yet accepted. The baseline `vi-digest.json` is not changed: it lists the cells of
  the new settings and targets as new until the main session accepts it after the last merge.
- The failing cells of the matrix are claimed again (`make vi-report-check` is green). `svi-graph` on the five conjugate models whose latents are all global
  (the normal mean, the gamma rate, the Dirichlet, the coin, the collinear regression) threw "the graph has no local edge" when the posterior was read
  and the matrix read it as diverged: `stochasticVmpLocals` now returns the state when there is no local variable (nothing to settle), and the five cells
  agree (mean errors of 0.002 to 0.03 reference sds). Stein variational gradient descent on the non-centred eight schools (the particles sit around the
  joint mode in log tau; 300 particles come much closer) and on the centred funnel (the median-heuristic bandwidth shrinks with the particles that run into
  the neck) is declared by those targets with the measured reasons, and the semi-implicit guide's divergence on the centred Gaussian process regression is a
  gap of its own (`semi-implicit-blowup-singular-kernel`). Seven cells of `vi-digest.json` changed (five diverged to agrees, two wrong to differs as declared);
  the registry section of it carries the two new declarations.

The engine side of moving the AI Field Notes from the aifn engine to omai (the review is `docs/aifn/gaps-review.md`; the request list it reviews is
`OMAI_ENGINE_GAPS.md` in the ml-concepts repository):
- **Changes of behaviour.**
  - `norm(x, ord?, axis?)` follows numpy: a tensor of rank above 2 with no `ord` gives the flat 2-norm, not one norm per matrix, and an `ord` on such a tensor without an axis throws; `cond` passes `[-2, -1]`.
  - The rule-quality measure `'accuracy'` is renamed `'precision'` (it was p / (p + n)); `'rule-accuracy'` is (p + N - n) / (P + N), as in Fürnkranz and Flach. No alias is kept.
  - `kstest` and `ks2samp` return `KsResult`, a `TestResult` with scipy's `statisticLocation` and `statisticSign`.
  - The binomial `linearModel` reports `classes: [0, 1]` and gains `predictProba`.
  - Classifiers on the trainer base map any labels to the sorted training labels (other labels than 0 to k - 1 crashed).
  - `FitOptions` loss, optimizer and epochs are optional (an objective or phases can stand in for them), with a runtime check.
- **Fixes**:
  - `groupDelay` evaluates the numerator and the denominator separately (a Chebyshev type II filter of order 10 at cutoff 0.05 pi: 22.54 samples, it gave 1.28).
  - `dirichletEnergy` is the edge sum, accurate at any scale, with `normalisation: 'gcn'`.
  - `splineFeatures` extrapolates constantly at every degree.
  - `versionSpaceMembers` keeps the empty hypothesis.
  - `pca` and `incrementalPca` accept their `null` defaults.
  - `basisPursuit` takes `method: 'admm' | 'linprog'` and says in `message` which residuals are still above tolerance.
- **Speed**:
  - `rademacherAlgorithm`, `degreesOfFreedomAlgorithm` and `vmdAlgorithm` grow their state in place (20,000 Rademacher draws: 797 to 92 ms; VMD gains `serialise`).
  - `toFlat`, `toVector` and `toArray` copy by a loop (10x); `add`, `sub`, `mul` and `div` of a float64 tensor and a number skip the 0-d tensor (both bit-identical).
  - `cubicSpline` solves banded (1,024 knots: 3.1 s to 2.9 ms; the last bits differ from the dense solve).
  - `enetPath` solves on the Gram matrix for tall data (`precompute`, `lassoCoordinateDescentGramAlgorithm`; four diabetes paths 327 to 15 ms), `groupLassoPath` warm-starts each penalty.
  - The Cholesky solve of the LP, QP and conic solvers is 5x faster.
  - The measurements and decisions are `docs/perf/small-tensor-overhead.md`.
- **Datasets**:
  - `makeBlobs` (centre rows, counts and spreads per centre, a polygon layout).
  - `gaussianClasses` (posterior, log-odds and the exact Bayes error for a shared covariance).
  - `moons` spacing, `makeContextualSbm` by edge probabilities and `blockModelProbabilities`, `pinwheel`, `gaussianRing`, `curve` (and a `'gapped'` design on the named curves), `digitFont`, the low fidelity of `forrester`.
  - The label modifiers take any dataset; `base.largestRemainder`.
- **Learning and statistics**:
  - `harmonicLabels` and `spreadLabels` (exact label propagation and spreading).
  - Self-training's `k_best_per_class` and per-round state.
  - `whitening` (ZCA, PCA, Cholesky) and the provenance of SMOTE-family rows.
  - The folds of `nestedCrossValidation`.
  - AdaBoost `stagedDecisionFunction` and `stagedPredict`.
  - `linear.ridgeLoo` (leave-one-out and GCV over a grid from one SVD).
  - `dists.kstwo` (`kolmogn` moved to `numerics/special`).
  - `random.scrambledHalton` and `random.starDiscrepancy`.
  - `probprog.dic` and `pseudoBmaPlusWeights`; a fixed `range` on `ps()`.
  - DTW `cost: 'squared'`; `proxScad`, `proxMcp`, `proxHardThreshold`, `scadPenalty`, `mcpPenalty`; the CMA-ES `population`.
- **Graphs and environments**: `linkPredictionScores` and `splitEdges`, `weisfeilerLehmanJoint`, grid-world traps that return to the start.
- **Neural networks**:
  - `fit` takes an objective of the parameters and a minibatch, readouts at chosen steps and phases (Adam, then L-BFGS); `mlpClassifier`.
  - GATv2 (`gatConv` `variant: 'v2'`, `GATv2Conv`), `pairNorm` and `PairNorm`, `dropEdge`, stochastic rounding and the clipped share in quantisation.
  - `sparseAttentionMask`, `attentionReach` and `maskDensity`; `linearAttention` states.
  - The beam-search tree, decoding distributions and speculative rounds; HMC trajectories.
  - `layerCost` and `networkCost` from a layer description (`docs/aifn/cost-model.md`).
- **Tuning and ratings**:
  - `bayesianOptimisationAlgorithm` (the posterior in every state; EI, PI, LCB with the Srinivas schedule, Thompson, max-value entropy search; batches by kriging believer, constant liars or Thompson draws).
  - `maxValueEntropySearch`, `maxValueSamples`, `multiPointExpectedImprovement`, `expectedHypervolumeImprovement`, `ucbBeta`, `gpSurrogate`.
  - `tpeAlgorithm` and `tpeProposal`; `simulateSchedule` and `nextParallelAssignment`.
  - `trueskillThroughTime` by expectation propagation on the message-passing operators (the oracle gains the `trueskillthroughtime` reference).
- **Traces**: sub-step events (`docs/design/sub-step-events.md`, the reader `subSteps`); unification takes `occursCheck` and records its rules at the step.

The efficiency programme of the engine core (2026-11-28 to 2026-12-05). The audit is `docs/perf/core-efficiency-audit.md`, the reviews are in `docs/code-review/findings/` (the core, then distributions and probabilistic programming, then neural networks, signals, graphs and text, then optimisation and learning, then dynamics, reinforcement learning and logic), the decisions are in `docs/code-review/decisions.md`, and the before and after of 144 workloads (median gain 3.9x, geometric mean 6.2x, 44 at 10x or more) is `docs/perf/before-after-2026-12.md`. Results are bit-identical to the code before unless an entry says otherwise. The entries that move last bits are the pairwise order of the tensor sums (`docs/perf/pairwise-summation.md`), the FDLIBM `erf`, `erfc` and `ndtr`, the trigamma kernel, the fused normalisation layers, activations and recurrent cells (input and hidden-weight gradients), batched Jacobians inside reverse mode, the running sums of EP, stereo matching and box filters, the FFT route of `convolve` and `correlate` for the library's own callers, the banded smoothing spline and the `interp1d` spline kinds; pinned values that moved were retaken with a note, and the EP and VI digests are to be checked by the full run.
- **Efficiency: tensor, autodiff and the tape**:
  - Products in 4 x 4 register blocks for every dtype and transpose flag (matmul 256^3 17.5 -> 5.2 ms; MLP step ~1.6x, attention ~1.5x); transposes, slices and pads without a call per element (transpose 500x500 1.2 -> 0.56 ms; pad 840 -> 200 us); results unchanged bit for bit.
  - Tensor kernels: branch-free comparisons, float64-only loops (no slowdown after other dtypes ran), row blocks for broadcasts, a merge-sort argsort (1e5: 52 -> 12 ms), topk by selection (1e5, k=10: 71 -> 0.36 ms; Backend.argtopk optional, internal argtopk primitive), faster searchsorted/unique/cumsum/cumprod, single-allocation float64 reductions; base: quantilesOf (five quantiles of 1e4: 3.3 -> 0.6 ms), faster toRows (578 -> 22 us); faster tensor() for matrices. Results unchanged bit for bit.
  - Products read an operand transposed in the vjp of matmul (GLM gradients up to 2.7x; MatmulParams transA/transB; backend matmul gains two optional flags); where, concat, convolve, spmv and lfilter skip unneeded cotangents; customVjp/customJvp, convolve, spmv, lfilter and proxTv1d have batch rules (vmap up to 7x, 40x for gradients of vmapped custom functions); new batchRows (tensor/batching.ts). Single-level results unchanged bit for bit; four nested cases (two vmap levels with a shared-input gradient through customVjp, convolve, lfilter; Hessian of a vmapped spmv) move in the last bits (accepted under the last-bits decision).
  - Reverse mode: the sweep marks nodes and keeps cotangents in integer slots, and a pullback sorts its graph once (pullbackOf): scalar gradients 1.2-1.3x, L-BFGS and NUTS on small problems 4-13%; gradients unchanged bit for bit. backward throws 'value' when outputs come from two different traces. New fields ReverseValue.slot, TapeNode.primals/needs/mark.
  - jacfwd, jacrev and hessian take all columns in one batched pass (Hessians 2 to 4x faster, Newton 2x, Laplace Hessian stage 2.5x); inside a reverse-mode transform the per-column loop is kept so results stay bit-identical. The HMC and NUTS vector updates go through the BLAS kernels with reused buffers (NUTS 1.6 to 2.3x, HMC 1.3 to 1.6x). New dlascl2 (numerics/linalg); daxpy takes an optional output array. Results unchanged bit for bit.
  - Gradients through jacfwd, jacrev and hessian are batched inside reverse mode too (the insideReverse fallback is removed; callers: LagrangianNet, residualFlow, lagrangianField, hamiltonianOfLagrangian, implicitRoot second order, the implicit ODE solvers): values move by rounding, up to ~3e-15 relative to the largest entry (7e-14 on single small entries); the gradient of a squared tanh-net Hessian 1.6 -> 0.6 ms (d=10), 4.1 -> 0.6 ms (d=30). Traced cdist, pdist, pairwiseDistances and distanceMatrix for euclidean, sqeuclidean, cityblock, chebyshev, minkowski (p >= 1), cosine and correlation use one primitive with its own derivative rules (numerics/geometry/_pairwise.ts): first derivatives take memory m n instead of m n d (800x800x20: 162 MB against 907 MB; gradient 122 vs 331 ms), forward values bit-identical, gradients agree with the broadcast to rounding (up to 2e-15); second and higher derivatives and other metrics keep the broadcast.
  - Tensor: softplus, relu, the slopes of tanh and sigmoid, and the shares of maximum, minimum and clip are single kernels; logsumexp and softmax are primitives with fused forward kernels and a one-pass logsumexp gradient. Backward passes 1.2-2x faster (softmax gradient 256x10 111 -> 64 us; attention 79 -> 55 us); vmap(grad(tanh)) is exact beyond |x| ~ 19; vmap(grad(logsumexp)) on a row with +Infinity gives [0,1,0]. Gradients keep their bits except the softmax gradient and reverse-over-reverse second derivatives (last bits, closer to the closed forms) and the softplus gradient (now sigmoid(x)).
  - Tensor CPU kernels: reductions over axes with a gap, no axes, 0-d, and int32 products run row by row (foldStrided; sum over [0,2] of 50^3 558 -> 96 us; max 1946 -> 86; batch-norm shape sum 1933 -> 125 us; float32 1839 -> 216); small products take their own loops (batched 3x3 x 3x1 36 -> 29 us per 1000; about 10% remains against the pre-blocking loop); transposes of >= 262,144 elements tiled 32x32 (1024^2 4.9 -> 2.7 ms; 2048^2 30 -> 11.6 ms); results bit-identical; walkStrided kept only as the reference walk in tests.
  - Transforms run in an arena of 4 KB chunks for small arrays (65-1,024 bytes, at most 4 MB per call): grad, valueAndGrad, gradAndAux, jvp, jacrev, jacfwd, jacobian, hessian, hvp, vhp and vmap (not vjp or linearize); opens only when no transform is running (nested transforms join); every arena-backed tensor and typed array in the result (including inside arrays and plain objects) is copied out. retain(x), arena: false per call, configureArena, OMAI_ARENA=off, OMAI_ARENA_POISON=1 (fills closed chunks with 0xFF; off by default; vitest.config.ts untouched). Bit-identical; L-BFGS 20-d 1.28-1.43x, NUTS 1.13-1.25x, logistic gradient 1.07-1.29x, MLP ~1.0x. New exports (tensor/arena.ts): inArena, retain, configureArena, ArenaOptions, ArenaSettings; optional trailing options on jvp, jacrev, jacfwd, jacobian, hvp, vhp, gradAndAux, vmap; GradOptions/HessianOptions gain arena. scripts/perf/arena-workloads.ts.
  - A session's run() is a constant-time view (RunView, tapeOf) over an append-only tape whose per-path index is built when a read asks (200,000 steps: run() 387 -> 0.16 us; metricSeries 6.5 -> 0.64 ms; stateAt(0.75 n) 1.06 ms -> 1.7 us; a page's run() + 3 series 15.1 -> 1.5 ms); a window's forget leaves a tombstone, compaction at a quarter dead (floor 16), serials keep views and since cursors valid. Checkpoints are encoded when first read (export, seek, worker transfer): the stepper keeps persistent state, the algorithm's snapshot, or the new copyState; CheckpointEvent.state unchanged; OMAI_EAGER_CHECKPOINTS=1 encodes at once. resume and seek decode the JSON. New exports Tape, TapeSince, RunView, tapeOf, copyState, Algorithm.persistent; RunHandle.checkpoint also takes a function.
  - Fits keep no checkpoints (decision tree 1000x10: 200 -> 80 ms and 25 MB less; forest of 100 trees: 1.2 s -> 0.3-0.45 s and 37 MB less); a session without a past seeks, probes and forks by replaying from its start. Sessions observe only at steps a subscribed path is due (EP radon logs off 2.18 -> 1.49 s; EP logistic 20 -> 10 ms). Checkpoints are encoded in one pass (stateToJson 30 -> 12 us); full tensor events copy by a loop (19 -> 2 us). toJson(x, own); runFor and initialSlice take due; trainer settings.readouts (TrainerReadout) on the tape as readout/<name>. One test changed by decision: stateAt with no past replays instead of throwing.
  - Tensor/nn: batchNorm (training, with running statistics, evaluation), layerNorm, rmsNorm, groupNorm and instanceNorm are one primitive each with a fused forward kernel (one pass for the statistics, one for normalise and affine) and standard closed-form rules written as operations (second order, vmap, vmap(grad), Taylor work; a first derivative with nothing else traced runs as one fused backward kernel); silu, mish, elu, selu, celu, leakyRelu, hardswish, softsign, logsigmoid, softplus (beta, threshold) and the tanh gelu are single kernels with the closed-form slope fused into the cotangent; the exact gelu is its own primitive (nn/functional/_gelu.ts; keeps the erf it computed). Forward values bit-identical (NaN, infinities, signed zeros, float32 included); scale and shift gradients bit-identical; input gradients move by at most 3.1e-16 of the largest entry. Kink conventions now follow PyTorch: ELU and CELU at 0 give alpha and 1 (old tie rule: half), leaky ReLU at 0 the negative-side slope, hard swish at +-3 gives -0.5 and 1.5. Forward + gradient: batchNorm 8x16x16x16 training 662 -> 125 us (5.3x), fwd+grad 3.6x; layerNorm 64x128 3.9x / 2.5x; groupNorm 4.7x / 3.3x; instanceNorm 3.6x / 3.6x; rmsNorm 2.4x / 1.7x; hardswish 5.9x; elu 3.4x; selu 3.2x; celu 2.7x; softsign 3.2x; gelu 1.4x; silu 1.1x; mish 1.3x. float32 and backends without the kernels keep the old chain.
  - Tensor sums along a contiguous axis (sum, mean, variance, std, norm, and the sums inside the fused logsumexp, its gradient, softmax, and the row statistics of the fused layer, RMS, group and instance normalisation) and pairwiseSum add in numpy's blocked pairwise order (blocks of 128 in eight running sums, halving above; bit-identical to numpy on float64, checked to length 100003; float32 rows widened to float64 and rounded once): contiguous sum and mean about 0.5x the old time (1e6 numbers 1.00 -> 0.49 ms), variance 0.73-0.83x; column sums unchanged. Accuracy against math.fsum: a million tenths 9.2e4 ulps off before, 2 now; a cancelling set of 1e6 values 258 ulps off before, 1 now; variance matches np.var. The last bits of sums, means and variances change; pins retaken in 19 test files (list and distances in docs/perf/pairwise-summation.md); 26 new oracle cases in oracle/cases/tensor/ops/reduce.py (sum, mean, variance, std over long axes at tolerance 0; logsumexp and 2-norm at 1e-12), fixture regenerated with --only tensor/ops/reduce (283 cases pass, no other fixture moved). Left in order: column sums and axes with a gap (foldStrided: the fused normalisation channel statistics and scale/shift gradients are bit-coupled to it), cumsum, int32 and bool, ddot, dnrm2, stats/_bandwidth.ts (a pairwise sum over n^2 pairs would need them in memory). softmax over rows of ~10 about 16% slower (rows under 8 summed inline).
  - Convolution and pooling read their windows in place: im2col and col2im (no index table) are the primitives patches and unpatches (disjoint windows one pass; overlapping add in the old order: bit-identical), a depthwise kernel (groups = channels = output channels, multiplier 1; a larger multiplier stays on the register-blocked matmul, the kernel was slower there; own vjp closed under differentiation), maxPool as a kernel that saves the forward output and recomputes the tie rule exactly (equal split, all-equal windows, -inf padding, NaN and non-finite semantics), avgPool and adaptiveAvgPool as kernels that save what the backward needs (adaptive falls back to dense sums when the output is non-finite so 0*Inf pollution is reproduced; avgPool's divisors built once per geometry, kept in a 64-entry map and retained out of the arena); globalAvgPool unchanged (at the serial-sum floor). Each primitive has abstractEval, jvp, vjp, vmap and a chain fallback (second order, vmap(grad), Taylor work); float32 keeps the old chains for maxPool and avgPool. 8x16x32x32 CPU ms old -> new: depthwise 3x3 fwd 4.6 -> 3.0, fwd+bwd 11.0 -> 6.4; maxPool 2x2 fwd 0.58 -> 0.25, fwd+bwd 3.1 -> 1.35; avgPool 2x2 fwd 0.84 -> 0.32, fwd+bwd 1.7 -> 0.72; adaptiveAvgPool 4x4 fwd 0.71 -> 0.29, fwd+bwd 2.0 -> 0.89; conv2d 3x3 16-16 fwd 11.0 -> 12.0 (equal: the product dominates; gather alone im2col 2.3 -> 1.4 ms, col2im 6.0 -> 1.4 ms), fwd+bwd 39.4 -> 38.0; standalone fold 2.8 -> 1.6.
  - LSTM and GRU steps are one primitive each in float64 (fusedLstmStep, fusedGruStep in tensor/ops/cells.ts with kernels in _cpu/cells.ts; four optional Backend methods lstmStep, lstmStepGrad, gruStep, gruStepGrad; tanhSlope and sigmoidSlope in ops/math.ts; all @internal), the projections stay on matmul. Forward bit-identical to the chain in all 47 pin cases plus special values (NaN, infinities, +-0, huge) and the saturated range where the tanh slope switches branch. When a transformation is looking, the forward pass also returns the exps and tanh it computed (a residuals output) which the gradient kernel reads instead of calling libm again (LSTM forward+backward 142 -> 124 us at the small size). Second derivatives, forward mode, Taylor mode and vmap use the closed form written with operations; float32 and backends without the kernels take the chain. The float64 hidden-state projection is one product reading its weight transposed in place (no per-step swapaxes copy: it cost +9 us at B=8,H=32 and +170 us at B=64,H=128); float32 keeps the old chain and projection. Microseconds per step (200 steps, old -> new), B=8 I=16 H=32 forward / forward+backward: LSTM 69 -> 53 / 184 -> 124; GRU 57 -> 38 / 163 -> 93; tanh RNN 21 -> 20 / 55 -> 45; B=64 H=128: LSTM 3344 -> 3092 / 8351 -> 7320; GRU 2420 -> 2168 / 6044 -> 5385; RNN 808 -> 773 / 1912 -> 1832. Small size: product kernel 4 (RNN), 9 (GRU), 12 (LSTM) us; old LSTM step 70 us (~55 us dispatch);
- **Efficiency: numerics**:
  - Pairwise distances (cdist, pdist, pairwiseDistances, distanceMatrix) loop over rows for concrete points: 5 to 25 times faster, memory m n instead of m n d, values unchanged bit for bit (traced inputs keep the broadcast). Brute-force neighbours select with a bounded heap (about 25x); spatial-tree queries allocate nothing per node. New: nearestColumns (numerics/spatial) and DistanceEntry.pairwise.
  - Dense linear algebra reads by rows (triangular solves with 4+ right-hand sides, QR reflectors, eigh tridiagonal reduction and QL; public eigh 300: 286 -> 80 ms); small copies removed from tensor() (nested arrays written straight to storage), k-means (fit 2000x2 22 -> 5 ms), the mixture generators, JSON of typed arrays; CoSaMP, IHT and active-learning top-k by argTopKOf; dualDecomposition offsets a running total. Results unchanged bit for bit.
  - Linear algebra: operands read without copying (views of float64 data in solve, solveTriangular, lu, slogdet, det, isSymmetric, eigh, qr, svd, solveBanded, solveToeplitz, luFactor, luSolve), and one factorisation for a matrix shared by a batch of right-hand sides (solve 400 vectors 50x50: 32 -> 2.2 ms; vmap the same; gradient in b 75 -> 8.6 ms; choSolve 2-3x; cholesky one pass; norm 2x), results unchanged bit for bit. solve, choSolve and solveTriangular now throw 'shape' for a right-hand side without n rows (NC-1; before: extra rows ignored, missing rows read as zeros, [B, n] broadcast to [B, B, n]).
  - interp, interp1d, regularGridInterpolator (linear, nearest) and B-spline evaluation no longer build dense [queries, knots] weights (interp 1,000 on 1,000: 15.9 ms -> 97 us; makeInterpSpline evaluate 126 ms -> 147 us; grid 100x100 14.2 -> 0.14 ms), O(m) memory, results unchanged bit for bit. A non-finite data value reaches only the queries that use it (numpy and scipy), where every output used to be NaN.
  - Gauss rules made once and cached (numerics/quadrature/_rules.ts; gaussHermite(64) 0.95 ms -> 1 us; normalExpectation ~14x; message-passing grids share them); special-function gradients compute only the partials asked for (betainc in x 3.3x, stdtr in t ~4x, gammainc 2x; betainc/betaincinv shape derivatives from one continued fraction via specialPair), unchanged bit for bit; erf, erfc and ndtr by FDLIBM's rational forms, 7 to 19x faster (ndtri 19x) and more accurate against mpmath (erfc 33 -> 1.4 ulp, ndtr 27 -> 3.1); last bits move (decided; within the 1e-10 fixture tier); one pinned logProbit value moved 2 ulp. End of run: ep-digest with --bits will list probit/ndtr items as moved; re-baseline (main session). erfcx could use the same rational forms (not decided). owensT keeps its own 48-point rule (import cycle).
  - Sylvester and Lyapunov solvers (continuous and discrete) by Bartels-Stewart, O(n^3) (n=30: 334 -> 3.2, 376 -> 1.7, 479 -> 1.9 ms; slightly slower at n=5), differentiable to second order, a singular case throws 'value'; CSR and dense LinearOperators carry matvecKernel / rmatvecKernel (new export matvecKernel in numerics/sparse/csr.ts); CG, BiCGSTAB, GMRES, MINRES, eigsh and svds iterate on typed arrays (bit-identical iterates; 10-27% faster); luInverseKernel: slogdet and det gradients 1.35x faster (last bits move); SPD-inverse callers use choInverse or inv(assume spd): gp/likelihood, gp/svgp-bound, gp/relevance-vector, the multivariate normal's precision, exponential-family, conjugacy (GP marginal likelihood n=100 1.7x; MVN precision 2.4-2.6x).
  - eigvalsh, eigvals and svdvals skip the eigenvectors (eigvalsh n=200 22.6 -> 7.8 ms; eigvals n=100 36 -> 6.9 ms; svdvals 500x50 15 -> 3.4 ms); svdvals takes { method: 'jacobi' | 'golub-kahan' } (default jacobi; golub-kahan 7-13x, absolute accuracy eps*max(s)); concrete input takes the values-only kernel, traced input the full decomposition. The Jacobi SVD of a matrix at least twice as tall as wide (or the reverse) reduces by QR first (svd 500x50 18.5 -> 7.5 ms; last bits move ~1e-15). Kernel ridge inverts K + alpha I by the Cholesky inverse (n=300 49.5 -> 19 ms; LU fallback when not SPD). qrKernel forms Q in half the work; dgemm plain path 2.2x, same bits.
  - eig, eigvals and the real Schur form converge at every scale and on rank-deficient matrices (power-of-two scaling, scaled reflectors and shift polynomial, dlahqr deflation rule; fixes entries near 1e+-200 and the ones matrix at n = 18, 21, 30), a cyclic permutation times 1e-18 keeps its eigenvalues, the eigenvector inverse-iteration shift is relative to the matrix; kernel-methods/_ridged.ts invRidged (SPD inverse with LU fallback) for looScore, gcvScore, kernelCca and the multiple-kernel objective; norm(A,2), the H-infinity norm, nn/certify, kernels/expansion and feature-ridge read the largest singular value from Golub-Kahan (Jacobi stays for ord -2, matrixRank, nuclear norm, solveCare rank test, condition numbers); sharpness and trpoStep pass matvecKernel; forward inv from the LU factors (getri; 1.2-1.4x; differentiable to any order via luInverse).
  - makeSmoothingSpline uses Reinsch's banded method: LDL^T of the pentadiagonal R + lam Q^T W^-1 Q, smoother trace from the band of the inverse (Hutchinson and de Hoog); O(n) per penalty (default GCV: n=100 85 -> 1.2 ms; n=500 9.0 s -> 3.4 ms; n=2000 10.8 ms; n=50,000 0.4 s); fixed-penalty fitted values and edf agree with the dense route to 3e-14; the GCV-chosen penalty can differ by 3e-5 in log10(lam) (flat to rounding), fitted values by up to 8.5e-7; far more accurate on closely spaced knots (400 points, 0.0125 apart: dense 2.8e-6 to 7.5e-5 off, Reinsch 1.2e-9 to 1.5e-8); weights must be finite and positive, lam >= 0 and weights of length n (OmaiError; before garbage); a GCV-chosen penalty is held fixed under differentiation as before. Kernels internal to numerics/linalg/_banded.ts (bandedLdlKernel, bandedLdlSolveKernel, bandedInverseKernel) and numerics/interpolate/_reinsch.ts. Three scipy fixture cases appended.
  - sinpi and cospi reduce the argument exactly (r = x - round(x), sign (-1)^round(x); cospi uses sin(pi(1/2-|r|)) above |r| = 1/4): worst relative error over 1,290 grid arguments against mpmath 5.8e-5 -> 2.3e-16 (sinpi), 3.8e-5 -> 2.2e-16 (cospi); negative-argument digamma 5.8e-5 -> 1.1e-14, gamma 5.8e-5 -> 1e-13, even polygamma 1.7e-4 -> 1.7e-15, lgamma ~1e-15 absolute (as before), jv/iv at negative orders next to an integer 2e-12 -> 8e-13; jv/yv large-argument expansion for orders above 1/2 move a last bit or two; arguments in (0, 5) of lgamma/gamma/digamma/trigamma/polygamma and kv unchanged to the bit; message-passing/numerics/_scalar.ts trigammaOf calls the trigamma kernel. Hoeffding's D counts the dominance statistics with a Fenwick tree (stats/tests/_hoeffding.ts; bit-identical): statistic 5 ms -> 24 us; n=500 with 999 permutations 5.28 s -> 0.37 s (what is left: random permutation 0.28 ms each in random/permutation.ts). Gaussian KDE: precomputed log weights, scalar 1-D path, reused-buffer block loop (1-D 1,000x1,000 53.9 -> 11.2 ms; 5,000x5,000 1.70 s -> 0.27 s; 2-D 63 -> 23; 5-D 118 -> 63; weights and boundary 224 -> 22), bit-identical. Bandwidth cross-validation (likelihood and least-squares criteria and their derivatives, stats/_bandwidth.ts): n=500 likelihood 998 -> 137 ms, least squares 1,847 -> 433; bit-identical. runningMedian keeps a sorted window (n=10,000 window 51 92.6 -> 1.04 ms; window 5 20x; window 501 130x); bit-identical.
  - Ranks and quantiles: base gains argsortOf (stable, NaN last), sortIdsByKey (the merge-sort kernel moved out of tensor/_cpu/sort.ts, which imports it) and selectInPlace (quickselect); rankKernel (rank tests, Spearman), adjustPValues and the MCMC diagnostics' averageRanks use one ranks function (stats ranksOf); summary and diagnose rank-normalise a parameter's split draws once, shared by R-hat and the bulk ESS (splitScores); paretoKHat and paretoSmoothedWeights select the top tailLength + 1 values (ties to later indices as the stable sort; NaN takes the old sort); quantile, median, iqr, quantileOf/quantilesOf, medianOf and mcseQuantile select the order statistics they read (fall back to a full sort for NaN, -0, lists under 48, more than 8 positions). ranksOf 1e5 38 -> 16 ms; summary 4x1000 7.5 -> 4.0 ms; rhat 4x25,000 119 -> 71; paretoKHat 1e5 109 -> 31.6; median 1e5 9.5 -> 2.8; quantileOf 1e5 10 -> 1.6; adjustPValues 1e4 3.6 -> 1.9. No value changes (11,761 cases bit-identical).
  - Distribution logProb, cdf, sf, logCdf, logSf, ppf and isf (defineDistribution in dists/distribution.ts) skip the NaN and infinity guards for a concrete argument whose entries are all finite, with a float64 result at least as wide as the argument (traced, NaN or infinite entries, event arguments with too few dimensions, float32/int32 or narrower results keep the old path; guardsAreIdentity; value(x) converted once): normal logProb 1e5 4.48 -> 1.14 ms (3.9x), gamma 2.2x, student-t 2.8x, beta and poisson 1.6x; SVI step 220 -> 167 us; NUTS iteration 813 -> 481 us; bit-identical (53 pins from the old wrapper). trigamma kernel in numerics/special/_kernels.ts (recurrence to y >= 10, asymptotic series, reflection with own argument reduction): 11x (212 -> 19.5 us per 1000), max relative error 5.9e-16 against mpmath (old 4.7e-16), correct at 1e308 / Infinity, no longer loops at -Infinity; polygamma(1, x), the tensor polygamma/trigamma, digamma's derivative and lgamma Hessians route to it; dirichletShapesFromLogMeans moved in 1,110 of 1,214 outputs by up to 1.4e-13 relative.
  - SVI per-step monitor (probprog/variational _monitor.ts): the window is read from the tensor's storage, the median from a sorted copy, the spread only when the fall can be a blow-up: blowsUp 6.1-8.9 -> 0.58 us, look 1.8-2.5 -> 0.36 us per step; the finite and size checks of the SVI drivers (svi.ts, svi-natural.ts) read the storage (1e5 parameters 1.14 -> 0.10 ms per check); bit-identical. nnls and bvls: passiveLeastSquares (optim/minimize/_least-squares.ts, internal) solves each passive-column system from Gram rows kept per column and a Cholesky factor with one correction against A, falling back to lstsqSvd above condition number ~1e3; gradientAt shares one pass over A; the active-set path identical, solution within 1.8e-13 relative: random 500x50 30.4 -> 4.0 ms; mostly-free 500x50 114.9 -> 8.1; 80x80 26.1 -> 2.5; BVLS 4.1 -> 2.2. dpotrs(u, b, n, nrhs = 1): per-column bit-identical; a loop of n calls vs one call with nrhs = n is 1.5-2.2x slower. matrixView remembers the first NaN and the first infinity per float64 tensor of 256+ entries (first scan ~0.14 ms; a repeat 0.04 us; the 60-stage gradient boosting fit 2000x8 matrixView 29.6 -> 1.2 ms); errors and messages unchanged; the view is still a new object per call.
  - weightedGram(x, n, p, w?, { out?, triangle?, skipZero? }) and type WeightedGramOptions in numerics/linalg/blas.ts: symmetric weighted X'WX, entry (r,c) = sum over rows of (w_i x_ir) x_ic in row order, four rows per pass; triangle 'lower' (default), 'upper' or 'both' (each site passes the layout its old loop used: weighted sums differ in the last bit between layouts). Used by GLM IRLS normal equations, GLM covariance and HC meat/bread in olsSummary, OLS/ridge Cholesky route, Bayesian linear regression, GLS, subset regression, expectile Hessian, tobit Hessian, causal wls (causal/_dense.ts): fits bit-identical (48 outputs pinned from the old code), IRLS logistic 5000x20 28.1 -> 19.7 ms (1.43x); linearModel OLS 6.7 -> 4.7; ridge 3.1 -> 2.5; Bayesian linear 2.3 -> 1.7; expectile 69.5 -> 49.9; tobit 87.4 -> 66.0; subset 8.9 -> 7.5; GLS 13.0 -> 11.5; kernel alone 5000x51 lower 6.7 -> 3.7 ms, full square (bread) 16.1 -> 7.5.
- **Efficiency: inference and message passing**:
  - Message passing: TrueSkill through time and stepped or residual EP runs no longer scale quadratically (finiteness and the largest residual are tracked per step, the residual schedule uses a priority queue (graph IndexedQueue), the skills are recomputed only where a step moved them); results unchanged bit for bit. - EP engine: the belief of a variable and its cavity are read in one pass (beliefAndWithout; bit-identical); a variable of an additive family with 64 or more edges (TRACKED_DEGREE) keeps its belief as a running sum updated by the difference of the message written and the one replaced, with a running error bound (DRIFT_BOUND 1e-13) and an exact re-add when the bound is passed, when a message is not finite, and at every sweep end; the sums are in the state JSON (MpState.sums?, optional) so a mid-sweep resume takes the same steps; a weak map ties them to the messages they were made with. A sweep over N factors of one variable goes from N^2 to N (Gaussian star N=8,000 1.43 s -> 20 ms; probit 1.61 s -> 13 ms; N=250 4.2 -> 2.4 ms); flooding adds up its frozen beliefs once per sweep for every family (N=2,000 102 -> 4.5 ms; bit-identical). Realistic models are not sum-bound (radon 1630 -> 1581 ms, bit-identical: its largest variable has 50 edges). Below 64 edges the exact pass is kept: bits do not move. Last bits move for variables with 64+ edges (messages of atom/softmax-two-groups by 5.8e-7, as much as an equally valid reversed-order sum moves them: 4.1e-7; beliefs 7.7e-12; evidence 1.8e-12 absolute, above the digest's allowance: re-baseline). New file engine/_sums.ts.
  - pgm: ldsPosterior runs the Kalman filter and RTS smoother of dynamics/filtering (T=100 1.3 s -> 7-15 ms; T=400 32.5 s -> 16-26 ms; T=1000 54-60 ms), agreeing with the dense route to 1.9e-15 relative (pgm imports dynamics: layers accept it); an observation whose length is not m now throws 'shape' (the old code silently treated a short row as missing trailing readings). pgm/inference/chain: forwardFilter takes method ('scaled' default: filter T=1000 K=20 13.5 -> 3.0 ms, last bits move (1.4e-14); 'log' = old filter, bit-identical, no per-cell allocation, 10.6 ms); backwardSample uses the log filter (draws bit-identical, finite weights over hundreds of nats); forwardBackward takes pairwise: false (overload without pairwise; scaled 13 -> 6.8 ms, log 65 -> 19 ms); callers that read only posteriors or the likelihood pass it (crf, latent-crf, decoding, baum-welch, gmm-hmm, io-hmm, posteriorDecode, constrainedPosteriorDecode, probprog/engines/chain). New type ForwardBackwardMarginals.
- **Efficiency: learning and optimisation**:
  - tune: lowerConfidenceBound/upperConfidenceBound name their width kappa (the loop keeps Srinivas's beta); learn: mlpRegressor (MlpHyper / MLP_DEFAULTS replace MlpClassifierHyper / MLP_CLASSIFIER_DEFAULTS); nn: recordTree takes a cap (number or { max }); optim: linprog settles an infeasible verdict when both simplex variants agree; linear: group lasso solves on the Gram form (precompute 'auto' when n > d; 2-5x at n=500, d=20; GroupLassoState.residual optional, correlation new); learn: neighbour search auto rule is leafSize * 2^d * a per-metric factor, brute force answers in memory-bounded blocks (2^21 entries); nn/probprog: prefix offsets linear (additive model, hybrid).
  - interp1d spline kinds fit one spline (thousands of knots work; matches scipy 1.18 at 1e-12; last bits move; two pins retaken); makeInterpSpline solves banded (coefficients bit-identical to the dense solve); interp1d nearest/previous at a NaN query return the last data value (scipy); a NaN or infinite column of y gives NaN in that column only. quantilesOf: callers take several levels from one sort (ess, eti, rl percentileInterval, dataset summaries, GAM band, ABC, time-series features, posterior pairs, conditional permutation importance); two local copies of the linear-quantile formula removed. erfcx by FDLIBM's rational form from x = 5/4 (about 2 ulp; 29-43 ns against 0.4-1.8 us); logNdtr, ndtri and the log Phi derivative move in the last bits; EP digest items using logNdtr will list as moved. dgemv and dlascl2 take an optional output array; EuclideanMetric.velocity(p, out); HMC and NUTS dense-metric steps no longer allocate per position update.
  - L-BFGS-B factors its 2m x 2m compact matrix once (dgesv with k right-hand sides; subspace matrix accumulated on one triangle and mirrored): 1.6 to 2.5x per step (n=20 0.264 -> 0.105 ms), bit-identical. Adam, AdamW, AMSGrad, Adamax, NAdam, RAdam, RMSprop (plain and centred), Adagrad, Adadelta, Lion, momentum, Nesterov, ADVI and the weight decay update in one fused pass per parameter array (tensor/_cpu/fused.ts; optim/_fused.ts mapFused): Adam 31.5 -> 8.2 ms per 1M parameters (2.3-4x); concrete float64 tensors of one shape only (traced, other dtypes and differing shapes keep the chain of operations; not a zero-derivative primitive); bit-identical. New exports (omai-engine/tensor): fusedUpdate, FusedUpdate, Backend.fusedUpdate?.
  - baggingEstimator encodes the classes once and builds the per-row labels only when balance is set (5 trees n=2000 890 -> 61 ms); OPTICS, HDBSCAN and estimateBandwidth (mean shift) take the k-th distance of a row by the bounded heap behind nearestColumns (OPTICS n=1000 441 -> 42 ms; HDBSCAN n=500 205 -> 121 ms); a distance row containing NaN ranks NaN last; the AdaBoost regressor caches member outputs (WeakMap) and keeps the weighted-median order (medianTracker): 80 stages 1287 -> 279 ms, state and tape unchanged; mini-batch k-means gathers the batch with take (bit-identical) and gains assign: 'batch' (opt-in; hyperparameter default 'all'; centres, counts and moved bit-identical; labels and inertia computed on observation and from step batches; 10x at n=5000). New: MiniBatchKMeansOptions, a fourth parameter of miniBatchKMeansAlgorithm, MiniBatchKMeansHyper.assign.
  - Trees: the split search sorts each feature once (shared across boosting stages, guarded by a value hash) and orders nodes by rank; tree records keep the best five candidates per feature by default (record: 'all' for every one, 0 for none) and list a node's rows only with recordRows (TreeNode gains samples; rows optional; treeRecordOf takes { rows }); render's tree view reads samples; histogram boosting uses flat pooled histograms. Results unchanged; tree classifier 1000x10 155 -> 19 ms (record 8 MB -> 0.34 MB), regressor 474 -> 63 ms; gradient boosting ~3.5x; histogram boosting ~2.8x; forests 1.2-2x.
  - Trees: the standalone tree's logs (tree/leaves = (nodes+1)/2, tree/depth remembers the maximum, tree/impurity and classifier accuracy from partial sums before the changed node, regression R squared with leaf rows kept flat in node order; trees/_running.ts) and cost-complexity pruning (heap ordered by (alpha, node); costComplexityPath and pruneTree cut in place) no longer scan every node at every step: regression tree 5000x10 default fit 3.9 s -> 0.70 s; 1000x10 203 -> 100 ms; costComplexityPath at 9,999 nodes 522 -> 24 ms; pruneTree 507 -> 14 ms; fully grown regression trees at 3000 rows 2.5-3x. A split hands each feature's sorted rows to the children that will be searched (searchSplits orders/inherit options, ChosenSplit.leftOrders/rightOrders, NodeOrders; off for forests with a feature subset, the random splitter and children stopped by depth/size limits): gradient boosting regressor 50 stages 5000x10 828 -> 596 ms, classifier 1347 -> 990 ms. AdaBoost classifier members share one feature matrix and one split index (keyed by storage with shape and value-hash guards): 80 stages 340 -> 173 ms. Bit-identical.
  - GAM fit: gram remembers X'WX for the last four sets of weights of each design (compared by content; a Gaussian identity fit forms it once); PenalisedSolution.edf, edfTotal and OuterEvaluation.edf are lazy getters (REML, ML and inner fits never read them); penaltyLogDet from per-term closed forms (rank log lambda + eigenvalues once per PenaltyStructure; multi-penalty terms by a Cholesky of the penalties projected onto their common range; above log lambda = 16 the old eigenvalue route) with an option { exact: true } that gives the old route bit for bit (extended.ts and gamlss.ts pass it at four call sites); the outer gradient skips the leverages and X d-beta when dW/d-eta is exactly zero; factorise computes its ridge scale only on failure. Coefficients, eta, log-lambda, edf, deviances, scale and step counts bit-identical (15 pinned cases and 180 further fits); the reported criterion moves by at most 1.4e-15 relative. Two smooths n=500 22 -> 5.3 ms; n=5000 38 -> 25; tensor smooth n=500 153 -> 25.5; tensor + smooth n=1000 1896 -> 861; logit n=500 57 -> 40; Poisson 72 -> 24; outer iteration Gaussian 77 -> 46, tensor 143 -> 49; GCV no gain. API: penaltyLogDet(structure, logLambda, options?: { exact?: boolean }); docs/structure.md 4.51.
  - gpRegression builds the Cholesky factor of K + sigma^2 I (with its jitter) and alpha = K^-1 y on the first prediction and keeps them with the fitted object (not in params: serialisation unchanged; a revived fit builds its own); the mean no longer computes the variance; variance, covariance and samples share one triangular solve against the cross-covariance; the noise matrix is mul(eye(n), alpha): predict 300 vs 300 later calls 83.6 -> 4.1 ms (about 20x); first call 76.9 -> 24.1; 100 vs 100 3.63 -> 0.18; predictWithStd 76.2 -> 27.7; predictCovariance 62.2 -> 47.5; bit-identical. Relevance vector machine: each state's posterior formed once (kept in the algorithm's closure) and Phi'Phi and Phi't from one product of all columns (rows and columns taken per step; same bits): n=100 401 -> 172 ms; n=200 2.47 s -> 0.51 s; n=300 3.65 -> 1.38 s (Cholesky + choInverse ~85% at 272 relevance vectors).
  - SVM family: per-step bookkeeping removed (Array.from over typed arrays, closure-built Float64Array.from({length}), typed .map -> plain loops; the nu hinge threshold by selectInPlace; the SMO step copies with slice; rho of a state found once): a step at n=1000 122-144 -> 26-30 us. The SMO solvers read Q through a view of K (C-SVC pair of classes picks its rows of the full Gram; SVR reads the one n x n matrix as [K, -K; -K, K]); removed the pair copy, the signed copy, the 4n^2 SVR matrix, nested arrays of squared duals and conversion copies in kernelMatrix and matrixFrom; the Gram is computed once and only when the dual is first asked for: memory held after a fit starts SVC/nu-SVC 4.1 -> 1.1 x n^2, SVR 10.1 -> 1.1, one-class 6.1 -> 1.1, SVDD 4.1 -> 2.1; peak RSS at n=2000 SVC 458 -> 392 MB, SVR 804 -> 403 MB. SVC n=1000 371 -> 174 ms; nu-SVC 441 -> 157; SVR 1100 -> 497; one-class 282 -> 131; SVDD 237 -> 161; nu-SVR n=500 1439 -> 470; 3-class SVC n=600 182 -> 69; svrDual 545 -> 212, svddDual 140 -> 70. Bit-identical (46 digests in svm/identity.test.ts). New internal files optim/_smo-core.ts, _smo-matrix.ts. Small behaviour change: a failure computing the Gram from a custom kernel surfaces when the dual is first asked for (first step of a live session, still inside fit), not when the algorithm is built.
  - Agglomerative clustering (cluster/hierarchical.ts) updates its working matrix, slot lists, merges and labels in place and keeps each row's minimum beside the matrix (repairing only the rows a merge touches; ties break as the old scan broke them; same dendrogram); agglomerativeAlgorithm declares a snapshot: n=300 ward 167 -> 20 ms; n=500 676 -> 24; n=1000 ward 5.2 s -> 148 ms; single 4.7 s -> 66 ms; bit-identical (4,900-case randomised comparison). spectralClustering keeps its affinity, Laplacian and dense eigenproblem in a small memo (matrixMemo in cluster/_support.ts: last four results, bit-for-bit row match, copies in and out) instead of rebuilding per restart (4) and per session replay: n=300 rbf 417 -> 77 ms, nearest neighbours 460 -> 89; kernelKMeans init 'spectral' 297 -> 104 ms; OPTICS core distances memoised (params, constructor): 20 fittedAt reads n=600 169 -> 32 ms. Bit-identical. docs/structure.md 3.3, 4.40.
  - Estimator bases build the algorithm of a fit once (twice before; three times for a trainer; the agent base built its environment three times and its agent twice): defineMethod checks a function contract when its first session reads it (a contract given as a value is still checked at definition) and Method.defaults may be a function of the session's contract (the trainer and agent bases use it for their default logs, no build of their own); learn/bases/iterative.ts builds at the knob defaults first only when the configuration lies outside the space (keeps the particular's own error ahead of the generic one); the trainer builds its network once before the session and the session reuses it; the agent builds its environment and agent once. trace/logging.ts and trace/session.ts: one scheduler lookup per path asked about, one table for the firings of an event, no empty hook list per emit, no log context built for derived paths when none is subscribed: emit with nothing subscribed 51 -> 38 ns per step (the review's 10% share did not reproduce: trace functions ~1.2% of an SVC fit at n=1000, emit ~0.15%). DBSCAN n=300 fit 9 -> 5.2 ms; agglomerative 3.8 -> 2.9; GAM n=2000 saves 3.7 ms; MDS 61-66 -> 56-63; SVC, k-means, GP, tree, MLP no difference beyond noise.
- **Efficiency: graphs, vision, signal, text and time series**:
  - Graph algorithms with identical results: bfs (layers in arrays the run owns; declares a snapshot; bfs() without a tracer runs the layer kernel without the stepper): path of 8,000 200 -> 0.5 ms; maximalIndependentSet (free and chosen lists in place; the minimum-degree node from a heap of (degree, node) keys; minDegreeIndependent shares it; minDegreeNode deleted): BA n=8,000 min-degree 4.05 s -> 27 ms, random rule 0.71 s -> 34 ms; closeness, betweenness (snapshot), edge betweenness, eccentricity, diameter and averageShortestPathLength share one flat-buffer search (_hops.ts, internal): closeness n=400 32.6 -> 3.9 ms; betweenness 41 -> 13.4; eccentricity n=300 16.8 -> 2.3; Louvain 1.7x (BA 8,000 451 -> 273 ms; CommunityLinks in _levels.ts), Leiden 0.9-1.4x; graph() construction by counting sorts and numeric keys (11,800 edges 6.2 -> 2.9 ms; toDirected 11.1 -> 2.5; reverse 11.7 -> 1.7; toUndirected 18.9 -> 6.2), dense laplacian n=2,000 78 -> 34 ms; erdosRenyiGraph, stochasticBlockModel and gnmRandomGraph read their draws as they walk the pairs (ER n=4,000 2.3 s -> 0.35 s, peak RSS 865 -> 302 MB; G(n,m) 762 -> 15 ms; SBM 2.07 s -> 0.36 s); erdosRenyiGraph, stochasticBlockModel and randomDag gain method: 'skip' (geometric skipping, opt-in, default unchanged, O(n + m); ER p = 3/n n = 20,000 tested). docs/structure.md 3.3 note on in-place state and snapshot.
  - New export boxIouAt (omai-engine/metrics): one IoU from flat boxes without allocation. nms packs the boxes once and computes the overlap of each kept box with the boxes still standing (4,000 boxes 508 -> 3.8 ms, same 53 kept); softNmsAlgorithm one row per step; matchAnchors and boxIou faster (boxIou 1,500x1,500 70 -> 9.4 ms); detectionMeanAveragePrecision same arithmetic. correlate1d and correlateNd sum in one pass over the storage when nothing is traced (taps in the same order; traced calls keep the tensor-op sums): gaussianFilter sigma 2 256^2 27 -> 9.1 ms; gaussianBlur 7x7 11.3 -> 3.5; uniformFilter 16.3 -> 5.8; filter2D 24.7 -> 7.9; Gabor 652 -> 142. Rank filters (median, min, max, rank, percentile), bilateralFilter and grey morphology on one extended copy (signal/image/_extended.ts): medianFilter 5x5 125 -> 31 ms; rankFilter 9x9 692 -> 189; maximumFilter 91 -> 11.5; greyDilation 93 -> 6.4 (a real sort only when the data holds NaN or -0). Stereo cost volumes and nonLocalMeans read from extended/mirrored copies (blockMatching 128^2 177 -> 29 ms; nonLocalMeans 64^2 154 -> 35); knnMatch keeps the k nearest as it scans (sorts when NaN, k > 32 or k not a count): 800x800 128-d 380 -> 102 ms. 12 Float64Array.from(x, Number) entry copies and the per-pixel from(fn) mappings in pyramids, thresholds, histograms, colour balance, background models, scale-space, guided filter, TV denoising and image-quality metrics are loops/typed copies (pyrDown 24.6 -> 2.3 ms;
  - Stereo block matching (block, semi-global; NCC stays direct), non-local means, uniformFilter1d/uniformFilter (windows of 9 or more, untraced input) and blur (integer windows; also the Sauvola window) sum their windows by running sums along rows then columns, each sum re-added from its window when a running bound passes 1e-13 of it (the EP running-sum pattern); non-finite or >= 1e150 values, windows < 1 and non-integer minDisparity fall back to direct. A pixel whose second-lowest cost is within twice the rounding bound of the lowest, or whose parabola is nearly flat, takes direct sums at every disparity, so integer disparity and the lowest-disparity tie rule are the direct ones; sub-pixel offsets differ by at most 3e-9; NLM patch distances under 1e-12; box means under 1e-13 (2e-13 2-D); exact on multiples of 1/16. Option windowSums: 'direct' on DisparityOptions and NonLocalMeansOptions restores the old route (types BoxSumOptions, WindowSums). Block matching 128x128 window 3 26.8 -> 6.4 ms; window 9 67 -> 5.6; window 15 over 32 disparities 307 -> 10.5; semi-global 1.2-1.9x; NLM 64x64 patch 7 55 -> 13, 128x128 patch 9 543 -> 97; uniformFilter 256x256 size 9 2.84 -> 1.80, 15 3.16 -> 1.71, 31 5.46 -> 1.67, 63 10.1 -> 1.59; blur 15x15 2.6 -> 1.65, 31x31 7.0 -> 1.7, RGB 31x31 28.4 -> 6.5. knnMatch (Euclidean, k 1-32, finite descriptors) by the matrix product with near ties re-measured by descriptorDistance: matches, order and distances bit-identical;
  - signal/similarity.ts dtwAlgorithm fills each row from three locals over the band's columns with the local cost hoisted (3x at 2000x2000; states and tape identical); new dtwDistance keeps two rows. Matrix profile (timeseries/_profile.ts, _matrix-profile.ts): with k = 1 stump, stomp, stamp and mstump keep a running best and compute the covariance terms once per window (stump 2.5x, mstump 3x, stamp 2x; profiles bit-identical; k > 1 unchanged); mass takes an optional stats option (the series' subsequenceStats) validated against window length and series. numerics/convolution/one-d.ts: convolve and correlate take method ('direct' | 'fft' | 'auto'; default for user calls stays 'direct'; cost model puts the FFT crossover at about 100 multiply-adds per output sample, measured over 42 size pairs: auto within 1.1x of the best in 41 and 1.28x in the other; overlap-add slower than a single FFT at every size, so not used); matchedFilter, cwt, crossCorrelationLag and movingAverage default to 'auto' ('direct' keeps the old route); movingAverage running sum from 16 taps for finite 1-D untraced input, refreshed exactly every w windows. Gains: crossCorrelationLag 33x at 8,000 samples, cwt 6-9x, matchedFilter 500 taps 4x, movingAverage 60x at 500 taps. Last bits on the new routes: matchedFilter ~2e-15, movingAverage 1e-15 to 3e-15 of the signal's largest value, cwt 2e-13 to 4e-13; crossCorrelationLag differs only where the cross-correlation has exact ties.
- **Efficiency: dynamics, logic, survival and agents**:
  - logic/unify.ts applySubstitution walks list spines in a loop (same terms, shared subterms and cycle handling; a list of 40,000 items in 1.05 ms where the old code overflowed the stack at ~5,000; 2,000 items 0.12 -> 0.06 ms); new applySubstitutionBounded(t, s, budget), ELLIPSIS, Bindings.resolveBounded and Bindings.resolveShared (keeps the ground terms it resolves until a binding they used is undone, by a stamp on each trail entry; same terms as resolve). Datalog (logic/_relations.ts, datalog.ts): facts keyed by interned constants, each predicate with lazily built column indexes holding per-bucket ordinals (a superset in insertion order, match still filters: model order, derived-fact order, provenance, rounds unchanged), the semi-naive old/new relations are ranges over append-only arrays, a join whose in-stratum literal has no new facts is skipped: transitive closure over a chain of n edges n=20/40/80/200/400 2.3/13.9/110/2000/21900 -> 0.38/0.84/3.0/22/154 ms. Prolog (logic/resolution.ts): solve options events: false and goalBudget (default unlimited, event texts unchanged; cut text is the goal as instantiated with the atom '...' where cut, e.g. [1,2,3|...]); solve() without a tracer or parent skips events (its result carries none); the machine uses resolveShared for event goals when no budget is set: range+len 1600/3200 with tracer 1064/4570 -> 272/693 ms (events: false 41/43; goalBudget 200 162/298), solve 871/3609 -> 15/27 ms;
  - Faster, with identical results (bar item 2): correlationDimension (dynamics/nonlinear.ts) places each pair distance in a histogram over the sorted radii, logR/logC in the order of options.radii (n=400/800/1600 21/125/607 -> 1.4/5.6/22.3 ms); largestLyapunovExponent defaults (rosensteinDefaults) take the spectrum from rfft (mean frequency moves by at most 4e-14 relative; no ceil flipped in 3000 series; 4.1/16.0/65.5 -> 0.41/1.5/6.2 ms at n=400/800/1600); concordanceIndex by a Fenwick tree over dense ranks of the scores (NaN scores tie with everything as before): n=2000/8000 17.5/286 -> 0.45/2.2 ms, coxPh n=2000/8000 28/277 -> 13/40 ms (Cox and AFT concordance unchanged bit for bit); adaptive range and arithmetic coders keep counts in a Fenwick tree (whole-number increments up to 65536; static models and fractional or negative increments keep the old path; coded bytes identical): rangeEncode 20000 symbols K=4/64/256 1.06/9.2/40.0 -> 0.50/0.82/0.98 ms, arithmeticEncode K=256 41 -> 2.6, rangeDecode K=256 36 -> 1.5; silhouetteScore, silhouetteSamples and dunnIndex compute 256 rows against all samples through the same cdist per block (eachDistanceRow; memory block x n instead of n^2; the same distance whatever the block; 11 metrics checked): n=1000/2000/4000 silhouette 11.9/47/247 -> 7.8/40/167 ms; chaosGame no longer copies its cloud every step (a full cloud returns s.cloud;
  - Sparse LU (dynamics/ode/_sparse-lu.ts): sparseLu packs its factor into typed arrays while factorising (the eliminations as three arrays in the order they ran, the upper triangle in compressed rows plus a diagonal in the order the old Maps stored them; accepts typed triplets) and the solve is two loops over them in the same order: solve 441/1681/3721 unknowns 0.072/0.80/4.9 -> 0.026/0.18/0.58 ms (2.8x/4.5x/8.5x); 2-D Crank-Nicolson 41x41 200 steps 298 -> 168 ms; csrApply (dynamics/pde/_linear.ts) one pass into a new output (1681: 22.9 -> 13.7 us), shiftedLu typed triplets (no gain); the factor itself unchanged (a version that packed in a separate pass made it 15% slower, so the packing is fused into the elimination). Tabular agents (agents/_tabular.ts WorkingTables, workingTables, writeTables, private; agents/tabular.ts towards changes the update's working tables in place and returns the TD error; the first write copies Q and visits, later writes of the same update reuse them; an update that writes nothing returns the state's own arrays; no state aliases its predecessor): Q-learning, SARSA, expected SARSA, n-step SARSA, double Q, Dyna-Q: Dyna-Q 50 planning steps on Taxi 941/882 -> 90/96 us per step (9-10x); terminal SARSA step and n-step SARSA flush up to n+1 copies -> one; Q-learning, SARSA(lambda), prioritised sweeping no gain (already one copy per table per update).
  - mapCloud (dynamics/fractals/attractors.ts) no longer copies its cloud at every step: chaosGame and mapCloud share the buffer code in the private dynamics/fractals/_cloud.ts (roomBehind, cloudView); a full cloud returns the state's own array; a step that diverges partway leaves the unwritten values at zero as before: Henon 500/2000/4000 steps 241/1158/2782 -> 191/754/1517 ms (the rest is the map call itself, ~3.8 us per iterate through tensors), identical clouds (tests keep the old step as the reference: every step through the cap and past a divergence, states stepped twice in any order, resume from the serialised state, runAlgorithm tape, session stepped, sought back, forked and resumed). base/heap.ts: heap(compare, items, { ordered: true }) (HeapOptions) copies the list and skips the heapify, default unchanged; prioritised sweeping uses it: Taxi 10 planning steps 4000 steps 274/283/287 -> 186/118/116 us per step, 1000 steps 69/74/55 -> 67/48/47; pins taken from the old code first (tabular.pins.test.ts: Taxi runs of 4000 and 2500 steps with a hash of every update applied, the queue every 1000 steps, the longest queue 17,172, final state, a 600-step tape). information/stream-coding.ts model(): a non-finite adaptive increment throws OmaiError('value') (a NaN one made rangeDecode loop forever; positive infinity used to work (reset counts to uniform after each symbol) and is now refused too; every finite increment of either sign behaves as before).
- **Reviews, designs and the benchmark**:
  - Reviews of efficiency, read-only, with ranked findings, fix batches and decisions for the owner: `docs/code-review/findings/core-tensor-base-efficiency.md`, `core-autodiff-trace-efficiency.md`, `core-numerics-efficiency.md`, `dists-sampling-probprog-efficiency.md`, `nn-signal-graph-text-efficiency.md`, `optim-learn-efficiency.md` and `dynamics-rl-logic-efficiency.md` (17 findings, ten fix batches, eight decisions).
  - Designs: `docs/design/sub-step-events.md`, `docs/design/live-run-without-copies.md` (the live-run tape that landed), `docs/design/ep-message-store.md` (a persistent chunked message array for EP: not built, it changes `MpState.messages`) and `docs/design/small-tensor-arena.md` (landed); `docs/perf/small-tensor-overhead.md`.
  - The benchmark harness `scripts/perf/compare.ts` (`--before` and `--after` roots, `--report` writes `docs/perf/before-after-2026-12.md`), with its workloads in `scripts/perf/workloads/`; `scripts/perf/recurrent-cells.ts` for the recurrent cells.
  - New private and internal pieces worth knowing: `weightedGram` (numerics/linalg), `fenwick` and `pairwiseSumRange` (base), `heap` option `ordered`, `dpotrs` with `nrhs`, `boxIouAt`, `dtwDistance`, `nearestColumns`, `argTopKOf`, `argsortOf`, `selectInPlace`, `quantilesOf`, `retain` and the arena (`OMAI_ARENA=off`, `OMAI_ARENA_POISON=1`), the window primitives of `tensor/ops/windows.ts`, the fused primitives of `tensor/ops/{normalise,activations,cells}.ts`.

## 0.1.13

Released 2026-11-13. This release covers the whole probabilistic-programming increment: the inference methods, the message-passing
engine and expectation propagation with its compiler and test suite, the validation tables, the Bayesian trees, and the fixes from two
review rounds. The plan is `docs/probprog/PLAN.md` (with its status section), the validation tables are in `docs/probprog/results/`,
and the expectation propagation design is `docs/probprog/ep.md`. The showcase and the proofs of concept (`apps/showcase`, `apps/pocs`)
are private apps and are not part of the packages.

Bayesian trees (omai-engine, `trees`, new `bayesian/` folder; design in `docs/probprog/bayesian-trees.md`): one tree with a conjugate posterior in every
leaf (Normal-Gamma, Dirichlet), the exact evidence and prior of a tree, a myopic grower that takes the split with the largest posterior odds one at a time
(`growBayesTree`), a streaming tree whose leaves add rows to their statistics (precision up, step size 1/precision down), the exact posterior over all trees of
depth two (`enumerateTrees`) and a Metropolis-Hastings sampler over structures (`sampleTrees`), checked against each other.

Second review of the probabilistic-programming code, fixes (2026-11-12; the EP ones are in `docs/probprog/ep-changelog.md`): the odds of a split in
the grower and the stream price each new leaf by the rules it really has (`childRules`; a child that cannot split is a leaf for certain), as the
exact and sampled methods do; `dirichletLeaf` refuses a label outside `0..K-1` instead of dropping the row; `probabilityOfCutIn` gives the
posterior probability that a cut lies in a window (the sum of the rules' expected uses over a window counted a tree once for each cut in it);
`ops.pick` refuses a code that names no entry (it answered the last entry, where `at` and the factor-graph compiler refuse it); Gibbs takes a known
parameter that the likelihood broadcasts to the data (a spread per row beside data `[feature, row]`) as a value for each observation; the
showcase pages say plainly when a run did not settle, say that the trees weighed are up to two levels deep (up to three cuts, with the share of the
tree with no cut), quote the chance of a cut near a greedy cut as a probability, and keep their measured claims as named constants.

Expectation propagation, from a few rules to a suite (omai-engine, `message-passing`, `probprog/model`, `probprog/inference`,
`probprog/ep`; the numbers are those of 2026-11-11, and `docs/probprog/ep-status.md` is generated from the code and says what they are
today). EP stopped being a handful of models that happened to compile and became a capability with a design (`docs/probprog/ep.md`),
a measurement and a proof that a change moved nothing. What a user gets:
- **EP on a model spec.** `epSpecMethod(bound)` compiles a bound spec to a factor graph (`toFactorGraph`) and runs EP with the knobs of
  the engine (schedule, granularity, damping, improper policy, tolerance, sweep cap, restarts) and `power` for fractional EP; its
  `check` names the node and the missing rule when it does not apply. EP runs on all 27 benchmark models (25 as they are, 2 inside a
  grid over hyperparameters). The rules are the engine's 66 factor operators (35 with a closed-form EP message, 30 numeric), 19 of which take a
  power; the message families now include `wishart` and `normal-wishart` beside the Gaussian, gamma, beta, Bernoulli, discrete,
  Dirichlet and normal-gamma ones.
- **What the compiler reads** (beyond the first increment's normal, probit, logistic, conjugate and gate forms): a Gaussian with an
  unknown noise level (`gaussian-gamma-precision`, an EP rule for an observed value and a latent one, the moments of the precision from a
  grid in `log lambda`), the normal-inverse-gamma pair (exact), the numeric likelihood registry (Student-t, Laplace, Poisson and negative
  binomial with a log link, Weibull, ordinal probit and logistic, asymmetric Laplace, binomial and the hurdle count), the two-variable
  numeric site (a random scale or shape beside the location), the multiclass site (softmax and multinomial probit), unary functions of a
  random value (`exp`, `square`, `tanh`, ...), exact numeric priors (half-normal, half-Cauchy, uniform, truncated normal, log-normal),
  gates (`ops.pick`, `where`, `at` over known or random components, switches summed out, random transition rows, a gate whose components
  have gamma precisions of their own), spike and slab, dense Gaussian vectors (Gaussian processes, a Kalman chain with a vector state,
  `gaussian-transition`), a random smoothing parameter on a whole coefficient vector (`gaussian-mv-precision-scale`) and the dense
  non-centred form (`gaussian-mv-function-scale`, the Bayesian GAM on all 12 forms), stick-breaking, and the covariance families
  (`mvn-wishart`, `mvn-normal-wishart`, a bivariate normal with sds and a correlation, `mvn-sd-corr`). The explicit `gate` node of the model
  layer is still reserved and not built; the gate atoms run through the lookups above.
- **Two more methods.** `epGridMethod` (EP inside an evidence-weighted grid over the scalar hyperparameters a custom function reads: a
  Gaussian process length scale, a stochastic-volatility persistence) and `epMultiStartMethod` (EP from several starts of the discrete
  messages, with relabelling and a canonical read-out, the distinct fixed points weighted by their EP evidence), both registered in
  `methodKinds`. `epRoute(bound)` says how EP runs a model (plain, in a grid, or refused) and is the one place that chooses; the three
  methods share one declaration of the run knobs (`epRunKnobs`, per-method defaults) and the grid and multi-start methods take
  `schedule`, `improper`, `restarts` and `power` as plain EP does.
- **What EP reports.** An honest verdict (converged only when every update was recomputed, stalled, degenerate), a damped restart of a
  stalled run, one flat-cavity policy for the operators that need a density, the log evidence of every rule (and of a plated factor with an
  improper cavity, from the rows-expanded model, named as such), variational messages for the numeric rules (`vmpSpecMethod` runs 84 of the 92
  atoms), `describeMessage` for a long vector.
- **The suite** (`omai-engine/probprog/ep`): 92 atoms (63 basic, 29 `-learned` twins whose data are simulated from a stated truth and whose
  90% intervals are held to a recovery promise), each a small model with a reference that is not EP (closed form, quadrature or a sampler)
  and a tolerance with its reason; `epCoverage` and `vmpCoverage` (measured, not remembered); `epGaps` and `epDirections` as data, the refusals
  of a gap derived from the verdicts; `atomCalibration` and `recoverySummary`; the typed knobs of an atom (`EpKnobs`: a misspelled knob now
  throws instead of running on the defaults). The atlas of priors (`docs/probprog/ep-priors.md`) and the notes in `docs/probprog/notes/`
  (covariance matrices, the dense non-centred scale, multimodality, power EP on the softmax slopes, stochastic volatility on a grid, the
  evidence of plated factors) record what was measured. The proofs of concept show a page per atom, the programs and a coverage page.
- **The digest** (`make ep-digest`, `make ep-digest-check`, the committed `docs/probprog/ep-digest.json`): the compiled graphs, verdicts, beliefs
  and evidence of every atom, benchmark model and EP program, the operator registry and the knob spaces, compared bit for bit; the proof for
  a refactoring that nothing moved. `make ep-report` writes `docs/probprog/ep-status.md` and `make ep-report-check` fails when it is stale.
- **Known limits** (each is a gap in `ep-gaps.ts`, with its plan): a non-conjugate Wishart beyond dimension 3 and an LKJ prior beyond a
  bivariate correlation, the softmax beyond six classes, random ordinal cut points, a gate over likelihoods of different families
  chosen by a latent the data do not determine, EP on a multimodal posterior (one run commits to one reading: the multi-start method
  is the answer, the calibration shows the rest), loopy overconfidence, and stochastic volatility with unknown parameters.

Chart labels (omai-render): the values on bars and the other series labels are plain token-coloured text with no outline. ECharts gave a label with no colour of its own an automatic contrast colour and a stroke to match, which showed as an embossed, outlined number on a dark page; the theme now sets the colour and no border for the series that carry labels (`echartsTheme`), so every chart is fixed at once, in the page and in SVG export.

Probit classification (omai-engine, `omai-engine/probprog/models`): `probitClassifier(priorScale)` (the probit regression for a design of
any width), `polynomialFeatureMap` (the inputs standardised, every monomial up to a degree, each column standardised, an intercept
first, divided by a `weightScale` so the linear predictor is of order one at the starting weights), `probitPredictive` and
`probitPredictiveGrid` (the posterior predictive from draws of the weights), `heldOutScores`. The `probit` operator of the model
layer now keeps its value in (0, 1) (`1e-300` to `1 - eps/2`): a Bernoulli on it had an infinite logit where the normal CDF rounds
to one, and a gradient method (a variational guide, a leapfrog step) that wandered there ended in a not-a-number gradient. The
proof of concept `probit-lab` (Probit regression lab) runs the methods ticked in Web Workers within a time budget and replays
their frames on one playhead.

Probabilistic programming (omai-engine). The design: a model is written once as a value (a spec), every method is its own
thing with its own knobs and tape, the user chooses (no universal `infer`, no automatic decomposition; the planner `plan`,
`explainPlan` and `infer` is unchanged), and every long-running method gives anytime results.

Model layer (`omai-engine/probprog/model`):
- `defineModel`: a builder with named dimensions (`range`), `data`, `latent` (with constraints), `observe`, `derived`,
  `generated`, `factor`, `param`, `custom` and `include`, producing a JSON-able `ModelSpec` (`Var` handles and `ops`,
  checked as the model is written). A closed registry of 26 operators (`defaultOperators`) and 22 distribution families as
  data (`model/dists`, mapped to the constructors of `omai-engine/dists`). The `gate` node (mixtures) is reserved and not built.
- `scan`, the recurrence node: `m.scan(name, { over, init, step, emit })` writes a time series, a state-space model or a
  hidden Markov chain once (the step reads the previous state, the emissions are observed at each step; one scan is one
  series). It compiles to one `markov` loop (the states are the sites `<scan>[t]`, the emissions `<emission>[t]`), is checked,
  drawn (one node in the plate of its dimension with a `t-1` self-loop), identified (`ids.ts`), analysed (`analyseSpec().scans`,
  `scanLinearGaussian`, a Gaussian chain as one linear-Gaussian block, a structure-report suggestion that names `chain` or the
  particle filter) and read by the chain and particle-filter methods; `unrollScans` writes it out as scalar nodes, which is what
  `toFactorGraph` compiles for message passing.
- Data binding: `bind` (checks arrays against the spec, names the fault), `withData`, `bindDataset`, missing values (NaN in
  an observed node, by policy), batches as subsampled plates, `boundToJSON` and `boundFromJSON`.
- `toProgram` compiles a bound spec to the existing `sample`/`observe` program, so every engine, handler, guide and
  criticism function runs a spec unchanged (the log joint of a spec is `logJoint(toProgram(bound))`; there is no second
  evaluator). `conditionSpec`, `doSpec`, `include` and `fromJSON` compose and carry specs.
- `toStructure` draws a spec in plate notation (or as its factor graph) with ids that name the same nodes in posteriors,
  tapes and factor graphs (`ids.ts`).
- `fromProgram` lifts a `sample`/`observe` program to a spec of its site structure by tracing it (opaque `custom` nodes
  where a parameter moves with other sites; refuses a program whose structure varies).
- Structure analysis, nothing run: `analyseSpec` (dependencies, plates, conjugate pairs, a linear-Gaussian check, nodes
  opaque to message passing), `conjugacyRecords` (through plates, `at` lookups, affine maps, scaled rates, hierarchies
  and joint priors, with the closed form and the conditions), `linearGaussianBlocks`, `graphStructure` (Markov blankets,
  independent components, discrete width, minibatch axes), `structureReport` and `analyseSpec(model).explain()`: advice
  that names the existing method or handler and its knobs, never applied by the library. `collapsePlan` and
  `applyCollapse` (which conjugate sites the `collapse` handler can take out, why not the rest).
- `toFactorGraph` compiles a bound spec to a message-passing factor graph (a regression on a weight vector over a plate is
  one plated factor, other plates are expanded; products, gamma precisions, categorical and Bernoulli gates and maxima map
  to the engine's operators; what cannot be mapped is refused with the node and the reason), and `factorGraphPosterior`
  reads a run back as a `Posterior` by site name.

Inference methods (`omai-engine/probprog/inference`):
- The convention (`defineInferenceMethod`): a `Space` of knobs, a typed tape contract, a steppable, resumable `Algorithm`
  whose state serialises, a capability `check` that says why a method does not apply, an optional `posterior(state)`, and
  the budget and snapshot knobs (`withAnytime`, `runAnytime` with an injected clock; the library reads no clock).
- One method per engine, made from a spec or a program: `nutsMethod` (one iteration of every chain per step),
  `sviMethod`, `gibbsMethod`, `laplaceMethod`, `emMethod`, `importanceMethod`, `temperedSmcMethod`,
  `particleFilterMethod`, `abcSmcMethod`, and one-step methods for the exact engines (`conjugateMethod`,
  `gaussianMethod`, `enumerationMethod`, `chainMethod`, `abcRejectionMethod`). The one-call engines are unchanged.
- EP, VMP and BP on specs (`epSpecMethod`, `vmpSpecMethod`, `bpSpecMethod`).
- The kernels of `omai-engine/sampling` as methods on programs and bound specs, one method each with its own knobs and tape, on
  a shared driver (one transition of every chain per step, warm-up with the library's own adaptation, enumerated discrete sites
  recovered as for NUTS, resumable, published as a posterior): `rwmMethod`, `malaMethod`, `barkerMethod`, `hmcMethod`,
  `sliceMethod`, `ellipticalSliceMethod`, `sgldMethod`, `sghmcMethod`, `mclmcMethod`, the ensemble samplers `aiesMethod` and
  `ensembleSliceMethod`, `cheesMethod` (ChEES-HMC) and `temperingMethod` (parallel tempering over HMC, NUTS, MALA, Barker or a
  random walk, with the ladder, the swap rates and the round trips on the tape); `hybridMethod`, the plan the user writes:
  blocks of latent sites, each with a kernel (`blockKernels`: `hmc`, `nuts`, `mala`, `barker`, `rwm`, `slice`, exact Gibbs
  conditionals, or `custom`), optionally with discrete sites summed out of a block's density. `GibbsOptions.sites` lets the Gibbs
  engine update only the sites it is given. Dense mass matrices take a `lowRank` knob. Not built: MEADS, an adaptive temperature
  ladder, adjusted MCLMC, tempering of the likelihood only, an elliptical slice block in `hybrid`.
- `runAnytimeAsync`: `runAnytime` in slices that hand the thread back to the page between them (the caller supplies the hand-over:
  the library has no timers), so a page keeps painting and answering clicks while runs share the thread within a budget.
- `chainMethod` and `particleFilterMethod` accept a spec with one `scan`, and say why not otherwise.
- A model registry by name for workers (`modelRegistry`, `methodKinds` with 39 kinds, `inferenceMethods` naming each
  method `<kind>/<model>`): a page asks for `nuts/radon` with only knob values.
- Variational methods beyond `sviMethod`, each with its own knobs and tape: `traceGraphSviMethod`, `traceEnumSviMethod`,
  `stickingTheLandingMethod`, `renyiSviMethod`, `structuredSviMethod`, `mixtureSviMethod`, `amortisedSviMethod`,
  `naturalGradientSviMethod`, `conjugateNaturalSviMethod`, `pathfinderMethod`.
- Particle and evidence methods: `pmmhMethod` and `particleGibbsMethod` (particle MCMC; a state-space family, not a spec),
  `stateSpaceFilterMethod` (resampling scheme, ESS threshold and proposal as knobs), `nestedMethod`, and the evidence
  estimators `steppingStoneMethod`, `thermodynamicIntegrationMethod`, `bridgeSamplingMethod`, `importanceEvidenceMethod`
  (`evidenceEstimators` lists what exists and why the harmonic mean is refused).
- `defineKernel`: write a sampler in a few lines on the handlers and trace operations (`resimulationKernel`,
  `randomWalkKernel` as worked examples); it runs as a chain or as an `MCMCKernel` of `sampling`.

Handlers (`omai-engine/probprog`): `reparam` with `locScale` (non-centring), `transformReparam` and `circular`; `collapse`
(delayed sampling of conjugate sites, with `recover`); `lift` (params to latent sites); `scope`; `mean`; `inferConfig` and
`inferHint`; trace operations `assess`, `generate`, `propose`, `regenerate`, `update` (Gen's interface). Not built: Pyro's
`escape` and `equalize`.

SVI breadth (`omai-engine/probprog`): the ELBOs `traceGraphElbo` (Rao-Blackwellised score function with baselines),
`traceEnumElbo` (discrete latents summed out or enumerated), `stlElbo` and `dregElbo`, and `gradientMoments` for the
variance of a gradient estimator; the guides `autoStructured` (follows the model's graph), `laplaceInitialParams`,
`amortisedGuide` (with `amortisationGap`), `autoFlowNormal` (planar, radial and coupling flows) and `autoMixtureNormal`;
natural-gradient SVI (`conjugateNaturalGradientAlgorithm`, `gaussianNaturalGradientAlgorithm`); Pathfinder
(`pathfinderAlgorithm`, a BlackJAX moments fixture); and ADVI's step-size sequence in `omai-engine/optim` (`scaleByAdvi`,
the `advi` optimiser, the `adviDecay` schedule, all three in the option tables).

MCMC kernels (`omai-engine/sampling`): `barkerKernel` (Barker's gradient-skewed proposal), `sghmcKernel` (stochastic-gradient
HMC), `mclmcKernel` with its three-phase tuning `mclmcAdaptationAlgorithm` (microcanonical Langevin Monte Carlo),
`stretchMoveKernel` (the affine-invariant stretch move, or differential evolution) and `ensembleSliceKernel`,
`parallelTemperingKernel` with `temperedTarget` and `temperatureLadder` (swap statistics and round trips in the state),
`cheesKernel` with `cheesAdaptationAlgorithm` (ChEES-HMC), `lowRankInverseMassMatrix` and the `lowRank` option of
`windowAdaptationAlgorithm`, and `chainEssCurves` (the effective sample size by quantile and as the draws accumulate).

SMC, particle MCMC, nested sampling and evidence: `sampling/pmcmc.ts` (`pseudoMarginalMetropolis`), `sampling/nested.ts`
(`nestedAlgorithm`, `nestedSampler`, evidence with an error bar), `sampling/evidence.ts` (`bridgeSampling`,
`thermodynamicIntegration`, `steppingStone`, and `harmonicMeanEvidence`, which refuses by default),
`dynamics/filtering/guided.ts` (`gaussianGuidedModel`, guided proposals through `ParticleModel.guide`, with unbiased
evidence) and `dynamics/filtering/pmcmc.ts` (`pmmhKernel`, `conditionalSmc` with ancestor sampling, `particleGibbs`).

Message passing (`omai-engine/message-passing`, a new domain): a factor-graph engine over exponential-family messages
(Gaussian, gamma, beta, Bernoulli, normal-gamma, multivariate Gaussian, discrete, Dirichlet) with 35 factor operators at its first version (66 by the end of this increment)
(affine, truncation and probit, logistic, conjugate, discrete tables, gates, mixtures, products, `max` and `min`, regression
rows and plates, the spin site), and EP, VMP and BP as named settings of one steppable, resumable algorithm
(`epMethod`, `vmpMethod`, `bpMethod`: projection, schedule and its granularity, damping and the improper-message policy
with counts as slots). Variations, each its own algorithm and method: power and fractional EP, alpha-divergence message
passing, numerical projections (Gauss-Hermite, unscented, Laplace and sample rules, panelled quadrature for numeric
factors), stochastic and averaged EP, region graphs and generalised belief propagation (Bethe, Kikuchi, junction regions),
expectation consistent inference (adaptive TAP) and approximate message passing with its state evolution. Anytime runs
with periodic marginal snapshots. It reproduces the existing `pgm` BP, EP and VMP, the `gp` probit EP, TrueSkill and the
Bayesian Gaussian mixture, matches numerical integration for each operator, and is exact on Gaussian trees.

Validation and benchmarks (`omai-engine/probprog/validation`, `omai-engine/probprog/models`, `make probprog-validate`):
- A validation kernel: `gridPosterior` (evidence and marginals to quadrature), closed-form conjugate oracles, `agree`
  (error in sds and Monte Carlo standard errors, sd ratio, Kolmogorov, Wasserstein and KL against an oracle),
  simulation-based calibration (`sbc`), Geweke's joint distribution test, and a campaign runner.
- Twenty-seven benchmark models as specs with truth, tags, references, a seeded generator and method plans (conjugate
  trio, logistic, probit, Poisson and negative binomial regression, eight schools in both parametrisations, a Gaussian
  mixture with and without label switching, Neal's funnel in both parametrisations, Haario's banana, a two-mode target,
  radon, a three-player TrueSkill, an AR(1) state space as a scan, and nine more: stochastic volatility and a Gaussian
  hidden Markov model as scans, Gaussian process regression centred and non-centred, a small LDA with an exact posterior
  by enumeration, a small Bayesian neural network with a reference run, 2PL item response scoring, a truncated
  stick-breaking mixture and Minka's clutter problem with EP), `benchmarkModels`, `whereBenchmarks`. Simplified from the plan:
  stochastic volatility has known parameters, the IRT items are known, the stick-breaking components are known, the neural
  network has a reference and no closed form. `trueskillTournament` and `trueskillModel` (games added one at a time) and
  `bananaDraws` are generators for the demonstration pages; in `omai-engine/message-passing`, `clutterProblem` (a function,
  not the benchmark model of the same name in `probprog/models`), `clutterGraph`, `clutterPosterior` and `ampProblem` are the
  same for EP and AMP.
- Calibration as a method: `sbcMethod` (one replication per step, the ranks so far as the state, `result(state)` the tests),
  with `sbcReplication` and `sbcSummary` that `sbc` is made of; `posteriorChains` (a posterior's draws regrouped by chain).
- `make probprog-validate` (`scripts/probprog-validate.ts`, not part of `make verify` or `make check`) runs the campaigns and
  writes the committed tables of `docs/probprog/results/`: calibration of NUTS and SVI and of two deliberately wrong guides
  (which must fail), agreement with the grid, the funnel under non-centring, Geweke tests, a campaign per benchmark model,
  the evidence estimators against closed forms, nested sampling's error bar, particle filters and particle MCMC against
  the Kalman filter, the structure report of every model, the variational methods against the truths, the kernel methods
  (`kernels/geweke`; simulation-based calibration of thirteen methods; agreement with the truth on three models; parallel
  tempering against NUTS on the two-mode target) and the later benchmark models with the clutter problem's EP comparison. A
  compiled evaluation plan was measured and not built (`results/eval-overhead.md`).

Engine fixes:
- `potentialEnergy`: a point where the program builds a distribution that refuses its parameter (an overflowing scale or
  rate) has log density -Infinity instead of throwing out of the sampler (`invalidIsImpossible`, default on).
- Gibbs: a site constrained beyond its family's support (`ordered`, a bound on a normal) is updated by slice steps on its
  own scale and starts inside its support (the ordered mixture now agrees with its truth).
- SVI and the guides: a vector support over a plated scalar site (ordered means) is the site's event, so the guides draw it
  outside the plate and SVI runs on the ordered mixture.
- Laplace: `laplaceAt` is the curvature stage, and a mode that is not a point of the posterior (a scale run off to the
  boundary, an ill-conditioned or non-finite curvature) is reported with the coordinates that ran off.
- A posterior summary skips a listed site the posterior holds nothing of; the samplers' and approximations' spec checks
  accept a model with no observed node (a density) and say so.
- `traceView` on a thinned trace places each draw at its own index and marks the divergent transitions at their values
  (`ChainQuantity.atDivergences`), so the markers sit on the line.
- `numerics/special`: `ndtr`, `erf` and `erfc` no longer give NaN at large arguments (0 times Infinity in `expMinusSquare`).

Rendering and exposition (omai-engine, omai-render):
- `modelRun` (beliefs, messages and convergence of inference on a model graph, from a tape or anytime snapshots,
  `modelRunFromTape`) and `chainDiagnostics` (trace, rank and R-hat and ESS data of chains, `chainsFromTape`) exposition
  records, with the views `modelRunScene` and friends, `traceView` and `rankView`, the React `ModelRunPlayer` and
  `ChainDiagnosticsView`, and standard views in the registry.
- Three more records, `sbcRun` (simulation-based calibration: rank histograms with the exact binomial band, the ECDF
  difference with the simultaneous band of Säilynoja et al., the tests and a verdict that says how a method is wrong),
  `elboRun` (a variational fit: the bound, the gradient, the guide's parameters, the beliefs and the final posterior against
  the truth, from the tape of `svi` or Pathfinder or from snapshots, `elboRunFromTape`) and `posteriorComparison` (several
  methods' posteriors against the oracle's as densities, ECDFs or ECDF differences, with the agreement table), which makes 66
  record kinds, with the views `sbcRankView`, `sbcEcdfView`, `elboRunView` and `posteriorComparisonView`, the React `SbcRunView`,
  `ElboRunView` and `PosteriorComparisonView` and standard views in the registry. `chainDiagnostics` gains the charts of ArviZ:
  the ECDF difference with its band (`ecdfBand`), autocorrelation, the effective sample size by quantile and as the draws
  accumulate, the energy with each chain's E-BFMI and the pair plot with the divergent transitions marked (`ecdfView`,
  `autocorrelationView`, `essView`, `energyView`, `pairView`; `ChainDiagnosticsView` offers the charts the record can draw and
  takes an `initial` chart).
- `posteriorPairs` (`omai-engine/exposition`): the corner plot of several methods' posterior draws as a record: each method's
  draws thinned to `maxPoints` (the same points in every pair, with the step each arrived at, the divergent transitions apart),
  the shared axis range and grid of each coordinate, and the density, mean, sd and correlations of the draws up to each of
  `frames` cursor positions, so a view plays the draws arriving with nothing to compute; plain numbers, sized for a Worker
  boundary. The view `posteriorPairsView` (scatter below the diagonal, densities on it, correlations or Gaussian ellipses
  above, the truth marked, divergences in red, a cursor, methods and coordinates to show) and the React `PosteriorPairsView`
  (a switch per method and coordinate, drag to reorder, the upper triangle) and `PosteriorPairsPlayer` (play, pause, scrub, speed;
  the cursor can be the page's: `cursor` and `onCursor`, the hook `usePairsCursor`). `pairView` shares its grid, edge labels
  and thinning with it (`pairGrid`, `pairEdge`, `thinEvenly`).
- Model graphs as plate diagrams: `modelGraph` and `diagram` draw plates that cross (nodes over `[student]`, `[exam]` and
  `[student, exam]`), write sizes as `N = 40`, draw data as dots and unroll vector sites; `StructureNode.groups` and
  `StructureGroup.intersection` in the `Structure` record; `DiagramOptions.decorate` draws a glyph inside each node;
  overlay edges carry a `label`; `StructureView` scales its diagram down to a narrow container. Gallery recipes
  `diagrams/16-model-inference` (extended to the new chain charts), `trust/09-simulation-calibration`,
  `steps/15-variational-run` and `statistical/11-posterior-comparison`.
- `apps/pocs` has groups (`src/groups.ts`, a section per group on the index, a page per group, `groupPocs`); the existing pocs
  joined `probabilistic-programming`, `structured-prediction`, `models` and `graphics-and-fields`. Nine new proofs of concept in
  `probabilistic-programming`: `probit-two-engines`, `ep-alpha-clutter`, `eight-schools-funnel`, `trueskill-messages`,
  `svi-guides`, `tempering-bimodal`, `calibration-sbc`, `evidence-race` and `amp-sparse`, on shared plumbing (`useAnytimeRuns`,
  `RunBar`, `CurveChart`, `useDeferred`) that runs several methods at once within a time budget the user chooses, with a
  snapshot about once a second.

Oracle: `pyro-ppl` joined the `oracle-prob` group (the `lift` and `reparam` goldens use it); new fixtures for `reparam`,
`lift`, Pathfinder (BlackJAX moments), the grid posterior, the exact conjugate oracles and the kernel methods
(`oracle/cases/probprog/inference/kernels.py`: summaries of long chains of NumPyro's AIES and ESS and BlackJAX's MALA, Barker,
MCLMC, SGLD and SGHMC on two programs, compared within the Monte Carlo errors of both).

Docs: `docs/probprog/` (the plan with its status, the inventory, the survey, the algorithm repertoire, the verification
notes and the result tables), `docs/structure.md` sections 4.32 and 4.32a.

Known limits:
- The periodic validation campaigns draw their keys from the campaign's position in the list, so adding or reordering a
  campaign changes every table's draws; a campaign near its tolerance can then flip. The agreement tolerances of the
  slow mixers (`rwm`, `aies`, `ensemble-slice`, and `mala`/`barker` on non-centred eight schools) are therefore `report`
  or carry larger budgets; `rwm` learns its proposal shape from a short warm-up and freezes it, which is the weakness
  behind that.
- The agreement table's mean z uses the sampler's reported ESS, which is overestimated for antithetic chains (HMC on some
  models), so a run with a tiny mean error can still trip `meanZ`; `tempered-smc` shows a mean error larger than its Monte
  Carlo error on item response scoring at 1000 particles (its moves are weak). Both are listed, not fixed.
- EP, VMP and BP are tested against references (the grid for the probit regression, `pgm`, `gp`, TrueSkill, the Bayesian
  mixture; the 92 EP atoms against closed forms, quadratures and samplers). The probprog-validate benchmark campaigns still include
  EP in only two (`benchmark/item-response-scoring`, `benchmark/clutter-ep`) and VMP and BP in none; the whole benchmark suite is
  covered by `epCoverage` instead (EP runs on all 27 models), and the atoms are the accuracy check.
- Region-graph (Kikuchi) belief propagation needs damping and does not converge at strong coupling (the tests cover a moderate
  one).
- VMP has no rule for the hard comparison `greater-than` (and the like), and `max` and `min` are expectation propagation only;
  `check` says so per model. (`gaussian-gamma-precision` has an EP rule for an observed and a latent value: see the EP paragraph.) Region graphs and generalised BP are for discrete
  models; AMP is for linear models with iid priors; expectation consistent inference is for a Gaussian times
  one-dimensional sites.
- The explicit `gate` node is not built (mixtures run through `ops.pick`, `where` and `at`). Particle MCMC takes a `StateSpaceFamily`, not a spec with a scan (PMMH on scans is
  not done). SMC squared, dynamic nested sampling and Chib's estimator are not built.
- `hybridMethod`, particle MCMC, nested sampling, the evidence methods and the state-space filter are not in `methodKinds`
  (they take inputs other than a model).
- MCMC: no MEADS, no adaptive temperature ladder, no adjusted MCLMC, parallel tempering tempers the whole density (the prior
  too), no elliptical slice block in `hybrid`. MCLMC, SGLD and SGHMC are unadjusted and biased by their step size.
- The nine later benchmark models are simplified: stochastic volatility with known parameters, 2PL scoring with known items,
  the stick-breaking mixture with known components, the neural network with a reference run and no closed form. Not in the
  suite: a normal-gamma linear regression, Gaussian process classification, a change-point model, TrueSkill with teams.
- The 2-column small multiples of the chain and calibration views clip at narrow widths, and the new records have no panel in
  `SessionPanels` (a page builds them from snapshots or a tape: the pocs do).
- Statistical limits recorded in the tables: NUTS diverges on the centred funnel and centred eight schools; a Gaussian guide
  misses the banana and the second mode; Laplace has no mode at tau = 0 of a centred hierarchy; on the logistic regression
  the variational plans are reported, not asserted (the structured guide's means are several Monte Carlo standard errors off,
  sticking the landing's sds are 15 to 20 percent small).
- No browser timings (everything measured in Node), so the decision not to build a compiled evaluation plan rests on Node
  measurements; Pyro's MCMC page and some other web claims of the plan are unverified (`docs/probprog/verification.md`).
- No `examples/` programs for probit on two engines, eight schools or the calibration check (the pocs show them).

Fixes (omai-render), from the notes site's 0.1.12 report:
- A `Chart` no longer makes ECharts warn "has been disposed" when it unmounts (its event handlers were unbound after the
  instance had been disposed).
- `points` `symbolRotate` is a clockwise heading as documented (ECharts turns markers counterclockwise, so the angle is negated).
- A real `Worker` is accepted as a `StageWorker` and a `WorkerLike` without a cast.

Fixes (omai-engine, `probprog`), from the author of the Gaussian-mixtures showcase story:
- Gibbs: the closed-form update of mixture components (`mu.at(z)`) failed with a shape error when the likelihood's known
  spread was a value for each row (`sd.at(z)`, a spread for each group): the known parameter was taken for every row and not
  for the group. It is now taken for the group; when it differs between the rows of one group the site is updated by slice
  steps, which are correct, and not by a closed form.
- Gibbs: a latent with a feature axis and a group axis (`dims: [feature, group]`, looked up along the group axis with
  `ops.pick(mu, z)`) failed with "take: index 2 out of range" once there were three groups (and, with two, was silently
  updated by slice steps): the analysis looked every site up along axis 0. The component axis is now the axis along which the
  discrete site's codes reproduce the likelihood's parameter, and the closed-form update works along it.
- Model layer: `ops.pick(a, index)` goes along the last dimension of `a`, so `ops.pick(ops.mul(slope, x), z)` (dimensions
  `[group, row]`, the index over `row`) picked along the wrong axis and gave wrong numbers without an error. The model now
  refuses it when the last dimension of the first operand is also a dimension of the index, with the order that works
  (`ops.mul(x, slope)`), and the TSDoc of `pick` states the rule with an example. Models that put the picked dimension last
  (every one in the library) are unchanged.
- Model layer (2026-11-12): a scalar discrete latent used by a plated observation (a switch time `s` in
  `ops.where(ops.lt(year, s), a, b)` over a `year` dimension) failed under NUTS (and every engine that enumerates) with "batch dimension -3
  ... belongs to no enumerated site". The enumeration handler gives such a latent an axis of its states left of the plates
  (`[K, 1]`), which the compiler's named layout (dimensions first, event axes after) read as event axes, so the rate came out
  as `[year, K, 1]` instead of `[K, year]`. An enumerated latent now carries its states as a dimension of its own
  (`enum:<site>`) that broadcasts like any other, and goes back to its batch dimension where a distribution, a factor or a
  recorded derived value takes it. The marginal posterior of the switch year of the coal-mining counts from NUTS with the
  year summed out agrees with direct summation over it (mode 1892, regression test `engines/enumerated-plate.test.ts`).

## 0.1.12

- `DraggableLine`: the label of a vertical line flips to the left of the line when it would run off the overlay (a line near the
  right edge of the plot, as on a phone).
- `data-omai-state` has a fourth value, `idle`: the run is incomplete and nothing is computing now (a `useLiveRun` that has not
  been played or is paused, a session that is inactive or was halted, a live session never played). `preparing` is work under way
  towards the end, `ready` is the whole run, `failed` is an error. `waitForSettled` treats `idle` like `ready` and `failed`
  (an exporter captures what is shown) and lists the idle roots in its result (`idle`); `live.settled` still resolves only when
  the whole tape exists. A paused live (`'play'`) session stays `preparing`: pausing does not stop its producer, which goes on
  computing the whole run. Before, an unstarted `useLiveRun` read `preparing` for ever, so an exporter waited out its timeout.
- `DraggableRect` and `DraggableLine`: `handleFill` (`'solid'`, `'bg'` or a CSS colour), a visible focus ring drawn in the accent
  colour when focus comes from the keyboard (not from a pointer press), and `keyStep`, the arrow-key step separate from the
  drag snap `step` (default unchanged). `DraggableRect` also takes `drawable` (press outside the rectangle and drag to draw a
  new one, clamped, snapped, `minSize` kept, Escape cancels, a click draws nothing) and `onDrawEnd`.

Structured prediction (omai-engine), all under `pgm/structured/`:
- The CRF family has one home. `crf.ts` and its training moved from `pgm/models` to `pgm/structured` (still exported from
  `omai-engine/pgm`; the golden fixture is now `pgm/structured/crf`). Every model there offers the `StructuredOracle` contract
  (features, expected counts and log Z, an optional `clamped`, cost-augmented `decode`, `loss`), so one table of solvers trains
  them all.
- `structuredSolvers` / `trainStructured`: L-BFGS and every generic smooth solver, `owlqn` (the existing OWL-QN as a CRF
  solver for the L1 penalty, exact zeros, the default when `c1 > 0`; `optim/solvers.ts` gains the reusable `owlqnMode`),
  and the online `perceptron`, `averaged`, `passive-aggressive` and `arow`. `crfSolvers`, `crfSmoothProblem` and `trainCrf` keep
  their signatures and now honour `c1`. Chain data can be compiled once (`compileChainData`, `chainOracle`); `forwardBackward`
  and the CRF attribute lookups are faster.
- Feature extraction reaches the models from all three template languages: `FeatureExtractor` with `crfppExtractor`,
  `wapitiExtractor`, `attributeExtractor` (CRFsuite), `functionExtractor`, `combineExtractors` and `hashedExtractor`,
  `crfModelFor`, and `crfTopFeatures` / `crfTemplateWeights` to read a fitted model back. `text.hashedColumn`, `featureRecord`.
- CRFs beyond the chain: `graphCrf` / `graphOracle` for trees, grids (4 or 8 neighbourhood, directional), skip chains,
  order-k chains and arbitrary graphs with tied weights, exact inference on forests and low-treewidth graphs and loopy or
  tree-reweighted BP otherwise, pseudo-likelihood training, `generalCrfOracle`; `semiMarkovOracle` (semi-Markov CRF);
  `memmSmoothProblem` (the MEMM, with the label-bias example); `partialLabelOracle`, `hiddenStateOracle` (latent-dynamic CRF).
- The CRF estimator in sklearn-crfsuite's shape: `crf(hyper)` / `CRF` (CRFsuite's hyperparameters and feature generation, any solver
  of the slot, a tape of the fit, `predictMarginals`, `stateFeatures`, `constraints` for valid decoding; weights equal
  sklearn-crfsuite's) and `graphCrfEstimator`.
- The neural CRF layer `NeuralCrf` / `neuralCrfLogLikelihood`, `neuralCrfDecode` and `neuralCrfMarginals` (differentiable over tensors,
  masks, start and end transitions; golden-tested against pytorch-crf), and the BiLSTM-CRF `SequenceTagger` with `taggerAlgorithm`
  and `fitTagger`.
- Max-margin: `structuredSvmModes` (subgradient, block-coordinate Frank-Wolfe, one-slack and n-slack cutting planes) and
  `trainStructuredSvm`.
- Decoding: `viterbiKBest`, `constrainedViterbi`, `constrainedPosteriorDecode` and `ChainConstraints` (pgm/inference),
  `allowedTransitions`, `crfDecodeConstrained`, `crfNBest`, `crfPosteriorDecode`, `crfSample`; `sequenceAccuracyScore`.
- MAP: `graphCutMap` (exact binary submodular MAP by min cut, QPBO roof duality for the rest), `alphaExpansion`,
  `alphaBetaSwap`, `ad3Map` and `lpRelaxationMap`; `treeReweighted` also returns `edgeBeliefs`.
- Data: `hyphenationWords` (a 3984-word sample of the public-domain Moby Hyphenator list, one tag per letter),
  `hyphenationTables` and `hyphenationPatternsEnUs` (TeX's US English patterns as the Liang baseline).

From the notes site's last figures (omai-render):
- Fix: `useChartProjection` returns a new projection after a redraw that moved the plotting box, so an overlay held as a stable
  element (`ResponsiveChart`'s `overlay` node) redraws its handles when the chart is resized or its colour bar changes (the
  handles were left 150 to 260 px off after a resize). A test measures `chartProjection` against real ECharts for a heatmap
  with and without a colour bar; a colour bar alone was not found to move the box.
- `DraggablePoints place`: a press on the plot puts the single point (or moves it) and it follows the pointer until release.
  `InteractionOverlay` now keeps one catching rectangle and passes pointer events to every `Backdrop`, so `Probe`, `Brush`,
  `NearestHover` and `DraggablePoints` stack instead of blocking one another.
- `workerStage` and `serveStage` (`omai-render/producer`): a `useJob` stage that runs in a Web Worker with progress and is
  terminated when the job is replaced. `JobContext.onCancel(undo)` runs cleanups when a job is replaced, deactivated or
  unmounted, and a stage still pending then is dropped instead of awaited.
- `image()` takes `Pixels` (RGBA bytes) as well as image data.
- `ControlPanel columns` drops columns on a narrow screen (`minColumnWidth`, default the controls' own minimum).
- The `Player` row wraps its scrubber and stamp onto a second line on a narrow screen instead of clipping the stamp.
- `points` takes `symbol: 'plane'` (new `SYMBOLS` table and `symbolOf`; `cross` moved there from the complex-plane view),
  `symbolRotate` (one angle or one per point) and `labelOffset` (pixels).
- `heatmap cellText(value, row, col, x, y)` gives per-cell hover text.

## 0.1.11

From the notes site's port off its local kit.
- `FigureFrame` can be fluid: `width="fill"` or `height="auto"` makes the content the width of its container and the height its
  content makes, with no fixed box and no clipping, so a figure of several stacked `ResponsiveChart`s, controls and readouts
  fits. It keeps the title and its permalink, purpose, controls, readouts, caption and the export menu; it cannot expand to the
  modal, and it gives no `useFrameSize` (a `ResponsiveChart` inside measures its own container). Numbers behave as before.
- `DraggableLine` with no `span` now runs the plotting box when the projection knows it (`projection.rect`), so the line stops at
  the axes instead of crossing the tick labels; with no known box it still runs the whole overlay.
- `FigureFrame`'s `controls` takes the controls themselves, not a `Controls` row (the frame wraps them): documented.
- Right-angle diagrams, fewer overlaps: `DiagramOptions.separate` (default true) gives a long edge (one that skips a rank) its own
  port and track instead of merging it into a bundle of short edges that share its end and look, and puts runs of different
  edges that end end to end (one reads as the continuation of the other) on separate tracks; `clearance` (pixels, default 18,
  was 6) is the distance a detour or channel track keeps from the nodes, and `trackGap` (default 10, was 8) the spacing of
  parallel tracks. A back edge over a row of nodes now sits clear of their tops, and the scene grows to contain it. Edges
  that share an end and a look and span one rank still merge into one trunk. `separate: false` with `clearance: 6` and
  `trackGap: 8` gives the previous routes exactly; straight routes ignore all three. The gallery entry has controls for them.
- `Player` carries `data-omai-state` from the controller it plays: `useLiveRun`'s controller is `preparing` until the run ends or
  reaches `maxSteps`, then `ready` (`failed` if the run was disposed first); `usePlayback` and `useTimelinePlayback` are `ready` at
  once; a controller with no state gives no attribute. `waitForSettled` on a slide with a player and a chart now waits for the run.
- The control scale (`--omai-control-scale`) also multiplies the default widths of `NumberField`, `Select`, `Choice`, `Toggle`
  and `SeedInput` and the 176 px default of a `Controls` row, so a scaled field is as wide as under CSS zoom. A `width` passed in
  pixels stays literal. Unset, the widths are the same.
- `DraggableRect` (`omai-render/react`): a draggable, resizable rectangle in data coordinates with eight grips (`handles`:
  `all`, `corners` or `edges`), a body that moves it, `min`/`max`, `minSize`, `step`, keyboard nudges (Shift for ten times), Escape
  to cancel a drag, and flipped axes handled. `Handle` is exported and shared with `DraggableLine`.
- `NumberField`'s ladder popup (and `Select` menus of eleven options) no longer clips its last value: the menu was capped at 16 rem,
  and eleven rows need a little more.
- `chartProjection` on ECharts 6: ECharts 6's default `grid.outerBoundsMode: 'auto'` moves the plotting box inside the box a
  chart's option names, by 20 to 40 px, to keep the axis labels and names in the figure; in 0.1.10 the analytic projection assumed
  the box was where the option said, so `project`, `rect` and every overlay on them were that far off. Now a grid that says
  `outerBoundsMode: 'none'` is computed from the option, as before, and any other grid with value axes and numeric limits is
  read from ECharts once per redraw (the pixels of the two corners of the axes, after `finished`) and computed from those, so a
  drag still makes no ECharts call and logs no warning, and `project`, `unproject` and `rect` are where the axes are drawn. The
  charts themselves are unchanged. A test draws real ECharts instances and compares.
- `Chart` takes `ratio` (the magnification: the canvas is made at `devicePixelRatio x ratio`) and `PixelRatioProvider ratio` /
  `usePixelRatio()` set it for every chart below (nestable, the innermost wins); `ResponsiveChart` and `FigureGrid` pass it on. An
  expanded `FigureFrame`'s scale composes with the provider's; an explicit `ratio` wins. Nothing is clamped (the host clamps);
  SVG-rendered charts ignore it.
- Engine, scikit-learn and imbalanced-learn gaps (`docs/completeness/sklearn.md`):
  - Sparse coding and dictionary learning: `sparseCode`/`sparseCoder` (OMP, LARS, lasso-LARS, lasso by coordinate descent,
    thresholding; `positive` where the solver has it), `dictionaryLearning` (batch; the atom update is a slot: coordinate descent,
    MOD or K-SVD; unused atoms are replaced), `miniBatchDictionaryLearning` and `dictLearningOnline` (Mairal et al.), the
    `sparseCodedSignal` generator; all stepped and traced.
  - imbalanced-learn: SMOTEN, SMOTENC, SVM-SMOTE, K-means SMOTE, edited and repeated edited nearest neighbours, AllKNN, condensed
    nearest neighbour, one-sided selection, the neighbourhood cleaning rule, instance hardness threshold, cluster centroids,
    SMOTEENN, SMOTETomek, and the balanced ensembles (balanced bagging, balanced random forest, EasyEnsemble, RUSBoost); the
    deterministic cleaners match imbalanced-learn index for index.
  - Estimators and small items: `kMeans`, `miniBatchKMeans`, `kmeansPlusPlus`, `gaussianMixture`, `bayesianGaussianMixture`,
    `dummyClassifier`, `dummyRegressor`, `fixedThresholdClassifier`, `tunedThresholdClassifierCV`, `truncatedSvd`, `miniBatchNmf`,
    `ardRegression`, `lassoLarsIC`, `classLikelihoodRatios`, `addDummyFeature`, image patches (`extractPatches2d`,
    `reconstructFromPatches2d`, `patchExtractor`, `imgToGraph`), `dictVectorize` and `featureHash`.
  - `latentDirichletAllocation` (batch and online variational Bayes), spectral co-clustering and biclustering with
    `consensusScore`, and `linearSvc` / `linearSvr` (liblinear's model: dual coordinate descent, OWL-QN for L1, the smooth solvers
    for the squared losses).
  - `larsPath` in lasso mode left the optimum on collinear columns and, more rarely, on ordinary designs after a variable left and
    re-entered (30 of 1800 random paths); fixed, and `positive` added.
- Covariance estimation (a new area in `docs/completeness/covariance.md`): the Marchenko-Pastur law (`dists`), spiked-model
  thresholds, `denoiseCorrelation` and `detoneCorrelation`, shrinkage towards diagonal, constant-correlation and single-factor
  targets with analytic intensities and a `shrinkagePath`, Ledoit-Wolf nonlinear shrinkage, `selectCovariance` by held-out
  likelihood, nearest correlation and covariance matrices (Higham with Dykstra; matches statsmodels), `GraphicalLassoCV` with EBIC
  and StARS penalty selection, neighbourhood selection, CLIME, nonparanormal correlations, the adaptive graphical lasso (the
  graphical lasso takes a per-entry penalty matrix and a warm start), and generators with a known covariance or precision graph.
- `Controls` (and so the `controls` of a `FigureFrame`) gives the number fields, selects and choices in it a default width of
  176 pixels (`controlWidth` on `Controls` to change it, a control's own `width` to override), so a row of fields and toggles
  lines up without a `width` on each; a toggle keeps its natural width. Outside a `Controls` row nothing changes.
- `useParams`: values may be nested read-only arrays (a list of points), `set` takes a read-only tuple where the initial value
  was inferred as a mutable array, nested arrays are compared by value, and `reset` can be passed as an event handler
  (`onClick={reset}` resets all).

## 0.1.10

What a notes page needs to use omai directly, with no local kit (the circular statistics page and decksmith).
- `ResponsiveChart` (`omai-render/react`): a chart that fills its container. `build(fig)` makes the option for the measured
  width (rebuilt only when the width changes by a pixel), `narrowAspect` below `narrowBelow` (default 520 px), `square` for a
  square plotting area (`squarePlot` in `omai-render/figure`), and an `overlay` slot that gets `{ projection, size }` so draggable
  handles sit on a fluid chart. An empty (0 by 0, hidden) measurement is ignored and the last size kept. Wrap `build` in
  `useCallback`.
- Colour modes: a layer built with no `mode` is now right in the mode of the chart that draws it. Before, `lines([{ colour: 'fg' }])`
  drawn in a dark `cartesian` had the light foreground (`#0a0a0a`, invisible); every layer builder in `omai-render/charts` (40
  of them) is now redrawn in the chart's mode by `cartesian`, `subplots` and `plotRectOf`. An explicit `mode` on a layer still
  wins, and light output is unchanged. A layer copied or edited as plain data (`{ ...layer, secondary: true }`) keeps the colours
  it had.
- Projection for overlays: `chartProjection` and `useChartProjection` make no ECharts call for a chart whose grid box and value
  axis limits are numbers (the usual omai chart): the map comes from the option. Dragging a handle used to log about 14 ECharts
  warnings ("No coordinate system that supports convertToPixel"); now it logs none. Log, category, time and auto-range axes, a
  `containLabel` grid and any `dataZoom` still use ECharts' converters. `Projection` gained `project(x, y)` and `unproject(px, py)`
  (required members: a hand-built `Projection` needs them), and `useChartProjection` re-renders its host when a redraw moves the box.
- `useJob`: a heavy one-shot computation in named stages with progress (`phase`, `stage`, `stageName`, `progress`, `result`,
  `restart`). Nothing runs until `active`, a change of `inputs` starts a new job and drops the old one's late result, a stage may be
  a generator that yields a fraction and is run in slices of 8 ms so the bar paints. The stage is readable while it runs. A single
  stage that blocks for seconds still blocks the page: only a worker helps.
- `useParams(initial)` (`omai-render/react`): a figure's own knobs as one record (`values`, `set(patch)`, `reset`, `isDefault`).
- Controls: `NumberField`, `Toggle`, `Select` and `Choice` take `size` (`sm`, `md`, `lg`) and `width` (pixels, a CSS length, `fill`
  or `auto`), and their labels wrap instead of truncating (`truncate` brings the old behaviour back). Defaults look as before.
- `FigureFrame`: slots `purpose`, `controls`, `readouts` and `caption`, with small `Readouts` (a label and value list) and `Controls`
  (a wrapping row) components; the title is a permalink (`#id`, copies the address, scrolls to the figure when the page is
  opened at it; `id` and `permalink={false}` to set or turn off). The host-token mapping onto the `--wb-*` variables is documented
  in `react/theme.tsx`.
- Ambient `active`: `ActiveProvider` (`omai-render/react`) says whether everything below it may compute and play; `useSession`,
  `useSessions`, `useLiveRun`, `usePlayback`, `useJob` and `SessionPlayer` read it when their own `active` option is not given
  (an explicit option replaces it). Providers nest: a figure is active only when every provider above it is.
- `ThemeProvider` nests and carries the colour mode, token overrides (`tokens`: a patch, a `{ light, dark }` pair or a function of
  the mode) and the host's CSS variable names (`cssVariables: { fg: '--foreground' }` writes `--wb-fg: var(--foreground)`), so a
  deck can pin a light slide inside a dark deck and stop mapping `--wb-*` by hand. Charts (`Chart`, `ResponsiveChart`), scenes and
  structures follow it; popups in a portal copy its variables. It now renders a `display: contents` wrapper. Colours a builder
  writes from `tokens(mode)` itself stay the mode's (only the ECharts theme follows `tokens`).
- Control scale: one CSS variable `--omai-control-scale` (or `ControlScaleProvider scale={1.3}`) scales the heights, text and
  paddings of the controls and players, popups included, in place of CSS `zoom`; `Player` and `SessionPlayer` take `size`
  (`sm`, `md`, `lg`). Unset, the sizes are the standard ones.
- A settled signal for export: every live figure root carries `data-omai-state` (`preparing`, `ready` or `failed`: `SessionPlayer`,
  `SessionPanels`, `Chart`, `ResponsiveChart`, `SceneView`, `StructureView`); a session handle has `settled`, a promise that never
  rejects and resolves `{ ok: true }` when the whole tape exists, or `{ ok: false, error }` (`'disposed'` when the run was remade or
  dropped first), so an exporter awaits it; `waitForSettled(root, { timeoutMs })` waits for every figure under a root. A run that
  threw on the main thread is now reported (`live.error`, the player's alert) instead of escaping into the page.
- Import safety is tested: every entry point of `omai-engine` and `omai-render` imports in Node with no `window`, `document`,
  `Worker` or similar (`scripts/import-safe.test.ts`).
- Registration is tolerant of a second copy of omai-engine: the same object listed twice in a registry is kept once (two different
  objects under one name still throw), and the default context lives on a `Symbol.for('omai-engine/defaultContext')` holder, so
  a seed set through one copy applies to all.
- `DraggableLine`: `handleShape` (adds `diamond`) and `handleSize`. `NumberField`'s `format`, `parse` and `draftText` are documented
  precisely (format is never applied to a focused draft).

## 0.1.9

Follow-ups from decksmith and from the circular statistics page.
- `useLiveRun`: `stepsPerFrame: 'auto'` times the steps as they run and takes as many per frame as fit in `frameBudgetMs` (default
  8, at most `maxStepsPerFrame`, default 16), so a cheap algorithm plays fast and a dear one does not stall the page; no fixed
  number suits a method whose step cost varies with the data. `catchUpMs` (default 40) bounds the time one tick spends computing
  the steps a slow frame owes: before, a long frame was paid back in one tick of up to half a second of frames' steps (a freeze
  of 500 ms with a 4.7 ms step); past the bound the rest of the debt is dropped and the animation runs a little slow. With cheap
  steps nothing changes. `useLiveRun` is not paced like `useSession` (it computes in the frame that draws), so a step dearer than a
  frame still blocks the main thread: use `useSession` with `workerProducer`.
- `omai-engine/worlds`: `policyPath` follows a policy's own actions from a cell (to the goal, stuck where blocked, round a loop,
  or into a hazard, which ends the path), so a policy that has not learnt yet shows as it is; `greedyPath` follows values and can
  show a full path where the policy is stuck.
- Popups: `Select` takes `container` (as `Popover` does; `menuContainer` is kept), its menu is at least as wide as its trigger, and
  Escape closes the popup before any handler of a surrounding card or dialog sees it (the capture phase).
- Structure diagrams, routing (decksmith round 2): `StructureNode.obstacle` (an invisible node, shape `none` with no label, is now
  crossed by orthogonal edges, and a node can be marked as passable); `StructureEdge.fromSide`, `toSide`, `fromAt` and `toAt`
  (which side an edge leaves and enters by, and where along it); edges that look different (colour, width, dash, kind) get
  ports side by side instead of merging into one port and one colour (`DiagramOptions.merge: false` gives every edge its own);
  a back or skip edge leaves a free side (the autoencoder's dashed edge no longer overdraws the solid one); parallel edges
  entering one wide box are spread; `DiagramOptions.labelPlate` (`'page'`, `'none'` or a paint, for a card that is not the page
  colour), `cornerRadius` (rounded right-angle corners; `cornerRadius` on a scene path), ids for edge labels (`edge:<i>:label`
  with its plate `edge:<i>:plate`) and `origin` for manual layouts (so states of a figure line up). Orthogonal diagrams whose
  edges of different looks met at one port now have shifted ports; straight routes are unchanged.
- Structure diagrams, looks: `fillOpacity` and `strokeOpacity` on scene styles and on node and group looks (pale tinted
  regions); edge `labelColour`, `labelSize` and `labelWeight`; `StructureGroupLook.labelWeight`, `labelPosition` and
  `labelSize`; node shape `'pill'` and `fontWeight` and `fontSize` on the node look; `StructureNode.note` may be a record
  (`position` above, below or beside, a solid or dashed `tie`, colour, size and weight); and TeX labels are sized from their
  typeset width (`texExtent` in `omai-render/maths`), so the boxes around them fit: **existing diagrams with TeX labels come
  out smaller**.
- Docs: `active` keeps a playing run playing when a slide is shown again; pause explicitly to stay paused.

## 0.1.8

Live playback is paced, so a playing session no longer spends its frames building a buffer nobody is watching. Measured on the
main thread with a 5 ms step and a 3000-step run (30 steps a second), the median frame went from 23 ms to 8 ms, the buffer
from about 880 steps ahead of the cursor to 15, and the steps computed in 8 s from 1119 to 249, with the cursor at the same
place.
- `useSession` and `useSessions` (main-thread producer, `'play'` start policy): while playing, computing stops once the head is
  `lookahead` steps ahead of the cursor and goes on when half of that is used. By default that is half a second of playback
  at the player's rate (at least 8 steps); `lookahead` in the hook options sets a number of steps, or `false` for the earlier
  behaviour (the whole run as fast as the frame budget allows). A primed or eager session still computes the whole run, at
  4 ms a frame while it plays (it was 12). The view moves when the head moves, so a resting producer never leaves the player
  waiting on a stale head. `LiveHandle.follow(step, fps?)` takes the rate.
- `SessionPlayer` plays a live run with a preroll: after Play, and whenever the clock catches up with the head, it waits for a
  quarter of a second of steps, or at most 250 ms and one step, then plays; the statistics line shows "buffering" and the steps
  ahead. Pressing Play therefore waits up to about 250 ms before the first motion (it was 40 to 120 ms). A single step
  dearer than a frame on the main thread still blocks the page at the step's rate: use a worker.

## 0.1.7

Fixes and additions from decksmith's work on 0.1.6, including orthogonal edge routing for diagrams. Everything is optional and the defaults draw as before, except the
line height of colour-bar labels.
- Sessions and players: `pause()`, `seek()` and `reset()` now win over a tick already queued, in `useLiveRun`,
  `usePlayback` and `SessionPlayer` (a `seek` after a `pause` could be overwritten by a late tick, so a run parked at the
  start or the end could land a few steps off). Every controller verb reads the current position and playing flag, not the
  values of the render it was made in, so a controller kept from an earlier render acts on the present state.
  `usePlayback` takes `active`, as `useLiveRun` and `useSession` do. `useLiveRun` has `madeWith` (the algorithm, config,
  seed, `maxSteps` and `capacity` the current run was made with; the data a slide draws is not captured, and the TSDoc shows
  how to snapshot it). `LiveHandle.playingNow()` is the synchronous playing flag.
- `chrome={false}` on the panel components (`SessionPanels`, `TapeView`, `RowsPanel`, `FieldPanel`, `ZoomPanel` and the record
  panels), and `FigureChromeProvider` and `PanelFigureProvider chrome` to set it for all panels below; a frame's own `chrome`
  wins. `StructureView` follows the provider.
- Charts: the lines of a multi-line colour-bar label are spaced at 1.3 times the type size (they were one type size apart, so a
  second line touched the value under it); `ticks.fontFamily` and `ticks.fontWeight`; point labels take `labelWeight` and
  `labelFamily`; `maskMatrix`'s `on` may be a function of the row and column, to colour cells by part.
- Controls: `Popover` and `Select appearance="menu"` take `container` (draw into a given element, placed in its coordinates and
  corrected for the scale it is drawn at, for a scaled slide), and `PopoverContainer` sets it for all popups below.
- Worlds: `greedyPath` never steps onto hazardous terrain (holes, lava, cliffs) unless `skip` says otherwise; the path of a world
  scene is the node `path`, the walls one group `walls`, and the explored and frontier overlays of `worldView` the groups
  `explored` and `frontier`, so `tones` and `recolour` reach them.
- Structure diagrams: `route: 'orthogonal'` on `diagram()` (default `'straight'`, unchanged) draws edges with right-angle bends:
  a connector leaves the side or bottom facing its target and enters perpendicular to its side with the arrowhead pointing in;
  straight when the boxes overlap on an axis, else an L or a Z (bend at the middle of the gap) that clears the other nodes with
  the fewest bends, else a detour; parallel segments are spread and edges that share a port merge; labels sit on a plate in the
  middle of the longest segment; bounds come from the routed points. The layered layout routes through its rank channels, the
  manual layout takes `route`, and the other layouts are re-routed (`withOrthogonalRoutes`). New: `StructureEdge.via` (waypoints),
  a multi-line muted `detail`, multi-line and TeX edge labels, `StructureGroup.look` (colours, dashed frame), `StructureNode.note`
  (text under a node), and factor and dot labels that avoid edges and nodes. Known limits: overlapping boxes still fall back to a
  slanted line, and the shapes do not minimise crossings. Existing diagrams are unchanged except where a factor or dot label
  crossed an edge or a node, which now moves.
- Belief propagation: the observation's frame lists `sent`, the messages (by variable and factor name) the last step sent.

## 0.1.6

Convolutional sparse coding and dictionary learning, ported from the AIFN engine. Nothing else in the packages changes.
- `omai-engine/optim`: `convolutionalSynthesis` and its adjoint `convolutionalAnalysis`; `convolutionalSparseCode` (ISTA or
  FISTA, built on `proximalGradientAlgorithm` and `proxL1`) and `convolutionalDictionaryLearning`, each with an
  `Algorithm` form that serialises and resumes and logs on typed `cdl/` paths; `matchFilters` (learnt against known
  filters, up to shift and sign). The signal is a vector or an `[N, 1]` column, so a window of a `TimeSeriesData` works,
  including the `electrocardiogram` dataset (the docs show how). With every code map at zero, the filter update no longer
  divides by zero (the AIFN version returned `NaN`). `initialisation: 'energy'` starts the filters on the most energetic
  stretches and recovers planted pulses for every key; the default stays `'random'`.
- `omai-engine/datasets`: `pulseTrain`, a signal of planted pulses with known filters, sparse maps and positions as its truth.
- `omai-engine/decomposition`: `convolutionalDictionaryMethod` and `convolutionalDictionaryProblem`, a session over
  `pulseTrain` with the probes `cdl/filters`, `cdl/codes`, `cdl/reconstruction`, `cdl/planted` and `cdl/recovery`.

## 0.1.5

Closes the gaps found by decksmith while it moved its slides onto omai 0.1.4, and adds the front page to the repository's
website. Everything new is optional and the defaults draw as before, except where a line below says otherwise.

Packaging and the agent index:
- `omai-render` now ships `dist/react/maths.css`: the build copies stylesheets after `tsc` and fails if a `.css` import in
  `dist/` has no file. (0.1.4 imported a file it did not ship.)
- The diffusion kit (`stochastic`: noise schedules, `forwardSample`, `weightedDiffusionLoss`, `ddimSampler`,
  `diffusionTrainer`, `scoreNetwork`, `networkModel`), the 2-D target densities (`datasets/densities`) and importance
  sampling are in `llms.txt` and `index/*.md`, with `@index` tags. Both `slicedWasserstein` functions (`losses`: returns
  the power unless `root`; `optim`: always the root) are indexed and say which is which.

Render:
- `chrome={false}` on `FigureFrame` and `SceneFrame` draws the figure bare (no expand, export or settings buttons);
  `StructureView` takes `chrome={false}` and `zoomControls`.
- Charts: axis labels follow `figure.fontSize` (`cartesian`, `subplots`); the literal 10 and 12 px sizes in the layers
  are gone, so labels that were 10 px are now the figure's size (11 px at the default); give `fontSize` or `labelSize`
  to pin one. Colour bars take `fontSize` and `width` and reserve room for long labels. `adjustable: 'box'` shrinks the
  plot box for `aspect: 'equal'` instead of widening the ranges. `AxisSpec.ticks` (`interval`, `rotate`, `fontSize`).
  `points` labels take `labelSize`, `labelPosition` and `labelColour` and show with `symbol: 'none'`. `annotations`
  takes `regions` (shaded rectangles and bands); `plotRectOf` and `Projection.rect` give the plot rectangle.
  `vectorField` takes `range` and `ramp`. Matrices take `rowColours`, `colColours` and `marks`, and there is a
  `maskMatrix`.
- `DraggableLine` takes `handle` (`bar`, `square` or `circle`; hollow or solid), `DraggablePoints` takes `shape`.
  `NumberField` takes `parse` and `draftText`, so a value can be shown and typed as words. `Select` takes
  `appearance="menu"` (a library popup in place of the browser's list; `DatasetPicker` passes it on). `Tex`, `Equation`
  and `Derivation` take `align`. `SceneView` and `SceneFrame` take `tones` (draw named nodes in other paints).
- Sessions and players: `useSession` and `useLiveRun` take `active` (nothing computes while false; the tape is kept),
  expose `disposed` and, on a session, `madeWith` (the config and seed the current run was made with). A callback queued
  before `dispose()` no longer throws or advances a disposed run. `SessionPlayer` takes `fps`, `onFpsChange`,
  `eagerToggle` and `statistics`; `SessionPreferencesProvider` and `useSetSessionPreferences` set the defaults (the
  stored value still wins; `storage={false}` keeps nothing); `PanelFigureProvider` and `usePanelFigure` set the size and
  type size of every panel; `SessionPanels` takes `figure`. A finished run reports `progress` 1 against its own length.

Structure diagrams (`omai-engine/scene` `structure` and `omai-render/structures`):
- `StructureNode.position` and `layout: 'manual'`; `look` on nodes and edges (colour, stroke, dash, shape) with the
  shapes `none` (text only) and `stack`; multi-line labels (`\n`); `bidirectional` and `labelAt` on edges; `describe`
  takes `target` (an input to output edge, for an autoencoder).
- Edge labels are drawn above the nodes on a small plate and move off nodes they would cover; group boxes are as wide as
  their labels; the scene grows to hold labels below shapes and notes (so a diagram can be a little larger and a label a
  little off where it was). The tree, bipartite, circular and force layouts honour `rankSep` and `nodeSep`.

Engine:
- Worlds: `valueStyle` for `toScene` and `worldView` values (a paint or a colour ramp, `range`, `maxOpacity`); a `NaN`
  among the values no longer switches all shading off; `greedyPath`. Scenes: `recolour`.
- Belief propagation: `granularity: 'factor' | 'message'` takes smaller steps and ends in the same beliefs; every
  variable's belief is in the observation's frame.
- `inverseSqrtDecay` (and an `inverseSqrt` schedule in the table); `swissRoll` takes `dimension: 2`;
  `importanceEstimate` (unbiased estimate with its standard error).
- Traced states: `Algorithm` documents what a view may read (`observe` and `ctx.log` at emit time; `session.state` is the
  live object; `stateAt` is exact through checkpoints) and takes an optional `snapshot`, which `useLiveRun` uses when it
  keeps a state.

Moving from the earlier library, what changes an answer:
- Random draws come from keys, so a toy example's numbers differ from the old streams.
- `linearModel`'s `alpha` is the penalty on the per-sample deviance: an old `l2` on a summed loss is `alpha = l2 / n`.
  Numbers are rounded half to even.
- A training run's loss is the batch loss before the update, so it is one iteration behind the old figure.
- The diffusion forward process takes continuous times `t`, where the old code drew integer levels 1 to 1000.

## 0.1.4

The project is renamed omai (Observable Methods in Machine Learning); the repository is `njtwomey/omai`. Nothing else
changes in what the code does. The renames are the breaking part:
- The packages are `omai-engine`, `omai-render` and `omai-meta` (were `mdml-*`), so every import path changes:
  `omai-engine/tensor` for `mdml-engine/tensor`.
- `MdmlError` is `OmaiError` and `isMdmlError` is `isOmaiError`.
- The environment variables `MDML_*` are `OMAI_*` (`OMAI_TEST_WORKERS`, `OMAI_SITE_BASE`, ...).
- The schema strings of saved files start with `omai.` (`omai.run/1` for a trace, `omai.fixture/` for fixtures). Tapes saved
  by 0.1.3 and earlier carry the old strings and do not load.
- The Python package of the oracle is `omai_oracle`.

## 0.1.3

A structural review of the core (record: `docs/code-review/`, start at `summary.md`). Much of it is behaviour-preserving, but
the public surface changes in the ways listed here, so read this before upgrading from 0.1.2.

**Numerical results that were wrong are now right.** Rank-deficient `lstsq` and `polyfit` return the minimum-norm solution
(they returned garbage of size 1e15); `matmul` no longer turns 0 x NaN into 0 (so neither does `einsum`); `delaunay` on
cocircular points; `svd`, `norm` and the root finders at extreme scales; empty-axis reductions throw as numpy does; the
samplers validate their parameters; NaN no longer reads as a tie in rank tests or as certainty in `chdtr` and `fdtr`;
`permutationTest` with `pairings` enumerated every permutation n! times; `erfinv`, `betainc`, `gammainc`, `tanhSinh`, the
Cauchy `ppf` tails and `floorDiv(0, -1)` at their edges; `vmap(grad(f))` evaluated `f` twice before reporting a missing rule.

**Speed (results unchanged).** `scheduler.fired`, the gamma and count samplers (about 20x), `einsum` (30x), general `eig`
(n = 200: 15.6 s to 0.26 s), `convolve`, `spmv`, OMP, the stationary kernels' Gram matrices (7x to 20x), the elementwise and
reduction kernels, reverse mode (`grad` of a chain 142 ms to 10 ms) and the decision-surface frame (29 ms to 5 ms).

**Breaking: native arrays become tensors (decision D-009).** Public numeric functions take a `TensorLike` (a tensor, a typed
array or nested arrays, so old calls still compile) and return tensors. Done for `random`, `data`, `stats`, `metrics`,
`numerics`, `optim` and `losses` and their result records (about 180 signatures; the full lists are in `docs/structure.md`,
section 2). Examples: `random.dirichlet`, `categorical`, `multinomial`, `aliasTable` (its fields are tensors), `data.balancedWeights`
and `noiseTransition`, `stats.ranksOf`, `metrics.auc` and the curve and confusion records, the polynomial functions (`polymul`,
`polyroots`, ...), `homography`, `GlmProblem.x` (now the `[n, d]` matrix; `n` and `d` are gone), `constraintNullSpace(C)` (no `k`).
Exposition records stay plain data. New: `tensor.toVector`, `tensor.fromVector`.

**Breaking: one name, one meaning.** 59 generic type names that meant different things in different places were renamed to what
they are: `Matrix` (now `ShapedArray`, `ExprMatrix`, `DenseMatrix`, `Rows`), `Box` (`BoundVectors`, `BoxCoords`, `LayoutBox`, `Aabb`),
`Mat` (`ObservationMatrix`), `Bounds`, `Constraint`, `Schedule`, `Selection`, `Direction`, `Kernel`, `Sampler`, `Tree` and others;
`metrics.matrix` is `shapedArray`. No deprecated aliases. `make lint` now forbids redefining the retired names.

**Breaking: removed.** `Context.backend` and `Context.dtype`, `BackendCapabilities`, `supportsDType`, the `not`, `and`, `or` and
`xor` kernels, `avalOf`, `Tolerance`, `defaultTolerance`, `resolveTolerance`, `data.RowColumn`.

**One failure convention.** Result records carry `status` (the one `RunStatus` vocabulary: `converged`, `completed`, `stopped`,
`diverged`, `failed`) and `converged`; non-convergence does not throw (`fixedPoint` now returns a result at its cap instead of
throwing); invalid arguments throw `MdmlError('value')` (`shape` only for dimensions that disagree, `domain` only for a kernel
hyperparameter range). The factorisations, Krylov solvers and nearest-neighbour queries reject NaN and Infinity input with `value`.
`iterate`, `runAlgorithm` and `runFor` share one stepper and agree on the end status. Tape end statuses of the root finders
and eigen iterations at their cap are `completed`.

**Other additions.** `Kernel.psd`; `Primitive.linear`; `RecordBoundary`, `expositionSamples` and `validateScene`; `useTape(file,
registry, onError)`; optional `label` on `Chart`; opt-in `gradTolRel` on the generic solvers; preconditioned `minres`; optional
`CreateOptions` on `arange`, `linspace`, `eye` and the other constructors; `GroupReport.minSize`; `TestResult.status`.

**Tapes.** Checkpoint states are written with the shared JSON codec (typed arrays as `{ $typed, values }`, non-finite numbers and
-0 survive JSON text). Tapes saved by 0.1.2 still load.

**Tooling.** `make layers` checks the tiers of the core and file-level import cycles; `make api-surface-check` (the digest of every
export's signature) runs in `make verify`, `make check` and CI; the render test helpers are no longer in the published package.

## 0.1.2

- mdml-render: a third start policy for sessions, `start: 'first'` (primed): `useSession`, `useSessions`,
  `useLiveRun` and `SessionPlayer` compute the whole run in the background and park the cursor at step 0, paused,
  until play. `start: 'play'` is today's live (the default) and `start: 'end'` today's eager.
- mdml-render: eager no longer blocks the page. An engine `mode: 'eager'` (and `start: 'end'`) is computed in
  animation-frame slices by the hook, and the cursor jumps to the end when the run is done, instead of computing the
  whole run synchronously when the session is made.
- mdml-render: the live handle has `status` (`preparing`, `ready`, `running`), `progress` (0 to 1), `playing`, `play()`,
  `pause()`, `dispose()` and an `onReady` hook option; `dispose` stops the producer, terminates the worker and
  releases the tape, and unmounting calls it. `useLiveRun` returns `phase`, `progress`, `oldest` and `dispose`, takes
  `start` and `onReady`, and keeps its history in a ring buffer.
- mdml-render: the player's clock no longer slows when drawing is slow (it skips steps instead), and
  `SessionPlayer` takes a `playhead` ref that holds the step the clock has reached.
- mdml-render: hand-made handles need `...STILL_HANDLE` for the new members.
- mdml-engine: the linear-programming solver no longer ends on a singular basis for programs where every ratio ties (a
  nearly tied game's correlated equilibrium): a pivot must be large beside its column (`pivotFloor`, default 1e-7),
  `linprog` retries without that floor before the interior point, and a simplex that reaches its default iteration limit
  falls back too. Measured on a nearly-tied generator: 4 failures in 120,000 solves before, 2 in 240,000 after.
- Tests: five flaky property tests fixed (autocorrelation of denormals, the ray cast at a world's boundary, NMS
  thresholds, the spline's finite-difference step, and the text round trip of a negated sum among them); each was a
  false or too-tight claim, not a library bug.

## 0.1.1

- The agent index covers mdml-render as well as mdml-engine: `packages/render/llms.txt` (with a hand-written
  `llms.header.md`), `packages/render/index/` and `index.json`, published with the package. 161 render entries are
  tagged (67 in `react/`, 94 elsewhere), each with a short call to copy, for example `gridSpec(2, 3)`, `bento(...)` or
  `<SessionPlayer live={live} at={at} onScrub={setAt} />`.
- A generated `llms.txt` at the repository root maps the packages (mdml-engine, mdml-render, and mdml-meta as not
  indexed).
- The collector (`mdml-meta` extract, `scripts/agent-index.ts`) indexes several packages: outputs per package, a check
  of stale files per package and of the root file, the same tag vocabulary for all.
- The headers of the engine's and render's `llms.txt` refer to each other.
- mdml-render: removed exports that nothing in the repository used or that the session layer replaced: `EnvView`,
  `EnvViewProps`, `useEnvStepper`, `EnvStepper`, `EpisodePlayer`, `EpisodePlayerProps`, `MethodControls`,
  `MethodControlsProps`, `SessionControls`, `SessionSettings`, `initialSettings`, `logsOf`, `PlaybackSource`,
  `LiveOptions`, `precomputedSource`, `liveSource`, `EpisodeStep`, `episodeSteps`, `stepCaption`, `episodeTimeline`,
  `SunIcon`, `MoonIcon`, `MonitorIcon`, `MenuIcon`, `SceneFigure`, `bestTrialText` and `isProbePending`.
- mdml-render: the player's buttons are grouped (the run, the playback, the frames).
- mdml-engine: the planar flow's inverse works when `w . u_hat` exceeds 1 (the bisection bracket was too narrow).

## 0.1.0

- First release. mdml-engine and mdml-render were released as separate GitHub releases.
