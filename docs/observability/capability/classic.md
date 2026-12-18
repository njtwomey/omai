# Capability view: the classical families

2026-12-17. Read from the joined worktree `.claude/worktrees/agent-jn1-join`.
Paths without a root are under `packages/engine/src/lib/`. Nothing in either repository was changed and no test was run.

## Words used

- Present: a typed channel on fit or predict.
- Weak: there, but thin or easy to misread.
- Hidden (available, not exposed): computed in a fitted object or by a function, or reachable only through a session
  probe, so `withObservables` cannot ask for it.
- Missing: I did not find it computed anywhere. This means a grep under several names found nothing, not proof.

## How it was checked

- A probe imported each family and listed every estimator's fit and predict channels
  (a probe script, not kept).
- A second probe fitted `linearModel` to see what reaches the typed channels and what reaches a tracer
  (a probe script, not kept).
- The rest is reading and grep. Metrics and kernels are functions, so those two rows are thinner than the others.

## The picture in numbers

251 estimators in these families (the 42 preprocessing transformers are not counted).
- 28 report nothing during fit. 7 report nothing at all (dummies, `featureUnion`, selectors).
- 29 report only a counter or an objective during fit (`solver/rows`, `solver/problems`, `solver/objective`).
- 98 can answer `query/contributions`.
- 10 report `query/std` or `query/variance` (ARD, online Bayesian linear, Bayesian logistic, four GPs, the RVM, two
  GAMs). The two Bayesian networks put an sd inside `query/predictive`; NGBoost reports distribution parameters. The
  rest give spread only through a verb (`predictDistribution`) or not at all.
- Typed channels: survival 1 estimator, causal 2 (both default nuisance models), text, metrics and explain none.

## Five things that cut across families

1. **Session probes the typed channels cannot reach.** Forest proximity and importances (`ensembles/forest.ts:413-430`),
   boosting weights, stump and margins (`ensembles/adaboost.ts:787-798`), GP posterior, samples and surface
   (`gp/regression.ts:559-570`), support vectors, additive bands, tree structure, dictionary atoms, LDA topics. They are
   `derived` probes. Only a session serves them.
2. **A session cannot be asked with observables.** `learn/bases/observable.ts:348-383`: `fit` answers with `observed`,
   `session.fittedAt(t)` does not. So the model at step t cannot say why it answers as it does.
3. **The inner solver's numbers stop at the tracer.** `linearModel().withObservables({ fit: 'all' })` gives
   `solver/objective` only. With a tracer passed, the solver's run also carries `change` and `halvings` (IRLS) or
   `gradNorm`, `step`, `nfev`, `pairs` (L-BFGS).
4. **One name, different meanings.**
   - `query/std`: sd of the latent function (GP regression, sparse GP; `gp/channels.ts:142-158,222`), sd of a new
     observation (RVM, `:203`), "predictive" sd (ARD and online Bayesian linear, `linear/channels.ts:582`), standard
     error of the linear predictor (GAM, `gam/channels.ts:82`). Bayesian networks call it `query/predictive`
     (`learn/channels.ts:529`).
   - `query/contributions`: one column per feature (linear, NB, GAM, EBM, decomposition, covariance, anomaly), but one
     per training row in exact GP regression and per relevance vector in the RVM (`gp/channels.ts:154-201`).
5. **Three names for "what each training row added".** `query/support` (kernel methods, SVM, kernel perceptron),
   `query/contributions` (GP, RVM), `query/weights` (kNN regression, label propagation, quantile forest).

## Per family

### linear

|         |                                                                                                                                                                                                                                                                                                                                                                       |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | Coefficient, gradient and step paths on most iterative fits. Per-row weights on robust fits (`solver/weights`). RANSAC per-trial sample and consensus. ARD evidence and precisions, BLR mean and covariance. Per-feature contributions on every query; both parts of hurdle and zero-inflated                                                                         |
| Weak    | `linearModel` and `negativeBinomialRegression` report only `solver/objective` (`linear/channels.ts:523-526`). adaptiveLasso, deming, gls, quantileRegressor, relaxedLasso, totalLeastSquares, bayesianLogistic report nothing during fit. Standard errors only for unpenalised fits (`linear/model.ts:278-292`)                                                       |
| Hidden  | Leverage, studentised residuals, Cook's, dffits, VIF, condition indices (`linear/diagnostics.ts:189-603`). GLM residuals and influence (`linear/glm-diagnostics.ts:77,142`). Coefficient covariance (`linear/model.ts:279`). The solver's change, halvings, gradient norm. Ridge degrees of freedom and leave-one-out (`learn/theory.ts:1555`, `linear/paths.ts:279`) |
| Missing | Standard error or interval of a prediction for `linearModel` and the GLMs (`predictDistribution` gives the noise spread only). The coefficient path of `linearModel` over solver iterations. Rank of the design as a channel                                                                                                                                          |

### learn (generative, neighbours, reductions, semi-supervised, neural)

|         |                                                                                                                                                                                                                                                                                                                |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | NB per-feature contributions and running accuracy and log loss. Squared distance to class means. kNN neighbours, votes, weights. Label propagation row weights. Self- and co-training counts. Dawid-Skene and label model likelihoods. KAN, MLP, BNN curves and activations. Pipeline `query/outputs` per step |
| Weak    | kNN, discriminant analysis, nearest centroid report a row count during fit. Reductions (one-vs-rest, chains, output codes) report only `solver/problems` and `query/problems`; inner channels must be set on the inner estimator. kNN classifier and regressor report no distances                             |
| Hidden  | Conformal wrappers compute calibration scores and keep only the quantile (`learn/conformal.ts:82-90,167`); they are not estimators, so they have no channels                                                                                                                                                   |
| Missing | Margin to the runner-up class as a channel. kd-tree nodes visited by a kNN query                                                                                                                                                                                                                               |

### trees

|         |                                                                                                                                                                                                                                   |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | Each split, the candidates, impurity, the search table, depth, leaves. Query path and leaf. Soft trees: gates and reach                                                                                                           |
| Weak    | `tree/search` is unbounded (off by default; channels.md 7.6). Oblique trees report counts only during fit                                                                                                                         |
| Hidden  | TreeSHAP and interactions (`explain/shapley.ts:478,625`) with the converter `trees/tree.ts:504` (no categorical splits). Impurity importances (session probe). Newton gain, histograms, split scan (`ensembles/newton-splits.ts`) |
| Missing | Per-feature account of one answer as a channel. The training rows in the reached leaf. How far the row is from flipping a split                                                                                                   |

### ensembles

|         |                                                                                                                                                                                                                                                                                          |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | Member, weight, train and validation loss, residuals, leaf values, bins, bootstrap counts, out-of-bag score, forest importances. Query members, leaves (forests), score and stages (boosting), contributions (EBM only)                                                                  |
| Weak    | Gradient and histogram boosting answer no leaves and no per-row account. Members are fitted without the caller's tracer (`docs/observability/audits/ensembles.md:36`)                                                                                                                    |
| Hidden  | Proximity. Forest weights of training rows (`ensembles/forest-weights.ts:85`; only quantileForest reports `query/weights`). Out-of-bag curve (`:207`). Each row's out-of-bag prediction (`ensembles/averaging.ts:90-91`). Staged decisions. Ensemble TreeSHAP (`explain/shapley.ts:648`) |
| Missing | Per-row attribution for forests and boosting as a channel. (`explain` imports trees and ensembles, so they cannot import TreeSHAP without a cycle: it has to move down)                                                                                                                  |

### kernel-methods and svm

|         |                                                                                                                                                                                                                                                       |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | The richest family with GP and covariance. Loss, dual, gap, violation, alphas, changed alphas, working pair, dictionary and novelty. Query kernel values and each support row's share (`kernel-methods/channels.ts:185`, `svm/classifier.ts:437`)     |
| Weak    | Exact kernel ridge fit is one number each. Approximate kernel ridge has per-feature contributions, no rows                                                                                                                                            |
| Hidden  | SMO bias `rho` and Platt `b` per step (in the state with `recordBias`, `optim/smo.ts`; no channel). Per-row leave-one-out residuals behind `looMse` (`kernel-methods/kernel-ridge.ts:445`). Landmark approximation error (`kernels/expansion.ts:720`) |
| Missing | Nothing large                                                                                                                                                                                                                                         |

### kernels

|         |                                                                                                          |
| ------- | -------------------------------------------------------------------------------------------------------- |
| Present | No estimators. Kernel values appear as query channels of kernel models and GPs                           |
| Weak    | Nothing to report                                                                                        |
| Hidden  | Alignment, target alignment, HSIC, MMD, effective dimension (`kernels/matrices.ts:103-265`)              |
| Missing | The share of each part of a sum or product kernel in a prediction (grep in gp and kernels found nothing) |

### gp

|         |                                                                                                                                                                                     |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | Log marginal likelihood, hyperparameters, latent values, inducing points, bound, ELBO terms. Query kernel, std or variance, per-row contributions (exact regression, RVM)           |
| Weak    | `std` means different things (above). Classifier, sparse GP, svgp have no per-row account                                                                                           |
| Hidden  | The two halves of the evidence, data fit and log determinant (`gp/likelihood.ts:97`). EP site parameters (`gp/classification.ts:139-140,210`). Posterior and surface (session only) |
| Missing | Leave-one-out predictive of a GP                                                                                                                                                    |

### gam

|         |                                                                                                                                         |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Present | Deviance, penalised deviance, total edf, criterion, scale, coefficients, smoothing parameters. Query contributions per term, score, std |
| Weak    | `edf` is the total only (`gam/channels.ts:45`)                                                                                          |
| Hidden  | Per-term bands (session probe `model/band`). k-index, concurvity, Cook's (`gam/diagnostics.ts:170,261,340`)                             |
| Missing | Per-term standard error at a query                                                                                                      |

### cluster

|         |                                                                                                                                                                                                                                                                                                                                                             |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | Labels, centres, inertia. Elkan's bounds and skips. The whole HDBSCAN pipeline with strengths. OPTICS reachability and order. Query distances, nearest, kernel                                                                                                                                                                                              |
| Weak    | A query gets distances only: no noise or membership answer with a strength                                                                                                                                                                                                                                                                                  |
| Hidden  | DBSCAN core and border roles (`cluster/density.ts:239-244`). OPTICS core distances (`density.ts:283-312`). Affinity propagation responsibilities and availabilities (`cluster/exemplar.ts:36`). Spectral eigenvalues and affinity (`cluster/spectral.ts:90-116`). Silhouette per row (`metrics/cluster-validity.ts:89`). Hopkins (`cluster/tendency.ts:74`) |
| Missing | HDBSCAN outlier score (GLOSH). OPTICS xi extraction. k-prototypes, consensus, sparse subspace clustering                                                                                                                                                                                                                                                    |

### mixture

|         |                                                                                                                               |
| ------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Present | Log likelihood or bound, change, responsibilities, means, weights, covariances. Query log joint                               |
| Weak    | Two estimators                                                                                                                |
| Hidden  | The variational posterior itself: concentrations, mean precision, degrees of freedom (`mixture/variational.ts:47-51,147-181`) |
| Missing | A Dirichlet-process mixture by collapsed Gibbs sampling (the variational one has the prior, `mixture/variational.ts:29`)      |

### decomposition

|         |                                                                                                                                                                                                                        |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | Components, explained variance, correlations, objective, sparsity, coherence, dictionary, codes, LDA bound and perplexity. Query projections, contributions, reconstruction, Mahalanobis; q and t2 on the PCA detector |
| Weak    | pcr, plsSvd, randomProjection, reducedRankRegression report nothing during fit                                                                                                                                         |
| Hidden  | Factor analysis uniquenesses `psi` (`decomposition/probabilistic.ts:469`), though the fit reports its components                                                                                                       |
| Missing | Oblique rotations (promax, oblimin)                                                                                                                                                                                    |

### manifold

|         |                                                                                                                                                                                               |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | Stress, KL or loss, gradient norm, embedding per step, SOM quantisation error. Query neighbours, distances, weights                                                                           |
| Weak    | isomap, LLE, spectral embedding, diffusion map report nothing during fit                                                                                                                      |
| Hidden  | t-SNE bandwidth per row (`manifold/tsne.ts:670-686`), UMAP sigma and rho (`umap.ts:348-371`). Trustworthiness, continuity, co-ranking (`manifold/quality.ts:65-206`). U-matrix (`som.ts:195`) |
| Missing | Quality or loss share per point. Eigengap and Shepard pairs. The perplexity search as steps                                                                                                   |

### embedding

|         |                                                                                                                |
| ------- | -------------------------------------------------------------------------------------------------------------- |
| Present | Loss, learning rate, change, embedding per step (node2vec, hyperbolic)                                         |
| Weak    | Two estimators and no query channels. word2vec, GloVe, knowledge graph embeddings are functions and algorithms |
| Hidden  | Evaluation scores (analogy, neighbour purity, distortion, ranks) are functions                                 |
| Missing | Asking a word or entity for its neighbours and scores as an observed query                                     |

### covariance

|         |                                                                                                                                                                         |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | Shrinkage, log determinant, condition and eigenvalues before and after, subsets, graphical lasso gap, edges, precision. Query centred row and per-feature contributions |
| Weak    | Nothing large                                                                                                                                                           |
| Hidden  | The weight each row gets in Tyler and Maronna iterations (`covariance/scatter.ts:209`): only `change` and `scatter` are reported                                        |
| Missing | Nothing I found                                                                                                                                                         |

### anomaly

|         |                                                                                                                                                                     |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | The best "why" outside linear: per-feature contributions (COPOD, ECOD, HBOS, PCA), tails, q and t2; LOF k-distance, lrd, reach; isolation path length in every tree |
| Weak    | COPOD, ECOD, HBOS, PCA detector report nothing during fit                                                                                                           |
| Hidden  | Isolation path probe (session only)                                                                                                                                 |
| Missing | Per-feature account for isolation forests and neighbour detectors (no DIFFI or similar). A density-model detector                                                   |

### explain

|         |                                                                                                      |
| ------- | ---------------------------------------------------------------------------------------------------- |
| Present | Exposition records and stepped algorithms (sampled SHAP, LIME, anchors, counterfactuals, valuation)  |
| Weak    | No typed channels. Most take a prediction function, not a model's observables                        |
| Hidden  | TreeSHAP, influence functions (`explain/valuation.ts:94`), k-NN Shapley (`:385`), representer values |
| Missing | A route from a fitted model to its explanation under the same channel names                          |

### causal

|         |                                                                                                                                                                                                         |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | The two default nuisance models report an objective                                                                                                                                                     |
| Weak    | Everything else is a function returning a result                                                                                                                                                        |
| Hidden  | Influence value per row (`causal/data.ts:35`), propensities (`estimation.ts:102`), matched pairs (`matching.ts:47`), balancing weights (`balancing.ts:167-169`), causal forest propensity and residuals |
| Missing | Interval or variance per row from the causal forest (`causal/heterogeneous.ts:26-31`)                                                                                                                   |

### survival

|         |                                                                                                                                                           |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present | Random survival forest: trees, leaves; query leaves and members                                                                                           |
| Weak    | Cox, AFT, Fine-Gray, discrete hazard are functions: no channels, no per-row account of a risk                                                             |
| Hidden  | Schoenfeld and martingale residuals (`survival/cox.ts:421,469`), Breslow baseline (`cox-loss.ts:170`), coefficient path (`cox-path.ts:225`), Brier scores |
| Missing | Each event's share of the partial likelihood                                                                                                              |

### text

|         |                                                                                                       |
| ------- | ----------------------------------------------------------------------------------------------------- |
| Present | No typed channels. Retrieval results carry per-term contributions                                     |
| Weak    | No estimators                                                                                         |
| Hidden  | Per-token probability through the language model's `prob`; edit operations (`text/similarity.ts:120`) |
| Missing | Which back-off order answered each token. Per-order chrF and BLEU counts in the breakdown             |

### metrics

|         |                                                                                                   |
| ------- | ------------------------------------------------------------------------------------------------- |
| Present | Value, interval, count, named breakdown (`base/results.ts:70-75`). Silhouette per row             |
| Weak    | A breakdown is numbers only                                                                       |
| Hidden  | The loss of each row is computed inside each averaged metric and dropped; per-query NDCG likewise |
| Missing | Per-row terms as an option (grep for perSample, perRow, pointwise found nothing)                  |

## Old plans, checked against the code

### Observability (docs/observability)

| item                                                                                                            | state                                            | evidence                                                          |
| --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ | ----------------------------------------------------------------- |
| Decision 4, linear O-F03: residuals, leverage, dof, rank on linear regressors, off by default (recommended yes) | not done                                         | functions only; `linearModel` fit channels are `solver/objective` |
| Decision 64, channels 7.3: pass `stop` and add `observed` to an estimator's session                             | not done                                         | `learn/bases/observable.ts:348-383`                               |
| Decision 61: channel tables for plain algorithms                                                                | open (answer proposed: yes, after the first ten) | decisions.md row 61                                               |
| Decision 67: size of `tree/search`                                                                              | open, left off by default                        | channels 7.6                                                      |
| Linear O-F07 (`ngev`, `nhev`), O-F10 (empty end summary), O-F11 (no convergence record)                         | not done                                         | `audits/optim-linear.md:414-418`                                  |
| P-F08: work inside a step (PCA rounds, FastICA)                                                                 | done                                             | `audits/decomposition.md:122-124`; channels present               |
| Ensemble members without the caller's tracer                                                                    | not done                                         | `audits/ensembles.md:36`                                          |

### Methods catalogue (docs/methods-catalog)

It predates the typed channels and belongs to the retired methods layer, so its track names are a poor to-do list:
of 2253 names in all chapters, 398 appear literally in the engine, and many of the rest exist under other names. Classic
tracks I checked by content:

| track                                                                               | state                                       |
| ----------------------------------------------------------------------------------- | ------------------------------------------- |
| solver step halvings (IRLS)                                                         | partly: on the tracer, not a channel        |
| model residual summary, IRLS working weights                                        | not done                                    |
| effective kernel at a query (kNN, smoothers)                                        | partly: `query/weights`, `smootherWeights`  |
| Gram matrix, kd-tree visits, class ellipses                                         | partly or not: query kernel only; no visits |
| DBSCAN core set and expansion                                                       | not done as channels                        |
| affinity propagation messages, t-SNE quality per step, eigengap, Shepard, geodesics | not done                                    |
| per-term GAM bands, k-index                                                         | partly: session probe and functions         |
| survival: hazard ratios, baseline hazard, Schoenfeld as tracks                      | not done as tracks (functions exist)        |
| data valuation: influence, Shapley of rows                                          | done as functions, no channels              |

### What the owner's site asked for (ml-concepts)

The functions asked for on 2026-12-11 are very largely there now. Checked:

| item                                                                                                                                                        | state                                                    |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| Staged AdaBoost decisions, NGBoost session, survival forest revive, GP-CG iterations per column, edit operations                                            | done                                                     |
| Forest weights, proximity, out-of-bag curve, Newton gain and leaf, gradient histograms                                                                      | done as functions, not channels                          |
| RANSAC per-trial state, spectral eigenvalues, rotation matrix, GLM offset, weighted standard errors                                                         | done                                                     |
| SMO bias trace                                                                                                                                              | done in the state, not a channel                         |
| LOESS diagnostics, per-order text metric counts                                                                                                             | partly (the site's own note)                             |
| Smoothing spline weights at a point, spline equivalent kernel, perplexity search as steps, co-ranking at many K under that name                             | not done (co-ranking curves exist)                       |
| quantile forest weights by leaf membership (still listed in `ml-concepts/docs/omai-open-items.md`)                                                          | done: `weights` option, `ensembles/forest-weights.ts:35` |
| mixture discriminant analysis, consensus and k-prototypes clustering, density-model detector, Brownian kernel, adjacent-category ordinal, oblique rotations | not done                                                 |

## New ideas that no plan has

As far as my grep of `docs/` goes. All are opt-in; none is a rule or a required field.
1. **One answer for "which training rows".** Put forests (`forestWeights` exists), single trees (leaf members), least
   squares (hat rows), sparse GP and GP classifier beside the families that already answer, under one name. Partly in the
   catalogue (the effective kernel of a smoother). Size S to M.
2. **Margin to flip, per query.** How far this row is from another answer: the gap to the nearest threshold on a tree
   path, SVM margin, kNN vote margin, log-odds gap of NB and discriminants. Size S per family.
3. **Outside the training data, per query.** Distance to the nearest training row, or largest kernel value, or leaf
   support, where it is already computed. Says when not to trust an answer. Size S per family.
4. **Per-row terms of a metric.** Ask a metric for each row's loss, then rank the worst rows. Size S to M.
5. **Keep what a wrapper computes.** Calibration scores of conformal and calibration wrappers, out-of-fold predictions of
   stacking, out-of-bag predictions. Size S.
6. **Kernel parts.** For a sum kernel, each part's share of a GP prediction (trend against season). Size M.

## Top five

| rank | what                                                                                                                                                                                                                                                                   | what someone could find out                                                                                                              | size             |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| 1    | `query/contributions` on trees, forests and boosting from the TreeSHAP already written (move it under `trees` first; categorical splits stay unsupported until the converter handles them)                                                                             | Which features moved this row's answer, in the same words as linear, NB, GAM and EBM. Today the most used tabular models cannot be asked | M                |
| 2    | Fit internals and doubt for `linearModel` and the GLMs: solver change, halvings, gradient norm and coefficient path as fit channels; leverage, Cook's and residuals; standard error of a prediction from the covariance already computed                               | Why a fit converged or did not, which rows pull it, how sure one prediction is                                                           | M                |
| 3    | Ask the model at step t: `observed` on `session.fittedAt(t)`, and the existing session probes askable                                                                                                                                                                  | How one row's answer, support and contributions build up over boosting rounds or SMO iterations                                          | S to M           |
| 4    | Channels for state already computed: DBSCAN roles, OPTICS core distances, affinity propagation messages, t-SNE and UMAP bandwidths, variational mixture posterior, factor uniquenesses, SMO bias, the two halves of the GP evidence, EP sites, M-estimator row weights | Why a point is noise, what neighbourhood each point got, which term drives a hyperparameter, which rows a robust fit ignores             | S each, M in all |
| 5    | One "training rows" answer across families (idea 1)                                                                                                                                                                                                                    | Which rows decided this answer, compared between a forest, a kernel model, kNN and a GP                                                  | S to M           |

Close behind: survival and causal models as estimators with channels (M to L), and settling what `std` means in each
family (S).

## The most surprising thing

`linearModel`, the central estimator (least squares, ridge, lasso, logistic, Poisson), has the thinnest view in its
family: one fit channel, `solver/objective`, although its own solver records more on the tracer and the fit computes a
coefficient covariance; and neither it nor the other GLMs can give any doubt about a prediction through a channel.
