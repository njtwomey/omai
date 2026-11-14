# TOC: tier methods/ (groups learn, nn, time) and the functional layer base/functional

Written 2026-11-14 by the methods agent. Source: the 623 TypeScript files of 26 domains (learn without the 25 files the workbench
agent owns, linear, gam, kernels, kernel-methods, svm, gp, trees, ensembles, rules, patterns, cluster, mixture, decomposition,
manifold, covariance, anomaly, survival, embedding, nn, fields, signal, timeseries, dynamics, stochastic, systems). Every file is
mapped exactly once in `map/<domain>.tsv` (41 of them, `dynamics/ode`, `dynamics/pde` and `signal/windows`, land in the base
tier by the base-math agent's hints). Nothing here is built. **Every crate except the three of `base/functional` is
provisional**: the first branch of the port is the core only, and `base/functional` (marked `[core-1]`) is the one piece of this
file that belongs to it.

How to read it:
- Paths are `tier/group/crate/folder/file.rs`; `src/` is left out. `[N ts files]` counts TypeScript files that map to the module
  (a split file counts in each piece; `, M merged` says how many of them were small private files merged in). `+K via X` counts
  files of other domains that the base-math, infer and workbench agents place here (read from their `map/*.tsv`). `NEW` means no
  TypeScript behind it. `core-1` marks the first branch. `LOW` on a crate marks a crate that lower tiers import (Notes a5).
- Tests are property tests and in-process comparison with scikit-learn, scipy, statsmodels, PyTorch, librosa, PyWavelets, STUMPY,
  python-control and the TypeScript library. No fixture or conformance corpus is part of this design. `golden paths` are the twelve
  workloads of `PLAN-core-design.md` 8.2; numbers 25 and up are proposals of this file (Notes d).
- Shared vocabulary (owner correction, 2026-11-14): no master engine. A run is model + engine + data + observer. The engines here
  are separate: **analytic** (closed-form fits: ridge, OLS, PCA), **gradient-based with a solver slot** (every model that is an
  objective: GLMs, SVM primal, CRFs, GPs), **neural training** (`nn/train`, the Lightning-like one), **EM** (mixtures, factor
  models), **Kalman** (`time/state_space`), and the many small steppers (k-means, SMO, MCMC over trees, DTW, matrix profile). They
  share the `Stepper` lifecycle, observers (typed state views and events, cadence as a wrapper, the default observer keeps the final
  state), controllers (early stopping, learning-rate steering: separate from observers) and the building blocks of base and math. An
  estimator is a model (an objective), an engine (a solver or a stepper) and data; `solver=` is a slot filled from the
  `math/optimise` tables, never fused to one solver. Where an event is named below, it is a typed event, not a string channel.

## Tier base/: the functional neural-network layer (first branch)

### Group base/functional/ (3 crates, 26 modules)

Added at the coordinator's request: the pure functions of a neural network, so that the tiers below `methods` (losses, the AD
tests, the numerics benchmarks, inference with network likelihoods) can use them. Everything here is a function of tensors (no
module, no parameters, no training loop); `methods/nn` is built on it. It depends only on base crates (`array/tensor`, `diff/ad`,
`numerics/{special, transform}`, `random/rand`). Three crates.

#### numeric/functional/ops  [core-1: the dense and spatial functions; the sequence, graph and field encodings are provisional]

Activations, linear maps and embeddings, normalisation, stochastic regularisers, attention, convolution and pooling over any
number of spatial axes, resampling, position encodings, and the provisional recurrences, scans, graph and set functions. Each
function is a primitive with kernels and `jvp`/`vjp` rules (convolution calls `transform::conv_nd`, activations call the scalar
kernels of `special`); nothing in it allocates a module.
- depends on: numeric/array/tensor, numeric/diff/ad, base/numerics/{special, transform}, numeric/random/rand
- replaces: TS nn/functional (16 files)
- laws: `primitive_laws!` on every function (vjp and jvp against finite differences, no input mutated); NEW `functional_laws!`
  (activations against closed forms, convolution against the direct sum and its adjoint, attention against an explicit softmax,
  normalisation invariants, dropout mean and mask by key), compared in process with PyTorch (`torch.nn.functional`)
- golden paths: 5 (the MLP and CNN step is these functions), 10 (convolution shares the FFT kernel)
- status: core-1 for activation, linear, norm, dropout, attention, spatial/{conv, pool, image}, encoding/positional
```
numeric/functional/ops/
  activation.rs  ReLU family, ELU, SELU, GELU, SiLU, Mish, softplus, softmax and log-softmax, gated units, hard and shrink functions  [1 ts file; core-1]
  linear.rs  linear, bilinear, embedding and embedding-bag lookups, one-hot  [1 ts file; core-1]
  norm.rs  batch, layer, RMS, group, instance, local-response and Lp normalisation  [1 ts file; core-1]
  dropout.rs  dropout, channel and alpha dropout, drop path: a key decides the mask  [1 ts file; core-1]
  attention.rs  scaled dot-product attention with masks: causal, sliding-window, local; multi-head and grouped-query  [1 ts file; core-1]
  spatial/  operations over any number of spatial axes
    conv.rs  conv1d, conv2d, conv3d, transposed forms, unfold and fold over transform::conv_nd  [1 ts file; core-1]
    pool.rs  max pooling with indices and unpooling, average, Lp and adaptive pooling  [1 ts file; core-1]
    image.rs  interpolate, pixel shuffle and unshuffle, padding modes, patch embedding  [1 ts file; core-1]
    resample.rs  affine grid, grid sample, ROI align and ROI pool  [1 ts file]
  encoding/  position and coordinate encodings
    positional.rs  sinusoidal, learned absolute and rotary position encodings  [1 ts file; core-1]
    coordinate.rs  coordinate encodings for neural fields: frequency, random Fourier, hash grid, spherical  [1 ts file]
  sequence/  recurrences and scans as functions
    recurrent.rs  RNN, LSTM and GRU cells, scan over time, stacked and bidirectional, packed sequences  [1 ts file]
    linear_recurrent.rs  decayed linear attention and the WKV recurrence  [1 ts file]
    state_space.rs  discretisation (zero-order hold, bilinear), SSM kernel, parallel and selective scans, SSD, LRU  [1 ts file]
  relational/  graphs and sets
    graph.rs  message passing, edge softmax, GCN, GAT, SAGE, GIN, global and top-k pooling  [1 ts file]
    sets.rs  masked set pooling, Set Transformer attention blocks  [1 ts file]
```

#### numeric/functional/init  [core-1]

Weight initialisers in torch.nn.init's shape (fans and gains, Xavier, Kaiming, LeCun, truncated normal, orthogonal, identity,
Dirac, sparse), written over `rand` keys, and the HiPPO and S4D state matrices of state-space layers. Three modules from one
TypeScript file plus one provisional module; kept as its own crate because layers, models and tests all call it and it has
nothing in common with `ops` but the tensor type.
- depends on: numeric/array/tensor, numeric/linalg/linalg (orthogonal), numeric/random/rand
- replaces: TS nn/init (1 file), nn/blocks/hippo (1 file)
- laws: NEW `init_laws!` (variance of each scheme at its fan, orthogonality of the orthogonal scheme, same key same weights),
  compared in process with torch.nn.init statistics
- golden paths: 5
- status: core-1 for fan, scheme, fill
```
numeric/functional/init/
  fan.rs  fan-in and fan-out of a shape; the recommended gain per nonlinearity  [1 ts file; core-1]
  scheme.rs  Xavier, Kaiming, LeCun, torch default and truncated normal, orthogonal  [1 ts file; core-1]
  fill.rs  zeros, ones, constant, uniform, normal, identity, Dirac, sparse  [1 ts file; core-1]
  structured.rs  HiPPO and S4D state matrices for state-space layers  [1 ts file]
```

#### numeric/functional/loss  [core-1] (modules expected from the losses domain; see Notes a10)

The functional losses that need only tensors and special functions: reductions, regression, classification, margin, penalty and
contrastive losses, as scalar kernels over a `Real` trait that the metric twins (`workbench/evaluate/metrics`) and the boosting
losses (`learn/tree/boost/loss.rs`) call with f64. **None of its modules maps from my domains**: the `losses` domain is the workbench
agent's, mapped to `workbench/evaluate/loss`. This block records what I expect the merge to find here instead; the workbench
modules that need `probability/dist/dist`, `math/information` or `math/optimise` (density, divergence, generative, Sinkhorn, structured and
physics losses) stay there.
- depends on: numeric/array/tensor, numeric/diff/ad, numeric/functions/special
- replaces: TS losses (reduction, regression, classification, margin, penalty, contrastive: 6 of 18 files; workbench map)
- laws: `primitive_laws!` on every loss; NEW `loss_laws!` (zero at the optimum, symmetry and convexity where claimed, reduction and weight invariants)
- golden paths: 5
- status: core-1
```
numeric/functional/loss/
  reduction.rs  Reduction (mean, sum, none) and weights  [from losses/reduction.ts; core-1]
  regression.rs  squared, absolute, Huber, log-cosh, pinball, expectile: scalar kernels over a Real trait  [from losses/regression.ts; core-1]
  classification.rs  binary cross-entropy, softmax cross-entropy, focal, label smoothing  [from losses/classification.ts; core-1]
  margin.rs  hinge, squared hinge, exponential, modified Huber  [from losses/margin.ts; core-1]
  penalty.rs  L1, L2, elastic net, group lasso penalties  [from losses/penalty.ts; core-1]
  contrastive.rs  InfoNCE, NT-Xent, triplet: tensor-only representation losses  [from losses/contrastive.ts]
```

## Tier methods/

### Group learn/ (22 crates, 296 modules)

The learning methods that are not decision-making, reasoning or perception. Organised by what kind of model it is, with
scikit-learn's module names as the guide and its surface (`fit`, `predict`, `predict_proba`, `transform`, `score`, `get_params`,
`set_params`, `clone`, pipelines, the `solver=` names) as the interface. The crates below are listed in families; the paths are
flat (Notes a1 asks whether you want the families as one more path level).

**Family: the estimator layer**

#### recipes/learn/estimator

The sklearn layer. The `Estimator` trait is model + engine + data in sklearn clothes: typed hyperparameters (an unknown field is an
error, one name per concept), `fit` as a run of the shared lifecycle (so it can be stepped, streamed, budgeted and resumed),
`Fitted` values that serialise, the kinds (classifier, regressor, clusterer, transformer, outlier detector) with their verbs,
pipelines and column transformers, the multi-class, multi-label and multi-output wrappers, baselines, feature selection around any
estimator, and the `estimator_laws!` conformance suite. The TypeScript `learn/bases` is reduced to what has users (Notes a2).
- depends on: base/foundation/{base, params, step, run}, base/array/{matrix, tensor}, math/stats, engines/optimise/problem (the solver slot), workbench/evaluate/{metrics, split} (both LOW). Not on `score` or `validate`: `workbench/evaluate/score` depends on this crate, so RFECV in `select/wrapper.rs` takes its cross-validation as a function argument that `validate` fills
- replaces: TS learn/{estimator, validation, _shared, _classify, _staged, _stages, compose, dummy, explained, multiclass, multilabel, multioutput, feature-selection*, mrmr, relief, knockoffs, stability-selection, selective-inference, feature-synthesis}, learn/bases/{iterative, kinds}
- laws: NEW `estimator_laws!` (the equivalent of check_estimator: params round trip, fit deterministic for a key, clone independent, shapes and error messages, sample-weight invariance where claimed, refit and warm start, describe returns its views); pipeline laws (a pipeline equals its stages by hand)
- golden paths: none directly (every estimator below runs through it)
- layer: LOW for `protocol` (probprog/models/probit-classification and the CRF estimators import it)
```
recipes/learn/estimator/
  protocol/  the traits every learner implements
    estimator.rs  Estimator: typed params, fit as a Stepper run, Fitted value, get_params, set_params, clone  [1 ts file]
    params.rs  hyperparameter struct with Default, builder and knob metadata; unknown fields are errors  [1 ts file]
    fitted.rs  fitted value: feature and class names, serialise and revive, importances  [1 ts file]
    fit.rs  fit under the shared lifecycle: partial_fit, warm start, fitted_at(t), live sessions  [1 ts file]
    kinds.rs  Classifier, Regressor, Clusterer, Transformer, OutlierDetector, DensityEstimator verbs; classifier from per-class scores  [4 ts files, 3 merged]
    validate.rs  check_array and check_X_y: float matrices, label encoding, sample weights, consistent lengths  [1 ts file]
  compose/  pipelines and column-wise composition
    pipeline.rs  Pipeline and make_pipeline: transformers then a final estimator, resampling steps, fit cache  [1 ts file]
    union.rs  FeatureUnion and ColumnTransformer  [1 ts file]
    target.rs  TransformedTargetRegressor  [1 ts file]
    stages.rs  what a pipeline records per stage: data, fitted parameters, final-estimator views  [1 ts file]
  wrap/  meta-estimators over any base estimator
    multiclass.rs  one-vs-rest, one-vs-one, error-correcting output codes, nested dichotomies  [1 ts file]
    multilabel.rs  binary relevance and classifier chains  [1 ts file]
    multioutput.rs  one estimator per output, regressor and classifier chains  [1 ts file]
    staged.rs  the shared algorithm: one base fit per step, recorded  [1 ts file]
  select/  feature selection around any estimator
    filter.rs  univariate scores (F, chi-squared, mutual information) and the Select* rules  [1 ts file]
    wrapper.rs  recursive feature elimination (fixed or fractional step), RFECV, sequential selection  [2 ts files, 1 merged]
    mrmr.rs  minimum-redundancy maximum-relevance  [1 ts file]
    relief.rs  the Relief family of neighbour-based feature weights  [1 ts file]
    knockoffs.rs  knockoff variables with false discovery rate control  [1 ts file]
    stability.rs  stability selection with the Meinshausen-Buhlmann bound  [1 ts file]
    inference.rs  post-selection inference by the polyhedral lemma (lasso, forward stepwise)  [1 ts file]
    synthesis.rs  deep feature synthesis over entity tables  [1 ts file]
  baseline.rs  dummy classifier and regressor  [1 ts file]
  explain.rs  explained estimators: fit returns exposition records, decision surfaces  [1 ts file]
  laws.rs  estimator_laws!: params round trip, fit determinism per key, clone independence, shapes, warm start, describe  [NEW]
```

**Family: linear and additive models**

#### recipes/learn/linear

Linear and generalised linear models. The model is an objective (a `SmoothProblem` over a response family of `probability/dispersion/dispersion` and a
penalty) and the solver is a slot: Cholesky, QR, SVD, `lsqr`, conjugate gradient, L-BFGS, Newton-CG, OWL-QN, coordinate descent,
IRLS, SAG and SAGA, with `solver: auto` choosing by size, conditioning and penalty as scikit-learn does. Every named model (ridge,
lasso, elastic net, logistic, Poisson, gamma, Tweedie, negative binomial) is a configuration of one estimator. Around it: models for
other responses (multinomial, ordinal, zero-inflated, censored), paths and selection, robust and expectile regression, Bayesian
and online fits, correlated errors, and the statistical inference of statsmodels.
- depends on: numeric/linalg/linalg, probability/dispersion/dispersion, math/optimise/{problem, smooth, composite, firstorder}, recipes/learn/estimator, math/stats
- replaces: TS linear (27 files), learn/{pava, pava-options}, the model half of optim/glm (via `optim/glm.ts`), the covariance types of stats/_linear
- laws: `estimator_laws!`; `solver_matrix` rows for logistic regression on separable data and L1 problems; NEW `glm_laws!` (score equations hold at the fit, deviance against scikit-learn and statsmodels in process, every solver reaches the same optimum on a well-posed problem)
- golden paths: 25 (ridge, lasso and elastic-net paths on 1e5 rows by 1e3 columns with each solver), 2 (the logistic objective that EP is compared with)
```
recipes/learn/linear/
  core/  the penalised GLM and its solver slot
    design.rs  features, targets and weights read once; weighted centring; intercept recovery; affine verbs  [2 ts files, 1 merged]
    model.rs  the one penalised GLM estimator: family, link, penalty, solver slot; every named model is a configuration  [1 ts file]
    objective.rs  the GLM objective as a SmoothProblem and the fit through the solver slot  [+1 via optim]
    solver.rs  Solver slot: Auto, Cholesky, Qr, Svd, Lsqr, Cg, Lbfgs, NewtonCg, Irls, OwlQn, CoordinateDescent, Sag, Saga  [2 ts files, 1 merged]
    direct.rs  closed-form fits through linalg: normal equations, ridge path from one SVD, weights and intercept  [1 ts file]
  glm/  responses beyond the Gaussian
    multinomial.rs  multinomial logit (softmax regression), maximum entropy as a log-linear objective  [1 ts file]
    ordinal.rs  cumulative-link models: proportional odds, ordered probit, complementary log-log  [1 ts file]
    zero_inflated.rs  zero-inflated and hurdle count models  [1 ts file]
    censored.rs  Tobit: censored regression with lower and upper limits  [1 ts file]
  sparse/  paths and selection
    lars.rs  least angle regression: the piecewise-linear lasso path, one knot per step  [1 ts file]
    paths.rs  regularisation paths over a penalty grid with warm starts  [1 ts file]
    group.rs  group lasso and structured sparsity  [1 ts file]
    subset.rs  best subset, forward and backward selection by an information criterion  [1 ts file]
  robust/  outliers, heavy tails, asymmetric loss
    robust.rs  Huber M-estimation, Theil-Sen and quantile regression  [1 ts file]
    expectile.rs  expectile regression by asymmetric least squares  [1 ts file]
    errors_in_variables.rs  total least squares and Deming regression  [1 ts file]
  bayes/  Bayesian linear models
    conjugate.rs  conjugate Gaussian prior on the weights, known noise precision, posterior and predictive  [1 ts file]
    evidence.rs  evidence maximisation: MacKay and EM updates of the precisions  [1 ts file]
    ard.rs  automatic relevance determination regression  [1 ts file]
    online.rs  Bayesian online regression, one observation per step  [1 ts file]
  correlated/  models with correlated or grouped errors
    gls.rs  generalised least squares: given covariance, AR(1) errors, GLSAR, heteroscedastic regression  [1 ts file]
    sur.rs  seemingly unrelated regressions  [1 ts file]
    mixed.rs  linear mixed-effects models by REML  [1 ts file]
  inference/  standard errors, tests and diagnostics
    wald.rs  Wald tables: standard errors, t and z statistics, p-values, intervals  [1 ts file]
    covariance.rs  classical, HC0 to HC3 and cluster-robust sandwich covariances  [1 ts file, 1 merged]
    diagnostics.rs  hat matrix, leverage, studentised residuals, Cook, DFFITS, DFBETAS, COVRATIO, VIF, condition indices, Breusch-Pagan, White  [1 ts file]
  online.rs  perceptron family, kernel perceptron, passive-aggressive classifiers and regressors  [1 ts file]
  isotonic.rs  isotonic regression by pool-adjacent-violators, as a Stepper  [2 ts files, 1 merged]
```

#### recipes/learn/gam

Generalised additive models after mgcv: terms and their penalised designs on the spline bases of `numeric/approximation/interp/basis`,
penalised IRLS as a Stepper, smoothing-parameter selection by REML, ML or GCV in an outer iteration, extended families and GAMLSS,
Cox with smooths, and the inference and checking of a fitted model. Neural additive models are in `nn/additive`.
- depends on: recipes/learn/linear, base/numerics/{interp, linalg}, probability/dispersion/dispersion, math/optimise/{problem, smooth}, recipes/learn/estimator
- replaces: TS gam (16 of 17 files; neural.ts goes to nn/additive)
- laws: `estimator_laws!`; NEW `gam_laws!` (a penalised fit equals the unpenalised one at lambda 0; effective degrees of freedom between rank bounds; REML gradient against finite differences), compared in process with statsmodels and pyGAM behaviour
- golden paths: 30 (a REML fit of five smooths on 1e4 rows)
```
recipes/learn/gam/
  terms/  what a smooth model is made of
    terms.rs  smooth, tensor-product, linear, factor and random-effect terms and their penalised design  [1 ts file]
    shape.rs  shape constraints on a smooth as linear inequalities: monotone, convex, bounded  [1 ts file]
  fit/  fitting
    penalised.rs  penalty assembly and penalised weighted least squares  [1 ts file]
    pirls.rs  penalised iteratively reweighted least squares as a Stepper  [1 ts file]
    outer.rs  outer iteration for smoothing parameters: REML, ML, GCV, by Newton  [1 ts file]
    backfitting.rs  backfitting for additive models  [1 ts file]
    profile.rs  family parameters fitted with the smooths: negative binomial theta, Tweedie power  [1 ts file]
    estimator.rs  gam, gam classifier and gam regressor estimators  [1 ts file]
  family/  responses beyond the exponential family
    extended_model.rs  extended families: log-likelihood with derivatives in several linear predictors, Hessian  [1 ts file]
    extended_fit.rs  inner fit, algorithm, prediction and term tests of extended models  [1 ts file]
    gamlss.rs  every distribution parameter an additive predictor with its own smooths  [1 ts file]
    cox.rs  Cox proportional hazards with smooth terms  [1 ts file]
  infer/  inference and checking
    inference.rs  summary table, effective degrees of freedom, term tests from the Bayesian covariance  [1 ts file]
    posterior.rs  coefficient posterior sampling beyond the Gaussian approximation  [1 ts file]
    derivatives.rs  partial effects, derivatives and differences of smooths with standard errors  [1 ts file]
    diagnostics.rs  residuals, QQ data, concurvity, Cook's distance  [1 ts file]
    selection.rs  AIC and BIC with effective degrees of freedom, model comparison  [1 ts file]
```

**Family: kernel machines (one kernel owner)**

#### recipes/learn/kernel

Kernel functions with their hyperparameters as data, kernel algebra, Gram and cross-Gram builders on one pairwise-distance path,
the scikit-learn kernel names, explicit feature maps (random Fourier, Nystroem, sketches) and kernel-matrix statistics. The one
owner: SVMs, kernel methods, Gaussian processes, the inference atoms and the tuning surrogate all call it. Gram gradients are
derivatives through the tape, not hand-written per kernel.
- depends on: base/numerics/{geometry (pairwise), linalg}, numeric/diff/ad, numeric/array/tensor
- replaces: TS kernels (9 files), the rbfGram and squared-distance copies of learn/_shared (X12)
- laws: NEW `kernel_laws!` (Gram symmetric and positive semi-definite where claimed, closure of the algebra, hyperparameter gradient against finite differences, a feature map's inner product converges to the kernel), compared in process with scikit-learn's `pairwise_kernels`
- golden paths: 1 (the RBF plus periodic Gram of the GP), 7 (SMO kernel rows)
- layer: LOW (imported by probprog atoms and models, the variational suite and tune/surrogate): ranked before infer
```
recipes/learn/kernel/
  contract.rs  the Kernel trait: hyperparameters as data with constraints, PSD flag, Gram, cross-Gram, Gram gradient  [1 ts file]
  algebra.rs  sum, product, scale and power of kernels, on_dimensions, ARD, fixed hyperparameters  [1 ts file]
  gram.rs  Gram builders on pairwise distances: fused squared distance as a differentiable primitive, guarded elementwise functions  [3 ts files, 2 merged]
  named.rs  scikit-learn kernel names with gamma, degree, coef0: rbf, linear, poly, sigmoid, laplacian, cosine  [1 ts file]
  family/  the kernel functions
    stationary.rs  RBF, Matern, rational quadratic, gamma-exponential, Laplacian, periodic, spectral mixture  [1 ts file]
    dot_product.rs  linear, polynomial, sigmoid, cosine similarity, arc-cosine, neural tangent and empirical NTK kernels  [1 ts file]
    structured.rs  white noise, constant, chi-square, histogram intersection, string, set, Jaccard, diffusion and graph kernels  [1 ts file]
  expansion/  explicit feature maps that approximate a kernel
    fourier.rs  random Fourier and orthogonal random features  [1 ts file]
    nystrom.rs  Nystroem map over landmarks, approximate Gram, approximation error  [1 ts file]
    sketch.rs  tensor sketch, polynomial count sketch, additive and skewed chi-square samplers  [1 ts file]
  statistics.rs  feature-space centring, kernel and target alignment, HSIC, MMD, effective dimension, pairwise kernel metrics  [1 ts file]
```

#### recipes/learn/kernel_methods

Regularised learning in a feature space through a Gram matrix: kernel ridge in the dual and over explicit features, kernel
selection by evidence, leave-one-out and GCV, kernel quantile and expectile regression, kernel logistic regression and LS-SVM,
kernel CCA and PLS, multiple kernel learning, mean embeddings with MMD, kernel Bayes and Stein discrepancies, and online kernel
learners. Each estimator keeps the closed form as one more way to reach the same optimum as the solver.
- depends on: recipes/learn/kernel, numeric/linalg/linalg, math/optimise/{problem, smooth}, recipes/learn/estimator, math/stats
- replaces: TS kernel-methods (13 files), the kernel perceptron of linear/online
- laws: `estimator_laws!`; closed form equals solver optimum; NEW `online_laws!` (a budgeted learner never exceeds its budget; KRLS equals batch ridge when the dictionary is complete)
- golden paths: 1 (kernel ridge shares the Cholesky path)
```
recipes/learn/kernel_methods/
  ridge/  regularised least squares in a feature space
    kernel_ridge.rs  kernel ridge regression: the closed-form dual solve and the same optimum by a solver  [1 ts file]
    feature_ridge.rs  ridge in a Nystroem or random Fourier feature space, solved in the primal  [1 ts file]
    selection.rs  kernel and ridge choice by log evidence, leave-one-out and GCV as differentiable functions  [1 ts file]
    quantile.rs  kernel expectile and quantile regression  [1 ts file]
  classify.rs  kernel logistic regression, import vector machine, LS-SVM, kernel ridge classifier  [1 ts file]
  slot.rs  the solver slot of the smooth-objective estimators, the closed form as one more option; shared classification setup  [2 ts files, 1 merged]
  multivariate.rs  regularised kernel CCA and kernel PLS  [1 ts file]
  multiple.rs  multiple kernel learning: a convex combination chosen from the data  [1 ts file]
  embedding.rs  mean embeddings, MMD witness, conditional embeddings, kernel Bayes rule, kernel Stein discrepancy  [1 ts file]
  online/  one observation per step
    krls.rs  kernel recursive least squares (ALD or coherence test) and NORMA  [1 ts file]
    budgeted.rs  KLMS, quantised KLMS, kernel perceptron and passive-aggressive with a budget on the expansion  [2 ts files]
```

#### recipes/learn/svm

Support vector machines on the SMO solver of `engines/optimise/constrained/dual`: C-SVC, nu-SVC, SVR, nu-SVR, one-class and SVDD as six duals over one interface, probabilities from pairwise coupling, the liblinear primal models (LinearSVC, LinearSVR with squared-hinge and epsilon-insensitive losses on the solver slot), and the squared-loss variants with a smooth primal.
- depends on: recipes/learn/kernel, math/optimise/{constrained, problem, smooth}, recipes/learn/estimator, numeric/linalg/linalg
- replaces: TS svm (9 files)
- laws: `estimator_laws!`; `kkt_laws` (KKT residuals at the answer), decision values against libsvm and liblinear in process
- golden paths: 7 (an RBF SVM with SMO on 1e4 samples)
```
recipes/learn/svm/
  dual.rs  the six SVM duals as one interface over the SMO states: C-SVC, nu-SVC, SVR, nu-SVR, one-class, SVDD  [1 ts file]
  classifier.rs  SVC and NuSVC: kernel expansion, one-vs-one pairs, decision values  [1 ts file]
  regressor.rs  SVR and NuSVR: the epsilon-insensitive tube  [1 ts file]
  one_class.rs  one-class SVM and SVDD for novelty detection  [1 ts file]
  probability.rs  Platt scaling of pair margins and pairwise coupling into class probabilities  [1 ts file]
  linear/  liblinear's models in the primal
    problem.rs  LinearSVC and LinearSVR primal problems, losses, penalties and solver slots  [1 ts file]
    estimator.rs  LinearSVC and LinearSVR estimators  [1 ts file]
  squared/  squared-loss variants with a smooth primal
    hinge.rs  squared-hinge classifier: smooth primal, SMO dual, solver slot  [1 ts file]
    slack.rs  squared epsilon-insensitive regressor and squared-slack SVDD  [1 ts file]
```

#### recipes/learn/gp

Gaussian processes: exact regression and classification, the log marginal likelihood differentiated through `cholesky`, `solve` and
`logdet`, hyperparameter search by a bounded quasi-Newton solver, Laplace and EP for non-Gaussian likelihoods (EP is a
configuration of the one EP of `engines/infer/message`, not a fourth copy), sparse and variational approximations, the relevance
vector machine, and the stochastic variational GP. Structured matrices (Toeplitz, Kronecker, low-rank plus diagonal) give the
cheap solves.
- depends on: recipes/learn/kernel, numeric/linalg/linalg, numeric/diff/ad, math/optimise/{problem, constrained}, engines/infer/message, recipes/learn/estimator
- replaces: TS gp (12 files)
- laws: `estimator_laws!`; NEW `gp_laws!` (marginal-likelihood gradient against finite differences, posterior equals the dense formula, sparse bounds are lower bounds, SVGP ELBO is a lower bound of the exact evidence)
- golden paths: 1 (RBF plus periodic, n = 1,000 to 5,000, L-BFGS), 4 (SVGP with Adam)
```
recipes/learn/gp/
  likelihood.rs  exact log marginal likelihood and its gradient in the log hyperparameters  [1 ts file]
  search.rs  hyperparameter search: bounded L-BFGS on a differentiable objective of a flat parameter vector  [1 ts file]
  regression.rs  GaussianProcessRegressor over any kernel, structured solves, posterior sampling  [1 ts file]
  classification.rs  GaussianProcessClassifier: binary and one-vs-rest, Laplace or EP  [1 ts file]
  approximate.rs  Laplace and expectation-propagation posteriors of a latent GP under a non-Gaussian likelihood  [1 ts file]
  sparse.rs  inducing-point regression: SoR, DTC, FITC, variational free energy  [1 ts file]
  rvm.rs  relevance vector machine: sparse Bayesian regression over kernel bases  [1 ts file]
  view.rs  the posterior over a grid along the first feature: the probe every GP estimator offers  [1 ts file]
  svgp/  stochastic variational GP
    bound.rs  the SVGP evidence lower bound as a differentiable function, optimal q  [1 ts file]
    likelihood.rs  SVGP likelihood table: Gaussian closed form, quadrature for the rest  [1 ts file]
    fit.rs  SVGP as an algorithm and an estimator: minibatches, whitening, natural or Adam updates  [1 ts file]
    vi_fit.rs  SVGP as a row of the variational suite: a fitter for a target that carries the data  [1 ts file]
```

**Family: trees, rules and neighbours**

#### recipes/learn/tree

Decision trees, forests and boosting on one split search and one set of impurities (exact and histogram-based): CART as a Stepper, the classic growers, pruning, Hoeffding trees for streams, Bayesian trees (a prior over structures, exact enumeration and Metropolis-Hastings), averaging ensembles (bagging, random forests, extra trees), gradient, histogram and cyclic boosting, AdaBoost, stacking and voting. The isolation forest is in `anomaly`.
- depends on: recipes/learn/estimator, numeric/array/matrix, numeric/random/rand, math/stats (binning), math/information (entropy), workbench/{evaluate/validate (stacking's cross-fitting), data/prepare (resampling)}
- replaces: TS trees (16 files), ensembles (12 files)
- laws: `estimator_laws!`; NEW `tree_laws!` (a fitted tree reproduces its training partition; importances sum to one; the histogram search equals the exact search on binned data; bit-identical on 1 and 16 threads), compared in process with scikit-learn's trees, forests and boosting
- golden paths: 6 (a random forest on 1e5 rows by 50 columns, 100 trees; trees are the parallel unit)
```
recipes/learn/tree/
  core/  what every tree learner shares
    criteria.rs  impurities and criteria: Gini and entropy for classification, squared error and Friedman improvement for regression; node values  [1 ts file]
    split.rs  split search over features and thresholds, exact and histogram-based: the one search for trees, forests and boosting  [1 ts file]
    tree.rs  a fitted tree as arrays in scikit-learn's tree_ layout: apply, decision path, importances  [1 ts file]
    binning.rs  features binned once for histogram methods; the cyclic booster's binning and loss  [2 ts files, 1 merged]
  grow/  single trees
    grow.rs  CART as a Stepper: one node per step, depth-first or best-first  [1 ts file]
    prune.rs  cost-complexity, reduced-error and pessimistic pruning  [1 ts file]
    estimator.rs  decision tree classifier and regressor, extra tree  [1 ts file]
    classic.rs  ID3, C4.5 and relatives: multiway splits on categorical features, pessimistic pruning  [1 ts file]
    hoeffding.rs  the Hoeffding tree: a tree learnt from a stream, one example per step  [1 ts file]
  bayes/  Bayesian trees
    space.rs  the space of trees over a finite set of candidate rules, cheap prior and exact evidence  [1 ts file]
    prior.rs  the Chipman-George-McCulloch prior over structures  [1 ts file]
    leaf.rs  conjugate leaf models: Normal-Gamma and Dirichlet  [1 ts file]
    tree.rs  the tree structure and the data-only operations on it  [1 ts file]
    search.rs  split search over every feature and threshold at once  [1 ts file]
    grow.rs  the myopic Bayesian tree: split by largest posterior odds  [1 ts file]
    sampler.rs  Metropolis-Hastings over structures: grow, prune, change, swap  [1 ts file]
    enumerate.rs  the exact posterior over small trees by enumeration  [1 ts file]
    stream.rs  the streaming Bayesian tree: conjugate statistics updated by addition  [1 ts file]
  forest/  averaging ensembles
    averaging.rs  the core of bagging, random forests and extra trees: one member per step on a bootstrap  [1 ts file]
    bagging.rs  bagging classifier and regressor over any estimator  [1 ts file]
    forest.rs  random forests, extremely randomised trees, random trees embedding  [1 ts file]
    balanced.rs  balanced bagging, balanced random forest, EasyEnsemble and RUSBoost (imbalanced-learn)  [1 ts file]
  boost/  boosting
    boosting.rs  shared machinery: the boosting algorithm adding one stage per step, stage growers, exact or histogram trees  [1 ts file]
    loss.rs  boosting losses with gradients and hessians (shared scalar kernels with numeric/functional/loss)  [1 ts file]
    gradient.rs  gradient boosting regressor and classifier  [1 ts file]
    histogram.rs  histogram gradient boosting after LightGBM  [1 ts file]
    adaboost.rs  AdaBoost classifier and regressor over stumps or trees  [1 ts file]
    cyclic.rs  cyclic boosting for explainable boosting machines  [1 ts file]
  stacking.rs  voting and stacking over base estimators, one fit per step  [1 ts file]
  stages.rs  scores of a running sum of members, class alignment, the staged-ensemble projection  [1 ts file]
```

#### recipes/learn/rules

Rule learning and pattern mining: the rule representation, sequential covering (CN2, PRISM), RIPPER, rule lists over mined antecedents, OneR, frequent itemsets (Apriori, FP-growth, Eclat), association rules, sequential patterns (PrefixSpan, GSP) and subgroup discovery.
- depends on: recipes/learn/estimator, math/stats (binning), math/information, decide/search (refinement operators; Notes a5)
- replaces: TS rules (7 files), patterns (4 files)
- laws: `estimator_laws!`; NEW `mining_laws!` (every miner returns the same itemsets as brute force on small data; support is anti-monotone), compared in process with mlxtend
- golden paths: none directly
```
recipes/learn/rules/
  rule.rs  literal, rule, rule set: a conjunction of tests with the class counts of the rows it covers  [1 ts file]
  table.rs  the training table the rule learners search and its pool of candidate literals  [1 ts file]
  view.rs  the model/rules view and typed events every rule learner returns  [1 ts file]
  learn/  rule learners
    covering.rs  sequential covering: CN2 and PRISM  [2 ts files]
    ripper.rs  RIPPER and IREP  [1 ts file]
    lists.rs  rule lists over pre-mined antecedents: CORELS-style optimal lists and Bayesian rule lists  [1 ts file]
    sets.rs  OneR, decision tables and rule sets read off trees  [1 ts file]
  mining/  pattern mining
    itemsets.rs  frequent itemsets: Apriori, FP-growth, Eclat  [1 ts file]
    association.rs  association rules and their interestingness measures  [1 ts file]
    sequences.rs  sequential patterns: PrefixSpan and GSP  [1 ts file]
    subgroups.rs  subgroup discovery: conditions on columns ranked by a quality function; beam and refinement search  [1 ts file]
```

#### recipes/learn/neighbours

Nearest-neighbour learners over the spatial indexes of `numeric/geometry/geometry/spatial`: k-nearest and radius classifiers and regressors, nearest centroid and shrunken centroids, and metric learning (NCA, LMNN) as objectives on a solver slot.
- depends on: numeric/geometry/geometry (pairwise, spatial), math/optimise/{problem, smooth}, recipes/learn/estimator
- replaces: TS learn/{neighbours, metric-learning}
- laws: `estimator_laws!`; the kd-tree and ball-tree answers equal brute force
- golden paths: none directly (kNN search is the shared hot path of manifold and anomaly)
```
recipes/learn/neighbours/
  knn.rs  k-nearest classifier and regressor: uniform or distance weights, any metric, brute force, KD or ball tree  [1 ts file]
  radius.rs  radius-neighbours classifier and regressor with outlier labels  [1 ts file]
  centroid.rs  nearest centroid and shrunken centroids with their path  [1 ts file]
  metric/  learning the metric for neighbour search
    nca.rs  neighbourhood components analysis: value and gradient, solver slot  [1 ts file]
    lmnn.rs  large-margin nearest neighbour  [1 ts file]
```

#### recipes/learn/generative

Models of the data first and the label second: finite mixtures fitted by one EM (Gaussian, Bayesian Gaussian by variational inference, mixtures of experts), naive Bayes in five variants plus tree-augmented and AODE, and discriminant analysis. **One EM**: the driver (restarts, acceleration, convergence on the bound) is `engines/infer/point/em.rs`; the models here implement its `EmModel` trait through `em.rs`; HMM Baum-Welch, probabilistic PCA and factor analysis use the same driver.
- depends on: engines/infer/point (EM), methods/learn/{estimator, cluster (k-means initialisation), covariance}, probability/dist/dist, numeric/linalg/linalg
- replaces: TS mixture (4 files), learn/{naive-bayes, discriminant}
- laws: `estimator_laws!`; NEW `em_laws!` (the bound never decreases; responsibilities sum to one; agreement with scikit-learn's mixture on shared starts)
- golden paths: 9 (k-means and a Gaussian mixture on 1e5 rows)
```
recipes/learn/generative/
  em.rs  EmModel: e-step, m-step, bound and restarts over the one EM driver of engines/infer/point  [NEW]
  mixture/  finite mixtures
    gaussian.rs  Gaussian mixture by EM: four covariance types, k-means or random start, n_init  [1 ts file]
    variational.rs  Bayesian Gaussian mixture: Dirichlet and stick-breaking priors by variational inference  [1 ts file]
    experts.rs  mixture of linear experts: softmax gating, EM  [1 ts file]
    estimator.rs  GaussianMixture and BayesianGaussianMixture estimators  [1 ts file]
  classify/  classifiers from class-conditional densities
    naive_bayes.rs  Gaussian, multinomial, Bernoulli, categorical and complement naive Bayes; weighted partial fit  [1 ts file]
    bayes_net.rs  tree-augmented naive Bayes and AODE  [1 ts file]
    discriminant.rs  LDA and QDA with shrunk covariances; kernel Fisher discriminant  [1 ts file]
```

**Family: unsupervised structure**

#### recipes/learn/cluster

Clustering: centre and medoid partitions (Lloyd, mini-batch, Elkan, bisecting, kernel k-means, k-medoids, fuzzy c-means, constrained), density-based (DBSCAN, OPTICS, HDBSCAN, mean shift), graph-based (spectral, affinity propagation), agglomerative, biclustering, and the gap statistic. Cluster-quality indices are `workbench/evaluate/metrics`.
- depends on: methods/learn/{estimator, neighbours}, numeric/geometry/geometry, structures/graph/structure (spanning trees, Laplacians), engines/optimise/problem, numeric/random/rand
- replaces: TS cluster (16 files)
- laws: `estimator_laws!`; NEW `cluster_laws!` (labels partition the rows; inertia non-increasing per Lloyd step; Elkan equals Lloyd; single linkage equals the minimum spanning tree cut), compared in process with scikit-learn and scipy
- golden paths: 9 (k-means on 1e5 rows)
```
recipes/learn/cluster/
  partition/  centre- and medoid-based partitions
    kmeans.rs  Lloyd's and mini-batch k-means, k-means++ seeding, n_init restarts  [1 ts file]
    variants.rs  Elkan accelerated k-means, bisecting k-means, kernel k-means  [1 ts file]
    medoids.rs  k-medoids: PAM build and swap  [1 ts file]
    fuzzy.rs  fuzzy c-means with soft memberships  [1 ts file]
    constrained.rs  COP-k-means and pairwise-constrained clustering  [1 ts file]
  density/  clusters as dense regions
    dbscan.rs  DBSCAN, one cluster per step  [1 ts file]
    optics.rs  OPTICS reachability ordering and cluster extraction  [1 ts file]
    hdbscan.rs  HDBSCAN: mutual reachability tree, condensed tree, excess-of-mass or leaf selection  [2 ts files, 1 merged]
    mean_shift.rs  mean shift with estimated bandwidth  [1 ts file]
  graph/  clusters from affinities
    spectral.rs  spectral clustering: affinity graph, Laplacian eigenvectors, k-means on the embedding  [1 ts file]
    exemplar.rs  affinity propagation by damped message passing  [1 ts file]
  bicluster/  rows and columns together
    algorithms.rs  spectral co-clustering and spectral biclustering  [1 ts file]
    normalise.rs  scaling, bistochastic and log normalisations before the SVD  [1 ts file]
    score.rs  the consensus score between sets of biclusters  [1 ts file]
    estimator.rs  SpectralCoclustering and SpectralBiclustering estimators  [1 ts file]
  hierarchical.rs  agglomerative clustering: Lance-Williams linkages, single-linkage tree, dendrogram, cophenetic measures; BIRCH  [1 ts file]
  validity.rs  choosing the number of clusters: the gap statistic and reference-data comparisons  [1 ts file]
```

#### recipes/learn/anomaly

Outlier detection: the shared verbs and exposition (score, decision function, predict as -1 and 1), thresholds (contamination, quantile, peaks over threshold, Tukey fences, robust z-score), score normalisation and combination for ensembles of detectors, the isolation forest and its extended form, and neighbour-based detectors. The elliptic envelope is in `covariance/estimate/robust.rs` and the one-class SVM in `svm`; both are listed here for discovery only.
- depends on: methods/learn/{estimator, neighbours}, math/stats (quantile, tail fit), numeric/random/rand
- replaces: TS anomaly (3 files)
- laws: `estimator_laws!`; contamination equals the flagged fraction; scores monotone in a planted outlier's distance
- golden paths: none directly
```
recipes/learn/anomaly/
  detector.rs  outlier verbs: score_samples, decision_function, predict (-1, 1) and the exposition every detector returns  [1 ts file]
  threshold.rs  thresholds: contamination, quantile, peaks over threshold, Tukey fences, robust z-score  [1 ts file]
  combine.rs  score normalisation (z-score, min-max, rank, unification) and combination (average, maximum, AOM, MOA)  [1 ts file]
  isolation.rs  isolation forest and extended isolation forest  [1 ts file]
  local.rs  local outlier factor, connectivity outlier factor and k-nearest-neighbour distance detectors  [1 ts file]
```

#### recipes/learn/decomposition

Matrix factorisation and dictionary methods: PCA (full, randomised, truncated), probabilistic PCA and factor analysis, FastICA, kernel PCA, random projections, rank regression, PLS and CCA, non-negative factorisation (full and mini-batch), matrix completion, latent Dirichlet allocation, sparse coding, and batch, online and convolutional dictionary learning. Matrix completion, K-SVD, MOD and convolutional sparse coding came from `numerics` and `optim` as learners.
- depends on: base/numerics/{linalg, sparse}, math/optimise/{composite (pursuit), problem}, methods/learn/{estimator, kernel}, math/stats, numeric/random/rand
- replaces: TS decomposition (16 files), numerics/linalg/completion, optim/{dictionary, convolutional-sparse} (via maps of other agents), the kernel PCA of kernels/matrices
- laws: `estimator_laws!`; NEW `decomposition_laws!` (orthonormal components, explained variance sums, reconstruction error non-increasing, NMF stays non-negative), compared in process with scikit-learn
- golden paths: 27 (randomised PCA on 1e5 rows by 500 columns)
```
recipes/learn/decomposition/
  linear/  linear projections and factor models
    pca.rs  PCA by full or randomised SVD, whitening, incremental PCA, sparse PCA, likelihood  [1 ts file]
    truncated_svd.rs  truncated SVD and latent semantic analysis on term matrices  [1 ts file]
    probabilistic.rs  probabilistic PCA and factor analysis  [1 ts file]
    ica.rs  FastICA: whitening, fixed-point unmixing  [1 ts file]
    kernel_pca.rs  kernel PCA over a Gram matrix  [1 ts file]
    random_projection.rs  Gaussian and sparse random projections  [1 ts file]
    rank_regression.rs  principal-component regression and reduced-rank regression as closed forms  [1 ts file]
    cross.rs  PLS regression and canonical, PLS-SVD, CCA  [1 ts file]
  factor/  non-negative and count factorisations
    nmf.rs  non-negative matrix factorisation: multiplicative and coordinate descent  [1 ts file]
    minibatch_nmf.rs  online NMF over minibatches  [1 ts file]
    completion.rs  matrix completion: ALS, SGD, soft-impute  [+1 via numerics]
    lda.rs  latent Dirichlet allocation by variational Bayes  [1 ts file]
  sparse_coding/  dictionaries and sparse codes
    coder.rs  sparse coding over a fixed dictionary: OMP, lasso, threshold  [1 ts file]
    dictionary.rs  dictionary learning: alternating atoms and codes; K-SVD, MOD  [1 ts file; +1 via optim]
    online.rs  online dictionary learning over minibatches  [1 ts file]
    convolutional.rs  convolutional sparse coding and dictionary learning  [+1 via optim]
    shared.rs  coding signals over a dictionary, the objective and its sparsity measures  [1 ts file]
```

#### recipes/learn/manifold

Nonlinear embeddings and layouts: Isomap, locally linear embedding, spectral embedding, multidimensional scaling (SMACOF), t-SNE (exact and Barnes-Hut), UMAP, PaCMAP, TriMap, self-organising maps, and the quality measures of an embedding and of a learned representation (trustworthiness, co-ranking, alignment, uniformity, CKA).
- depends on: methods/learn/{estimator, neighbours}, base/numerics/{geometry, linalg, sparse}, structures/graph/structure, engines/optimise/firstorder, numeric/random/rand
- replaces: TS manifold (10 of 12 files; `_support` merges into the estimator kinds and `_planted` is dropped), learn/representation
- laws: `estimator_laws!`; NEW `embedding_laws!` (an exact distance-preserving map is recovered by MDS; trustworthiness 1 for the identity), compared in process with scikit-learn
- golden paths: 26 (t-SNE and UMAP on 1e4 points)
```
recipes/learn/manifold/
  classic/  embeddings from distances and graphs
    isomap.rs  Isomap: geodesic distances through the neighbour graph  [1 ts file]
    lle.rs  locally linear embedding  [1 ts file]
    spectral.rs  Laplacian eigenmaps and spectral embedding  [1 ts file]
    mds.rs  classical and SMACOF multidimensional scaling  [1 ts file]
  layout/  stochastic-gradient layouts
    tsne.rs  t-SNE: perplexity calibration, exact and Barnes-Hut gradients  [1 ts file]
    umap.rs  UMAP: fuzzy neighbour graph, curve fitting, layout by SGD  [1 ts file]
    pacmap.rs  PaCMAP from three kinds of pairs  [1 ts file]
    trimap.rs  TriMap from triplets  [1 ts file]
  som.rs  the self-organising map  [1 ts file]
  quality/  how well an embedding preserves its data
    embedding.rs  trustworthiness, continuity, neighbourhood preservation, the co-ranking matrix  [1 ts file]
    representation.rs  alignment, uniformity, effective rank and CKA of learned representations  [1 ts file]
```

#### recipes/learn/covariance

Covariance and precision estimation: empirical, shrunk (Ledoit-Wolf, OAS, other targets, nonlinear shrinkage), robust (FastMCD), nearest valid matrices, random-matrix tools, selection by held-out likelihood; and the sparse Gaussian graph (graphical lasso, adaptive lasso, neighbourhood selection, nonparanormal, penalty choice, recovery scores). The shrinkage numerics are shared with `probability/stats/estimate/covariance`.
- depends on: probability/stats/estimate, numeric/linalg/linalg, engines/optimise/composite, recipes/learn/estimator
- replaces: TS covariance (13 of 14 files)
- laws: `estimator_laws!`; NEW `covariance_laws!` (estimates symmetric positive semi-definite; glasso solution satisfies its KKT conditions), compared in process with scikit-learn
- golden paths: none directly
```
recipes/learn/covariance/
  estimate/  covariance and correlation estimators
    shrunk.rs  empirical, fixed-shrinkage, Ledoit-Wolf and OAS estimators with fit, score and precision  [1 ts file]
    targets.rs  shrinkage towards non-identity targets with closed-form intensity  [1 ts file]
    nonlinear.rs  analytical nonlinear (quadratic-inverse) shrinkage of the eigenvalues  [1 ts file]
    robust.rs  FastMCD minimum covariance determinant and the elliptic envelope  [1 ts file]
    nearest.rs  nearest valid covariance and correlation matrix: Higham, PSD projections  [1 ts file]
    spectral.rs  random-matrix tools: Marchenko-Pastur edge, noise variance, eigenvalue denoising  [1 ts file]
    select.rs  choosing an estimator by held-out Gaussian log likelihood  [1 ts file]
  graphical/  sparse precision matrices and Gaussian graphs
    glasso.rs  the graphical lasso: L1-penalised Gaussian likelihood, block coordinate descent  [1 ts file]
    adaptive.rs  the adaptive graphical lasso  [1 ts file]
    neighbourhood.rs  neighbourhood selection: a lasso of each variable on the others  [1 ts file]
    rank.rs  the nonparanormal: rank-based Gaussian copula input  [1 ts file]
    selection.rs  the penalty path and its choice by criteria and stability  [1 ts file]
    evaluation.rs  graphs from precision matrices and recovery scores  [1 ts file]
```

#### recipes/learn/embedding

Learned vector representations of discrete things: word2vec (skip-gram and CBOW, negative sampling or hierarchical softmax), GloVe, the closed-form PPMI plus SVD route, knowledge-graph embeddings, and their evaluation. Objectives on a solver slot (they use no network modules).
- depends on: recipes/perception/text (co-occurrence, vocabularies), math/optimise/{problem, firstorder}, numeric/random/rand, math/stats
- replaces: TS embedding (5 files)
- laws: `estimator_laws!`; the analogy and similarity scores of a planted embedding are recovered
- golden paths: none directly
```
recipes/learn/embedding/
  word2vec.rs  word2vec: skip-gram and CBOW, negative sampling and hierarchical softmax, fastText buckets  [1 ts file]
  glove.rs  GloVe: weighted least squares on log co-occurrence counts  [1 ts file]
  count_based.rs  the closed-form route: shifted positive PMI and truncated SVD  [1 ts file]
  knowledge_graph.rs  knowledge-graph embeddings: TransE and relatives, scoring and negative sampling  [1 ts file]
  evaluation.rs  analogy tests and similarity correlations for word vectors  [1 ts file]
```

**Family: survival, structured prediction and rating**

#### recipes/learn/survival

Time-to-event analysis: right-censored data, Kaplan-Meier, log-rank tests, Cox proportional hazards by partial likelihood, accelerated failure time models, the concordance index and censoring-adjusted prediction scores.
- depends on: probability/dist/dist, math/optimise/{problem, smooth}, numeric/linalg/linalg, recipes/learn/estimator, math/stats
- replaces: TS survival (7 of 8 files)
- laws: `estimator_laws!`; Cox score equations hold at the fit; Kaplan-Meier equals the empirical survival without censoring, compared in process with lifelines behaviour
- golden paths: 32 (Cox on 1e5 rows with ties)
```
recipes/learn/survival/
  data.rs  right-censored observations validated once and read as typed arrays  [1 ts file]
  kaplan_meier.rs  Kaplan-Meier and Nelson-Aalen with Greenwood variance and intervals  [1 ts file]
  log_rank.rs  the log-rank family of tests between survival curves  [1 ts file]
  cox.rs  Cox proportional hazards by partial likelihood: tie methods, baseline hazard, Schoenfeld and martingale residuals  [1 ts file]
  aft.rs  accelerated failure time models  [1 ts file]
  concordance.rs  Harrell's concordance index  [1 ts file]
  prediction.rs  Brier and integrated Brier scores and time-dependent AUC with censoring weights  [1 ts file]
```

#### recipes/learn/structured

Conditional random fields and structured prediction, as the infer agent placed them (23 files of `pgm/structured`, the paths are theirs): a CRF is a log-linear model over a structure, so its negative log-likelihood is the log partition (from `engines/infer/exact`) minus the feature score and its gradient is the difference of empirical and expected feature counts: a `SmoothProblem`, with OWL-QN for L1 and minibatches for the stochastic case. Chain, semi-Markov, latent, MEMM and neural CRFs, graph CRFs with pseudo-likelihood, structured SVM, constrained and n-best decoding. None of its files is mine; I list the modules so the crate is complete.
- depends on: engines/infer/exact (chain, junction tree), probability/dispersion/dispersion (log-linear), math/optimise/{problem, composite, firstorder}, recipes/learn/estimator
- replaces: TS pgm/structured (23 files; mapped by the infer agent)
- laws: `estimator_laws!`; the gradient of log Z equals the expected counts (against finite differences); the chain CRF equals the graph CRF on a chain
- golden paths: 12 (a CRF with OWL-QN on a chain of 1e4 positions)
```
recipes/learn/structured/
  oracle.rs  the StructuredOracle contract: log partition, expected feature counts, decoding  [+1 via pgm]
  objective.rs  penalised conditional log-likelihood over an oracle as a SmoothProblem  [+1 via pgm]
  solvers.rs  the solver slot over a StructuredProblem: L-BFGS, OWL-QN, SGD  [+1 via pgm]
  structured_svm.rs  structured SVM by cutting planes and subgradient  [+1 via pgm]
  chain/  CRFs over sequences
    crf.rs  the linear-chain CRF model  [+1 via pgm]
    crf_estimator.rs  the CRF estimator  [+1 via pgm]
    training.rs  CRF training: gradients, regularisation, minibatches  [+1 via pgm]
    decoding.rs  Viterbi, constrained and n-best decoding  [+1 via pgm]
    features.rs  feature functions and templates for sequences  [+1 via pgm]
    oracle.rs  the chain oracle over engines/infer/exact/chain  [+1 via pgm]
    compiled.rs  compiled chain models for fast scoring  [+1 via pgm]
    latent_crf.rs  latent-variable CRF  [+1 via pgm]
    memm.rs  maximum-entropy Markov model  [+1 via pgm]
    neural_crf.rs  the CRF layer of a neural tagger  [+1 via pgm]
    semi_markov_crf.rs  semi-Markov CRF  [+1 via pgm]
    sequence_tagger.rs  BiLSTM-CRF tagger (may belong to nn/arch)  [+1 via pgm]
  graph/  CRFs over general graphs
    crf.rs  the graph CRF model  [+1 via pgm]
    crf_estimator.rs  the graph CRF estimator  [+1 via pgm]
    features.rs  graph feature functions  [+1 via pgm]
    general_oracle.rs  oracle over arbitrary graphs through exact inference  [+1 via pgm]
    oracle.rs  expected feature counts from exact/chain and junction tree (gradient of log Z)  [+1 via pgm]
    pseudo_likelihood.rs  pseudo-likelihood training  [+1 via pgm]
    structures.rs  trees, grids and skip chains  [+1 via pgm]
```

#### recipes/learn/rating

Latent strengths from comparisons, matches and clicks: Plackett-Luce and Bradley-Terry choice models and item response theory (objectives on a solver slot), Elo, Glicko and Glicko-2 (online filters), and click models (position-based, cascade, dynamic Bayesian network) fitted by EM. TrueSkill is EP on a model and sits in `workbench/suites/models/hierarchical/ranking.rs`.
- depends on: math/optimise/{problem, smooth}, probability/dispersion/dispersion, methods/learn/{estimator, generative}, engines/infer/point (EM)
- replaces: TS learn/click-models; pgm/{choice-models, irt, ratings} (3 files; mapped by the infer agent)
- laws: `estimator_laws!`; the fitted strengths of a planted tournament are recovered; ratings are shift-invariant
- golden paths: none directly
```
recipes/learn/rating/
  choice.rs  Plackett-Luce and Bradley-Terry choice models as estimators on a SmoothProblem  [+1 via pgm]
  irt.rs  item response theory: Rasch, 2PL, 3PL as an estimator on a SmoothProblem  [+1 via pgm]
  elo_glicko.rs  Elo, Glicko and Glicko-2: online rating filters  [+1 via pgm]
  click.rs  click models: position-based, cascade, dynamic Bayesian network  [1 ts file]
```

**Family: learning under constraints on data and trust**

#### recipes/learn/weak

Learning when labels, samples or distributions are imperfect: semi-supervised learners (self-, co- and tri-training, label propagation, Laplacian RLS, S3VM), weak and noisy labels (labelling functions, Dawid-Skene, the label model, confident learning, loss correction, positive-unlabelled, label proportions, multiple instances), active learning (query strategies, batch and stream), coresets, and dataset shift (density ratios, label shift, drift detectors).
- depends on: methods/learn/{estimator, kernel_methods (KLIEP, uLSIF), linear, neighbours}, structures/graph/structure, engines/optimise/problem, math/stats
- replaces: TS learn/{semi-supervised, weak-supervision, noisy-labels, active-learning, active-learning-options, stream-active-learning, coresets, density-ratio, shift, drift}
- laws: `estimator_laws!`; NEW `weak_laws!` (a self-trained fit equals the supervised one with no unlabelled rows; Dawid-Skene recovers planted annotator confusion; active strategies beat random on a separable stream)
- golden paths: none directly
```
recipes/learn/weak/
  semi/  a few labels and many unlabelled rows
    self_training.rs  self-training with confidence thresholds  [1 ts file]
    co_training.rs  co-training and tri-training  [1 ts file]
    graph.rs  label propagation, label spreading, Laplacian regularised least squares  [1 ts file]
    s3vm.rs  semi-supervised SVM  [1 ts file]
  label/  noisy, weak and partial labels
    label_model.rs  labelling functions, majority vote, Dawid-Skene, the label model  [1 ts file]
    noise.rs  noise-transition estimation, confident learning, label issues, forward and backward loss correction  [2 ts files, 1 merged]
    pu.rs  positive-unlabelled risk and the Elkan-Noto classifier  [1 ts file]
    bags.rs  learning from label proportions and multiple-instance learning  [1 ts file]
  active/  choosing what to label next
    uncertainty.rs  least confidence, margin, entropy, vote entropy and committee disagreement  [1 ts file]
    expected.rs  expected error reduction, expected model change, BALD, BatchBALD, density-weighted  [1 ts file]
    batch.rs  ranked batches, core-set greedy and BADGE selection  [1 ts file]
    pool.rs  the active-learning loop on a pool with its acquisition table  [1 ts file]
    stream.rs  stream-based active learning: label an arriving row only when unsure  [2 ts files, 1 merged]
  coreset.rs  k-center greedy, kernel herding, leverage and sensitivity coresets, Bayesian coresets  [1 ts file]
  shift/  the test distribution differs from the training one
    density_ratio.rs  density-ratio estimation: classifier ratio, KLIEP, uLSIF  [1 ts file]
    label_shift.rs  black-box shift estimation and EM prior adjustment  [1 ts file]
    drift.rs  stream drift detectors: DDM, EDDM, ADWIN, KSWIN and the population stability index  [1 ts file]
```

#### recipes/learn/guarantees

What can be proved or must be bounded: statistical learning theory as functions with their assumptions stated (PAC and VC bounds, Rademacher complexity, stability, PAC-Bayes, regret, bias-variance and degrees of freedom), and differential privacy (mechanisms, composition and the RDP accountant) with the attacks that measure it (membership inference, inversion, gradient leakage). DP-SGD, which trains a module, is `nn/train/engine/private.rs`; conformal prediction is `workbench/evaluate/calibrate`.
- depends on: probability/dist/dist, math/information, math/stats, numeric/random/rand, recipes/learn/estimator
- replaces: TS learn/{theory, privacy, privacy-attacks}
- laws: NEW `bound_laws!` (every bound is at least the empirical risk gap on simulated data; composition theorems are monotone); privacy mechanisms pass a frequency test at the stated epsilon
- golden paths: none
```
recipes/learn/guarantees/
  theory/  statistical learning theory as functions, each with its assumptions
    pac.rs  PAC sample complexity and finite-class bounds: realisable, agnostic, union and Sauer  [1 ts file]
    vc.rs  VC dimension by shattering, growth function, VC bounds  [1 ts file]
    complexity.rs  Rademacher complexity, margin bounds, uniform stability  [1 ts file]
    pac_bayes.rs  KL inversion, McAllester, Seeger and Catoni bounds, Gibbs risk, mutual-information bound  [1 ts file]
    regret.rs  Hedge and online gradient descent regret bounds  [1 ts file]
    bias_variance.rs  bias-variance decompositions, degrees of freedom, covariance penalty  [1 ts file]
  privacy/  differential privacy and attacks on it
    mechanism.rs  Laplace, Gaussian, exponential mechanisms and randomised response  [1 ts file]
    accounting.rs  basic, advanced and heterogeneous composition; the RDP accountant  [1 ts file]
    membership.rs  membership inference: loss threshold, shadow models, LiRA, attribute inference  [1 ts file]
    leakage.rs  model inversion, gradient leakage and extraction attacks  [1 ts file]
```

### Group nn/ (10 crates, 120 modules)

Neural networks, built on the functional layer `base/functional` (functions, initialisers, losses) and on automatic differentiation. The group is the Lightning-like picture: `module` is the LightningModule side (what to compute), `train` is the engine (the Trainer) with its data loader, controllers and observers (callbacks and loggers), and `arch`, `additive`, `generative`, `bayes`, `fields` are models. A fit is the combination module + engine + data + observer; the engine uses the gradient machinery itself and reads the optimisers of `engines/optimise/firstorder`.

#### recipes/nn/module

The `Module` abstraction over a pure functional core: forward, parameters, buffers, state dicts, train and eval modes (PyTorch's shape, so weights load), containers, weight reparametrisations, parameter-efficient adapters (LoRA and relatives), the basic layers, convolution and pooling layers, recurrent and attention layers, transformer layers, graph and set layers, and network description (shapes, parameters, FLOPs, receptive fields). Every layer is a thin parameter holder around a function of `numeric/functional/ops`.
- depends on: base/functional/{ops, init}, core/params, numeric/diff/ad, numeric/random/rand
- replaces: TS nn/module (19 files), nn/{describe, receptive-field}
- laws: NEW `module_laws!` (state dict round trip, train and eval behave as documented, gradients against finite differences, parameter names equal PyTorch's), compared in process with PyTorch layer outputs
- golden paths: 5
```
recipes/nn/module/
  core/  the Module abstraction
    module.rs  Module: forward, parameters, buffers, state dicts, train and eval modes over a pure functional core  [1 ts file]
    container.rs  Sequential, ModuleList, ModuleDict, Residual, Parallel branches  [1 ts file]
    parametrise.rs  WeightNorm and SpectralNorm reparametrisations  [1 ts file]
    adapt.rs  LoRA with merge and unmerge, bottleneck adapters, prompt and prefix tuning  [1 ts file]
  layers/  the basic layers
    linear.rs  Linear, Bilinear, Embedding, EmbeddingBag, Flatten, Unflatten, Identity  [1 ts file]
    activation.rs  activations as parameter-free modules, PReLU with learnt slopes  [1 ts file]
    norm.rs  batch norm with running statistics, layer, RMS, group and instance norm  [1 ts file]
    regularise.rs  dropout variants and DropPath, active in training only  [1 ts file]
    positional.rs  sinusoidal and learned position embeddings, rotary embedding  [1 ts file]
    encoding.rs  coordinate encodings as modules: identity, frequency, random Fourier  [1 ts file]
    siren.rs  SIREN: sine activations with their initialisation  [1 ts file]
  spatial/  image layers
    conv.rs  Conv1d to Conv3d, transposed, Unfold and Fold with PyTorch weight names  [1 ts file]
    pool.rs  max, average, Lp and adaptive pooling layers  [1 ts file]
    image.rs  upsampling, pixel shuffle, padding layers  [1 ts file]
  sequence/  sequence layers
    recurrent.rs  RNN, LSTM, GRU: stacked, bidirectional, packed sequences  [1 ts file]
    attention.rs  MultiheadAttention with torch's parameter layout, grouped-query attention  [1 ts file]
    transformer.rs  encoder and decoder layers of torch.nn  [1 ts file]
  relational/  graphs and sets
    graph.rs  GCNConv, GATConv, SAGEConv, GINConv with PyG parameter names  [1 ts file]
    sets.rs  Set Transformer blocks: SAB, ISAB, PMA  [1 ts file]
  inspect/  describing a network
    describe.rs  per-layer shapes, parameter counts, FLOPs and memory; torchinfo-style table  [1 ts file]
    receptive_field.rs  receptive field of convolution and pooling stacks  [1 ts file]
```

#### recipes/nn/arch

Architectures built from layers: sequence models and their mixers (state-space layers, Mamba, linear attention, RWKV, the mixer table, generation with a cache), transformer blocks and mixture of experts, vision blocks and equivariant convolutions, graph and recommender blocks, and networks for physical systems (neural ODEs, operators, Hamiltonian and Lagrangian networks).
- depends on: recipes/nn/module, numeric/functional/ops, numeric/calculus/ode (neural ODEs), numeric/diff/ad (adjoint), engines/optimise/problem
- replaces: TS nn/blocks (19 of 24 files; generative, flow, rbm and hopfield go to `nn/generative`, hippo to `numeric/functional/init`), nn/equivariant, learn/sequence-model
- laws: `module_laws!`; the recurrence and convolution forms of a state-space layer agree; a mixer's step equals its sequence form
- golden paths: 5 (a small MLP and a small CNN), 11 (neural ODE with sensitivities)
```
recipes/nn/arch/
  sequence/  sequence models and their mixers
    mixer.rs  the interface every sequence mixer shares  [1 ts file]
    mixers.rs  the mixer slot: every mixer by name and knobs in one table  [1 ts file]
    model.rs  mixer blocks and sequence models with per-layer caches  [1 ts file]
    generate.rs  generation from a sequence model as a Stepper: the mixer state as cache  [1 ts file]
    state_space.rs  S4D, S4, S5, LRU and H3 layers: convolution form for training, recurrence for inference  [1 ts file]
    mamba.rs  Mamba and Mamba-2 blocks: selective scan, causal depthwise convolution  [1 ts file]
    linear_attention.rs  linear attention, RetNet, Gated linear attention, DeltaNet  [1 ts file]
    recurrent.rs  RWKV, minimal GRU and LSTM, long convolutions as mixers  [1 ts file]
    blocks.rs  convolutional and recurrent blocks for sequences: temporal convolution stacks  [1 ts file]
    forecast.rs  N-BEATS and related forecasting blocks  [1 ts file]
    trainer.rs  language-model and sequence-to-sequence trainers over the mixers  [1 ts file]
  transformer/  transformer building blocks
    block.rs  pre-norm blocks: gated feed-forward, grouped-query attention, rotary embeddings  [1 ts file]
    experts.rs  mixture-of-experts layers with routers  [1 ts file]
  vision/  image models
    blocks.rs  ResNet, squeeze-and-excitation, ConvNeXt, MobileNet and EfficientNet blocks  [1 ts file]
    masked.rs  causal 1-D convolutions and the masked convolutions of PixelCNN  [1 ts file]
    equivariant.rs  group-equivariant convolutions for the rotation group p4  [1 ts file]
  relational/  graphs and recommenders
    graph.rs  R-GCN, E(n)-equivariant and other graph blocks beyond the basic convolutions  [1 ts file]
    recommender.rs  factorisation machines, field-aware, DeepFM and relatives over ids and categories  [1 ts file]
  science/  networks for physical systems
    continuous.rs  neural ODE blocks and continuous-depth networks  [1 ts file]
    operators.rs  operator learning: DeepONet, Fourier neural operator  [1 ts file]
    mechanics.rs  Hamiltonian and Lagrangian neural networks  [1 ts file]
```

#### engines/neural/train

The neural training engine (the Lightning-like one): a module, a loss and an optimiser setup plus a data loader, run as a Stepper over epochs and batches with validation, clipping, schedules and checkpoints. Controllers (early stopping, learning-rate steering) are separate from observers (norm loggers, tapped activations); both are values passed in, with typed events and state views. It is also the sklearn adapter of a module (`estimator.rs`) and the DP-SGD variant. The one place that drives a network optimiser by hand; the 19 hand loops of audit X17 call it or the minimiser.
- depends on: recipes/nn/module, base/foundation/{step, run, params}, engines/optimise/firstorder, workbench/data/dataset (batches and samplers; LOW), recipes/learn/estimator
- replaces: TS nn/training (5 files), learn/{dp-sgd, bases/trainer, bases/_trainer}
- laws: `algorithm_laws!`; NEW `train_laws!` (a step equals loss, grad and update by hand; same key same weights on 1 and 16 threads; resume from a checkpoint continues the same run; a controller's requirements cannot be switched off)
- golden paths: 5 (a few thousand steps of a small MLP and a small CNN)
```
engines/neural/train/
  engine/  the neural training engine: module, loss, optimiser setup and a data loader
    fit.rs  the engine: epochs and batches, loss, gradients, clipping, optimiser step, validation, as a Stepper  [1 ts file]
    state.rs  the functional training step: TrainState and one step of loss, gradients and update  [1 ts file]
    loader.rs  data loader: batches, shuffling by epoch key, padding and collation  [NEW]
    estimator.rs  the sklearn adapter of the engine: a module plus a trainer is an estimator  [2 ts files, 1 merged]
    alternating.rs  several modules trained against one another: GAN-style players  [1 ts file]
    private.rs  DP-SGD: per-example gradients, clipping, noise, accounting hook  [1 ts file]
  hooks/  controllers and observers of a training run
    controllers.rs  early stopping, learning-rate steering, plateau rules: may stop or steer a run  [1 ts file]
    observers.rs  loggers of gradient and parameter norms, learning rates, tapped activations: read-only  [1 ts file]
    events.rs  typed events and state views of the engine (batch, epoch, gradient, activation)  [NEW]
  checkpoint.rs  saving and loading parameters and buffers: JSON form, PyTorch state-dict loader  [1 ts file]
```

#### recipes/nn/decode

Decoding sequence models: the Tokenizer and LanguageModel contracts, logit processors, greedy and sampled generation, beam search, constrained decoding and speculative decoding, each a Stepper.
- depends on: recipes/nn/module, numeric/functional/ops, numeric/random/rand, recipes/perception/text (tokenisers)
- replaces: TS nn/decoding (6 files), nn/language-model
- laws: `algorithm_laws!`; beam of width 1 equals greedy; speculative decoding keeps the target distribution (a distribution test)
- golden paths: none directly
```
recipes/nn/decode/
  model.rs  the Tokenizer and LanguageModel contracts: next-token logits for batches of sequences  [1 ts file]
  processors.rs  logit processors: temperature, top-k, top-p, min-p, repetition, frequency and presence penalties  [1 ts file]
  generate.rs  autoregressive generation, one token per step: greedy and sampled  [2 ts files, 1 merged]
  beam.rs  beam search with length-normalised scores  [1 ts file]
  constraints.rs  constrained decoding by masking forbidden logits  [1 ts file]
  speculative.rs  speculative decoding with a draft model  [1 ts file]
```

#### recipes/nn/compress

Making a trained network smaller: magnitude pruning (unstructured, structured, N:M), iterative pruning with rewinding, quantisation (per tensor and per channel, fake quantisation, post-training) and GPTQ.
- depends on: methods/nn/{module, train}, numeric/array/tensor, numeric/linalg/linalg
- replaces: TS nn/{pruning, pruning-iterative, pruning-options, quantise, quantise-options}
- laws: `algorithm_laws!`; sparsity equals the requested fraction; dequantise(quantise(x)) within half a step
- golden paths: none
```
recipes/nn/compress/
  prune.rs  magnitude pruning: per tensor or global masks, structured channel masks, N:M sparsity  [1 ts file]
  lottery.rs  iterative magnitude pruning with rewinding as a Stepper; scope and rewind option tables  [2 ts files, 1 merged]
  quantise.rs  quantisation parameters per tensor or channel, fake quantisation, post-training quantisation  [1 ts file]
  gptq.rs  GPTQ column-wise quantisation with its column order  [2 ts files, 1 merged]
```

#### recipes/nn/robust

Adversarial examples and certified robustness: FGSM, PGD, Carlini-Wagner, DeepFool, transfer and Square attacks, adversarial training, randomised smoothing, interval bound propagation and Lipschitz certificates.
- depends on: methods/nn/{module, train}, numeric/diff/ad, numeric/random/rand, probability/dist/dist
- replaces: TS nn/{adversarial, certify}
- laws: `algorithm_laws!`; an attack stays inside its norm ball; a certified radius is never beaten by an attack of that size
- golden paths: none
```
recipes/nn/robust/
  attack/  adversarial examples for any differentiable classifier
    gradient.rs  fast gradient sign method and projected gradient descent, norms and losses  [1 ts file]
    optimise.rs  Carlini-Wagner L2 and DeepFool  [1 ts file]
    blackbox.rs  transfer attack and the Square attack  [1 ts file]
  training.rs  adversarial training step and robust accuracy  [1 ts file]
  certify/  certified robustness
    smoothing.rs  randomised smoothing: certified radius and accuracy  [1 ts file]
    interval.rs  interval bound propagation certificates  [1 ts file]
    lipschitz.rs  Lipschitz bounds and the radii they certify  [1 ts file]
```

#### recipes/nn/bayes

Networks with uncertainty: variational layers (Bayes by Backprop with local reparameterisation), the network ELBO, last-layer Laplace, SWAG, deep ensembles, Monte Carlo dropout and the decomposition of predictive uncertainty. The two `vi_fit` rows adapt them to the variational suite of `infer`.
- depends on: methods/nn/{module, train}, probability/dist/dist, engines/optimise/firstorder, engines/infer/variational
- replaces: TS nn/variational (6 files), nn/swag, learn/{uncertainty, bayes-by-backprop, bayes-by-backprop-vi-fit}
- laws: `module_laws!`; the network KL equals the closed form; predictive variance shrinks with more data on a planted problem
- golden paths: 4 (SVI with Adam on a network posterior)
```
recipes/nn/bayes/
  variational/  networks with a distribution over weights
    layer.rs  BayesLinear: mean-field Gaussian posterior over weights and biases  [1 ts file]
    network.rs  Bayesian MLPs and the network KL  [1 ts file]
    elbo.rs  the evidence lower bound of a variational network  [1 ts file]
    forward.rs  forward estimators of a factorised-Gaussian layer: weight sampling, local reparameterisation  [1 ts file]
    predictive.rs  the Monte Carlo predictive distribution  [1 ts file]
    laplace.rs  last-layer Laplace  [1 ts file]
  swag.rs  stochastic weight averaging Gaussian  [1 ts file]
  ensemble.rs  deep ensembles and the decomposition of predictive uncertainty  [1 ts file]
  dropout.rs  Monte Carlo dropout  [1 ts file]
  estimator.rs  Bayes by Backprop as an estimator  [1 ts file]
  vi_fit.rs  Bayes by Backprop as a row of the variational suite  [1 ts file]
```

#### recipes/nn/additive

Interpretable networks: learnable univariate splines (knots fixed, at quantiles or trained), additive models with a link, distributional heads (GAMLSS in a network), neural additive estimators, and Kolmogorov-Arnold networks with their grid extension, pruning, sparsification, symbolic regression on edges and the progressive training loop. The B-spline basis itself is `numeric/approximation/interp/basis/bspline.rs`, written over differentiable values.
- depends on: methods/nn/{module, train}, numeric/approximation/interp, recipes/learn/gam (terms), reason/symbolic
- replaces: TS nn/additive (5 of 6 files), nn/kan (8 files), gam/neural, learn/{kan, kan-progressive}
- laws: `module_laws!`; a spline layer reproduces its basis; a pruned KAN equals the unpruned one on the kept edges
- golden paths: 5
```
recipes/nn/additive/
  spline_layer.rs  SplineLayer: learnable univariate splines, the unit of additive networks and KANs  [1 ts file]
  knots.rs  the knot slots: fixed, quantile or free and trained with the weights  [1 ts file]
  terms.rs  additive terms: spline, net, linear, interaction, sub-network  [1 ts file]
  model.rs  AdditiveModel: an intercept plus terms through a link  [1 ts file]
  heads.rs  distributional heads: GAMLSS inside a network  [1 ts file]
  estimator.rs  additive networks as estimators on the trainer: neural GAMs and GAMLSS  [1 ts file]
  kan/  Kolmogorov-Arnold networks
    layer.rs  KanLayer: one layer of edge functions  [1 ts file]
    network.rs  KAN: a stack of layers given by its widths  [1 ts file]
    edge_bases.rs  the function families an edge is drawn from, as one slot  [1 ts file]
    grid.rs  grid extension that keeps what the network computes  [1 ts file]
    prune.rs  pruning a KAN to what matters  [1 ts file]
    sparsity.rs  the sparsification penalties  [1 ts file]
    symbolic.rs  symbolic regression on the edges  [1 ts file]
    curves.rs  edge functions on a grid as plain data for views  [1 ts file]
    estimator.rs  KAN classifier and regressor on the trainer  [1 ts file]
    progressive.rs  the paper's loop: train, sparsify, prune, extend the grid, as one staged Stepper  [1 ts file]
```

#### recipes/nn/generative

Generative networks: diffusion models (noise schedules, forward and reverse processes, losses, guidance, samplers as Steppers, the U-Net blocks and a small trainer), normalising flows with network blocks (couplings and the continuous flow), and energy-based models (restricted Boltzmann machines, Hopfield memories). The three diffusion files came from `stochastic`: they train a network, they are not stochastic-process theory.
- depends on: methods/nn/{module, train}, probability/dist/dist (bijectors), numeric/calculus/ode, time/stochastic (SDE steppers), numeric/random/rand
- replaces: TS stochastic/{diffusion-models, diffusion-samplers, diffusion-training}, nn/blocks/{generative, flow, rbm, hopfield}
- laws: `algorithm_laws!`; flows are invertible with the stated log-determinant; the reverse process of a known Gaussian mixture recovers it; the exact RBF log partition matches enumeration on small models
- golden paths: 31 (a diffusion model on a 2-D mixture, 5,000 steps)
```
recipes/nn/generative/
  diffusion/  diffusion models
    schedule.rs  noise schedules (linear, cosine, sigmoid, VE, EDM), signal-to-noise, preconditioning, time spacing  [1 ts file]
    process.rs  forward marginals, VP and VE SDEs, model parameterisations (x0, noise, v)  [1 ts file]
    loss.rs  weightings, the weighted diffusion loss, batches  [1 ts file]
    guidance.rs  classifier-free guidance and guided models  [1 ts file]
    sampler.rs  the reverse process as Steppers: DDPM, DDIM, DPM-style and Euler samplers  [1 ts file]
    train.rs  the score network, Fourier time encoding, training on low-dimensional data, mixture truth  [2 ts files]
    unet.rs  time embeddings, U-Net down and up stages, spatial self-attention  [1 ts file]
  flow/  normalising flows with network blocks
    coupling.rs  affine and additive coupling layers  [1 ts file]
    continuous.rs  the continuous normalising flow (FFJORD)  [1 ts file]
  energy/  energy-based models
    rbm.rs  restricted Boltzmann machines: free energy, Gibbs sampling, exact log partition, contrastive divergence  [1 ts file]
    hopfield.rs  Hopfield networks and modern associative memories  [1 ts file]
```

#### recipes/nn/fields

Neural fields, NeRF and Gaussian splatting. **Decision: nn, not perception.** All three are coordinate-based fits: a minibatch of coordinates, pixels or rays, a differentiable renderer, a loss against a signal and an optimiser, which is the neural training engine with a different batch source; the fit loops here were three of the 19 hand optimiser loops. Cameras, rays and rasterisation come from `perception/graphics` (a dependency); only the renderers that are tied to the learnable parameterisation (emission-absorption volume rendering, projecting and compositing Gaussians) live here. If graphics later grows a differentiable renderer, `nerf/volume.rs` and `splat/{project, render}.rs` move there.
- depends on: methods/nn/{module, train}, numeric/functional/ops/encoding, recipes/perception/graphics (cameras, rays), numeric/geometry/geometry, numeric/diff/ad
- replaces: TS fields (13 of 16 files; the three `*-method.ts` demonstrations become examples)
- laws: `algorithm_laws!`; NEW `render_laws!` (volume rendering of constant density equals the closed form; a single Gaussian projects to the analytic ellipse), compared in process with the TypeScript library
- golden paths: 5 (the small-network step), 33 (a splat fit of 1e4 Gaussians on 20 views)
```
recipes/nn/fields/
  field.rs  the neural field: a coordinate encoding slot and a backbone slot  [1 ts file]
  tables.rs  the slots as option tables: encodings (none, positional, random Fourier, hash grid) and backbones  [1 ts file]
  fit.rs  fitting a field to samples of a signal as a Stepper: coordinate minibatches, loss, optimiser  [1 ts file]
  quality.rs  PSNR of a mean squared error and decoding a field on a regular grid  [1 ts file]
  nerf/  radiance fields
    model.rs  the NeRF network and its renderer  [1 ts file]
    sampling.rs  stratified and hierarchical sampling along rays  [1 ts file]
    volume.rs  differentiable emission-absorption volume rendering  [1 ts file]
    fit.rs  fitting a NeRF to posed images: ray batches over all views, coarse and fine networks  [1 ts file]
  splat/  Gaussian splatting
    gaussians.rs  the set of 3-D Gaussians: parameters, activations, densification  [1 ts file]
    project.rs  projecting Gaussians onto an image: covariance through the camera and the projection Jacobian  [1 ts file]
    render.rs  front-to-back alpha compositing of projected Gaussians, differentiable  [1 ts file]
    export.rs  Gaussians as plain ellipsoids for views  [1 ts file]
    fit.rs  the training loop of Gaussian splatting on posed views  [1 ts file]
```

### Group time/ (9 crates, 182 modules)

Signals, series, filtering, systems and dynamics, organised by capability and in dependency order: `systems` (linear systems) is below `signal` (filters are systems) and `control`; `state_space` (Kalman) is below `series` (ARIMA's exact likelihood runs it); `similarity` and `changepoint` stand on `signal` and `stochastic`.

#### recipes/time/systems

Linear time-invariant systems: one `Lti` type with state-space, transfer-function, zero-pole-gain and second-order-section forms and their conversions, discretisation, block-diagram algebra, time and frequency responses, stability, margins, norms, structure (controllability, observability, minimal realisation), balanced reduction, and identification from input and output data (ARX, ARMAX, subspace, recursive least squares).
- depends on: base/numerics/{linalg, roots, transform, interp (rational)}, core/params, numeric/array/small, engines/optimise/lsq
- replaces: TS systems (18 files), signal/filters/response, the identification half of dynamics/identification
- laws: NEW `lti_laws!` (conversions round trip, the step response of a discretisation equals the exact response at the samples, Bode of a cascade is the sum), compared in process with scipy.signal and python-control
- golden paths: 10 (frequency responses on dense grids)
```
recipes/time/systems/
  lti/  linear time-invariant systems as data
    representation.rs  one Lti type: state space, transfer function, zeros-poles-gain, second-order sections  [1 ts file]
    convert.rs  conversions between representations; transfer-function normalisation  [1 ts file]
    sections.rs  second-order sections: zpk to sos with scipy's pairing, cascade evaluation  [1 ts file]
    discretise.rs  continuous to discrete: zero and first-order hold, bilinear, matched; sample_system  [1 ts file]
    interconnect.rs  block-diagram algebra: series, parallel, feedback, append, connect  [1 ts file]
    transforms.rs  difference and differential equations to and from transfer functions; inverse Laplace and z transforms  [1 ts file]
    pairs.rs  tables of Laplace and z transform pairs with evaluators  [1 ts file]
  analysis/  what a system does
    frequency.rs  frequency responses and grids, Bode, Nyquist, Nichols, DC gain, freqs and freqz  [4 ts files, 3 merged]
    response.rs  time responses: lsim, dlsim, step, impulse, initial condition  [1 ts file]
    stability.rs  poles, zeros, stability tests, Routh-Hurwitz and Jury arrays, root locus  [1 ts file]
    margins.rs  gain, phase, stability and delay margins with their crossover frequencies  [1 ts file]
    norms.rs  H2 and H-infinity norms from Gramians and the Hamiltonian test  [1 ts file]
    structure.rs  controllability and observability matrices and Gramians, staircase forms, minimal realisation, Kalman decomposition  [2 ts files, 1 merged]
    reduction.rs  Hankel singular values and balanced truncation  [1 ts file]
  identify/  models from measured inputs and outputs
    polynomial.rs  least-squares ARX and ARMAX by the prediction-error method  [1 ts file]
    subspace.rs  subspace identification of state-space models (N4SID)  [1 ts file]
    recursive.rs  recursive least squares with a forgetting factor  [1 ts file]
```

#### recipes/time/control

Control design: PID with anti-windup and tuning, lead and lag compensators, model-reference adaptive control, LQR and LQG by Riccati equations, pole placement, H-infinity synthesis, trajectory optimisation (iLQR, DDP, shooting, collocation), Pontryagin's indirect method and model predictive control with a QP solver slot.
- depends on: recipes/time/systems, base/numerics/{linalg, ode}, numeric/diff/ad, math/optimise/{constrained, problem}
- replaces: TS dynamics/control (12 files)
- laws: NEW `control_laws!` (the LQR gain makes the closed loop stable and optimal against a brute-force cost; placed poles are the requested ones), compared in process with python-control
- golden paths: 11 (sensitivities through a controlled system)
```
recipes/time/control/
  classical/  frequency-domain and loop-based control
    pid.rs  PID with anti-windup options, Ziegler-Nichols, Cohen-Coon and relay autotuning  [2 ts files]
    compensators.rs  lead, lag and lead-lag compensators from frequency-domain specifications  [1 ts file]
    adaptive.rs  model-reference adaptive control of a first-order plant  [1 ts file]
  state/  state feedback and estimation
    optimal.rs  continuous and discrete LQR, LQE, LQG, finite-horizon Riccati recursion  [1 ts file]
    placement.rs  pole placement: Ackermann, Tits-Yang and Kautsky-Nichols-Van Dooren; conditioning schemes  [2 ts files, 1 merged]
    robust.rs  H-infinity synthesis by the two Riccati equations  [1 ts file]
  optimal/  optimal control over a horizon
    model.rs  discrete-time control models and their derivatives along trajectories  [1 ts file]
    trajectory.rs  iLQR, DDP, single and multiple shooting, direct collocation  [1 ts file]
    indirect.rs  Pontryagin: Hamiltonian, state-costate system, shooting  [1 ts file]
    predictive.rs  linear and nonlinear model predictive control: receding horizon, QP solver slot  [2 ts files]
```

#### recipes/time/signal

Signal processing in scipy.signal, PyWavelets, librosa and scipy.ndimage style: the `Signal` record, filter design and application (FIR, IIR, minimum order, `lfilter`, `sosfilt`, `filtfilt`), adaptive and Wiener filters, multirate processing, spectral estimation (periodogram, Welch, parametric, Lomb-Scargle, cepstrum), time-frequency (STFT, constant-Q, reassignment, Wigner), wavelets, data-driven decompositions (EMD family, VMD, SSA), detection and peaks, and two cargo features: `audio` (the librosa-style analysis) and `image` (N-dimensional image processing; `perception/vision` builds on it). Windows, the FFT and convolution are `numeric/transform/transform`.
- depends on: recipes/time/systems, base/numerics/{transform, interp, linalg}, math/stats (ACF, quantile), numeric/array/tensor, numeric/random/rand
- replaces: TS signal (60 of 67 files; windows go to numeric/transform/transform/window)
- laws: NEW `filter_laws!` (the FIR design meets its specification; a perfect-reconstruction bank reconstructs; the filtered impulse is the impulse response), NEW `spectral_laws!` (Parseval; a sinusoid peaks at its bin), compared in process with scipy.signal, PyWavelets, librosa and scipy.ndimage
- golden paths: 10 (FFT-based filtering and spectral estimates on 1e6 samples)
```
recipes/time/signal/
  signal.rs  Signal (samples, sampling rate, start time), Spectrum and TimeFrequency records  [1 ts file]
  filter/  digital filters: design and application
    apply.rs  lfilter, sosfilt, filtfilt, steady-state conditions: the one rational-filter primitive  [2 ts files, 1 merged]
    adaptive.rs  LMS, NLMS and RLS adaptive filters and adaptive noise cancellation  [1 ts file]
    wiener.rs  non-causal and FIR Wiener filters, linear prediction (LPC), matched filter and its SNR  [1 ts file]
    design/  filter design
      fir.rs  window method, Kaiser order estimates, frequency sampling, Parks-McClellan, minimum phase  [1 ts file]
      iir.rs  iirfilter: Butterworth, Chebyshev I and II, elliptic, Bessel; notch, peak and comb filters; band transforms  [1 ts file]
      order.rs  minimum IIR order from passband and stopband specifications  [1 ts file]
      prototypes.rs  analog lowpass prototypes and the frequency transformations  [1 ts file]
  multirate/  changing and splitting sampling rates
    resample.rs  upfirdn, polyphase and Fourier resampling, decimation, interpolation  [1 ts file]
    filter_bank.rs  quadrature-mirror and wavelet two-channel banks, DFT banks, wavelet packets, reconstruction checks  [1 ts file]
    sampling.rs  sinc reconstruction, aliasing, quantisation, mu-law, dither, zero-order hold, SQNR  [1 ts file]
  spectrum/  frequency content
    fourier.rs  DTFT at arbitrary frequencies, zero padding, frequency resolution  [1 ts file]
    psd.rs  detrending, periodogram, Welch, Bartlett, Blackman-Tukey, multitaper, cross spectrum, coherence  [1 ts file]
    parametric.rs  autoregressive spectra (Levinson-Durbin, Yule-Walker, Burg), MUSIC, ESPRIT, Prony  [1 ts file]
    lomb_scargle.rs  the Lomb-Scargle periodogram for unevenly sampled data  [1 ts file]
    cepstrum.rs  real and complex cepstrum, inverse, liftering, cepstral pitch  [1 ts file]
    epicycles.rs  a closed curve as a complex Fourier series: rotating arrows  [1 ts file]
  timefreq/  frequency content over time
    stft.rs  STFT and its inverse by weighted overlap-add, spectrogram, instantaneous phase and frequency; librosa profile  [2 ts files, 1 merged]
    constant_q.rs  the constant-Q transform  [1 ts file]
    reassign.rs  reassigned spectrogram, synchrosqueezing and its inverse  [1 ts file]
    wigner.rs  Wigner-Ville, pseudo and smoothed pseudo Wigner-Ville distributions  [1 ts file]
  wavelet/  wavelet transforms
    families.rs  discrete wavelets by name with their filters, continuous wavelets, maximum decomposition level  [1 ts file]
    filters.rs  filter-bank coefficients generated from PyWavelets 1.8.0: data, built at build time  [1 ts file]
    dwt.rs  discrete wavelet transform in 1-D and 2-D: single level, multilevel, inverse  [1 ts file]
    swt.rs  stationary wavelet transform and its inverse  [1 ts file]
    cwt.rs  continuous wavelet transform and scalogram  [1 ts file]
    denoise.rs  soft, hard and garrote thresholding, noise-level estimate, wavelet denoising  [1 ts file]
  decompose/  data-driven decompositions into components that sum back
    emd.rs  empirical mode decomposition, EEMD and CEEMDAN, with its stopping-rule slot  [2 ts files, 1 merged]
    vmd.rs  variational mode decomposition by ADMM  [1 ts file]
    ssa.rs  singular spectrum analysis of the lagged trajectory matrix  [1 ts file]
  detect/  finding things in signals
    detection.rs  energy detector, matched filter, constant false-alarm rate detectors, ROC of known signals  [1 ts file]
    peaks.rs  find_peaks with height, distance, prominence and width  [1 ts file]
  audio/  audio analysis in librosa's conventions
    scales.rs  mel, Bark, ERB and semitone scales and their conversions  [1 ts file]
    filterbanks.rs  mel, chroma and gammatone filter banks  [1 ts file]
    features.rs  spectrogram, mel, MFCC, spectral centroid, bandwidth, rolloff, flatness, flux, chroma, RMS, zero-crossing rate  [1 ts file]
    pitch.rs  YIN, probabilistic YIN, autocorrelation and harmonic-product-spectrum pitch  [1 ts file]
    rhythm.rs  onset strength and detection, tempogram, tempo, beat tracking  [1 ts file]
    separate.rs  ideal and phase-sensitive masks, mask-based source separation  [1 ts file]
    enhance.rs  spectral subtraction, Wiener denoising, voice activity detection  [1 ts file]
    coding.rs  absolute threshold of hearing, spreading function, masking threshold and MDCT coding  [1 ts file]
    augment.rs  SpecAugment masks, phase vocoder, time stretch, pitch shift, noise at a given SNR  [1 ts file]
  image/  N-dimensional image processing in scipy.ndimage and scikit-image style
    correlate.rs  N-dimensional correlation and convolution with border handling  [1 ts file]
    filters.rs  Gaussian, uniform, rank, Sobel, Scharr, Prewitt, Laplace, bilateral and Gabor filters  [1 ts file]
    morphology.rs  binary and grey erosion, dilation, opening, closing, top-hats, labelling, distance transform, thinning, skeleton  [1 ts file]
    geometry.rs  coordinate mapping, affine and projective warps, shift, zoom, rotate, resize, image pyramids, integral image  [1 ts file]
    features.rs  structure tensor, Harris and Shi-Tomasi corners, Canny, local binary patterns, HOG, Hough lines and circles  [1 ts file]
    motion.rs  template matching, phase correlation, block matching, Lucas-Kanade and Horn-Schunck flow  [1 ts file]
    segmentation.rs  Otsu and Li thresholds, watershed, Felzenszwalb, graph cut, with a coarseness table  [2 ts files, 1 merged]
```

#### recipes/time/series

Time-series models and forecasting: ARMA theory and fitting, ARIMA and SARIMAX by exact Gaussian likelihood through the Kalman filter, exponential smoothing (ETS) with intervals, classical and STL decomposition, Box-Cox, GARCH and asymmetric volatility, vector autoregression, vector error correction and cointegration tests, hierarchical reconciliation (MinT) and a feature vector for a series. Maximum likelihood goes through `Problem::from_fn` with exact AD and the solver slot (the TypeScript central-difference objective is gone). The ACF is `math/stats`.
- depends on: recipes/time/state_space, recipes/time/signal (periodogram), math/optimise/{problem, smooth}, math/stats (ACF, tests), numeric/linalg/linalg, math/information
- replaces: TS timeseries (21 of 42 files; the matrix-profile files go to `similarity`, the changepoint files to `changepoint`, `state-space` and `state-filters` to `state_space`, `acf` to `math/stats`, and two helpers vanish)
- laws: `estimator_laws!` for the fitted models; NEW `series_laws!` (the ARMA autocovariance equals the simulated one; the exact likelihood equals the innovations form; ETS equals its state-space recursion), compared in process with statsmodels and arch
- golden paths: 28 (an ARIMA fit and a GARCH fit on 1e5 observations)
```
recipes/time/series/
  arma/  ARMA, ARIMA and seasonal models
    theory.rs  ARMA process theory: MA and AR weights, exact autocovariance, stationarity and invertibility  [1 ts file]
    fit.rs  Yule-Walker, Burg, least squares, innovations, Hannan-Rissanen estimators  [1 ts file]
    arima.rs  ARIMA and SARIMAX by exact Gaussian likelihood through the state-space form  [1 ts file]
    model.rs  model specification, regression columns, parameter layout, seasonal polynomial expansion  [1 ts file]
    params.rs  partial autocorrelations to and from AR coefficients (Durbin-Levinson); stationarity maps  [1 ts file]
    difference.rs  differencing and integration, regular and seasonal  [1 ts file]
    likelihood.rs  a log-likelihood as a Problem with AD derivatives, for the solver slot  [1 ts file; NEW]
  smooth/  smoothing and decomposition
    ets.rs  exponential smoothing as ETS state-space models, all error, trend and seasonal types  [1 ts file]
    ets_intervals.rs  prediction intervals for every ETS type  [1 ts file]
    decompose.rs  classical seasonal decomposition by moving averages  [1 ts file]
    stl.rs  STL: seasonal-trend decomposition by loess  [1 ts file]
    box_cox.rs  Box-Cox transformed decomposition with Guerrero's lambda  [1 ts file]
  volatility/  conditional variance
    garch.rs  GARCH(p, o, q): fit, filter, forecast, simulate  [2 ts files, 1 merged]
    asymmetric.rs  EGARCH and other asymmetric models  [1 ts file]
  multivariate/  several series together
    var.rs  vector autoregression: fit, order selection, impulse responses, forecast error variance decomposition, forecasts, Granger causality  [1 ts file]
    vecm.rs  vector error-correction models  [1 ts file]
    cointegration.rs  Engle-Granger and Johansen cointegration tests  [1 ts file]
    johansen_tables.rs  critical values of the Johansen trace and maximum-eigenvalue statistics (data)  [1 ts file]
  hierarchy.rs  hierarchical and grouped series: summing matrices, reconciliation (OLS, WLS, MinT), top-down proportions  [1 ts file]
  features.rs  a labelled feature vector for a series: statistics, ACF structure, entropies, spectral and fractal measures  [1 ts file]
```

#### recipes/time/changepoint

Changepoint detection: Bayesian online detection as a Stepper (hazards, conjugate segment models, an estimator), offline methods in the style of ruptures (PELT, binary segmentation with segment costs), online detectors (CUSUM, Page-Hinkley), one interface over detectors and scoring against the truth.
- depends on: probability/dist/dist (conjugacy), math/stats, recipes/learn/estimator, core/step
- replaces: TS dynamics/filtering/{changepoint, changepoint-options, hazards, segment-models, offline-costs, _check}, timeseries/{bocpd-detector, online-detection, changepoint-detectors, changepoint-scoring}
- laws: `algorithm_laws!`; NEW `changepoint_laws!` (PELT equals dynamic programming on small series; BOCPD equals its closed-form run-length posterior), compared in process with ruptures
- golden paths: none directly
```
recipes/time/changepoint/
  bocpd/  Bayesian online changepoint detection
    bocpd.rs  the run-length posterior as a Stepper whose state serialises; MAP changepoints  [1 ts file]
    hazard.rs  hazard functions: constant, survival-based, minimum-segment, Weibull, gamma, negative binomial  [2 ts files]
    segment_model.rs  conjugate segment models with prior knobs, run statistics and the exact run posterior  [2 ts files]
    estimator.rs  BOCPD as an estimator: segment model, hazard, threshold  [1 ts file]
  offline/  locating changes in a whole series
    pelt.rs  PELT: exact penalised optimal partitioning  [1 ts file]
    binseg.rs  binary segmentation  [1 ts file]
    cost.rs  segment costs of a stretch of a series under a model, as a table  [1 ts file]
  online.rs  two-sided CUSUM and Page-Hinkley detectors for a stream  [1 ts file]
  detector.rs  several detectors behind one interface, to lay their answers over the true changepoints  [1 ts file]
  score.rs  matching detections to truth within a margin; precision, recall, Hausdorff distance, covering  [1 ts file]
```

#### recipes/time/similarity

Similarity search and pattern discovery in series: sliding statistics and MASS distance profiles, dynamic time warping, the matrix-profile family (exact, approximate and anytime, streaming, multidimensional, pan), motifs, discords, FLUSS segmentation, snippets, and shapelets (searched and learned).
- depends on: numeric/transform/transform (FFT), math/stats, recipes/time/signal, numeric/random/rand, core/step
- replaces: TS signal/{sliding, mass, similarity, similarity-options}, timeseries/{matrix-profile, _matrix-profile, _profile, scrimp, stumpi, multidimensional-profile, pan-profile, motifs, segmentation, snippets, shapelets, learned-shapelets}
- laws: NEW `profile_laws!` (the profile equals the brute-force nearest-neighbour distance; anytime profiles converge to the exact one), compared in process with STUMPY and dtw-python
- golden paths: 29 (the exact matrix profile of 1e5 points)
```
recipes/time/similarity/
  distance/  comparing subsequences and series
    sliding.rs  rolling mean and standard deviation, constancy and finiteness masks, FFT sliding dot products  [1 ts file]
    mass.rs  MASS: z-normalised distance profile of a query against every window  [1 ts file]
    dtw.rs  dynamic time warping: step patterns, Sakoe-Chiba band, lower bounds  [2 ts files, 1 merged]
  profile/  the matrix profile family
    core.rs  options, validated setup, profile merge, diagonal-traversal kernels shared by every profile  [2 ts files, 1 merged]
    exact.rs  exact matrix profile (STAMP, STOMP), self-joins and AB-joins  [1 ts file]
    approximate.rs  PreSCRIMP and SCRIMP++ as anytime algorithms  [1 ts file]
    stream.rs  the incremental profile of a stream (STUMPI)  [1 ts file]
    multidim.rs  multidimensional profiles (mSTAMP, mSTOMP)  [1 ts file]
    pan.rs  the pan matrix profile over a range of window lengths  [1 ts file]
  discover/  patterns found from a profile
    motifs.rs  matches of a query, top motifs and discords  [1 ts file]
    segment.rs  FLUSS semantic segmentation and regime change  [1 ts file]
    snippets.rs  MPdist and snippets: representative windows  [1 ts file]
  shapelet/  discriminative subsequences
    search.rs  shapelet search and the shapelet transform  [1 ts file]
    learned.rs  learned shapelets by gradient descent  [1 ts file]
```

#### recipes/time/state_space

Filtering as an engine of its own (Kalman as a paradigm, not a function): the linear-Gaussian model, the filter and smoother as Steppers, consistency tests, EM for the model parameters, and the nonlinear filters (extended, unscented, ensemble). The Gaussian arithmetic (predict, update, RTS step in moment and information form) is `probability/dist/dist/natural/gaussian/kalman.rs`, so this crate defines no Gaussian type; messages are natural parameters. Particle filters and particle MCMC are `engines/infer/population/filter` (the infer agent's request), and HMMs are `recipes/graphical/pgm/hmm`. The ARMA state-space form takes plain coefficients so that `series` can depend on this crate and not the reverse (ETS keeps its own state-space recursion in `series/smooth/ets.rs`).
- depends on: probability/dist/dist (natural/gaussian), numeric/array/small, numeric/linalg/linalg, numeric/diff/ad, engines/optimise/problem
- replaces: TS dynamics/filtering/{kalman, em, nonlinear, nonlinear-options}, timeseries/{state-space, state-filters}
- laws: `algorithm_laws!`; NEW `kalman_laws!` (the filter equals the dense Gaussian conditioning; the smoother equals the joint posterior; the information form equals the moment form; EM never decreases the likelihood), compared in process with filterpy and statsmodels
- golden paths: 28 (a Kalman smoother of 1e5 steps in dimension 6, and EM on it)
```
recipes/time/state_space/
  kalman/  the Kalman engine: model, data and a filter, with the Gaussian algebra of probability/dist/dist/natural
    model.rs  LinearGaussianModel: matrices, missing observations, named model tables  [1 ts file]
    filter.rs  filter as a Stepper: predict, Joseph-form update, steady state, log likelihood  [1 ts file]
    smoother.rs  the RTS smoother  [1 ts file]
    consistency.rs  NIS and NEES consistency tests  [1 ts file]
    em.rs  EM for linear-Gaussian state-space models  [1 ts file]
  nonlinear/  filters for nonlinear models
    ekf.rs  extended Kalman filter, linearised by AD  [1 ts file]
    ukf.rs  unscented Kalman filter: Van der Merwe and Julier sigma points  [1 ts file]
    enkf.rs  ensemble Kalman filter  [1 ts file]
    model.rs  NonlinearModel and the filter, sigma-point and model option tables  [1 ts file]
  forms.rs  the Harvey state-space form of ARMA models from plain coefficients, and the filters that serve it  [1 ts file]
  estimator.rs  filters as estimators: fitted_at(t) is the filter after t observations  [1 ts file]
```

#### recipes/time/dynamics

Dynamical systems with truth: named continuous systems and their phase portraits, orbits, chaos measures and bifurcations, mechanics from a Lagrangian, synchronisation, compartmental epidemics and data-driven discovery (DMD, Koopman, SINDy); iterated maps and fractals (escape time, Newton, IFS, L-systems, box counting); celestial mechanics (Kepler, n-body, restricted three-body, geodesics); and cellular automata and agent-based lattices (elementary rules, Life, sandpile, forest fire, traffic, lattice gases, lattice Boltzmann, Schelling, Sugarscape, Wa-Tor, boids). The ODE and PDE steppers are `numeric/calculus/ode`.
- depends on: base/numerics/{ode, linalg, geometry}, numeric/diff/ad, numeric/random/rand, recipes/time/systems, engines/optimise/composite (SINDy)
- replaces: TS dynamics (59 of 93 files are mine: ode and pde go to `numeric/calculus/ode`; 4 of the 59 go to infer, 12 are control, `identification` splits with `systems`)
- laws: NEW `dynamics_laws!` (conserved quantities of the Hamiltonian systems; the Lorenz Lyapunov exponent; automata rules against a table), compared in process with scipy and the TypeScript library
- golden paths: 11 (an ODE solve with sensitivities uses these systems as problems)
```
recipes/time/dynamics/
  flow/  continuous-time systems and their analysis
    named.rs  named vector fields with truth: Lotka-Volterra, Lorenz, van der Pol, damped pendulum, Rossler, Thomas, SIR  [1 ts file]
    portrait.rs  phase portraits: Jacobians, divergence and curl by AD, equilibria from many seeds, classification  [1 ts file]
    orbits.rs  Poincare sections by event detection, periodic orbits by shooting, Floquet multipliers  [1 ts file]
    chaos.rs  Lyapunov spectra and exponents, delay embedding, correlation dimension, recurrence quantification  [1 ts file]
    bifurcation.rs  continuation of equilibria and detection of bifurcation points  [1 ts file]
    mechanics.rs  Euler-Lagrange equations and Hamiltonian flows derived by AD from L(q, qdot)  [1 ts file]
    sync.rs  Kuramoto and other coupled oscillators: order parameter, critical coupling  [1 ts file]
    epidemics.rs  the SEIR compartmental model as equations and its basic reproduction number  [1 ts file]
    discover.rs  dynamic mode decomposition, extended DMD for the Koopman operator, SINDy  [1 ts file]
  map/  iterated maps and fractals
    maps.rs  logistic, tent, Henon, de Jong, Clifford, Ikeda, standard and circle maps; orbits, cobwebs, bifurcation diagrams, Lyapunov exponents  [1 ts file]
    attractors.rs  strange attractors of planar maps accumulated batch by batch  [1 ts file]
    escape_time.rs  Mandelbrot, Julia, Burning Ship and multibrot sets  [1 ts file]
    newton.rs  Newton fractals coloured by root  [1 ts file]
    ifs.rs  iterated function systems and their attractors  [1 ts file]
    l_system.rs  Lindenmayer systems and their turtle interpretation  [1 ts file]
    dimension.rs  box-counting dimension  [1 ts file]
  celestial/  orbital mechanics with truth
    kepler.rs  Kepler's equation: the anomalies, their conversions and solvers  [1 ts file]
    elements.rs  the six classical orbital elements and state vectors  [1 ts file]
    nbody.rs  the n-body problem as a Hamiltonian system with symplectic steppers  [1 ts file]
    three_body.rs  the circular restricted three-body problem: Lagrange points, Jacobi constant  [1 ts file]
    geodesics.rs  light bending in the Schwarzschild metric  [1 ts file]
    configurations.rs  named n-body configurations with truth: two-body, Pythagorean, figure eight, Lagrange triangle, solar system  [1 ts file]
  lattice/  cellular automata and agent-based models
    core.rs  state codec for checkpoints, modular indices on a torus, board hashes for period detection  [1 ts file]
    cellular/  automata on a grid or ring
      elementary.rs  Wolfram's 256 elementary cellular automata  [1 ts file]
      life.rs  Conway's Game of Life and life-like B/S rules  [1 ts file]
      ant.rs  Langton's ant and its generalisations  [1 ts file]
      sandpile.rs  the Abelian sandpile and self-organised criticality  [1 ts file]
      forest_fire.rs  the Drossel-Schwabl forest-fire model  [1 ts file]
      traffic.rs  the Nagel-Schreckenberg traffic model  [1 ts file]
      lattice_gas.rs  lattice gases with conserved number and momentum  [1 ts file]
      boltzmann.rs  the lattice Boltzmann method on D2Q9 with BGK collision  [1 ts file]
    agent/  agents on a landscape
      schelling.rs  Schelling's segregation model  [1 ts file]
      sugarscape.rs  Sugarscape: agents with vision and metabolism on a resource landscape  [1 ts file]
      wa_tor.rs  Wa-Tor predator and prey on a torus  [1 ts file]
      flocking.rs  Reynolds' boids: separation, alignment, cohesion  [1 ts file]
```

#### recipes/time/stochastic

Stochastic processes: Markov chains in discrete and continuous time, queues, branching, random walks; sample paths (the `Paths` record, Brownian and fractional Brownian motion, Gaussian processes as random functions, Levy processes); stochastic differential equations (Euler-Maruyama, Milstein, stochastic Runge-Kutta as Steppers, named diffusions with closed forms, stochastic calculus); and random sets and measures (temporal and spatial point processes, determinantal point processes, Dirichlet and Pitman-Yor processes, the Chinese restaurant and Indian buffet). Generative diffusion models moved to `nn/generative`.
- depends on: probability/dist/dist, numeric/random/rand, base/numerics/{linalg, ode, transform}, structures/graph/structure, core/step
- replaces: TS stochastic (20 of 23 files)
- laws: NEW `process_laws!` (the empirical law of simulated paths against the exact transition law; stationary distributions solve pi P = pi; schemes converge at their stated strong order), compared in process with scipy and the TypeScript library
- golden paths: 34 (simulating 1e5 SDE paths for a convergence study)
```
recipes/time/stochastic/
  markov/  chains, queues and branching
    chain.rs  discrete-time chains: classes and periods, stationary and n-step laws, hitting and absorption  [2 ts files, 1 merged]
    ctmc.rs  continuous-time chains: generator, exp(tQ), uniformisation, embedded chain  [1 ts file]
    queues.rs  M/M/1, M/M/c and M/G/1 queues, Erlang B and C, queue simulation, Little's law  [1 ts file]
    branching.rs  Galton-Watson processes with generating functions and extinction, birth-death processes, Yule  [1 ts file]
    walks.rs  random walks on lattices and graphs, self-avoiding walks  [1 ts file]
  paths/  sample paths on a time grid
    paths.rs  the Paths record, time grids, path algorithms and simulate_paths  [2 ts files, 1 merged]
    brownian.rs  Brownian motion with drift, bridges, exact increments  [1 ts file]
    fractional.rs  fractional Brownian motion, long-range dependence, Hurst estimators  [1 ts file]
    gaussian.rs  Gaussian processes as random functions: Brownian, bridge and OU covariances, Karhunen-Loeve  [1 ts file]
    levy.rs  compound Poisson, alpha-stable and variance-gamma processes  [1 ts file]
  sde/  stochastic differential equations
    solve.rs  Euler-Maruyama, Milstein, stochastic Runge-Kutta, Heun schemes as Steppers  [1 ts file]
    diffusions.rs  named diffusions with closed forms: OU, Vasicek, geometric Brownian motion, CIR, Bessel, Langevin, jump diffusions  [1 ts file]
    calculus.rs  Ito and Stratonovich integrals, checks of Ito's lemma and isometry, Girsanov  [1 ts file]
  point/  random sets and measures
    temporal.rs  Poisson (homogeneous, thinned), counting, renewal, Hawkes (with fit), Cox and marked processes, with a family table  [2 ts files, 1 merged]
    spatial.rs  spatial Poisson, Thomas and Matern cluster processes  [1 ts file]
    dpp.rs  determinantal point processes: L-ensembles, sampling, inclusion probabilities  [1 ts file]
    measures.rs  random measures: stick-breaking, Dirichlet and Pitman-Yor, CRP, IBP, beta and gamma processes  [1 ts file]
```

## Other tiers' modules that my files map to

Files of my domains whose capability belongs to a lower tier or to infer (they are in `map/<domain>.tsv`; the owning agent adopts the module; generated from the maps):
```
numeric/diff/ad/derivative/sensitivity.rs  <-  dynamics/ode/adjoint.ts
numeric/geometry/geometry/distance/pairwise.rs  <-  learn/_shared.ts
numeric/approximation/interp/approx/remez.rs  <-  signal/filters/_remez.ts
numeric/approximation/interp/basis/bspline.rs  <-  nn/additive/bspline.ts
numeric/linalg/linalg/solve/lstsq.rs  <-  linear/solvers.ts
numeric/calculus/ode/*  <-  33 files of dynamics/ode and dynamics/pde
numeric/functions/special/elliptic.rs  <-  signal/filters/_numeric.ts
numeric/transform/transform/pad.rs  <-  signal/_extend.ts
numeric/transform/transform/window/*  <-  7 files of signal/windows
engines/infer/population/filter/particle_filter.rs  <-  dynamics/filtering/particle.ts, dynamics/filtering/particle-options.ts, dynamics/filtering/guided.ts
engines/infer/population/filter/pmcmc.rs  <-  dynamics/filtering/pmcmc.ts
probability/dist/dist/natural/gaussian/kalman.rs  <-  dynamics/filtering/kalman.ts
probability/stats/describe/association/acf.rs  <-  timeseries/acf.ts
probability/stats/estimate/covariance.rs  <-  covariance/shrinkage.ts
```

## Notes

### Status and numbers

- **Provisional.** Only `base/functional` is first-branch (marked `core-1`). The rest of the tree is complete so the file mapping is not redone, not because anything is scheduled.
- 623 TypeScript files in 26 domains, each mapped once (learn: 57 of 82; the other 25 are workbench's, `map/_xref-learn.tsv`). Actions:

| domain         | files   | port | merge | split | new-shape | drop | host |
| -------------- | ------- | ---- | ----- | ----- | --------- | ---- | ---- |
| learn          | 57      | 32   | 6     | 13    | 2         | 4    | 0    |
| linear         | 27      | 21   | 3     | 2     | 1         | 0    | 0    |
| gam            | 17      | 15   | 0     | 1     | 1         | 0    | 0    |
| kernels        | 9       | 4    | 2     | 3     | 0         | 0    | 0    |
| kernel-methods | 13      | 11   | 1     | 0     | 0         | 1    | 0    |
| svm            | 9       | 9    | 0     | 0     | 0         | 0    | 0    |
| gp             | 12      | 12   | 0     | 0     | 0         | 0    | 0    |
| trees          | 16      | 15   | 0     | 1     | 0         | 0    | 0    |
| ensembles      | 12      | 9    | 1     | 2     | 0         | 0    | 0    |
| rules          | 7       | 6    | 0     | 1     | 0         | 0    | 0    |
| patterns       | 4       | 4    | 0     | 0     | 0         | 0    | 0    |
| cluster        | 16      | 13   | 2     | 1     | 0         | 0    | 0    |
| mixture        | 4       | 4    | 0     | 0     | 0         | 0    | 0    |
| decomposition  | 16      | 14   | 0     | 0     | 0         | 2    | 0    |
| manifold       | 12      | 10   | 1     | 0     | 0         | 1    | 0    |
| covariance     | 14      | 12   | 0     | 1     | 0         | 1    | 0    |
| anomaly        | 3       | 2    | 0     | 1     | 0         | 0    | 0    |
| survival       | 8       | 7    | 0     | 0     | 0         | 1    | 0    |
| embedding      | 5       | 5    | 0     | 0     | 0         | 0    | 0    |
| nn             | 103     | 93   | 4     | 6     | 0         | 0    | 0    |
| fields         | 16      | 13   | 0     | 0     | 0         | 3    | 0    |
| signal         | 67      | 52   | 11    | 1     | 1         | 2    | 0    |
| timeseries     | 42      | 36   | 3     | 0     | 1         | 2    | 0    |
| dynamics       | 93      | 68   | 14    | 7     | 3         | 1    | 0    |
| stochastic     | 23      | 19   | 3     | 1     | 0         | 0    | 0    |
| systems        | 18      | 14   | 3     | 0     | 0         | 1    | 0    |
| **all**        | **623** | 500  | 54    | 41    | 9         | 19   | 0    |
- 44 crates (3 in `base/functional`, 22 crates, 296 modules in learn, 10 crates, 120 modules in nn, 9 crates, 182 modules in time), 624 modules in 116 folders; 17 modules are `core-1`, 5 are NEW (no TypeScript behind them), 35 receive two or more TypeScript files, and 30 files of other agents' domains land in these crates (pgm structured, rating and the three optim and numerics learners).
- Method: inventory summaries for every file, the top of about 40 source files and the export lists of about 60 (the files of 600 to 2,000 lines that hold several algorithms are split by their exports). No file was read in full; splits follow export lists. Duplicates marked "suspected" were not compared line by line.

### (a) TypeScript that did not fit, and what I propose

- **a1. `learn/` is wide.** It has 22 crates, 296 modules, about as many as scikit-learn has modules, and the crates differ in dependency weight (a GP needs the tape and structured solves, a rule miner needs nothing). I found no cut with fewer crates that did not mix weights. If the width bothers you, the mechanical fix is one more path level by family: `learn/{core, linear, kernel, tree, unsupervised, structured, imperfect}/<crate>`, which is how the family headings above are already grouped. The paths of `structured` and `rating` are the infer agent's proposals and I kept them flat.
- **a2. `learn/bases` (X17).** `defineAgentMethod` and `sweepMethod` have no adopter outside `learn/bases` (re-checked by grep: only `bases.test-d.ts`): dropped with `agent.ts`, `_agent.ts`, `sweep.ts` (a sweep is `workbench/evaluate/tune`; an agent is a `decide/rl` engine), plus `_session.ts` (sessions are the base runner's). `defineTrainer` now has four adopters (kan, bayes-by-backprop, sequence-model, gam/neural), so it is kept in reduced form: `trainer.ts` and `_trainer.ts` become `nn/train/engine/estimator.rs`, the sklearn adapter of the neural engine. `iterative.ts` (152 users) becomes `estimator/protocol/fit.rs`: fit as a Stepper run under the shared lifecycle, which is what the estimator base always was. `kinds.ts` and `_classify.ts` become `protocol/kinds.rs`. Dropped: 4 files (`agent`, `_agent`, `sweep`, `_session`); reduced: 2 (`trainer`, `_trainer`); redesigned: 1 (`iterative`); ported: 1 (`kinds`).
- **a3. Four `*-method.ts` demonstrations dropped** (`fields/{field,nerf,splats}-method.ts`, `decomposition/convolutional-method.ts`): each composes a dataset generator with a model and a fit into a runnable method. There is no methods layer in the engine (CLAUDE.md); in Rust a run is model + engine + data + observer and these are examples. Their ingredients (fits, generators with truth) are mapped.
- **a4. Moved by capability.** `stochastic/diffusion-{models,samplers,training}` (3 files) to `nn/generative/diffusion` (generative networks, not process theory). `learn/{dp-sgd, uncertainty, bayes-by-backprop*, kan*, sequence-model}` to `nn` (they train modules). `gam/neural` to `nn/additive`. `learn/representation` to `manifold/quality`. `learn/click-models` to `rating`. `kernels/matrices` splits: kernel statistics stay, kernel PCA to `decomposition`. `dynamics/identification` splits: ARX, N4SID and RLS to `systems/identify`; DMD, Koopman and SINDy to `dynamics/flow/discover`. `anomaly/combine` splits into verbs, thresholds and combination. `signal/{sliding, mass, similarity}` go with the matrix profile to `similarity`. Windows (7), ODE and PDE (34) follow the base-math hints.
- **a5. Layering.** (i) `kernel` is imported by 5 probprog files (the GP model, the EP kernel and likelihood atoms, the nonparametric VI target, SVGD) and by `tune/surrogate`: it is ranked before `infer` (`layer: LOW`), like the workbench agent's five LOW crates. If you prefer a tier rule, `math/kernel` is the honest home (it is pure mathematics). (ii) `estimator/protocol` is imported by `probprog/models/probit-classification` and the CRF estimators; only the first is a violation (infer suite above methods). (iii) `rules/mining/subgroups.rs` imports `search/refinement` (`decide/search`): the workbench agent already proposed moving `refinement.rs` here; I agree (it is a pattern-mining operator). (iv) `nn/fields` depends on `perception/graphics`; `nn/generative` depends on `time/stochastic`; `learn/gp` on `time/stochastic/paths/gaussian.rs` (posterior path sampling): all fine as crate edges, and none is a cycle. (v) `learn/embedding` depends on `perception/text`. (vi) `workbench/evaluate/score` depends on `learn/estimator` (workbench toc), so `estimator` cannot depend on `score` or `validate`; the one place that wants cross-validation inside `estimator` (RFECV) takes it as a function argument. `workbench/evaluate/calibrate` uses `learn/linear/isotonic.rs` and `tune` uses `learn/gp`: both are downward edges. I checked the 44 crates of this file for cycles from their `depends on:` lines: none. Group order is a listing; the crate graph is the rule.
- **a6. Image processing has two owners.** `time/signal/image` (scipy.ndimage and scikit-image: filters, morphology, geometry, correlation, features, motion, segmentation) and `perception/vision/image` (OpenCV conventions: blur, histograms, Canny, pyramids). Blur, Sobel, Canny and thresholds exist in both. Proposal: `signal/image` is the numerical layer and owns the algorithms; `vision` keeps the OpenCV conventions (channel order, point order, border defaults) as thin wrappers. The vision toc says it depends on `recipes/time/signal (image filters)`, which is this crate.
- **a7. Kalman and the infer tier.** `engines/infer/exact/gaussian.rs` (probprog's dense conditioning and a Kalman driver) and `time/state_space/kalman` are both thin drivers over the one arithmetic in `dist/natural/gaussian`. They are different views (a probabilistic model compiled to a chain versus a named state-space model with parameters, missing data and EM) and I keep both, but they must not each hold a loop of their own: the arithmetic is shared and the scan is one function (owner: `state_space/kalman/filter.rs`, callable from infer if you let infer depend on `time`, otherwise a 20-line scan in each).
- **a8. HMMs.** The infer agent put the hidden Markov family in `recipes/graphical/pgm/hmm`. Nothing in `time/` duplicates it. Their EM (Baum-Welch) and my `generative/em.rs` use the one driver of `engines/infer/point/em.rs`.
- **a9. Particle filters (4 files).** `dynamics/filtering/{particle, particle-options, guided, pmcmc}` map to `engines/infer/population/filter` as the infer agent asked; `time/state_space/estimator.rs` keeps only the Kalman family of `state-filters.ts`. The resampling schemes are the one owner (base-math says `numeric/random/rand/resample.rs`, infer says `population/resample.rs`: they must reconcile).
- **a10. The functional layer and losses.** All 16 `nn/functional` files, `nn/init` and `nn/blocks/hippo` map to `base/functional`. Of the workbench agent's `losses` modules I expect these in `numeric/functional/loss` (they need only tensors, special functions and AD): `reduction`, `supervised/regression`, `supervised/classification`, `supervised/margin`, `penalty`, `representation/contrastive`. These stay in `workbench/evaluate/loss` because they need `math/prob`, `math/information` or `math/optimise`: `probabilistic/{density, divergence, generative}`, Sinkhorn, `structured/*`, `supervised/{ranking, segmentation}` (could move), `representation/{invariance, preference}`, `table`, `vector_ops`. If the merge decides that the whole loss crate sits in base, it cannot depend on `dist`, so density and divergence would split off.
- **a11. `fields`: nn, not perception**, for the reasons in the crate block.
- **a12. Overlaps that need one owner** (merged here, checked against the audit): `signal/filters/response` with `systems/frequency` (freqz, freqs, group delay); `signal/filters/_remez` with `numerics/approximation/best` (X22); `signal/_extend` with `numerics/convolution/padding`; `kernel perceptron` in `linear/online` and `kernel-methods/online-learners`; `covariance/shrinkage` with `stats/covariance` (the estimator wrappers stay, the numerics are the stats owner's); `stochastic/point-processes` with `datasets/events` (X22: the process is the algorithm, the generator wraps it); `dynamics/epidemics` (compartmental equations) with `graph/network/spreading` (spreading on a network): both kept, one each; `timeseries/features` and `stochastic/fractional` share the Hurst estimators; Gauss-Hermite rescales and probit tilted moments in `gp` (X04, X19).
- **a13. Data in code.** `signal/wavelets/_filters.ts` (1,426 lines of coefficients generated from PyWavelets 1.8.0) becomes a build step that emits the tables (`new-shape`), as the workbench agent treats the vendored datasets. `timeseries/_johansen-tables.ts` (99 lines of critical values) stays as a data module next to the MacKinnon tables of `math/stats`.
- **a14. Names other agents used for my crates.** The workbench toc says `learn/{mixture, ensembles, trees}` and `learn/patterns`; they are `learn/generative/mixture`, `learn/tree` (trees and ensembles in one crate: they share the split search) and `learn/rules/mining`. The base-math toc says `methods/nn/functional`: it is `numeric/functional/ops` (coordinator's instruction), and its `recipes/learn/linear/glm/fit.rs` and `recipes/learn/decomposition/completion.rs` are `linear/core/objective.rs` and `decomposition/factor/completion.rs` here (the `sparse_coding` paths are unchanged). The infer toc's `recipes/learn/structured/{chain,graph}` and `recipes/learn/rating` are adopted as they are. `agents/control.ts` (`lqr`) in the decide tier duplicates `time/control/state/optimal.rs` (workbench toc, c): one owner, the crate here.
- **a15. Files dropped (19), each with its reason in the map:** dead abstractions (X17), demonstration methods, private test builders (X26), glue that vanishes with the typed `Matrix`, `Vector` and `Image` views (X01, X27), and one generated-data helper. No source file is dropped for lack of a use:
  - `covariance/_matrix.ts`: eigendecomposition helpers as row arrays: numeric/linalg/linalg owns them (X01, X27)
  - `decomposition/_linear.ts`: column means and a thin SVD as row arrays: numeric/linalg/linalg owns them (X01, X27)
  - `decomposition/convolutional-method.ts`: a demonstration composing a pulse-train generator with the convolutional fit: becomes an example, not a library module
  - `dynamics/filtering/_check.ts`: argument checks of the hazard and segment files: typed configs validate at construction
  - `fields/field-method.ts`: a demonstration composing generators, a field and a fit: becomes an example, not a library module
  - `fields/nerf-method.ts`: a demonstration composing a scene, a radiance field and a fit: becomes an example
  - `fields/splats-method.ts`: a demonstration composing a scene and a splat fit: becomes an example
  - `kernel-methods/_testdata.ts`: private test builder (X26); generators with truth in workbench/data
  - `learn/bases/_agent.ts`: tabular-agent maps and episodes of the dead agent base
  - `learn/bases/_session.ts`: extendSession delegates session verbs one by one; sessions are a Stepper run in core/run
  - `learn/bases/agent.ts`: defineAgentMethod has no adopter outside learn/bases (audit X17); agents are decide/rl engines
  - `learn/bases/sweep.ts`: sweepMethod has no adopter outside learn/bases (X17); a sweep is workbench/evaluate/tune
  - `manifold/_planted.ts`: planted layouts for tests: generators with truth in workbench/data/generate (X26)
  - `signal/_shared.ts`: float views, axis handling and small constructors: tensor and typed views in base
  - `signal/image/_plane.ts`: a grey image as a row-major plane: the Image view of tensor
  - `survival/_util.ts`: scalar special-function views and an SPD inverse: special and linalg own them (X01, X03)
  - `systems/_shared.ts`: number views of values, complex lists and polynomials: typed Polynomial and Complex in base
  - `timeseries/_matrix.ts`: small dense matrices as arrays of rows: linalg owns them (X01, X27)
  - `timeseries/_series.ts`: a series as a Float64Array of primal values: the typed Vector view

### (b) Capabilities the plan needs that the TypeScript lacks (NEW in the tree)

- **estimator layer**: `estimator/laws.rs` (`estimator_laws!`, the check_estimator equivalent). The sklearn names of solvers: `linear/core/solver.rs` offers today `auto, cholesky, qr, svd, irls, coordinate-descent, lbfgs, owlqn` (verified in `linear/solvers.ts`); the owner's list adds `lsqr`, conjugate gradient, Newton-CG, SAG and SAGA (all exist in `math/optimise` and `numeric/linalg/linalg/iterative`; the slot needs the wiring and the `auto` rule for them) and sklearn also has `newton-cholesky` and `liblinear`-style dual coordinate descent for logistic regression. Not found as named estimators: `SGDClassifier` and `SGDRegressor` (the stochastic slot exists, the named configuration does not; `linear/online.ts` has the perceptron family only), `RANSACRegressor` (RANSAC is in `probability/stats/describe/summary/robust.rs`, not in `linear/robust`, which has Huber, Theil-Sen and quantile regression), `NearestNeighbors` as a transformer, categorical features in `histogram-boosting` (missing values are handled, categoricals are not).
- **generative**: `em.rs`, the `EmModel` adapter over the one EM driver.
- **nn/train**: `engine/loader.rs` (the data loader: batches, shuffling by epoch key, padding and collation) and `hooks/events.rs` (typed events and state views of the engine). The TypeScript has neither: batches came from `workbench/data`, and callbacks wrote to string channels.
- **series**: `arma/likelihood.rs` (a log-likelihood as a `Problem` with exact AD instead of a central difference).
- **law suites**: `module_laws!`, `train_laws!`, `kernel_laws!`, `tree_laws!`, `em_laws!`, `cluster_laws!`, `lti_laws!`, `filter_laws!`, `kalman_laws!`, `profile_laws!`, `process_laws!` and the others named in the blocks.
- **Capabilities I see missing and did not add**: federated learning (the plan lists it); `Prophet`-style additive forecasting; structural time series (unobserved components) as state-space forms (only the ARMA form and the ETS recursion exist; no file in `timeseries` mentions unobserved components); a `partial_fit` surface across all estimators (`protocol/fit.rs` provides it; today `fit` is the stepped algorithm and few estimators expose incremental updates beyond the online learners, mini-batch k-means and incremental PCA).

### (c) Duplicates merged

- **Kernel owner**: kernels, kernel-methods, svm and gp share one crate `kernel`; `learn/_shared.rbfGram`, the squared-distance loops of `manifold/tsne`, `cluster/kmeans`, `kernels/_distance` go to the pairwise owner (X12).
- **EM**: mixture EM, probabilistic PCA and factor analysis, mixture of experts, click models and Baum-Welch use one driver (`engines/infer/point/em.rs`).
- **Kernel perceptron**: `linear/online` and `kernel-methods/online-learners` merge into `kernel_methods/online/budgeted.rs`.
- **Least squares** (X02): `linear/solvers.leastSquaresSolve`, `gls`, `kernel-methods/feature-ridge`, `timeseries/arma-fit`, `signal/filters/apply` call `lstsq`; **dense helpers** (X01) in `linear/{bayesian-online, mixed}`, `kernel-methods/{kernel-ridge, online-kernel}`, `decomposition/cross-decomposition`, `gam/extended` use the one SPD type.
- **Special functions** (X03, X09): the private `erf`, normal CDF, `lgamma`, `sigmoid`, `softmax` of `trees/{classic, hoeffding}`, `decomposition/lda`, `mixture/variational`, `embedding/word2vec`, `fields/fit-splats`, `timeseries/smoothing`, `linear/zero-inflated`, `kernel-methods/{_classifier, multiple-kernel}`, `learn/selective-inference`, `learn/privacy` call `special`.
- **Quantile, rank, binning** (X10): `learn/{dummy, mrmr}`, `trees/criteria`, `rules/{_table, sets}`, `ensembles/{histogram-boosting, cyclic-binning}`, `covariance/spectral`, `signal/{audio/rhythm, wavelets/denoise}`, `timeseries/{features, ets-intervals}` call `math/stats`.
- **Bootstrap loops** (X16): `kernel-methods/mean-embedding` calls `probability/stats/describe/resample`. **ACF and Hurst** (X11): `timeseries/acf` merges into `math/stats` (`association/acf.rs`).
- **Entropy and divergences** (X20, X33): `learn/naive-bayes` (conditional MI), `learn/theory.gaussianKl`, `timeseries/shapelets`, `nn/variational/elbo` call `math/information` and `dist`.
- **Root finders and line searches** (X07, X08): `systems/margins`, `dynamics/control/compensators`, `dynamics/celestial/kepler`, `signal/lomb-scargle`, `gam/{pirls, extended}` call `roots` and `linesearch`.
- **Optimiser loops** (X17): `fields/{fit-field, fit-nerf, fit-splats}`, `nn/adversarial`, `learn/dp-sgd`, `nn/training/alternating` are engines or variants of `nn/train`; the others call `engines/optimise/firstorder::minimizer`.
- **Boosting losses** (X25): `ensembles/_boosting` losses are the scalar kernels of `numeric/functional/loss`; SVM squared hinge likewise.
- **B-splines** (X24): `nn/additive/bspline` is the one B-spline basis of `interp`, written over differentiable values.
- Smaller merges into an owner module: 54 files in all (private helpers into the public module they serve).

### (d) Questions for the owner

1. a1: keep `learn/` flat with 22 crates (sklearn-like, but it breaks the ten-entries rule) or add the family level?
2. a5(i): `kernel` ranked LOW in `learn` (my proposal) or moved to `math/kernel`?
3. a10: does the whole `loss` crate sit in `base/functional`, or only the six modules above while the rest stays in `workbench/evaluate/loss`? Does `numeric/functional/ops` accept being a base crate (it depends only on base)?
4. a6: one owner for image processing: `time/signal/image` (my proposal) or `perception/vision`?
5. Where does the one EM driver live: `engines/infer/point/em.rs` (my assumption), or a small crate in `math/optimise` (an EM is a fixed-point engine with a bound, like the others there)? It is used by learn, rating and the HMMs.
6. a7: may `engines/infer/exact/gaussian.rs` call `time/state_space/kalman`? That needs infer to depend on a methods crate, which the tier order forbids; the alternative is to move the `kalman` filter and smoother drivers (not the model type) into `probability/dist/dist/natural/gaussian` next to the arithmetic. I lean to that.
7. `nn/fields` (my decision) or `perception`? And should `graphics` grow a differentiable renderer so that volume rendering and splat projection move there?
8. `learn/bases/trainer` reduced to one adapter (a2). Is it right to keep the sklearn adapter of the neural engine, or should networks stay out of the estimator protocol?
9. `time/series` stays classical (ARIMA, ETS, VAR, GARCH). Neural forecasters (N-BEATS) are in `nn/arch/sequence/forecast.rs`. Do you want a `forecast` facade over both, with one `Forecaster` trait and the backtesting of `workbench/evaluate/split/temporal`?
10. Golden paths 25 to 34 (new; the workbench agent proposed 13 to 24): 25 ridge, lasso and elastic-net paths on 1e5 rows by 1e3 columns with each linear solver; 26 t-SNE and UMAP on 1e4 points; 27 randomised PCA on 1e5 by 500; 28 a Kalman smoother of 1e5 steps in dimension 6 with EM, an ARIMA fit and a GARCH fit on 1e5 observations; 29 the exact matrix profile of 1e5 points; 30 a REML GAM of five smooths on 1e4 rows; 31 a diffusion model on a 2-D mixture, 5,000 steps; 32 Cox on 1e5 rows with ties; 33 a Gaussian splat fit of 1e4 Gaussians on 20 views; 34 1e5 SDE paths for a convergence study. Adopt, or keep the twelve?
11. The 22-crate `learn` and the 9-crate `time` mean 31 crates for 623 files. Is that too fine for a first publication, or should `learn` ship as fewer crates with the same module folders?

### (e) Observers, controllers and typed events (owner correction applied)

- `train` defines the typed events of its own engine (`BatchObs`, `EpochObs`, `GradObs`, `ActivationObs`); `state_space` defines `FilterObs` (step, filtered mean and covariance, innovation); `similarity` defines `ProfileObs` (diagonal, best so far); `cluster`, `tree` and `gam` define their own small events (`AssignObs`, `NodeObs`, `PirlsObs`). Cadence wraps an observer; the default observer keeps the final state. No string channels: the TypeScript `*-contract.ts`, `*-options.ts` and `defineContract` paths become typed events and `params` tables inside the module of each algorithm.
- Controllers are separate values: `train/hooks/controllers.rs` (early stopping, learning-rate steering), the patience rules of `math/optimise`, the stopping rules of EMD and the changepoint thresholds. A consumer that needs an observable declares it; the host's observer is unioned with those needs.
- Option tables (`*-options.ts`, 23 files here) are typed enums inside the module they configure (map action `merge-into-owner` or `new-shape`).

### (f) What each crate needs from the first branch

The first branch is tensors, numerics, autodiff, distributions with the natural parameterisation, linear algebra, the functional network layer and the basic optimisers. Read as a checklist for what has to exist before a crate here can be built; items outside the branch are marked `later`.

| crates                                                                        | needs from the first branch                                                                                                                                                                                                          | needs that is not in it                                                                                                                                        |
| ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `base/functional/{ops, init, loss}`                                           | tensor kernels (broadcast, reductions, gather and scatter, sort), AD primitives with `jvp` and `vjp`, `special` (logistic, erf, gamma), `transform::conv_nd`, `rand` keys, QR for the orthogonal initialiser                         | nothing: this is the branch                                                                                                                                    |
| `nn/{module, train}`                                                          | the functional layer, AD (reverse, no higher order), SGD, momentum, Adam, AdamW, schedules, clipping, `ParamSet`, `Stepper`, observers and controllers, checkpoint serialisation                                                     | `workbench/data` batch sources (a small loader is in `train/engine/loader.rs`)                                                                                 |
| `nn/{arch, additive, bayes, decode, compress, robust, generative, fields}`    | as above, plus `numerics/ode` with the adjoint rule (neural ODEs, continuous flows), `dist` bijectors (flows), `dist::natural` Gaussian KL (variational layers)                                                                      | `interp/basis/bspline` (additive), `perception/graphics` (fields), `engines/infer/variational` (the `vi_fit` rows), `time/stochastic` SDE steppers (diffusion) |
| `learn/estimator`                                                             | `Stepper`, params tables, `Key`, `Status` and `Outcome`, matrix views, the solver slot of `optimise/problem`                                                                                                                         | `workbench/evaluate/{metrics, split}`                                                                                                                          |
| `learn/{linear, survival, covariance}`                                        | linear algebra (Cholesky, QR, SVD, `lstsq`, `lsqr`, CG), `glm` families and deviances, L-BFGS, Newton-CG, coordinate descent, SAG and SAGA (the solver interface for L-BFGS-style methods, not only the stochastic ones), AD (`hvp`) | OWL-QN and proximal operators (`optimise/composite`), `stats` inference tables                                                                                 |
| `learn/{kernel, kernel_methods, gp, svm}`                                     | pairwise distances through `gemm`, Cholesky with an SPD policy, structured operators (Toeplitz, Kronecker, low rank), AD through `cholesky`, `solve`, `logdet`, L-BFGS                                                               | bounded L-BFGS (`optimise/constrained`), SMO (`constrained/dual`), EP for `gp/approximate` (`engines/infer/message`)                                           |
| `learn/{tree, rules, cluster, anomaly, neighbours, manifold}`                 | sort and argsort, histograms, `rand` (bootstrap, permutation, Philox streams), the executor for parallel trees                                                                                                                       | spatial indexes (`geometry/spatial`), graph structure (`math/graph`), `stats` binning                                                                          |
| `learn/{decomposition, generative, embedding, weak, guarantees, rating, gam}` | SVD and randomised SVD, `eigh`, sparse operators, Adam and L-BFGS                                                                                                                                                                    | the EM driver (`engines/infer/point`), `interp/basis`, pursuit solvers (`optimise/composite`), `dist` for the bounds                                           |
| `time/{systems, control, signal}`                                             | FFT, convolution, windows, polynomials and rational functions, root finding, `eig` and Schur with Riccati solvers, `special` (elliptic, Bessel)                                                                                      | `numerics/ode`, QP solvers (`optimise/constrained`), `interp/approx/remez`                                                                                     |
| `time/{series, state_space, changepoint, similarity}`                         | small fixed-size matrices, the natural Gaussian algebra (`natural/gaussian`), AD for `Problem::from_fn`, L-BFGS or BFGS, FFT                                                                                                         | `stats` ACF and tests, conjugate updates (`natural/conjugate`)                                                                                                 |
| `time/{dynamics, stochastic}`                                                 | `rand` streams and distributions, `numerics/ode` (including symplectic steppers), linalg                                                                                                                                             | `geometry`, `math/graph` (walks), `optimise/composite` (SINDy)                                                                                                 |

Suggested order after the core, following `CORE-v2.md` section 3: the neural engine (`nn/module`, then `nn/train`, which need only the branch), then the analytic and gradient-based estimators (`learn/estimator`, `learn/linear`, `learn/kernel`, `learn/gp` after bounded L-BFGS), then `time/{systems, signal}` (FFT and filters are first-branch numerics), and the Kalman engine once `natural/gaussian` is in; trees, clusters and the rest in any order, since they share only the kernels of the branch.
