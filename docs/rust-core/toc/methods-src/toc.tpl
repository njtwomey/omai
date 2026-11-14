# TOC: tier methods/ (groups learn, nn, time) and the functional layer base/functional

Written 2026-11-14 by the methods agent. Source: the @@TOTAL_FILES@@ TypeScript files of 26 domains (learn without the 25 files the workbench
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

### Group base/functional/ (@@G_BASE@@)

Added at the coordinator's request: the pure functions of a neural network, so that the tiers below `methods` (losses, the AD
tests, the numerics benchmarks, inference with network likelihoods) can use them. Everything here is a function of tensors (no
module, no parameters, no training loop); `methods/nn` is built on it. It depends only on base crates (`array/tensor`, `diff/ad`,
`numerics/{special, transform}`, `random/rand`). Three crates.

#### base/functional/ops  [core-1: the dense and spatial functions; the sequence, graph and field encodings are provisional]
Activations, linear maps and embeddings, normalisation, stochastic regularisers, attention, convolution and pooling over any
number of spatial axes, resampling, position encodings, and the provisional recurrences, scans, graph and set functions. Each
function is a primitive with kernels and `jvp`/`vjp` rules (convolution calls `transform::conv_nd`, activations call the scalar
kernels of `special`); nothing in it allocates a module.
- depends on: base/array/tensor, base/diff/ad, base/numerics/{special, transform}, base/random/rand
- replaces: TS nn/functional (16 files)
- laws: `primitive_laws!` on every function (vjp and jvp against finite differences, no input mutated); NEW `functional_laws!`
  (activations against closed forms, convolution against the direct sum and its adjoint, attention against an explicit softmax,
  normalisation invariants, dropout mean and mask by key), compared in process with PyTorch (`torch.nn.functional`)
- golden paths: 5 (the MLP and CNN step is these functions), 10 (convolution shares the FFT kernel)
- status: core-1 for activation, linear, norm, dropout, attention, spatial/{conv, pool, image}, encoding/positional
@@TREE base/functional/ops@@

#### base/functional/init  [core-1]
Weight initialisers in torch.nn.init's shape (fans and gains, Xavier, Kaiming, LeCun, truncated normal, orthogonal, identity,
Dirac, sparse), written over `rand` keys, and the HiPPO and S4D state matrices of state-space layers. Three modules from one
TypeScript file plus one provisional module; kept as its own crate because layers, models and tests all call it and it has
nothing in common with `ops` but the tensor type.
- depends on: base/array/tensor, base/numerics/linalg (orthogonal), base/random/rand
- replaces: TS nn/init (1 file), nn/blocks/hippo (1 file)
- laws: NEW `init_laws!` (variance of each scheme at its fan, orthogonality of the orthogonal scheme, same key same weights),
  compared in process with torch.nn.init statistics
- golden paths: 5
- status: core-1 for fan, scheme, fill
@@TREE base/functional/init@@

#### base/functional/loss  [core-1] (modules expected from the losses domain; see Notes a10)
The functional losses that need only tensors and special functions: reductions, regression, classification, margin, penalty and
contrastive losses, as scalar kernels over a `Real` trait that the metric twins (`workbench/evaluate/metrics`) and the boosting
losses (`learn/tree/boost/loss.rs`) call with f64. **None of its modules maps from my domains**: the `losses` domain is the workbench
agent's, mapped to `workbench/evaluate/loss`. This block records what I expect the merge to find here instead; the workbench
modules that need `math/prob/dist`, `math/information` or `math/optimise` (density, divergence, generative, Sinkhorn, structured and
physics losses) stay there.
- depends on: base/array/tensor, base/diff/ad, base/numerics/special
- replaces: TS losses (reduction, regression, classification, margin, penalty, contrastive: 6 of 18 files; workbench map)
- laws: `primitive_laws!` on every loss; NEW `loss_laws!` (zero at the optimum, symmetry and convexity where claimed, reduction and weight invariants)
- golden paths: 5
- status: core-1
@@TREE base/functional/loss@@

## Tier methods/

### Group learn/ (@@G_LEARN@@)

The learning methods that are not decision-making, reasoning or perception. Organised by what kind of model it is, with
scikit-learn's module names as the guide and its surface (`fit`, `predict`, `predict_proba`, `transform`, `score`, `get_params`,
`set_params`, `clone`, pipelines, the `solver=` names) as the interface. The crates below are listed in families; the paths are
flat (Notes a1 asks whether you want the families as one more path level).

**Family: the estimator layer**

#### methods/learn/estimator
The sklearn layer. The `Estimator` trait is model + engine + data in sklearn clothes: typed hyperparameters (an unknown field is an
error, one name per concept), `fit` as a run of the shared lifecycle (so it can be stepped, streamed, budgeted and resumed),
`Fitted` values that serialise, the kinds (classifier, regressor, clusterer, transformer, outlier detector) with their verbs,
pipelines and column transformers, the multi-class, multi-label and multi-output wrappers, baselines, feature selection around any
estimator, and the `estimator_laws!` conformance suite. The TypeScript `learn/bases` is reduced to what has users (Notes a2).
- depends on: base/foundation/{base, params, step, run}, base/array/{matrix, tensor}, math/stats, math/optimise/problem (the solver slot), workbench/evaluate/{metrics, split} (both LOW). Not on `score` or `validate`: `workbench/evaluate/score` depends on this crate, so RFECV in `select/wrapper.rs` takes its cross-validation as a function argument that `validate` fills
- replaces: TS learn/{estimator, validation, _shared, _classify, _staged, _stages, compose, dummy, explained, multiclass, multilabel, multioutput, feature-selection*, mrmr, relief, knockoffs, stability-selection, selective-inference, feature-synthesis}, learn/bases/{iterative, kinds}
- laws: NEW `estimator_laws!` (the equivalent of check_estimator: params round trip, fit deterministic for a key, clone independent, shapes and error messages, sample-weight invariance where claimed, refit and warm start, describe returns its views); pipeline laws (a pipeline equals its stages by hand)
- golden paths: none directly (every estimator below runs through it)
- layer: LOW for `protocol` (probprog/models/probit-classification and the CRF estimators import it)
@@TREE methods/learn/estimator@@

**Family: linear and additive models**

#### methods/learn/linear
Linear and generalised linear models. The model is an objective (a `SmoothProblem` over a response family of `math/prob/glm` and a
penalty) and the solver is a slot: Cholesky, QR, SVD, `lsqr`, conjugate gradient, L-BFGS, Newton-CG, OWL-QN, coordinate descent,
IRLS, SAG and SAGA, with `solver: auto` choosing by size, conditioning and penalty as scikit-learn does. Every named model (ridge,
lasso, elastic net, logistic, Poisson, gamma, Tweedie, negative binomial) is a configuration of one estimator. Around it: models for
other responses (multinomial, ordinal, zero-inflated, censored), paths and selection, robust and expectile regression, Bayesian
and online fits, correlated errors, and the statistical inference of statsmodels.
- depends on: base/numerics/linalg, math/prob/glm, math/optimise/{problem, smooth, composite, firstorder}, methods/learn/estimator, math/stats
- replaces: TS linear (27 files), learn/{pava, pava-options}, the model half of optim/glm (via `optim/glm.ts`), the covariance types of stats/_linear
- laws: `estimator_laws!`; `solver_matrix` rows for logistic regression on separable data and L1 problems; NEW `glm_laws!` (score equations hold at the fit, deviance against scikit-learn and statsmodels in process, every solver reaches the same optimum on a well-posed problem)
- golden paths: 25 (ridge, lasso and elastic-net paths on 1e5 rows by 1e3 columns with each solver), 2 (the logistic objective that EP is compared with)
@@TREE methods/learn/linear@@

#### methods/learn/gam
Generalised additive models after mgcv: terms and their penalised designs on the spline bases of `base/numerics/interp/basis`,
penalised IRLS as a Stepper, smoothing-parameter selection by REML, ML or GCV in an outer iteration, extended families and GAMLSS,
Cox with smooths, and the inference and checking of a fitted model. Neural additive models are in `nn/additive`.
- depends on: methods/learn/linear, base/numerics/{interp, linalg}, math/prob/glm, math/optimise/{problem, smooth}, methods/learn/estimator
- replaces: TS gam (16 of 17 files; neural.ts goes to nn/additive)
- laws: `estimator_laws!`; NEW `gam_laws!` (a penalised fit equals the unpenalised one at lambda 0; effective degrees of freedom between rank bounds; REML gradient against finite differences), compared in process with statsmodels and pyGAM behaviour
- golden paths: 30 (a REML fit of five smooths on 1e4 rows)
@@TREE methods/learn/gam@@

**Family: kernel machines (one kernel owner)**

#### methods/learn/kernel
Kernel functions with their hyperparameters as data, kernel algebra, Gram and cross-Gram builders on one pairwise-distance path,
the scikit-learn kernel names, explicit feature maps (random Fourier, Nystroem, sketches) and kernel-matrix statistics. The one
owner: SVMs, kernel methods, Gaussian processes, the inference atoms and the tuning surrogate all call it. Gram gradients are
derivatives through the tape, not hand-written per kernel.
- depends on: base/numerics/{geometry (pairwise), linalg}, base/diff/ad, base/array/tensor
- replaces: TS kernels (9 files), the rbfGram and squared-distance copies of learn/_shared (X12)
- laws: NEW `kernel_laws!` (Gram symmetric and positive semi-definite where claimed, closure of the algebra, hyperparameter gradient against finite differences, a feature map's inner product converges to the kernel), compared in process with scikit-learn's `pairwise_kernels`
- golden paths: 1 (the RBF plus periodic Gram of the GP), 7 (SMO kernel rows)
- layer: LOW (imported by probprog atoms and models, the variational suite and tune/surrogate): ranked before infer
@@TREE methods/learn/kernel@@

#### methods/learn/kernel_methods
Regularised learning in a feature space through a Gram matrix: kernel ridge in the dual and over explicit features, kernel
selection by evidence, leave-one-out and GCV, kernel quantile and expectile regression, kernel logistic regression and LS-SVM,
kernel CCA and PLS, multiple kernel learning, mean embeddings with MMD, kernel Bayes and Stein discrepancies, and online kernel
learners. Each estimator keeps the closed form as one more way to reach the same optimum as the solver.
- depends on: methods/learn/kernel, base/numerics/linalg, math/optimise/{problem, smooth}, methods/learn/estimator, math/stats
- replaces: TS kernel-methods (13 files), the kernel perceptron of linear/online
- laws: `estimator_laws!`; closed form equals solver optimum; NEW `online_laws!` (a budgeted learner never exceeds its budget; KRLS equals batch ridge when the dictionary is complete)
- golden paths: 1 (kernel ridge shares the Cholesky path)
@@TREE methods/learn/kernel_methods@@

#### methods/learn/svm
Support vector machines on the SMO solver of `math/optimise/constrained/dual`: C-SVC, nu-SVC, SVR, nu-SVR, one-class and SVDD as six duals over one interface, probabilities from pairwise coupling, the liblinear primal models (LinearSVC, LinearSVR with squared-hinge and epsilon-insensitive losses on the solver slot), and the squared-loss variants with a smooth primal.
- depends on: methods/learn/kernel, math/optimise/{constrained, problem, smooth}, methods/learn/estimator, base/numerics/linalg
- replaces: TS svm (9 files)
- laws: `estimator_laws!`; `kkt_laws` (KKT residuals at the answer), decision values against libsvm and liblinear in process
- golden paths: 7 (an RBF SVM with SMO on 1e4 samples)
@@TREE methods/learn/svm@@

#### methods/learn/gp
Gaussian processes: exact regression and classification, the log marginal likelihood differentiated through `cholesky`, `solve` and
`logdet`, hyperparameter search by a bounded quasi-Newton solver, Laplace and EP for non-Gaussian likelihoods (EP is a
configuration of the one EP of `infer/family/message`, not a fourth copy), sparse and variational approximations, the relevance
vector machine, and the stochastic variational GP. Structured matrices (Toeplitz, Kronecker, low-rank plus diagonal) give the
cheap solves.
- depends on: methods/learn/kernel, base/numerics/linalg, base/diff/ad, math/optimise/{problem, constrained}, infer/family/message, methods/learn/estimator
- replaces: TS gp (12 files)
- laws: `estimator_laws!`; NEW `gp_laws!` (marginal-likelihood gradient against finite differences, posterior equals the dense formula, sparse bounds are lower bounds, SVGP ELBO is a lower bound of the exact evidence)
- golden paths: 1 (RBF plus periodic, n = 1,000 to 5,000, L-BFGS), 4 (SVGP with Adam)
@@TREE methods/learn/gp@@

**Family: trees, rules and neighbours**

#### methods/learn/tree
Decision trees, forests and boosting on one split search and one set of impurities (exact and histogram-based): CART as a Stepper, the classic growers, pruning, Hoeffding trees for streams, Bayesian trees (a prior over structures, exact enumeration and Metropolis-Hastings), averaging ensembles (bagging, random forests, extra trees), gradient, histogram and cyclic boosting, AdaBoost, stacking and voting. The isolation forest is in `anomaly`.
- depends on: methods/learn/estimator, base/array/matrix, base/random/rand, math/stats (binning), math/information (entropy), workbench/{evaluate/validate (stacking's cross-fitting), data/prepare (resampling)}
- replaces: TS trees (16 files), ensembles (12 files)
- laws: `estimator_laws!`; NEW `tree_laws!` (a fitted tree reproduces its training partition; importances sum to one; the histogram search equals the exact search on binned data; bit-identical on 1 and 16 threads), compared in process with scikit-learn's trees, forests and boosting
- golden paths: 6 (a random forest on 1e5 rows by 50 columns, 100 trees; trees are the parallel unit)
@@TREE methods/learn/tree@@

#### methods/learn/rules
Rule learning and pattern mining: the rule representation, sequential covering (CN2, PRISM), RIPPER, rule lists over mined antecedents, OneR, frequent itemsets (Apriori, FP-growth, Eclat), association rules, sequential patterns (PrefixSpan, GSP) and subgroup discovery.
- depends on: methods/learn/estimator, math/stats (binning), math/information, decide/search (refinement operators; Notes a5)
- replaces: TS rules (7 files), patterns (4 files)
- laws: `estimator_laws!`; NEW `mining_laws!` (every miner returns the same itemsets as brute force on small data; support is anti-monotone), compared in process with mlxtend
- golden paths: none directly
@@TREE methods/learn/rules@@

#### methods/learn/neighbours
Nearest-neighbour learners over the spatial indexes of `base/numerics/geometry/spatial`: k-nearest and radius classifiers and regressors, nearest centroid and shrunken centroids, and metric learning (NCA, LMNN) as objectives on a solver slot.
- depends on: base/numerics/geometry (pairwise, spatial), math/optimise/{problem, smooth}, methods/learn/estimator
- replaces: TS learn/{neighbours, metric-learning}
- laws: `estimator_laws!`; the kd-tree and ball-tree answers equal brute force
- golden paths: none directly (kNN search is the shared hot path of manifold and anomaly)
@@TREE methods/learn/neighbours@@

#### methods/learn/generative
Models of the data first and the label second: finite mixtures fitted by one EM (Gaussian, Bayesian Gaussian by variational inference, mixtures of experts), naive Bayes in five variants plus tree-augmented and AODE, and discriminant analysis. **One EM**: the driver (restarts, acceleration, convergence on the bound) is `infer/family/point/em.rs`; the models here implement its `EmModel` trait through `em.rs`; HMM Baum-Welch, probabilistic PCA and factor analysis use the same driver.
- depends on: infer/family/point (EM), methods/learn/{estimator, cluster (k-means initialisation), covariance}, math/prob/dist, base/numerics/linalg
- replaces: TS mixture (4 files), learn/{naive-bayes, discriminant}
- laws: `estimator_laws!`; NEW `em_laws!` (the bound never decreases; responsibilities sum to one; agreement with scikit-learn's mixture on shared starts)
- golden paths: 9 (k-means and a Gaussian mixture on 1e5 rows)
@@TREE methods/learn/generative@@

**Family: unsupervised structure**

#### methods/learn/cluster
Clustering: centre and medoid partitions (Lloyd, mini-batch, Elkan, bisecting, kernel k-means, k-medoids, fuzzy c-means, constrained), density-based (DBSCAN, OPTICS, HDBSCAN, mean shift), graph-based (spectral, affinity propagation), agglomerative, biclustering, and the gap statistic. Cluster-quality indices are `workbench/evaluate/metrics`.
- depends on: methods/learn/{estimator, neighbours}, base/numerics/geometry, math/graph/structure (spanning trees, Laplacians), math/optimise/problem, base/random/rand
- replaces: TS cluster (16 files)
- laws: `estimator_laws!`; NEW `cluster_laws!` (labels partition the rows; inertia non-increasing per Lloyd step; Elkan equals Lloyd; single linkage equals the minimum spanning tree cut), compared in process with scikit-learn and scipy
- golden paths: 9 (k-means on 1e5 rows)
@@TREE methods/learn/cluster@@

#### methods/learn/anomaly
Outlier detection: the shared verbs and exposition (score, decision function, predict as -1 and 1), thresholds (contamination, quantile, peaks over threshold, Tukey fences, robust z-score), score normalisation and combination for ensembles of detectors, the isolation forest and its extended form, and neighbour-based detectors. The elliptic envelope is in `covariance/estimate/robust.rs` and the one-class SVM in `svm`; both are listed here for discovery only.
- depends on: methods/learn/{estimator, neighbours}, math/stats (quantile, tail fit), base/random/rand
- replaces: TS anomaly (3 files)
- laws: `estimator_laws!`; contamination equals the flagged fraction; scores monotone in a planted outlier's distance
- golden paths: none directly
@@TREE methods/learn/anomaly@@

#### methods/learn/decomposition
Matrix factorisation and dictionary methods: PCA (full, randomised, truncated), probabilistic PCA and factor analysis, FastICA, kernel PCA, random projections, rank regression, PLS and CCA, non-negative factorisation (full and mini-batch), matrix completion, latent Dirichlet allocation, sparse coding, and batch, online and convolutional dictionary learning. Matrix completion, K-SVD, MOD and convolutional sparse coding came from `numerics` and `optim` as learners.
- depends on: base/numerics/{linalg, sparse}, math/optimise/{composite (pursuit), problem}, methods/learn/{estimator, kernel}, math/stats, base/random/rand
- replaces: TS decomposition (16 files), numerics/linalg/completion, optim/{dictionary, convolutional-sparse} (via maps of other agents), the kernel PCA of kernels/matrices
- laws: `estimator_laws!`; NEW `decomposition_laws!` (orthonormal components, explained variance sums, reconstruction error non-increasing, NMF stays non-negative), compared in process with scikit-learn
- golden paths: 27 (randomised PCA on 1e5 rows by 500 columns)
@@TREE methods/learn/decomposition@@

#### methods/learn/manifold
Nonlinear embeddings and layouts: Isomap, locally linear embedding, spectral embedding, multidimensional scaling (SMACOF), t-SNE (exact and Barnes-Hut), UMAP, PaCMAP, TriMap, self-organising maps, and the quality measures of an embedding and of a learned representation (trustworthiness, co-ranking, alignment, uniformity, CKA).
- depends on: methods/learn/{estimator, neighbours}, base/numerics/{geometry, linalg, sparse}, math/graph/structure, math/optimise/firstorder, base/random/rand
- replaces: TS manifold (10 of 12 files; `_support` merges into the estimator kinds and `_planted` is dropped), learn/representation
- laws: `estimator_laws!`; NEW `embedding_laws!` (an exact distance-preserving map is recovered by MDS; trustworthiness 1 for the identity), compared in process with scikit-learn
- golden paths: 26 (t-SNE and UMAP on 1e4 points)
@@TREE methods/learn/manifold@@

#### methods/learn/covariance
Covariance and precision estimation: empirical, shrunk (Ledoit-Wolf, OAS, other targets, nonlinear shrinkage), robust (FastMCD), nearest valid matrices, random-matrix tools, selection by held-out likelihood; and the sparse Gaussian graph (graphical lasso, adaptive lasso, neighbourhood selection, nonparanormal, penalty choice, recovery scores). The shrinkage numerics are shared with `math/stats/estimate/covariance`.
- depends on: math/stats/estimate, base/numerics/linalg, math/optimise/composite, methods/learn/estimator
- replaces: TS covariance (13 of 14 files)
- laws: `estimator_laws!`; NEW `covariance_laws!` (estimates symmetric positive semi-definite; glasso solution satisfies its KKT conditions), compared in process with scikit-learn
- golden paths: none directly
@@TREE methods/learn/covariance@@

#### methods/learn/embedding
Learned vector representations of discrete things: word2vec (skip-gram and CBOW, negative sampling or hierarchical softmax), GloVe, the closed-form PPMI plus SVD route, knowledge-graph embeddings, and their evaluation. Objectives on a solver slot (they use no network modules).
- depends on: methods/perception/text (co-occurrence, vocabularies), math/optimise/{problem, firstorder}, base/random/rand, math/stats
- replaces: TS embedding (5 files)
- laws: `estimator_laws!`; the analogy and similarity scores of a planted embedding are recovered
- golden paths: none directly
@@TREE methods/learn/embedding@@

**Family: survival, structured prediction and rating**

#### methods/learn/survival
Time-to-event analysis: right-censored data, Kaplan-Meier, log-rank tests, Cox proportional hazards by partial likelihood, accelerated failure time models, the concordance index and censoring-adjusted prediction scores.
- depends on: math/prob/dist, math/optimise/{problem, smooth}, base/numerics/linalg, methods/learn/estimator, math/stats
- replaces: TS survival (7 of 8 files)
- laws: `estimator_laws!`; Cox score equations hold at the fit; Kaplan-Meier equals the empirical survival without censoring, compared in process with lifelines behaviour
- golden paths: 32 (Cox on 1e5 rows with ties)
@@TREE methods/learn/survival@@

#### methods/learn/structured
Conditional random fields and structured prediction, as the infer agent placed them (23 files of `pgm/structured`, the paths are theirs): a CRF is a log-linear model over a structure, so its negative log-likelihood is the log partition (from `infer/family/exact`) minus the feature score and its gradient is the difference of empirical and expected feature counts: a `SmoothProblem`, with OWL-QN for L1 and minibatches for the stochastic case. Chain, semi-Markov, latent, MEMM and neural CRFs, graph CRFs with pseudo-likelihood, structured SVM, constrained and n-best decoding. None of its files is mine; I list the modules so the crate is complete.
- depends on: infer/family/exact (chain, junction tree), math/prob/glm (log-linear), math/optimise/{problem, composite, firstorder}, methods/learn/estimator
- replaces: TS pgm/structured (23 files; mapped by the infer agent)
- laws: `estimator_laws!`; the gradient of log Z equals the expected counts (against finite differences); the chain CRF equals the graph CRF on a chain
- golden paths: 12 (a CRF with OWL-QN on a chain of 1e4 positions)
@@TREE methods/learn/structured@@

#### methods/learn/rating
Latent strengths from comparisons, matches and clicks: Plackett-Luce and Bradley-Terry choice models and item response theory (objectives on a solver slot), Elo, Glicko and Glicko-2 (online filters), and click models (position-based, cascade, dynamic Bayesian network) fitted by EM. TrueSkill is EP on a model and sits in `infer/suite/models/hierarchical/ranking.rs`.
- depends on: math/optimise/{problem, smooth}, math/prob/glm, methods/learn/{estimator, generative}, infer/family/point (EM)
- replaces: TS learn/click-models; pgm/{choice-models, irt, ratings} (3 files; mapped by the infer agent)
- laws: `estimator_laws!`; the fitted strengths of a planted tournament are recovered; ratings are shift-invariant
- golden paths: none directly
@@TREE methods/learn/rating@@

**Family: learning under constraints on data and trust**

#### methods/learn/weak
Learning when labels, samples or distributions are imperfect: semi-supervised learners (self-, co- and tri-training, label propagation, Laplacian RLS, S3VM), weak and noisy labels (labelling functions, Dawid-Skene, the label model, confident learning, loss correction, positive-unlabelled, label proportions, multiple instances), active learning (query strategies, batch and stream), coresets, and dataset shift (density ratios, label shift, drift detectors).
- depends on: methods/learn/{estimator, kernel_methods (KLIEP, uLSIF), linear, neighbours}, math/graph/structure, math/optimise/problem, math/stats
- replaces: TS learn/{semi-supervised, weak-supervision, noisy-labels, active-learning, active-learning-options, stream-active-learning, coresets, density-ratio, shift, drift}
- laws: `estimator_laws!`; NEW `weak_laws!` (a self-trained fit equals the supervised one with no unlabelled rows; Dawid-Skene recovers planted annotator confusion; active strategies beat random on a separable stream)
- golden paths: none directly
@@TREE methods/learn/weak@@

#### methods/learn/guarantees
What can be proved or must be bounded: statistical learning theory as functions with their assumptions stated (PAC and VC bounds, Rademacher complexity, stability, PAC-Bayes, regret, bias-variance and degrees of freedom), and differential privacy (mechanisms, composition and the RDP accountant) with the attacks that measure it (membership inference, inversion, gradient leakage). DP-SGD, which trains a module, is `nn/train/engine/private.rs`; conformal prediction is `workbench/evaluate/calibrate`.
- depends on: math/prob/dist, math/information, math/stats, base/random/rand, methods/learn/estimator
- replaces: TS learn/{theory, privacy, privacy-attacks}
- laws: NEW `bound_laws!` (every bound is at least the empirical risk gap on simulated data; composition theorems are monotone); privacy mechanisms pass a frequency test at the stated epsilon
- golden paths: none
@@TREE methods/learn/guarantees@@

### Group nn/ (@@G_NN@@)

Neural networks, built on the functional layer `base/functional` (functions, initialisers, losses) and on automatic differentiation. The group is the Lightning-like picture: `module` is the LightningModule side (what to compute), `train` is the engine (the Trainer) with its data loader, controllers and observers (callbacks and loggers), and `arch`, `additive`, `generative`, `bayes`, `fields` are models. A fit is the combination module + engine + data + observer; the engine uses the gradient machinery itself and reads the optimisers of `math/optimise/firstorder`.

#### methods/nn/module
The `Module` abstraction over a pure functional core: forward, parameters, buffers, state dicts, train and eval modes (PyTorch's shape, so weights load), containers, weight reparametrisations, parameter-efficient adapters (LoRA and relatives), the basic layers, convolution and pooling layers, recurrent and attention layers, transformer layers, graph and set layers, and network description (shapes, parameters, FLOPs, receptive fields). Every layer is a thin parameter holder around a function of `base/functional/ops`.
- depends on: base/functional/{ops, init}, base/foundation/params, base/diff/ad, base/random/rand
- replaces: TS nn/module (19 files), nn/{describe, receptive-field}
- laws: NEW `module_laws!` (state dict round trip, train and eval behave as documented, gradients against finite differences, parameter names equal PyTorch's), compared in process with PyTorch layer outputs
- golden paths: 5
@@TREE methods/nn/module@@

#### methods/nn/arch
Architectures built from layers: sequence models and their mixers (state-space layers, Mamba, linear attention, RWKV, the mixer table, generation with a cache), transformer blocks and mixture of experts, vision blocks and equivariant convolutions, graph and recommender blocks, and networks for physical systems (neural ODEs, operators, Hamiltonian and Lagrangian networks).
- depends on: methods/nn/module, base/functional/ops, base/numerics/ode (neural ODEs), base/diff/ad (adjoint), math/optimise/problem
- replaces: TS nn/blocks (19 of 24 files; generative, flow, rbm and hopfield go to `nn/generative`, hippo to `base/functional/init`), nn/equivariant, learn/sequence-model
- laws: `module_laws!`; the recurrence and convolution forms of a state-space layer agree; a mixer's step equals its sequence form
- golden paths: 5 (a small MLP and a small CNN), 11 (neural ODE with sensitivities)
@@TREE methods/nn/arch@@

#### methods/nn/train
The neural training engine (the Lightning-like one): a module, a loss and an optimiser setup plus a data loader, run as a Stepper over epochs and batches with validation, clipping, schedules and checkpoints. Controllers (early stopping, learning-rate steering) are separate from observers (norm loggers, tapped activations); both are values passed in, with typed events and state views. It is also the sklearn adapter of a module (`estimator.rs`) and the DP-SGD variant. The one place that drives a network optimiser by hand; the 19 hand loops of audit X17 call it or the minimiser.
- depends on: methods/nn/module, base/foundation/{step, run, params}, math/optimise/firstorder, workbench/data/dataset (batches and samplers; LOW), methods/learn/estimator
- replaces: TS nn/training (5 files), learn/{dp-sgd, bases/trainer, bases/_trainer}
- laws: `algorithm_laws!`; NEW `train_laws!` (a step equals loss, grad and update by hand; same key same weights on 1 and 16 threads; resume from a checkpoint continues the same run; a controller's requirements cannot be switched off)
- golden paths: 5 (a few thousand steps of a small MLP and a small CNN)
@@TREE methods/nn/train@@

#### methods/nn/decode
Decoding sequence models: the Tokenizer and LanguageModel contracts, logit processors, greedy and sampled generation, beam search, constrained decoding and speculative decoding, each a Stepper.
- depends on: methods/nn/module, base/functional/ops, base/random/rand, methods/perception/text (tokenisers)
- replaces: TS nn/decoding (6 files), nn/language-model
- laws: `algorithm_laws!`; beam of width 1 equals greedy; speculative decoding keeps the target distribution (a distribution test)
- golden paths: none directly
@@TREE methods/nn/decode@@

#### methods/nn/compress
Making a trained network smaller: magnitude pruning (unstructured, structured, N:M), iterative pruning with rewinding, quantisation (per tensor and per channel, fake quantisation, post-training) and GPTQ.
- depends on: methods/nn/{module, train}, base/array/tensor, base/numerics/linalg
- replaces: TS nn/{pruning, pruning-iterative, pruning-options, quantise, quantise-options}
- laws: `algorithm_laws!`; sparsity equals the requested fraction; dequantise(quantise(x)) within half a step
- golden paths: none
@@TREE methods/nn/compress@@

#### methods/nn/robust
Adversarial examples and certified robustness: FGSM, PGD, Carlini-Wagner, DeepFool, transfer and Square attacks, adversarial training, randomised smoothing, interval bound propagation and Lipschitz certificates.
- depends on: methods/nn/{module, train}, base/diff/ad, base/random/rand, math/prob/dist
- replaces: TS nn/{adversarial, certify}
- laws: `algorithm_laws!`; an attack stays inside its norm ball; a certified radius is never beaten by an attack of that size
- golden paths: none
@@TREE methods/nn/robust@@

#### methods/nn/bayes
Networks with uncertainty: variational layers (Bayes by Backprop with local reparameterisation), the network ELBO, last-layer Laplace, SWAG, deep ensembles, Monte Carlo dropout and the decomposition of predictive uncertainty. The two `vi_fit` rows adapt them to the variational suite of `infer`.
- depends on: methods/nn/{module, train}, math/prob/dist, math/optimise/firstorder, infer/family/variational
- replaces: TS nn/variational (6 files), nn/swag, learn/{uncertainty, bayes-by-backprop, bayes-by-backprop-vi-fit}
- laws: `module_laws!`; the network KL equals the closed form; predictive variance shrinks with more data on a planted problem
- golden paths: 4 (SVI with Adam on a network posterior)
@@TREE methods/nn/bayes@@

#### methods/nn/additive
Interpretable networks: learnable univariate splines (knots fixed, at quantiles or trained), additive models with a link, distributional heads (GAMLSS in a network), neural additive estimators, and Kolmogorov-Arnold networks with their grid extension, pruning, sparsification, symbolic regression on edges and the progressive training loop. The B-spline basis itself is `base/numerics/interp/basis/bspline.rs`, written over differentiable values.
- depends on: methods/nn/{module, train}, base/numerics/interp, methods/learn/gam (terms), reason/symbolic
- replaces: TS nn/additive (5 of 6 files), nn/kan (8 files), gam/neural, learn/{kan, kan-progressive}
- laws: `module_laws!`; a spline layer reproduces its basis; a pruned KAN equals the unpruned one on the kept edges
- golden paths: 5
@@TREE methods/nn/additive@@

#### methods/nn/generative
Generative networks: diffusion models (noise schedules, forward and reverse processes, losses, guidance, samplers as Steppers, the U-Net blocks and a small trainer), normalising flows with network blocks (couplings and the continuous flow), and energy-based models (restricted Boltzmann machines, Hopfield memories). The three diffusion files came from `stochastic`: they train a network, they are not stochastic-process theory.
- depends on: methods/nn/{module, train}, math/prob/dist (bijectors), base/numerics/ode, time/stochastic (SDE steppers), base/random/rand
- replaces: TS stochastic/{diffusion-models, diffusion-samplers, diffusion-training}, nn/blocks/{generative, flow, rbm, hopfield}
- laws: `algorithm_laws!`; flows are invertible with the stated log-determinant; the reverse process of a known Gaussian mixture recovers it; the exact RBF log partition matches enumeration on small models
- golden paths: 31 (a diffusion model on a 2-D mixture, 5,000 steps)
@@TREE methods/nn/generative@@

#### methods/nn/fields
Neural fields, NeRF and Gaussian splatting. **Decision: nn, not perception.** All three are coordinate-based fits: a minibatch of coordinates, pixels or rays, a differentiable renderer, a loss against a signal and an optimiser, which is the neural training engine with a different batch source; the fit loops here were three of the 19 hand optimiser loops. Cameras, rays and rasterisation come from `perception/graphics` (a dependency); only the renderers that are tied to the learnable parameterisation (emission-absorption volume rendering, projecting and compositing Gaussians) live here. If graphics later grows a differentiable renderer, `nerf/volume.rs` and `splat/{project, render}.rs` move there.
- depends on: methods/nn/{module, train}, base/functional/ops/encoding, methods/perception/graphics (cameras, rays), base/numerics/geometry, base/diff/ad
- replaces: TS fields (13 of 16 files; the three `*-method.ts` demonstrations become examples)
- laws: `algorithm_laws!`; NEW `render_laws!` (volume rendering of constant density equals the closed form; a single Gaussian projects to the analytic ellipse), compared in process with the TypeScript library
- golden paths: 5 (the small-network step), 33 (a splat fit of 1e4 Gaussians on 20 views)
@@TREE methods/nn/fields@@

### Group time/ (@@G_TIME@@)

Signals, series, filtering, systems and dynamics, organised by capability and in dependency order: `systems` (linear systems) is below `signal` (filters are systems) and `control`; `state_space` (Kalman) is below `series` (ARIMA's exact likelihood runs it); `similarity` and `changepoint` stand on `signal` and `stochastic`.

#### methods/time/systems
Linear time-invariant systems: one `Lti` type with state-space, transfer-function, zero-pole-gain and second-order-section forms and their conversions, discretisation, block-diagram algebra, time and frequency responses, stability, margins, norms, structure (controllability, observability, minimal realisation), balanced reduction, and identification from input and output data (ARX, ARMAX, subspace, recursive least squares).
- depends on: base/numerics/{linalg, roots, transform, interp (rational)}, base/foundation/params, base/array/small, math/optimise/lsq
- replaces: TS systems (18 files), signal/filters/response, the identification half of dynamics/identification
- laws: NEW `lti_laws!` (conversions round trip, the step response of a discretisation equals the exact response at the samples, Bode of a cascade is the sum), compared in process with scipy.signal and python-control
- golden paths: 10 (frequency responses on dense grids)
@@TREE methods/time/systems@@

#### methods/time/control
Control design: PID with anti-windup and tuning, lead and lag compensators, model-reference adaptive control, LQR and LQG by Riccati equations, pole placement, H-infinity synthesis, trajectory optimisation (iLQR, DDP, shooting, collocation), Pontryagin's indirect method and model predictive control with a QP solver slot.
- depends on: methods/time/systems, base/numerics/{linalg, ode}, base/diff/ad, math/optimise/{constrained, problem}
- replaces: TS dynamics/control (12 files)
- laws: NEW `control_laws!` (the LQR gain makes the closed loop stable and optimal against a brute-force cost; placed poles are the requested ones), compared in process with python-control
- golden paths: 11 (sensitivities through a controlled system)
@@TREE methods/time/control@@

#### methods/time/signal
Signal processing in scipy.signal, PyWavelets, librosa and scipy.ndimage style: the `Signal` record, filter design and application (FIR, IIR, minimum order, `lfilter`, `sosfilt`, `filtfilt`), adaptive and Wiener filters, multirate processing, spectral estimation (periodogram, Welch, parametric, Lomb-Scargle, cepstrum), time-frequency (STFT, constant-Q, reassignment, Wigner), wavelets, data-driven decompositions (EMD family, VMD, SSA), detection and peaks, and two cargo features: `audio` (the librosa-style analysis) and `image` (N-dimensional image processing; `perception/vision` builds on it). Windows, the FFT and convolution are `base/numerics/transform`.
- depends on: methods/time/systems, base/numerics/{transform, interp, linalg}, math/stats (ACF, quantile), base/array/tensor, base/random/rand
- replaces: TS signal (60 of 67 files; windows go to base/numerics/transform/window)
- laws: NEW `filter_laws!` (the FIR design meets its specification; a perfect-reconstruction bank reconstructs; the filtered impulse is the impulse response), NEW `spectral_laws!` (Parseval; a sinusoid peaks at its bin), compared in process with scipy.signal, PyWavelets, librosa and scipy.ndimage
- golden paths: 10 (FFT-based filtering and spectral estimates on 1e6 samples)
@@TREE methods/time/signal@@

#### methods/time/series
Time-series models and forecasting: ARMA theory and fitting, ARIMA and SARIMAX by exact Gaussian likelihood through the Kalman filter, exponential smoothing (ETS) with intervals, classical and STL decomposition, Box-Cox, GARCH and asymmetric volatility, vector autoregression, vector error correction and cointegration tests, hierarchical reconciliation (MinT) and a feature vector for a series. Maximum likelihood goes through `Problem::from_fn` with exact AD and the solver slot (the TypeScript central-difference objective is gone). The ACF is `math/stats`.
- depends on: methods/time/state_space, methods/time/signal (periodogram), math/optimise/{problem, smooth}, math/stats (ACF, tests), base/numerics/linalg, math/information
- replaces: TS timeseries (21 of 42 files; the matrix-profile files go to `similarity`, the changepoint files to `changepoint`, `state-space` and `state-filters` to `state_space`, `acf` to `math/stats`, and two helpers vanish)
- laws: `estimator_laws!` for the fitted models; NEW `series_laws!` (the ARMA autocovariance equals the simulated one; the exact likelihood equals the innovations form; ETS equals its state-space recursion), compared in process with statsmodels and arch
- golden paths: 28 (an ARIMA fit and a GARCH fit on 1e5 observations)
@@TREE methods/time/series@@

#### methods/time/changepoint
Changepoint detection: Bayesian online detection as a Stepper (hazards, conjugate segment models, an estimator), offline methods in the style of ruptures (PELT, binary segmentation with segment costs), online detectors (CUSUM, Page-Hinkley), one interface over detectors and scoring against the truth.
- depends on: math/prob/dist (conjugacy), math/stats, methods/learn/estimator, base/foundation/step
- replaces: TS dynamics/filtering/{changepoint, changepoint-options, hazards, segment-models, offline-costs, _check}, timeseries/{bocpd-detector, online-detection, changepoint-detectors, changepoint-scoring}
- laws: `algorithm_laws!`; NEW `changepoint_laws!` (PELT equals dynamic programming on small series; BOCPD equals its closed-form run-length posterior), compared in process with ruptures
- golden paths: none directly
@@TREE methods/time/changepoint@@

#### methods/time/similarity
Similarity search and pattern discovery in series: sliding statistics and MASS distance profiles, dynamic time warping, the matrix-profile family (exact, approximate and anytime, streaming, multidimensional, pan), motifs, discords, FLUSS segmentation, snippets, and shapelets (searched and learned).
- depends on: base/numerics/transform (FFT), math/stats, methods/time/signal, base/random/rand, base/foundation/step
- replaces: TS signal/{sliding, mass, similarity, similarity-options}, timeseries/{matrix-profile, _matrix-profile, _profile, scrimp, stumpi, multidimensional-profile, pan-profile, motifs, segmentation, snippets, shapelets, learned-shapelets}
- laws: NEW `profile_laws!` (the profile equals the brute-force nearest-neighbour distance; anytime profiles converge to the exact one), compared in process with STUMPY and dtw-python
- golden paths: 29 (the exact matrix profile of 1e5 points)
@@TREE methods/time/similarity@@

#### methods/time/state_space
Filtering as an engine of its own (Kalman as a paradigm, not a function): the linear-Gaussian model, the filter and smoother as Steppers, consistency tests, EM for the model parameters, and the nonlinear filters (extended, unscented, ensemble). The Gaussian arithmetic (predict, update, RTS step in moment and information form) is `math/prob/dist/natural/gaussian/kalman.rs`, so this crate defines no Gaussian type; messages are natural parameters. Particle filters and particle MCMC are `infer/family/population/filter` (the infer agent's request), and HMMs are `infer/graphical/pgm/hmm`. The ARMA state-space form takes plain coefficients so that `series` can depend on this crate and not the reverse (ETS keeps its own state-space recursion in `series/smooth/ets.rs`).
- depends on: math/prob/dist (natural/gaussian), base/array/small, base/numerics/linalg, base/diff/ad, math/optimise/problem
- replaces: TS dynamics/filtering/{kalman, em, nonlinear, nonlinear-options}, timeseries/{state-space, state-filters}
- laws: `algorithm_laws!`; NEW `kalman_laws!` (the filter equals the dense Gaussian conditioning; the smoother equals the joint posterior; the information form equals the moment form; EM never decreases the likelihood), compared in process with filterpy and statsmodels
- golden paths: 28 (a Kalman smoother of 1e5 steps in dimension 6, and EM on it)
@@TREE methods/time/state_space@@

#### methods/time/dynamics
Dynamical systems with truth: named continuous systems and their phase portraits, orbits, chaos measures and bifurcations, mechanics from a Lagrangian, synchronisation, compartmental epidemics and data-driven discovery (DMD, Koopman, SINDy); iterated maps and fractals (escape time, Newton, IFS, L-systems, box counting); celestial mechanics (Kepler, n-body, restricted three-body, geodesics); and cellular automata and agent-based lattices (elementary rules, Life, sandpile, forest fire, traffic, lattice gases, lattice Boltzmann, Schelling, Sugarscape, Wa-Tor, boids). The ODE and PDE steppers are `base/numerics/ode`.
- depends on: base/numerics/{ode, linalg, geometry}, base/diff/ad, base/random/rand, methods/time/systems, math/optimise/composite (SINDy)
- replaces: TS dynamics (59 of 93 files are mine: ode and pde go to `base/numerics/ode`; 4 of the 59 go to infer, 12 are control, `identification` splits with `systems`)
- laws: NEW `dynamics_laws!` (conserved quantities of the Hamiltonian systems; the Lorenz Lyapunov exponent; automata rules against a table), compared in process with scipy and the TypeScript library
- golden paths: 11 (an ODE solve with sensitivities uses these systems as problems)
@@TREE methods/time/dynamics@@

#### methods/time/stochastic
Stochastic processes: Markov chains in discrete and continuous time, queues, branching, random walks; sample paths (the `Paths` record, Brownian and fractional Brownian motion, Gaussian processes as random functions, Levy processes); stochastic differential equations (Euler-Maruyama, Milstein, stochastic Runge-Kutta as Steppers, named diffusions with closed forms, stochastic calculus); and random sets and measures (temporal and spatial point processes, determinantal point processes, Dirichlet and Pitman-Yor processes, the Chinese restaurant and Indian buffet). Generative diffusion models moved to `nn/generative`.
- depends on: math/prob/dist, base/random/rand, base/numerics/{linalg, ode, transform}, math/graph/structure, base/foundation/step
- replaces: TS stochastic (20 of 23 files)
- laws: NEW `process_laws!` (the empirical law of simulated paths against the exact transition law; stationary distributions solve pi P = pi; schemes converge at their stated strong order), compared in process with scipy and the TypeScript library
- golden paths: 34 (simulating 1e5 SDE paths for a convergence study)
@@TREE methods/time/stochastic@@

## Other tiers' modules that my files map to

Files of my domains whose capability belongs to a lower tier or to infer (they are in `map/<domain>.tsv`; the owning agent adopts the module; generated from the maps):
@@OUTSIDE@@

## Notes

### Status and numbers

- **Provisional.** Only `base/functional` is first-branch (marked `core-1`). The rest of the tree is complete so the file mapping is not redone, not because anything is scheduled.
- @@TOTAL_FILES@@ TypeScript files in 26 domains, each mapped once (learn: 57 of 82; the other 25 are workbench's, `map/_xref-learn.tsv`). Actions:

@@STATS@@

- @@N_CRATES@@ crates (3 in `base/functional`, @@G_LEARN@@ in learn, @@G_NN@@ in nn, @@G_TIME@@ in time), @@N_MODULES@@ modules in @@N_FOLDERS@@ folders; @@N_CORE1@@ modules are `core-1`, @@N_NEW@@ are NEW (no TypeScript behind them), @@N_MULTI@@ receive two or more TypeScript files, and @@N_OTHERFILES@@ files of other agents' domains land in these crates (pgm structured, rating and the three optim and numerics learners).
- Method: inventory summaries for every file, the top of about 40 source files and the export lists of about 60 (the files of 600 to 2,000 lines that hold several algorithms are split by their exports). No file was read in full; splits follow export lists. Duplicates marked "suspected" were not compared line by line.

### (a) TypeScript that did not fit, and what I propose

- **a1. `learn/` is wide.** It has @@G_LEARN@@, about as many as scikit-learn has modules, and the crates differ in dependency weight (a GP needs the tape and structured solves, a rule miner needs nothing). I found no cut with fewer crates that did not mix weights. If the width bothers you, the mechanical fix is one more path level by family: `learn/{core, linear, kernel, tree, unsupervised, structured, imperfect}/<crate>`, which is how the family headings above are already grouped. The paths of `structured` and `rating` are the infer agent's proposals and I kept them flat.
- **a2. `learn/bases` (X17).** `defineAgentMethod` and `sweepMethod` have no adopter outside `learn/bases` (re-checked by grep: only `bases.test-d.ts`): dropped with `agent.ts`, `_agent.ts`, `sweep.ts` (a sweep is `workbench/evaluate/tune`; an agent is a `decide/rl` engine), plus `_session.ts` (sessions are the base runner's). `defineTrainer` now has four adopters (kan, bayes-by-backprop, sequence-model, gam/neural), so it is kept in reduced form: `trainer.ts` and `_trainer.ts` become `nn/train/engine/estimator.rs`, the sklearn adapter of the neural engine. `iterative.ts` (152 users) becomes `estimator/protocol/fit.rs`: fit as a Stepper run under the shared lifecycle, which is what the estimator base always was. `kinds.ts` and `_classify.ts` become `protocol/kinds.rs`. Dropped: 4 files (`agent`, `_agent`, `sweep`, `_session`); reduced: 2 (`trainer`, `_trainer`); redesigned: 1 (`iterative`); ported: 1 (`kinds`).
- **a3. Four `*-method.ts` demonstrations dropped** (`fields/{field,nerf,splats}-method.ts`, `decomposition/convolutional-method.ts`): each composes a dataset generator with a model and a fit into a runnable method. There is no methods layer in the engine (CLAUDE.md); in Rust a run is model + engine + data + observer and these are examples. Their ingredients (fits, generators with truth) are mapped.
- **a4. Moved by capability.** `stochastic/diffusion-{models,samplers,training}` (3 files) to `nn/generative/diffusion` (generative networks, not process theory). `learn/{dp-sgd, uncertainty, bayes-by-backprop*, kan*, sequence-model}` to `nn` (they train modules). `gam/neural` to `nn/additive`. `learn/representation` to `manifold/quality`. `learn/click-models` to `rating`. `kernels/matrices` splits: kernel statistics stay, kernel PCA to `decomposition`. `dynamics/identification` splits: ARX, N4SID and RLS to `systems/identify`; DMD, Koopman and SINDy to `dynamics/flow/discover`. `anomaly/combine` splits into verbs, thresholds and combination. `signal/{sliding, mass, similarity}` go with the matrix profile to `similarity`. Windows (7), ODE and PDE (34) follow the base-math hints.
- **a5. Layering.** (i) `kernel` is imported by 5 probprog files (the GP model, the EP kernel and likelihood atoms, the nonparametric VI target, SVGD) and by `tune/surrogate`: it is ranked before `infer` (`layer: LOW`), like the workbench agent's five LOW crates. If you prefer a tier rule, `math/kernel` is the honest home (it is pure mathematics). (ii) `estimator/protocol` is imported by `probprog/models/probit-classification` and the CRF estimators; only the first is a violation (infer suite above methods). (iii) `rules/mining/subgroups.rs` imports `search/refinement` (`decide/search`): the workbench agent already proposed moving `refinement.rs` here; I agree (it is a pattern-mining operator). (iv) `nn/fields` depends on `perception/graphics`; `nn/generative` depends on `time/stochastic`; `learn/gp` on `time/stochastic/paths/gaussian.rs` (posterior path sampling): all fine as crate edges, and none is a cycle. (v) `learn/embedding` depends on `perception/text`. (vi) `workbench/evaluate/score` depends on `learn/estimator` (workbench toc), so `estimator` cannot depend on `score` or `validate`; the one place that wants cross-validation inside `estimator` (RFECV) takes it as a function argument. `workbench/evaluate/calibrate` uses `learn/linear/isotonic.rs` and `tune` uses `learn/gp`: both are downward edges. I checked the 44 crates of this file for cycles from their `depends on:` lines: none. Group order is a listing; the crate graph is the rule.
- **a6. Image processing has two owners.** `time/signal/image` (scipy.ndimage and scikit-image: filters, morphology, geometry, correlation, features, motion, segmentation) and `perception/vision/image` (OpenCV conventions: blur, histograms, Canny, pyramids). Blur, Sobel, Canny and thresholds exist in both. Proposal: `signal/image` is the numerical layer and owns the algorithms; `vision` keeps the OpenCV conventions (channel order, point order, border defaults) as thin wrappers. The vision toc says it depends on `methods/time/signal (image filters)`, which is this crate.
- **a7. Kalman and the infer tier.** `infer/family/exact/gaussian.rs` (probprog's dense conditioning and a Kalman driver) and `time/state_space/kalman` are both thin drivers over the one arithmetic in `dist/natural/gaussian`. They are different views (a probabilistic model compiled to a chain versus a named state-space model with parameters, missing data and EM) and I keep both, but they must not each hold a loop of their own: the arithmetic is shared and the scan is one function (owner: `state_space/kalman/filter.rs`, callable from infer if you let infer depend on `time`, otherwise a 20-line scan in each).
- **a8. HMMs.** The infer agent put the hidden Markov family in `infer/graphical/pgm/hmm`. Nothing in `time/` duplicates it. Their EM (Baum-Welch) and my `generative/em.rs` use the one driver of `infer/family/point/em.rs`.
- **a9. Particle filters (4 files).** `dynamics/filtering/{particle, particle-options, guided, pmcmc}` map to `infer/family/population/filter` as the infer agent asked; `time/state_space/estimator.rs` keeps only the Kalman family of `state-filters.ts`. The resampling schemes are the one owner (base-math says `base/random/rand/resample.rs`, infer says `population/resample.rs`: they must reconcile).
- **a10. The functional layer and losses.** All 16 `nn/functional` files, `nn/init` and `nn/blocks/hippo` map to `base/functional`. Of the workbench agent's `losses` modules I expect these in `base/functional/loss` (they need only tensors, special functions and AD): `reduction`, `supervised/regression`, `supervised/classification`, `supervised/margin`, `penalty`, `representation/contrastive`. These stay in `workbench/evaluate/loss` because they need `math/prob`, `math/information` or `math/optimise`: `probabilistic/{density, divergence, generative}`, Sinkhorn, `structured/*`, `supervised/{ranking, segmentation}` (could move), `representation/{invariance, preference}`, `table`, `vector_ops`. If the merge decides that the whole loss crate sits in base, it cannot depend on `dist`, so density and divergence would split off.
- **a11. `fields`: nn, not perception**, for the reasons in the crate block.
- **a12. Overlaps that need one owner** (merged here, checked against the audit): `signal/filters/response` with `systems/frequency` (freqz, freqs, group delay); `signal/filters/_remez` with `numerics/approximation/best` (X22); `signal/_extend` with `numerics/convolution/padding`; `kernel perceptron` in `linear/online` and `kernel-methods/online-learners`; `covariance/shrinkage` with `stats/covariance` (the estimator wrappers stay, the numerics are the stats owner's); `stochastic/point-processes` with `datasets/events` (X22: the process is the algorithm, the generator wraps it); `dynamics/epidemics` (compartmental equations) with `graph/network/spreading` (spreading on a network): both kept, one each; `timeseries/features` and `stochastic/fractional` share the Hurst estimators; Gauss-Hermite rescales and probit tilted moments in `gp` (X04, X19).
- **a13. Data in code.** `signal/wavelets/_filters.ts` (1,426 lines of coefficients generated from PyWavelets 1.8.0) becomes a build step that emits the tables (`new-shape`), as the workbench agent treats the vendored datasets. `timeseries/_johansen-tables.ts` (99 lines of critical values) stays as a data module next to the MacKinnon tables of `math/stats`.
- **a14. Names other agents used for my crates.** The workbench toc says `learn/{mixture, ensembles, trees}` and `learn/patterns`; they are `learn/generative/mixture`, `learn/tree` (trees and ensembles in one crate: they share the split search) and `learn/rules/mining`. The base-math toc says `methods/nn/functional`: it is `base/functional/ops` (coordinator's instruction), and its `methods/learn/linear/glm/fit.rs` and `methods/learn/decomposition/completion.rs` are `linear/core/objective.rs` and `decomposition/factor/completion.rs` here (the `sparse_coding` paths are unchanged). The infer toc's `methods/learn/structured/{chain,graph}` and `methods/learn/rating` are adopted as they are. `agents/control.ts` (`lqr`) in the decide tier duplicates `time/control/state/optimal.rs` (workbench toc, c): one owner, the crate here.
- **a15. Files dropped (@@N_DROPS@@), each with its reason in the map:** dead abstractions (X17), demonstration methods, private test builders (X26), glue that vanishes with the typed `Matrix`, `Vector` and `Image` views (X01, X27), and one generated-data helper. No source file is dropped for lack of a use:
@@DROPS@@

### (b) Capabilities the plan needs that the TypeScript lacks (NEW in the tree)

- **estimator layer**: `estimator/laws.rs` (`estimator_laws!`, the check_estimator equivalent). The sklearn names of solvers: `linear/core/solver.rs` offers today `auto, cholesky, qr, svd, irls, coordinate-descent, lbfgs, owlqn` (verified in `linear/solvers.ts`); the owner's list adds `lsqr`, conjugate gradient, Newton-CG, SAG and SAGA (all exist in `math/optimise` and `base/numerics/linalg/iterative`; the slot needs the wiring and the `auto` rule for them) and sklearn also has `newton-cholesky` and `liblinear`-style dual coordinate descent for logistic regression. Not found as named estimators: `SGDClassifier` and `SGDRegressor` (the stochastic slot exists, the named configuration does not; `linear/online.ts` has the perceptron family only), `RANSACRegressor` (RANSAC is in `math/stats/describe/summary/robust.rs`, not in `linear/robust`, which has Huber, Theil-Sen and quantile regression), `NearestNeighbors` as a transformer, categorical features in `histogram-boosting` (missing values are handled, categoricals are not).
- **generative**: `em.rs`, the `EmModel` adapter over the one EM driver.
- **nn/train**: `engine/loader.rs` (the data loader: batches, shuffling by epoch key, padding and collation) and `hooks/events.rs` (typed events and state views of the engine). The TypeScript has neither: batches came from `workbench/data`, and callbacks wrote to string channels.
- **series**: `arma/likelihood.rs` (a log-likelihood as a `Problem` with exact AD instead of a central difference).
- **law suites**: `module_laws!`, `train_laws!`, `kernel_laws!`, `tree_laws!`, `em_laws!`, `cluster_laws!`, `lti_laws!`, `filter_laws!`, `kalman_laws!`, `profile_laws!`, `process_laws!` and the others named in the blocks.
- **Capabilities I see missing and did not add**: federated learning (the plan lists it); `Prophet`-style additive forecasting; structural time series (unobserved components) as state-space forms (only the ARMA form and the ETS recursion exist; no file in `timeseries` mentions unobserved components); a `partial_fit` surface across all estimators (`protocol/fit.rs` provides it; today `fit` is the stepped algorithm and few estimators expose incremental updates beyond the online learners, mini-batch k-means and incremental PCA).

### (c) Duplicates merged

- **Kernel owner**: kernels, kernel-methods, svm and gp share one crate `kernel`; `learn/_shared.rbfGram`, the squared-distance loops of `manifold/tsne`, `cluster/kmeans`, `kernels/_distance` go to the pairwise owner (X12).
- **EM**: mixture EM, probabilistic PCA and factor analysis, mixture of experts, click models and Baum-Welch use one driver (`infer/family/point/em.rs`).
- **Kernel perceptron**: `linear/online` and `kernel-methods/online-learners` merge into `kernel_methods/online/budgeted.rs`.
- **Least squares** (X02): `linear/solvers.leastSquaresSolve`, `gls`, `kernel-methods/feature-ridge`, `timeseries/arma-fit`, `signal/filters/apply` call `lstsq`; **dense helpers** (X01) in `linear/{bayesian-online, mixed}`, `kernel-methods/{kernel-ridge, online-kernel}`, `decomposition/cross-decomposition`, `gam/extended` use the one SPD type.
- **Special functions** (X03, X09): the private `erf`, normal CDF, `lgamma`, `sigmoid`, `softmax` of `trees/{classic, hoeffding}`, `decomposition/lda`, `mixture/variational`, `embedding/word2vec`, `fields/fit-splats`, `timeseries/smoothing`, `linear/zero-inflated`, `kernel-methods/{_classifier, multiple-kernel}`, `learn/selective-inference`, `learn/privacy` call `special`.
- **Quantile, rank, binning** (X10): `learn/{dummy, mrmr}`, `trees/criteria`, `rules/{_table, sets}`, `ensembles/{histogram-boosting, cyclic-binning}`, `covariance/spectral`, `signal/{audio/rhythm, wavelets/denoise}`, `timeseries/{features, ets-intervals}` call `math/stats`.
- **Bootstrap loops** (X16): `kernel-methods/mean-embedding` calls `math/stats/describe/resample`. **ACF and Hurst** (X11): `timeseries/acf` merges into `math/stats` (`association/acf.rs`).
- **Entropy and divergences** (X20, X33): `learn/naive-bayes` (conditional MI), `learn/theory.gaussianKl`, `timeseries/shapelets`, `nn/variational/elbo` call `math/information` and `dist`.
- **Root finders and line searches** (X07, X08): `systems/margins`, `dynamics/control/compensators`, `dynamics/celestial/kepler`, `signal/lomb-scargle`, `gam/{pirls, extended}` call `roots` and `linesearch`.
- **Optimiser loops** (X17): `fields/{fit-field, fit-nerf, fit-splats}`, `nn/adversarial`, `learn/dp-sgd`, `nn/training/alternating` are engines or variants of `nn/train`; the others call `math/optimise/firstorder::minimizer`.
- **Boosting losses** (X25): `ensembles/_boosting` losses are the scalar kernels of `base/functional/loss`; SVM squared hinge likewise.
- **B-splines** (X24): `nn/additive/bspline` is the one B-spline basis of `interp`, written over differentiable values.
- Smaller merges into an owner module: @@N_MERGED@@ files in all (private helpers into the public module they serve).

### (d) Questions for the owner

1. a1: keep `learn/` flat with 22 crates (sklearn-like, but it breaks the ten-entries rule) or add the family level?
2. a5(i): `kernel` ranked LOW in `learn` (my proposal) or moved to `math/kernel`?
3. a10: does the whole `loss` crate sit in `base/functional`, or only the six modules above while the rest stays in `workbench/evaluate/loss`? Does `base/functional/ops` accept being a base crate (it depends only on base)?
4. a6: one owner for image processing: `time/signal/image` (my proposal) or `perception/vision`?
5. Where does the one EM driver live: `infer/family/point/em.rs` (my assumption), or a small crate in `math/optimise` (an EM is a fixed-point engine with a bound, like the others there)? It is used by learn, rating and the HMMs.
6. a7: may `infer/family/exact/gaussian.rs` call `time/state_space/kalman`? That needs infer to depend on a methods crate, which the tier order forbids; the alternative is to move the `kalman` filter and smoother drivers (not the model type) into `math/prob/dist/natural/gaussian` next to the arithmetic. I lean to that.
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

| crates | needs from the first branch | needs that is not in it |
| --- | --- | --- |
| `base/functional/{ops, init, loss}` | tensor kernels (broadcast, reductions, gather and scatter, sort), AD primitives with `jvp` and `vjp`, `special` (logistic, erf, gamma), `transform::conv_nd`, `rand` keys, QR for the orthogonal initialiser | nothing: this is the branch |
| `nn/{module, train}` | the functional layer, AD (reverse, no higher order), SGD, momentum, Adam, AdamW, schedules, clipping, `ParamSet`, `Stepper`, observers and controllers, checkpoint serialisation | `workbench/data` batch sources (a small loader is in `train/engine/loader.rs`) |
| `nn/{arch, additive, bayes, decode, compress, robust, generative, fields}` | as above, plus `numerics/ode` with the adjoint rule (neural ODEs, continuous flows), `dist` bijectors (flows), `dist::natural` Gaussian KL (variational layers) | `interp/basis/bspline` (additive), `perception/graphics` (fields), `infer/family/variational` (the `vi_fit` rows), `time/stochastic` SDE steppers (diffusion) |
| `learn/estimator` | `Stepper`, params tables, `Key`, `Status` and `Outcome`, matrix views, the solver slot of `optimise/problem` | `workbench/evaluate/{metrics, split}` |
| `learn/{linear, survival, covariance}` | linear algebra (Cholesky, QR, SVD, `lstsq`, `lsqr`, CG), `glm` families and deviances, L-BFGS, Newton-CG, coordinate descent, SAG and SAGA (the solver interface for L-BFGS-style methods, not only the stochastic ones), AD (`hvp`) | OWL-QN and proximal operators (`optimise/composite`), `stats` inference tables |
| `learn/{kernel, kernel_methods, gp, svm}` | pairwise distances through `gemm`, Cholesky with an SPD policy, structured operators (Toeplitz, Kronecker, low rank), AD through `cholesky`, `solve`, `logdet`, L-BFGS | bounded L-BFGS (`optimise/constrained`), SMO (`constrained/dual`), EP for `gp/approximate` (`infer/family/message`) |
| `learn/{tree, rules, cluster, anomaly, neighbours, manifold}` | sort and argsort, histograms, `rand` (bootstrap, permutation, Philox streams), the executor for parallel trees | spatial indexes (`geometry/spatial`), graph structure (`math/graph`), `stats` binning |
| `learn/{decomposition, generative, embedding, weak, guarantees, rating, gam}` | SVD and randomised SVD, `eigh`, sparse operators, Adam and L-BFGS | the EM driver (`infer/family/point`), `interp/basis`, pursuit solvers (`optimise/composite`), `dist` for the bounds |
| `time/{systems, control, signal}` | FFT, convolution, windows, polynomials and rational functions, root finding, `eig` and Schur with Riccati solvers, `special` (elliptic, Bessel) | `numerics/ode`, QP solvers (`optimise/constrained`), `interp/approx/remez` |
| `time/{series, state_space, changepoint, similarity}` | small fixed-size matrices, the natural Gaussian algebra (`natural/gaussian`), AD for `Problem::from_fn`, L-BFGS or BFGS, FFT | `stats` ACF and tests, conjugate updates (`natural/conjugate`) |
| `time/{dynamics, stochastic}` | `rand` streams and distributions, `numerics/ode` (including symplectic steppers), linalg | `geometry`, `math/graph` (walks), `optimise/composite` (SINDy) |

Suggested order after the core, following `CORE-v2.md` section 3: the neural engine (`nn/module`, then `nn/train`, which need only the branch), then the analytic and gradient-based estimators (`learn/estimator`, `learn/linear`, `learn/kernel`, `learn/gp` after bounded L-BFGS), then `time/{systems, signal}` (FFT and filters are first-branch numerics), and the Kalman engine once `natural/gaussian` is in; trees, clusters and the rest in any order, since they share only the kernels of the branch.
