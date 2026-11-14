# TOC: the Rust core as a directory tree (version 2)

Generated 2026-11-14 from the mapping files (`map/*.tsv`, one row per TypeScript source file) and the four tier files in `toc/`.
All 2,275 TypeScript source files are mapped exactly once (checked by script). This file is the overview at crate level; the full module-level tree of each part is in `toc/` (`base-math.md`, `infer.md`, `methods.md`, `workbench-decide.md`).
Paths in `toc/` and `map/` use the structure below; the prose of the tier files still says tier and group names of the first draft (`base/`, `math/`, `methods/`), which no longer exist. `crosswalk.json` maps every old crate path to its new one, and `map-v1/`, `toc-v1/` keep the first draft.

How to read: `path  [modules, TS files]` one-line scope. Crate names repeated in their group (`numeric/linalg/linalg`) are crates that are interim and will split (section 3). Everything beyond the first branch is provisional.

## 1. The tree

### core/  : the shared vocabulary and the lifecycle

```
core/base  [16 mod, 22 ts]
    The vocabulary every crate shares: one error type, one status and outcome vocabulary, tolerances, estimates and intervals, constants, the dtype and shape enums, the counter-based Key with its Philox stream and hash mixers, JSON fo
core/contracts  [11 mod, 61 ts]
    The records that cross hosts, with serde and generated TypeScript and Python types: results, typed columnar buffers for the tape, and the exposition records (what a method returns beside its result so a view can explain it)
core/params  [8 mod, 9 ts]
    Parameters and options as data: the pytree, the ParamSet (named, shaped, constrained leaves that flatten to one vector and back), constraint descriptors, hyperparameter spaces with sampling, encoding and conditional dimensions, op
core/run  [16 mod, 21 ts]
    Observers that keep things, and the ways to run an engine: a recorder that writes a typed tape (columnar batches), a streaming observer that pushes typed events to the host as they happen, state snapshots with after-the-fact probe
core/scene  [10 mod, 11 ts]
    Drawings as data: the scene graph, builders, geometry of nodes, paints, 3-D scenes and the orbit camera, timelines, structure descriptions (typed nodes, ports, plates), validation, and the headless software rasteriser (pixel obser
core/step  [5 mod, 6 ts]
    The shared vocabulary of every iterative method, and nothing more: the Stepper lifecycle (init, step, done, probes; a host can drive it step by step or let it run), the Observer trait (read-only hooks on_init, on_step with a typed
```

### numeric/  : everything that computes numbers; the kernel set of the first branch

**numeric/approximation/**

```
numeric/approximation/interp  [17 mod, 25 ts]
    Interpolation and approximation: grids and scattered data, cubic, shape-preserving, smoothing and B-splines, Bezier curves, polynomial families (power, orthogonal, rational), Chebyshev, Remez and Pade approximation, and the spline
```

**numeric/array/**

```
numeric/array/matrix  [3 mod, 3 ts]
    Vector, Matrix (owned) and strided views, rank 1 and 2, f64 and f32: the type every algorithm is written against, with BLAS levels 1 to 3 as blocked kernels, split by rows and columns and never along the inner dimension
numeric/array/small  [3 mod, 4 ts]
    Const-generic stack vectors and matrices (dimensions up to about 8) with unrolled Cholesky, solve, inverse and closed- form small eigen decompositions, no heap and no tape
numeric/array/tensor  [19 mod, 19 ts]
    The n-dimensional array: dtype f64, f32, i32, bool and complex as pairs; reference-counted storage, strided views, creation, elementwise, comparison, reductions, indexing, gather and scatter, sort and search, shape operations, mat
numeric/array/vmath  [1 mod, 1 ts]
    One deterministic maths library for every numerical crate: portable SIMD lanes with runtime dispatch and a scalar reference, vector exp, log, expm1, log1p, pow and trigonometric kernels (one definition, one-lane scalar entry), and
```

**numeric/calculus/**

```
numeric/calculus/differentiate  [6 mod, 7 ts]
    Numerical and worked calculus: finite differences and Ridders extrapolation, sequence acceleration (Richardson, Aitken, Wynn, Shanks), single-variable and vector calculus with every step recorded, series and convergence tests, com
numeric/calculus/ode  [22 mod, 34 ts]
    ODE and PDE steppers: explicit and adaptive Runge-Kutta, implicit (Radau, BDF, SDIRK), multistep, symplectic, exponential, Taylor, DAE, boundary value problems by shooting and collocation, and PDE by finite differences, elements, 
numeric/calculus/quad  [10 mod, 14 ts]
    Integration: Gauss rules (Legendre, both Hermite conventions, Laguerre, Jacobi, with a probabilists' rule and a normal-expectation helper so nobody rescales by hand), adaptive Gauss-Kronrod and tanh-sinh, Newton-Cotes, multi- dime
numeric/calculus/roots  [6 mod, 9 ts]
    Root finding and one-dimensional search: bracketing and open scalar methods, systems of equations (damped Newton, Broyden, fixed points), continuation, and 1-D minimisers (bracket, golden section, Brent, bounded)
```

**numeric/diff/**

```
numeric/diff/ad  [24 mod, 49 ts]
    Automatic differentiation for tensors: a Value that is concrete or traced (no tape and no overhead outside a transform), an arena tape with an op enum, primitives with kernel, jvp, vjp and batch rule written in public Value operat
```

**numeric/functional/**

```
numeric/functional/init  [4 mod, 4 ts]
    Weight initialisers in torch.nn.init's shape (fans and gains, Xavier, Kaiming, LeCun, truncated normal, orthogonal, identity, Dirac, sparse), written over `rand` keys, and the HiPPO and S4D state matrices of state-space layers
numeric/functional/loss  [new]
    The functional losses that need only tensors and special functions: reductions, regression, classification, margin, penalty and contrastive losses, as scalar kernels over a `Real` trait that the metric twins (`workbench/evaluate/m
numeric/functional/ops  [16 mod, 16 ts]
    Activations, linear maps and embeddings, normalisation, stochastic regularisers, attention, convolution and pooling over any number of spatial axes, resampling, position encodings, and the provisional recurrences, scans, graph and
```

**numeric/functions/**

```
numeric/functions/special  [10 mod, 18 ts]
    Scalar special functions as f64 kernels, each shipped with its first and second derivative so the value and the derivative use the same code and accuracy: error and normal functions, gamma family, incomplete gamma and beta with th
```

**numeric/geometry/**

```
numeric/geometry/geometry  [21 mod, 26 ts]
    Euclidean geometry and spatial search: vectors, lines and planes, coordinates and trigonometry; rotations (one Rotation type: quaternion, matrix, Euler in all 24 conventions) and rigid, affine and projective transforms; polygons, 
```

**numeric/linalg/**

```
numeric/linalg/linalg  [35 mod, 51 ts]
    Dense and structured linear algebra on Matrix and LinearOperator
numeric/linalg/sparse  [1 mod, 1 ts]
    Sparse matrix formats and direct methods: CSR, CSC and COO with conversions and arithmetic, sparse Cholesky and LU with fill-reducing orderings
```

**numeric/random/**

```
numeric/random/rand  [10 mod, 16 ts]
    Samplers and sequences over the Key of `base`: uniform and normal draws on the deterministic vector math, continuous and discrete samplers (each documenting how many 32-bit words it consumes and in what order), permutations and se
```

**numeric/transform/**

```
numeric/transform/transform  [13 mod, 16 ts]
    Fourier and related transforms and convolution: FFT (radix-2, Bluestein, mixed radix) with one planner, real and Hermitian forms, 2-D and N-D, DCT and DST, non-uniform FFT, direct and FFT convolution, deep-learning convolution wit
```

### probability/  : distributions with the natural parameterisation, statistics, information measures

**probability/dispersion/**

```
probability/dispersion/dispersion  [5 mod, 6 ts]
    The distribution families of generalised regression: link functions, exponential dispersion families with their unit deviances (the one owner of deviance formulas), distributional (GAMLSS) families, extended families whose log- li
```

**probability/dist/**

```
probability/dist/dist  [43 mod, 44 ts]
    The Distribution trait (log_prob, log_cdf, log_sf, ppf, isf, sample, moments, entropy, support), every family continuous, discrete and multivariate, copulas, composition (independent, transformed, truncated, censored, mixtures, co
```

**probability/information/**

```
probability/information/info  [12 mod, 15 ts]
    Information measures: entropies and divergences from probability tables (the one place entropy of counts and mutual information live), f-divergences and Renyi, estimators from samples (plug-in with Miller-Madow, KDE and k-nearest-
```

**probability/stats/**

```
probability/stats/describe  [14 mod, 17 ts]
    Descriptive statistics and resampling, one implementation each: moments, weighted forms, quantiles by the nine Hyndman-Fan definitions, ranks with ties, histograms and binning, running (one-pass) statistics, robust estimates, tran
probability/stats/design  [4 mod, 4 ts]
    Experimental design and online experimentation: randomisation (simple, permuted block, stratified, Pocock-Simon minimisation, matched pairs), factorial and fractional factorial designs with alias structure, Latin squares, power an
probability/stats/estimate  [5 mod, 6 ts]
    Estimators that fit something: maximum-likelihood fitting of a distribution or any log-likelihood through the solver slot (score and Hessian from `ad`), extreme-value fits (GEV, GPD, peaks over threshold, return levels), James-Ste
probability/stats/hypothesis  [21 mod, 21 ts]
    Hypothesis tests and the shape of their results: tests of means, nonparametric rank tests, two-sample tests, contingency tables, proportions, multivariate tests, ANOVA, equivalence (TOST), goodness of fit, kernel tests (MMD, HSIC)
probability/stats/nonparam  [4 mod, 4 ts]
    Nonparametric density and regression: kernel density estimation in any dimension with boundary handling, bandwidth selection (Scott, Silverman, cross-validation) in one place, local regression (LOWESS, LOESS, local linear, running
```

### structures/  : discrete structures: graphs, number theory and finite fields, sketches, coding

**structures/coding/**

```
structures/coding/coding  [10 mod, 12 ts]
    Coding and compression: prefix codes (Kraft, Sardinas-Patterson, Huffman), arithmetic and range and ANS stream coders, universal integer codes, dictionary coders (LZ77, LZ78, LZW), DEFLATE with zlib and gzip containers, binary blo
```

**structures/discrete/**

```
structures/discrete/discrete  [5 mod, 7 ts]
    Number theory (gcd, modular arithmetic, primality, factorisation, CRT, continued fractions), combinatorics (exact counts, ranking and unranking, Stirling, Bell, partitions), bit utilities, and finite-field arithmetic (GF(2), GF(2^
```

**structures/graph/**

```
structures/graph/structure  [22 mod, 38 ts]
    Graph types and algorithms over integer-indexed graphs with CSR adjacency: construction, matrices (adjacency, incidence, Laplacians), generators, traversal, components, shortest paths, spanning trees, maximum flow, minimum cut, mi
```

**structures/sketch/**

```
structures/sketch/sketch  [5 mod, 6 ts]
    Streaming sketches with one Sketch trait (update, merge, query, serialise) and mergeability laws: HyperLogLog, Count- Min and Count sketches with heavy hitters, Bloom filters, streaming quantile sketches (Greenwald-Khanna, KLL, t-
```

### engines/  : the ways of solving: optimisation, inference (MCMC, EP and message passing, variational, SMC, exact), neural training, search, planning, reinforcement learning

**engines/decide/**

```
engines/decide/bandit  [8 mod, 8 ts]
    `engines/decide/bandit`
engines/decide/deep-rl  [20 mod, 29 ts]
    `engines/decide/deep-rl`
engines/decide/plan  [9 mod, 10 ts]
    `engines/decide/plan`
engines/decide/rl  [19 mod, 21 ts]
    `engines/decide/rl`
engines/decide/search  [14 mod, 18 ts]
    `engines/decide/search`
```

**engines/infer/**

```
engines/infer/evidence  [6 mod, 6 ts]
    - scope: Marginal-likelihood estimators from draws and from ladders, each with its honest `EvidenceKind` and standard error: bridge sampling, stepping stone, thermodynamic integration, with a Gaussian proposal fit; the harmonic me
engines/infer/exact  [12 mod, 16 ts]
    - scope: Engines that give the answer in one computation (no iteration) and say so: enumeration, variable elimination, junction tree, forward-backward and Viterbi, conjugate updates, linear-Gaussian conditioning with Kalman and RT
engines/infer/factor_graph  [35 mod, 35 ts]
    - scope: The factor graph of message passing and its compiler from a model
engines/infer/mcmc  [32 mod, 46 ts]
    - scope: Markov chain Monte Carlo as one driver `Mcmc<K, A>` over a kernel slot and an adaptation slot: chains, warm-up phases, draws and thinning, one transition per step
engines/infer/message  [28 mod, 43 ts]
    - scope: The message-passing engine on a factor graph: expectation propagation, variational message passing and belief propagation
engines/infer/operator  [47 mod, 48 ts]
    - scope: The factor operators of message passing, one module per kind of factor: for each, the closed-form message rules by projection (moment, KL, sum-product) and the numeric fallback
engines/infer/point  [4 mod, 7 ts]
    - scope: Methods whose answer is a point with curvature rather than a distribution: Laplace (two stages in one state: the optimiser to the mode, then the Hessian), MAP, Pathfinder (the path of a quasi-Newton optimiser as a variati
engines/infer/population  [12 mod, 27 ts]
    - scope: Methods whose state is a population of weighted points: tempered SMC with MCMC moves, annealed importance sampling, particle filters and particle MCMC, importance sampling, nested sampling, ABC and ABC-SMC, direct sampler
engines/infer/variational  [23 mod, 41 ts]
    - scope: Variational inference and stochastic variational inference as one generic method `Svi<G, E, O>` over a guide (from `approx`), an estimator (the ELBO family), an initialisation and an optimiser (math/optimise): the eight T
```

**engines/infer_shared/**

```
engines/infer_shared/approx  [21 mod, 25 ts]
    - scope: The objects a method iterates on besides the model: `Approximation` (init, log_prob, sample, posterior), `Reparameterised` (pathwise gradients) and `NaturalParams` (natural-gradient steps), with the guide families of vari
engines/infer_shared/core  [6 mod, 6 ts]
    - scope: The shared vocabulary of inference engines, with nothing that runs: status and phase, work and budget, `Evidence` with its kind, typed `Diagnostics`, `Family` and `Guarantee`, `Requirements` against `Capabilities` (what a
engines/infer_shared/density  [6 mod, 8 ts]
    - scope: What a model offers to a numeric method: `LogDensity` on unconstrained reals (value, gradient, stochastic gradient, Hessian-vector product, batch) with capability flags, `PriorLikelihood` for tempering, `Factorised` for p
engines/infer_shared/diagnostics  [15 mod, 15 ts]
    - scope: Health of draws, weights and fitted guides, as computations only (the typed records are in core): split and rank-normalised R-hat, bulk and tail ESS, MCSE, BFMI, health checks, importance weights and the one PSIS k-hat, g
engines/infer_shared/method  [4 mod, 5 ts]
    - scope: The shared lifecycle and the runner, not an engine
engines/infer_shared/model  [36 mod, 39 ts]
    - scope: The model as a value: the `ModelSpec` IR (JSON-able, serde), its builder, binding of data, static analysis (one `ModelInfo` replaces the two analyses), pure spec transforms, and the views a method asks for
engines/infer_shared/planner  [4 mod, 5 ts]
    - scope: Which methods suit this model, and the advice, never an automatic choice (decision 2 of the probprog plan)
engines/infer_shared/posterior  [6 mod, 7 ts]
    - scope: The read side of every method: one `Posterior` enum (draws, weighted draws, beliefs, guide, point, mixture of runs, typed failure) and one `PosteriorRead` trait (marginal, mean, variance, quantiles, draws, log density, ev
```

**engines/neural/**

```
engines/neural/train  [8 mod, 9 ts]
    The neural training engine (the Lightning-like one): a module, a loss and an optimiser setup plus a data loader, run as a Stepper over epochs and batches with validation, clipping, schedules and checkpoints
```

**engines/optimise/**

```
engines/optimise/combinatorial  [3 mod, 3 ts]
    Discrete optimisation that does not need a graph: linear assignment (Hungarian, auction), mixed-integer linear programs by branch and bound with Gomory cuts, knapsack and set cover, and optimal transport between histograms (transp
engines/optimise/composite  [8 mod, 9 ts]
    Smooth plus nonsmooth, and L1: OWL-QN, proximal operators and projections (L1, group lasso, nuclear norm, simplex, box, PSD, total variation), ISTA and FISTA, Chambolle-Pock, ADMM and consensus ADMM, subgradient and mirror descent
engines/optimise/constrained  [15 mod, 21 ts]
    Problems with bounds, constraints or structure: convex QP (active set, interior point), LP (simplex, interior point on the homogeneous self-dual embedding, standard form), conic programs by barrier (second-order cone, LMI), SQP (S
engines/optimise/firstorder  [12 mod, 13 ts]
    Stochastic and online first-order methods
engines/optimise/global  [12 mod, 14 ts]
    Derivative-free and global search, and multi-objective: Nelder-Mead, Powell, pattern search, CMA-ES, differential evolution, particle swarm, simulated annealing, basin hopping, dual annealing, Pareto dominance and fronts, hypervol
engines/optimise/linesearch  [5 mod, 7 ts]
    Line searches: Armijo backtracking with cubic interpolation, strong Wolfe with safeguards and a bracketing fallback, More-Thuente and Hager-Zhang interval searches
engines/optimise/lsq  [6 mod, 7 ts]
    Nonlinear and linear least squares from the LeastSquares capability: damped Gauss-Newton and the curve-fit front end, Levenberg-Marquardt (MINPACK), trust-region reflective, dogbox for bounds, non-negative and bounded linear least
engines/optimise/problem  [4 mod, 7 ts]
    What a problem offers, and the negotiation with solvers
engines/optimise/smooth  [9 mod, 9 ts]
    Smooth unconstrained minimisation: gradient descent with line searches, Barzilai-Borwein and fixed steps, nonlinear conjugate gradients, coordinate descent, BFGS and L-BFGS, SR1, Newton and Newton-CG, trust region with dogleg, Ste
engines/optimise/solver_matrix  [new]
    The solver matrix: a standard problem set (More-Garbow-Hillstrom, Rosenbrock at several dimensions, ill-conditioned quadratics, logistic regression on separable data, L1 problems, a CRF, a GP marginal likelihood, a kernel hyperpar
```

### recipes/  : the named methods and application areas, built from the core: models, learners, time series, networks, logic, perception

**recipes/decide/**

```
recipes/decide/env  [7 mod, 7 ts]
    `recipes/decide/env`
recipes/decide/env-suite  [15 mod, 15 ts]
    `recipes/decide/env-suite`
recipes/decide/game  [20 mod, 24 ts]
    `recipes/decide/game`
recipes/decide/problems  [6 mod, 6 ts]
    `recipes/decide/problems`
recipes/decide/world  [12 mod, 14 ts]
    `recipes/decide/world`
```

**recipes/graphical/**

```
recipes/graphical/causal  [6 mod, 6 ts]
    - scope: Structural causal models and the reasoning on causal graphs: SCMs (discrete tables or linear equations), the do-operator by graph surgery, counterfactuals (abduction, action, prediction), identification (back-door, front-
recipes/graphical/pgm  [21 mod, 23 ts]
    - scope: Discrete and Gaussian graphical models as data (Bayes nets, Markov networks, factor graphs, dynamic nets, plate models, influence diagrams, linear-Gaussian nets), the hidden Markov family (HMM, factorial, Gaussian-mixture
```

**recipes/learn/**

```
recipes/learn/anomaly  [5 mod, 5 ts]
    Outlier detection: the shared verbs and exposition (score, decision function, predict as -1 and 1), thresholds (contamination, quantile, peaks over threshold, Tukey fences, robust z-score), score normalisation and combination for 
recipes/learn/cluster  [17 mod, 18 ts]
    Clustering: centre and medoid partitions (Lloyd, mini-batch, Elkan, bisecting, kernel k-means, k-medoids, fuzzy c-means, constrained), density-based (DBSCAN, OPTICS, HDBSCAN, mean shift), graph-based (spectral, affinity propagatio
recipes/learn/covariance  [13 mod, 13 ts]
    Covariance and precision estimation: empirical, shrunk (Ledoit-Wolf, OAS, other targets, nonlinear shrinkage), robust (FastMCD), nearest valid matrices, random-matrix tools, selection by held-out likelihood; and the sparse Gaussia
recipes/learn/decomposition  [17 mod, 18 ts]
    Matrix factorisation and dictionary methods: PCA (full, randomised, truncated), probabilistic PCA and factor analysis, FastICA, kernel PCA, random projections, rank regression, PLS and CCA, non-negative factorisation (full and min
recipes/learn/embedding  [5 mod, 5 ts]
    Learned vector representations of discrete things: word2vec (skip-gram and CBOW, negative sampling or hierarchical softmax), GloVe, the closed-form PPMI plus SVD route, knowledge-graph embeddings, and their evaluation
recipes/learn/estimator  [24 mod, 28 ts]
    The sklearn layer
recipes/learn/gam  [17 mod, 17 ts]
    Generalised additive models after mgcv: terms and their penalised designs on the spline bases of `numeric/approximation/interp/basis`, penalised IRLS as a Stepper, smoothing-parameter selection by REML, ML or GCV in an outer itera
recipes/learn/generative  [7 mod, 7 ts]
    Models of the data first and the label second: finite mixtures fitted by one EM (Gaussian, Bayesian Gaussian by variational inference, mixtures of experts), naive Bayes in five variants plus tree-augmented and AODE, and discrimina
recipes/learn/gp  [12 mod, 12 ts]
    Gaussian processes: exact regression and classification, the log marginal likelihood differentiated through `cholesky`, `solve` and `logdet`, hyperparameter search by a bounded quasi-Newton solver, Laplace and EP for non-Gaussian 
recipes/learn/guarantees  [10 mod, 10 ts]
    What can be proved or must be bounded: statistical learning theory as functions with their assumptions stated (PAC and VC bounds, Rademacher complexity, stability, PAC-Bayes, regret, bias-variance and degrees of freedom), and diff
recipes/learn/kernel  [11 mod, 13 ts]
    Kernel functions with their hyperparameters as data, kernel algebra, Gram and cross-Gram builders on one pairwise-distance path, the scikit-learn kernel names, explicit feature maps (random Fourier, Nystroem, sketches) and kernel-
recipes/learn/kernel_methods  [11 mod, 13 ts]
    Regularised learning in a feature space through a Gram matrix: kernel ridge in the dual and over explicit features, kernel selection by evidence, leave-one-out and GCV, kernel quantile and expectile regression, kernel logistic reg
recipes/learn/linear  [28 mod, 31 ts]
    Linear and generalised linear models
recipes/learn/manifold  [11 mod, 11 ts]
    Nonlinear embeddings and layouts: Isomap, locally linear embedding, spectral embedding, multidimensional scaling (SMACOF), t-SNE (exact and Barnes-Hut), UMAP, PaCMAP, TriMap, self-organising maps, and the quality measures of an em
recipes/learn/neighbours  [5 mod, 5 ts]
    Nearest-neighbour learners over the spatial indexes of `numeric/geometry/geometry/spatial`: k-nearest and radius classifiers and regressors, nearest centroid and shrunken centroids, and metric learning (NCA, LMNN) as objectives on
recipes/learn/rating  [4 mod, 4 ts]
    Latent strengths from comparisons, matches and clicks: Plackett-Luce and Bradley-Terry choice models and item response theory (objectives on a solver slot), Elo, Glicko and Glicko-2 (online filters), and click models (position-bas
recipes/learn/rules  [11 mod, 12 ts]
    Rule learning and pattern mining: the rule representation, sequential covering (CN2, PRISM), RIPPER, rule lists over mined antecedents, OneR, frequent itemsets (Apriori, FP-growth, Eclat), association rules, sequential patterns (P
recipes/learn/structured  [23 mod, 23 ts]
    Conditional random fields and structured prediction, as the infer agent placed them (23 files of `pgm/structured`, the paths are theirs): a CRF is a log-linear model over a structure, so its negative log-likelihood is the log part
recipes/learn/survival  [7 mod, 7 ts]
    Time-to-event analysis: right-censored data, Kaplan-Meier, log-rank tests, Cox proportional hazards by partial likelihood, accelerated failure time models, the concordance index and censoring-adjusted prediction scores
recipes/learn/svm  [9 mod, 9 ts]
    Support vector machines on the SMO solver of `engines/optimise/constrained/dual`: C-SVC, nu-SVC, SVR, nu-SVR, one-class and SVDD as six duals over one interface, probabilities from pairwise coupling, the liblinear primal models (L
recipes/learn/tree  [30 mod, 31 ts]
    Decision trees, forests and boosting on one split search and one set of impurities (exact and histogram-based): CART as a Stepper, the classic growers, pruning, Hoeffding trees for streams, Bayesian trees (a prior over structures,
recipes/learn/weak  [17 mod, 19 ts]
    Learning when labels, samples or distributions are imperfect: semi-supervised learners (self-, co- and tri-training, label propagation, Laplacian RLS, S3VM), weak and noisy labels (labelling functions, Dawid-Skene, the label model
```

**recipes/network/**

```
recipes/network/network  [6 mod, 6 ts]
    Processes on networks, as Steppers with known truth: growth models (Erdos-Renyi, preferential attachment) and their phase transitions, epidemic and cascade spreading (SIR, SIS, SEIR, Gillespie), opinion dynamics (voter, DeGroot, F
```

**recipes/nn/**

```
recipes/nn/additive  [16 mod, 16 ts]
    Interpretable networks: learnable univariate splines (knots fixed, at quantiles or trained), additive models with a link, distributional heads (GAMLSS in a network), neural additive estimators, and Kolmogorov-Arnold networks with 
recipes/nn/arch  [21 mod, 21 ts]
    Architectures built from layers: sequence models and their mixers (state-space layers, Mamba, linear attention, RWKV, the mixer table, generation with a cache), transformer blocks and mixture of experts, vision blocks and equivari
recipes/nn/bayes  [11 mod, 11 ts]
    Networks with uncertainty: variational layers (Bayes by Backprop with local reparameterisation), the network ELBO, last-layer Laplace, SWAG, deep ensembles, Monte Carlo dropout and the decomposition of predictive uncertainty
recipes/nn/compress  [4 mod, 6 ts]
    Making a trained network smaller: magnitude pruning (unstructured, structured, N:M), iterative pruning with rewinding, quantisation (per tensor and per channel, fake quantisation, post-training) and GPTQ. - depends on: methods/nn/
recipes/nn/decode  [6 mod, 7 ts]
    Decoding sequence models: the Tokenizer and LanguageModel contracts, logit processors, greedy and sampled generation, beam search, constrained decoding and speculative decoding, each a Stepper
recipes/nn/fields  [13 mod, 13 ts]
    Neural fields, NeRF and Gaussian splatting
recipes/nn/generative  [11 mod, 12 ts]
    Generative networks: diffusion models (noise schedules, forward and reverse processes, losses, guidance, samplers as Steppers, the U-Net blocks and a small trainer), normalising flows with network blocks (couplings and the continu
recipes/nn/module  [21 mod, 21 ts]
    The `Module` abstraction over a pure functional core: forward, parameters, buffers, state dicts, train and eval modes (PyTorch's shape, so weights load), containers, weight reparametrisations, parameter-efficient adapters (LoRA an
recipes/nn/robust  [7 mod, 7 ts]
    Adversarial examples and certified robustness: FGSM, PGD, Carlini-Wagner, DeepFool, transfer and Square attacks, adversarial training, randomised smoothing, interval bound propagation and Lipschitz certificates
```

**recipes/perception/**

```
recipes/perception/graphics  [14 mod, 14 ts]
    `recipes/perception/graphics`
recipes/perception/strings  [10 mod, 11 ts]
    `recipes/perception/strings`
recipes/perception/text  [30 mod, 38 ts]
    `recipes/perception/text`
recipes/perception/vision  [36 mod, 45 ts]
    `recipes/perception/vision`
```

**recipes/reason/**

```
recipes/reason/constraint  [12 mod, 15 ts]
    `recipes/reason/constraint`
recipes/reason/ilp  [5 mod, 6 ts]
    `recipes/reason/ilp`
recipes/reason/logic  [14 mod, 16 ts]
    `recipes/reason/logic`
recipes/reason/logic-programming  [8 mod, 9 ts]
    `recipes/reason/logic-programming`
recipes/reason/prob-logic  [6 mod, 6 ts]
    `recipes/reason/prob-logic`
recipes/reason/symbolic  [27 mod, 33 ts]
    `recipes/reason/symbolic`
```

**recipes/time/**

```
recipes/time/changepoint  [10 mod, 12 ts]
    Changepoint detection: Bayesian online detection as a Stepper (hazards, conjugate segment models, an estimator), offline methods in the style of ruptures (PELT, binary segmentation with segment costs), online detectors (CUSUM, Pag
recipes/time/control  [10 mod, 13 ts]
    Control design: PID with anti-windup and tuning, lead and lag compensators, model-reference adaptive control, LQR and LQG by Riccati equations, pole placement, H-infinity synthesis, trajectory optimisation (iLQR, DDP, shooting, co
recipes/time/dynamics  [35 mod, 35 ts]
    Dynamical systems with truth: named continuous systems and their phase portraits, orbits, chaos measures and bifurcations, mechanics from a Lagrangian, synchronisation, compartmental epidemics and data-driven discovery (DMD, Koopm
recipes/time/series  [20 mod, 21 ts]
    Time-series models and forecasting: ARMA theory and fitting, ARIMA and SARIMAX by exact Gaussian likelihood through the Kalman filter, exponential smoothing (ETS) with intervals, classical and STL decomposition, Box-Cox, GARCH and
recipes/time/signal  [48 mod, 52 ts]
    Signal processing in scipy.signal, PyWavelets, librosa and scipy.ndimage style: the `Signal` record, filter design and application (FIR, IIR, minimum order, `lfilter`, `sosfilt`, `filtfilt`), adaptive and Wiener filters, multirate
recipes/time/similarity  [14 mod, 16 ts]
    Similarity search and pattern discovery in series: sliding statistics and MASS distance profiles, dynamic time warping, the matrix-profile family (exact, approximate and anytime, streaming, multidimensional, pan), motifs, discords
recipes/time/state_space  [11 mod, 11 ts]
    Filtering as an engine of its own (Kalman as a paradigm, not a function): the linear-Gaussian model, the filter and smoother as Steppers, consistency tests, EM for the model parameters, and the nonlinear filters (extended, unscent
recipes/time/stochastic  [17 mod, 20 ts]
    Stochastic processes: Markov chains in discrete and continuous time, queues, branching, random walks; sample paths (the `Paths` record, Brownian and fractional Brownian motion, Gaussian processes as random functions, Levy processe
recipes/time/systems  [17 mod, 21 ts]
    Linear time-invariant systems: one `Lti` type with state-space, transfer-function, zero-pole-gain and second-order-section forms and their conversions, discretisation, block-diagram algebra, time and frequency responses, stability
```

### workbench/  : evaluation and selection, data and datasets, shipped test suites

**workbench/data/**

```
workbench/data/dataset  [16 mod, 16 ts]
    `workbench/data/dataset`
workbench/data/generate  [43 mod, 47 ts]
    `workbench/data/generate`
workbench/data/prepare  [9 mod, 10 ts]
    `workbench/data/prepare`
workbench/data/real  [11 mod, 69 ts]
    `workbench/data/real`
workbench/data/schema  [16 mod, 16 ts]
    `workbench/data/schema`
```

**workbench/evaluate/**

```
workbench/evaluate/calibrate  [9 mod, 10 ts]
    `workbench/evaluate/calibrate`
workbench/evaluate/causal  [13 mod, 14 ts]
    `workbench/evaluate/causal`
workbench/evaluate/explain  [27 mod, 28 ts]
    `workbench/evaluate/explain`
workbench/evaluate/fairness  [14 mod, 15 ts]
    `workbench/evaluate/fairness`
workbench/evaluate/loss  [18 mod, 18 ts]
    `workbench/evaluate/loss`
workbench/evaluate/metrics  [26 mod, 29 ts]
    `workbench/evaluate/metrics`
workbench/evaluate/metrics-media  [5 mod, 6 ts]
    `workbench/evaluate/metrics-media`
workbench/evaluate/score  [3 mod, 3 ts]
    `workbench/evaluate/score`
workbench/evaluate/split  [9 mod, 10 ts]
    `workbench/evaluate/split`
workbench/evaluate/tune  [28 mod, 32 ts]
    `workbench/evaluate/tune`
workbench/evaluate/validate  [14 mod, 14 ts]
    `workbench/evaluate/validate`
```

**workbench/suites/**

```
workbench/suites/atoms  [21 mod, 21 ts]
    - scope: The expectation-propagation atoms: small setups, one family each (priors, likelihoods, ordinal, counts, scales, functions, gates, weights, nonparametric, covariance, kernels, composed), each with its reference answer, its
workbench/suites/models  [25 mod, 30 ts]
    - scope: The example models of the library as data, each a `ModelSpec` with its truth: the benchmark suite (conjugate, hierarchical, regression, latent, dynamic, and geometry targets with no data) and the method plans that run the
workbench/suites/oracle  [12 mod, 13 ts]
    - scope: Independent reference answers for posteriors and evidence: closed forms, grids in one to three dimensions, enumeration, a reference Gibbs sampler
workbench/suites/validation  [17 mod, 20 ts]
    - scope: The checks that compare engines with oracles and with each other, and measure coverage: agreement harness, Geweke and simulation-based calibration (also for variational fits), campaigns per benchmark model, and coverage a
workbench/suites/vi_suite  [20 mod, 20 ts]
    - scope: The variational suite: every target against every setting (an estimator, a guide, an optimiser, an initialisation, a budget), one run per cell, each with a verdict and the numbers behind it
```

### surface/  : the registry and the bindings

```
surface/bindings  [new]
    `surface/bindings`
surface/registry  [new]
    `surface/registry`
```

## 2. Counts

| family         | crates | modules with TypeScript behind them | TypeScript files |
| -------------- | -----: | ----------------------------------: | ---------------: |
| `core/`        |      6 |                                  66 |              130 |
| `numeric/`     |     19 |                                 221 |              313 |
| `probability/` |      8 |                                 108 |              117 |
| `structures/`  |      4 |                                  42 |               63 |
| `engines/`     |     33 |                                 449 |              564 |
| `recipes/`     |     58 |                                 841 |              920 |
| `workbench/`   |     21 |                                 356 |              441 |
| `surface/`     |      2 |                                   0 |                0 |

Modules that are new (no TypeScript) are listed in the tier files with `[NEW]`.
