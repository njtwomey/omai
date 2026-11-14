# Plan: designing the Rust core before porting it

Written 2026-11-14. Nothing is started. This replaces the smaller `../rust-core-plan.md` and extends `TOC.md`. It is based on
the library as it is (an import graph I computed over all 2,439 non-test source files, the usage counts below, the EP
performance baseline, the five reviews, the redundancy audit and the inference-interface review). Where something is a
guess or I have not measured it, it says so. I have not read the benchmark results of your `poc/`; I only looked at its
file layout.

Assumption you asked for: **everything lives in Rust**, in separate packages, so that someone can import only the numerics,
or only the probability layer, and so on.

## 00. How to read the structure in this plan (added after your correction)

You said your list of areas was meant to give the colour and shape of what the library should reach, not to be exhaustive,
and that you do not want the directory or crate layout assumed from the old one: the structure should be designed so that it
comes out right.

What that changes in this document:
1. **Every layout in it is a hypothesis, not a decision.** The layers (3.1), the packages (3.2), the crate names, `TOC.md`
   and the ownership table of the redundancy audit all inherited the shape of the TypeScript folders (`optim`, `learn`,
   `dists`, `pgm`, `recipes` by sklearn area). I did that without noticing. Treat all of them as a first guess that the
   method below replaces.
2. **The areas you listed are examples.** The inventory of requirements in section 17 is a starting list with gaps to be
   found, not the scope.
3. **Section 16 (new) gives the method for deriving the structure** from capabilities, dependencies and use cases, and says
   what evidence each step needs. The sections that argue for specific designs (4 to 9) are about _capabilities_ (what a
   tensor, a solver, a family must do) and stay valid whatever the folders turn out to be.
4. **The "structural changes to make in TypeScript now" (section 12) are chosen to be neutral about layout.** They remove
   duplication, fix interfaces and record behaviour. None of them presumes where the pieces end up.

The things I would still hold fixed regardless of layout are principles, not folders: one owner per capability; no cycles;
numerics do not depend on tracing; determinism; the model-is-an-objective rule; packages as import units.

## 0. Corrections to TOC.md from the data

1. **`trace` and `space` are below `numerics`, not above it.** The import graph shows `numerics` importing `trace` in 23
   places and `optim` importing it in 69. In the TOC I had put them in tier 1 above tier 0. Either they move to the bottom,
   or (better, section 3.3) the numerics stop depending on tracing.
2. **`learn` is a hub, not a leaf.** `linear`, `cluster`, `trees`, `ensembles`, `anomaly` import it (26, 12, 18, 26 times).
   It holds the estimator base classes. In Rust that becomes a small `estimator` crate (traits and the sklearn-style
   conformance suite) below all the recipes, and what is left of `learn` becomes recipes.
3. **`exposition` and `scene` are at the bottom of the graph** (fan-in 20 and 18). They are the records everything speaks, so
   they belong in `contracts`, as the TOC already said.

## 1. What the code says (the evidence this plan stands on)

### 1.1 The dependency graph (distinct domains that import each domain)

| domain                    |              lines | imports from (distinct domains) | imported by (distinct domains) |
| ------------------------- | -----------------: | ------------------------------: | -----------------------------: |
| base                      |               1.6k |                               0 |                             66 |
| tensor                    |               8.2k |                               1 |                             59 |
| random                    |               2.2k |                               2 |                             58 |
| trace                     |               4.1k |                               4 |                             52 |
| space                     |               1.6k |                               3 |                             51 |
| numerics                  |              31.8k |                               6 |                             50 |
| optim                     |              35.2k |                               9 |                             32 |
| autodiff                  |               2.7k |                               4 |                             25 |
| dists                     |              13.3k |                               5 |                             23 |
| learn                     |              40.7k |                              24 |                             22 |
| exposition, stats, scene  |        9k, 19k, 3k |                        2, 10, 1 |                     20, 19, 18 |
| nn, dynamics, pgm, signal | 37k, 33k, 30k, 21k |                  15, 12, 17, 10 |                     8, 5, 4, 4 |
| probprog                  |                91k |                              23 |                              3 |
| datasets                  |                22k |                              17 |                              2 |

The shape is a tall thin base (base, tensor, random, trace, space, numerics, optim, autodiff, dists) that more than 20 other
domains use, and a wide top of large domains that almost nothing imports. The base is about 100k lines; getting it right
is leverage for the other 670k.

### 1.2 What the code actually calls (files that import the name)

- **Tensor:** `mul` 500, `add` 470, `sub` 377, `reshape` 303, `sum` 296, `div` 278, `sliceAxis` 244, `matmul` 210,
  `concat` 177, `square` 158, `zeros` 155, `exp` 149, `where` 141, `take` 131, `stack` 131, `sqrt` 129, `log` 113, `mean` 98.
  Plumbing is heavy: `toFlat` 737, `fromStorage` 486, `asTensor` 334, `primalOf` 286.
- **Numerics:** `ddot` 85, `dnrm2` 65, `solve` 65, `cholesky` 50, `lgamma` 50, `dgemv` 50, `ndtr` 47, `inv` 41, `ndtri` 35,
  `daxpy` 33, `dgemm` 27, `eigh` 27, `lstsq` 23, `brentq` 21, `solveTriangular` 18, `svd` 17, `fft` 15, `digamma` 15.
- **Random:** `Key` 635, `foldIn` 536, `uniform` 234, `normal` 226, `permutation` 115, `randint` 45, `categorical` 33.
- **Autodiff:** only 94 of 2,439 files call `grad` or `valueAndGrad`, and 51 call `jvp`, `vjp`, `hessian` or `hvp`.
  Most of the library has hand-written gradients or none.
- **Raw arrays:** 1,064 files (44 percent) use `Float64Array` and 830 use `toFlat`. The code often leaves the tensor type
  to run a plain loop. The tensor API is not what algorithm code wants to write against. This is the strongest hint for the
  vector and matrix design (section 4).

What this tells us: the hot, shared operations are elementwise arithmetic, reductions, `matmul`, a handful of BLAS-1/2
kernels, Cholesky and solves, special functions, `Key` derivation and normal and uniform draws. Everything else is rare by
comparison. This is a usage proxy, **not a runtime profile**. A profile of the golden workloads (section 8) is the first
measurement to make.

### 1.3 Measured costs we already have (M1 Pro, node, `docs/probprog/ep-perf.md`)

- The shared grid integrator: 27 to 179 ns per integrand call; 28 µs to 5 ms per integral; `shiftedSum` 9 ns per node;
  `findWindow` 162 ns per node.
- Slowest EP message calls are the Wishart and correlation operators at 8 to 72 ms per call, at dimensions of 2 to 4.
  These are small dense problems with many transcendental calls: small fixed-size matrices and vectorised `exp` and
  `lgamma` are the two things that would help.

### 1.4 Facts from the reviews that the port must not copy

- Slow tests were 5 to 30 s, mostly nested quadrature and repeated reference grids.
- The fair-representation case: L-BFGS on a function with a kink (`|t|`) ended with a line-search failure after 5 steps or
  after 48, depending on the last bit of `softmax`. The loss differed by a factor of 2.6. A solver that fails silently at
  the wrong spot is a design problem, not a test problem (section 7).
- 38 numerics, 31 autodiff, 32 tensor, 12 trace and space, 33 distribution findings. The port should be done from the
  **fixed** TypeScript, with those findings as tests.

## 2. Principles

1. **One definition of each thing.** A function is defined once, with its value, derivatives and domain behaviour together.
2. **Specialise by size and structure, generalise by trait.** Three sizes of linear algebra, five structures of matrix,
   dynamic rank only where needed (section 4).
3. **Determinism is a feature.** The same input gives the same bits on any platform and any number of threads (section 9).
4. **A model is an objective, a solver is a slot; a method is a config, a recipe is a composition.** Already the library's
   rule; the Rust makes it a type-level rule (section 6).
5. **No allocation in hot loops**, and workspaces are passed in.
6. **Everything is checkable**: each trait has a law test every implementer must pass, and each solver, distribution and
   estimator appears in a conformance matrix (section 11).
7. **Packages are import units** (section 3.2).

## 3. Structure

### 3.1 Layers (a hypothesis, see section 00 and section 16)

```
L0  core            errors, Status, Tol, Estimate, dtype and shape enums, the Stepper trait, constants
L1  tensor  rand    storage, views, kernels; keys and generators
L2  special  linalg  quad  roots  fourier  interp  geometry  graph  sparse     (pure numerics, no tracing)
L3  ad              values, tapes, primitives with jvp and vjp, transforms
L4  contracts  space  trace              records, hyperparameter spaces, runs and tapes
L5  dist  expfam  gauss  kernel  opt  stats  data  losses  metrics  info
L6  inference/*     model, density, mc, mp, vi, point, population, exact, posterior, evidence, diag, planner
L7  recipes/*       supervised, unsupervised, timeseries, signal, survival, nn, probabilistic, ...
L8  surface         registry; Python and WebAssembly bindings
```

L2 does not import `trace`. This is the structural change in 3.3.

### 3.2 Packages (what you can import; a hypothesis)

A package is a Cargo feature bundle over several crates, published as one unit. The packages form a DAG:

```
omai-numerics   = core, tensor, rand, special, linalg, quad, roots, fourier, interp, geometry, graph, sparse
omai-compute    = numerics + ad + opt + kernel                         (differentiation and optimisation)
omai-prob       = compute + space + trace + dist + expfam + gauss + inference/*   (probability and inference)
omai-learn      = compute + estimator + data + losses + metrics + stats + recipes/supervised, unsupervised
omai-nn         = compute + nn layers, modules, training
omai-signal     = numerics + signal, dynamics, stochastic, timeseries
omai-decide     = nn + prob(optional) + agents, environments, search, logic, games
omai-explain    = contracts, exposition, scene records (no numerics)
```

Rules: a package depends only on packages above it in this list; an optional dependency is a Cargo feature, not a
requirement (so `omai-decide` without `prob` is possible). The Python and WebAssembly builds follow the packages: one wheel
or `.wasm` module per package, which also keeps the WebAssembly size manageable.

### 3.3 Structural change 1: iterative methods are pure state machines

Today an iterative method is an `Algorithm` that logs through a context, which is why `numerics` and `optim` import
`trace` (23 and 69 times). In Rust:

```rust
/// A pure iterative method: no logging, no clock, no allocation policy of its own.
pub trait Stepper {
    type Config; type State: Clone; type Probe;
    fn init(cfg: &Self::Config, x0: ..., key: Key) -> Result<Self::State>;
    fn step(cfg: &Self::Config, s: &mut Self::State, ws: &mut Workspace) -> Outcome;   // Continue | Done(Status)
    fn probes(s: &Self::State) -> Self::Probe;     // cheap, pure, read-only
}
```

`trace` (L4) wraps any `Stepper` into an `Algorithm` with a schema, tape, policy, resume and fork. Root finders, ODE solvers,
line searches and optimisers (L2 and L5) are steppers and never see a tape. A caller who wants the answer calls
`solve(...)` and pays nothing for tracing. This also fixes the "two styles of iterative method" inconsistency found by
the audit, and makes `numerics` independent of `trace`.

**To do in TypeScript before the port:** introduce `Stepper` as the shape new numerics code is written against and move
`numerics` and `optim` onto it (the log calls become probes). This is the largest single refactor in this plan, and the
best cut of the dependency graph.

## 4. Tensors, vectors, matrices and their specialisations (the core of the core)

### 4.1 What the usage says

44 percent of files drop to raw arrays; `toFlat` and `fromStorage` are among the most imported names. Algorithm code wants
vectors and matrices with BLAS-like operations and does not want to think about rank. Neural-network code wants n-d tensors
with broadcasting, batching and differentiation. Inference code on small models (EP, Kalman, geometry) wants 2 to 8
dimensional fixed-size objects with no allocation. So there are three sizes of linear algebra, and I recommend three
types, not one.

### 4.2 The types

| type                                                                          | what                                                                                     | used by                                                         | notes                                                                                   |
| ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `Small<N>`, `SmallMat<N, M>` (const generic, stack)                           | dimensions known at compile time, N and M up to about 8                                  | EP operators, Kalman, 2-D and 3-D geometry, small covariances   | unrolled Cholesky, solve, inverse; no heap; no tape                                     |
| `Vector`, `Matrix` (owned) and `VectorView`, `MatrixView` (strided, borrowed) | dynamic size, rank 1 and 2, f64 or f32                                                   | all classical ML and numerics, solvers, kernels, GP, trees, SVM | the type every algorithm is written against; kernels take views, so no copies           |
| `Tensor` (dynamic rank, dtype, strides)                                       | n-d with broadcasting, batching, casting, dtypes f64, f32, i32, bool (c128 where needed) | `nn`, batched models, autodiff, host interop                    | operators overloaded; methods `exp`, `expm1`, `log1p`, `softplus` and so on on the type |

Conversions between them are free where possible (`Matrix::as_tensor()` is a view, `Tensor::as_matrix()` checks rank).
Dispatch **inside** `Tensor` ops by rank: rank 0, 1 and 2 contiguous cases have dedicated loops, found once per call, not
per element. The TypeScript review showed the fast paths are the place where bugs and bit-differences appear, so each fast
path is tested bit-for-bit against the generic route (the 55,900-comparison harness ports directly).

Dimension checking: `Small` has compile-time dimensions; `Vector` and `Matrix` carry runtime dimensions and check them at
the call; `Tensor` has a runtime `Shape`. I would not put const-generic dimensions in the public API of the dynamic types:
the compile-time cost and the awkwardness are not worth it. Where a function needs "this must be a square matrix" or "this
must be symmetric positive definite", it takes a **structured matrix type** (4.3).

### 4.3 Structured matrices as types

`Diagonal`, `Triangular`, `Symmetric`, `Banded`, `Toeplitz`, `LowRankPlusDiagonal`, `Sparse (CSR)` and a `Factored`
(Cholesky, LU, QR, eigen) wrapper, all implementing a `LinearOperator` trait (`apply`, `solve`, `logdet`, `diag`, `trace`).
Constructors detect or are told the structure (the `assume` option from the numerics review). Callers write
`k.solve(&y)`, and the cheapest correct algorithm runs: O(n) for banded and tridiagonal, Woodbury for low-rank plus
diagonal, Cholesky for symmetric positive definite. This is where Gaussian processes, Kalman smoothers, spline penalties and
EP with structured covariances gain the most.

### 4.4 Operator overloads and in-place access

- `Tensor`, `&Tensor`, `Vector`, `Matrix` and the traced `Var` all implement `Add`, `Sub`, `Mul`, `Div`, `Neg`, `Index`,
  comparison methods, and `@`-style `matmul` as a method (Rust has no `@`; `a.matmul(&b)`, and `a * b` for elementwise).
- **Methods for every elementary function**, as on PyTorch: `x.exp()`, `x.expm1()`, `x.log()`, `x.log1p()`,
  `x.softplus()`, `x.sigmoid()`, `x.log_sigmoid()`, `x.logsumexp(axis)`, `x.erf()`, `x.lgamma()`, and so on. They are
  defined **once** on a trait (`Elementwise`) implemented by every type, so the same expression compiles for a `Tensor`, a
  `Var` (differentiated) and a `Small`.
- **In-place and out-parameter forms** for hot loops: `add_assign`, `mul_assign`, `x.exp_into(&mut out)`, `axpy`.
- **Workspaces** (`Workspace`): a bump arena handed to a method so repeated sweeps do not allocate.
- The dtype and dimensionality are specifiable at construction: `Tensor::zeros::<f32>(&[2, 3])`, `Matrix::eye(n)`.

### 4.5 Scalars and generic code

I recommend generic code over a scalar trait **only at the bottom**: the scalar special functions and the scalar kernels
of distributions are written once with their derivatives (`f`, `df`, `d2f`). Higher up, everything is written against
`Tensor`/`Vector`/`Matrix` values and is differentiated by the tape (4.6). Reason: generic-over-scalar code multiplies
compiled code (f64, f32, dual numbers, tape variables) and WebAssembly size, and reverse mode over scalars is slow. This is
a decision to confirm (section 13).

### 4.6 Automatic differentiation

Keep the TypeScript design, which the review found sound, and make it faster:
- `Value` is `Concrete(Tensor)` or `Traced(Var)`; every operation checks the variant once. Outside a transform there is no
  tape and no overhead beyond that check.
- Every primitive has `forward`, `jvp`, `vjp`, and the rules are written **in terms of public operations on `Value`**, so
  derivatives of derivatives work (Hessians, Hessian-vector products, forward-over-reverse). `checkPrimitive` becomes a
  generic test run for every primitive.
- Special functions ship `f`, `f'`, `f''` as vectorised kernels in `special`, and their primitives wrap them, so the
  derivative and the value use the same code and the same accuracy.
- Linear algebra primitives (`solve`, `cholesky`, `logdet`, `eigh`, `svd`) have hand-written rules that use the structured
  types, with the repeated-eigenvalue and singular cases handled (open findings of the autodiff review).
- The tape is an arena of node records with an op enum, not boxed closures; `checkpoint` (rematerialisation) and
  `custom_vjp` stay; `vmap` is implemented as batching rules per primitive.
- `no_grad` is a type, not a flag: a `Concrete` value never touches a tape.
- Small fixed-size code (EP operators) has **no tape**: derivatives of small kernels are written by hand and checked by the
  same generic finite-difference test.

## 5. The probability core: random, distributions, natural parameters

### 5.1 Random

Philox4x32-10 is integer-only and already bit-stable. The Rust version generates blocks with SIMD, and every sampler is
defined by **how many 32-bit words it consumes and in what order**, documented and tested (this is the contract that keeps
Rust results equal to the TypeScript fixtures while the TypeScript still exists, and the one that makes forks reproducible).
Continuous samplers use the deterministic vector math of section 9, so they are identical across platforms, which the random
review showed they are not today (1 to 20 percent of draws differ by an ulp).

### 5.2 Distributions

One trait; one place for tails and edge cases:

```rust
pub trait Distribution {
    type Params;                                   // a ParamSet: named, shaped, constrained leaves
    fn log_prob(&self, x: &Value) -> Value;        // differentiable in x and in the parameters
    fn log_cdf(&self, x: &Value) -> Value;  fn log_sf(&self, x: &Value) -> Value;
    fn ppf(&self, q: &Value) -> Value;      fn isf(&self, q: &Value) -> Value;
    fn sample(&self, key: Key, shape: &[usize]) -> Value;       // reparameterised where the family allows
    fn mean(&self) -> Value; fn variance(&self) -> Value; fn entropy(&self) -> Value;
    fn support(&self) -> Support;                  // with the bijector to the unconstrained space
}
```

Every tail function is computed **in log space** and has no default that does `1 - cdf`. The law test
(`distribution_laws!`) checks normalisation, cdf-ppf round trip, log-prob against numerical integration, the support edges
and one ulp outside them, sampler Kolmogorov-Smirnov, and gradient against finite differences. The 33 findings of the
random and distributions review become the first test set. Gradients pass through parameters and arguments because
`log_prob` is written in `Value` operations and special functions whose derivatives exist.

### 5.3 Exponential families and natural parameters, centralised

One crate `expfam` owns:

```rust
pub trait ExpFamily: Distribution {
    type Natural; type Mean;
    fn natural(&self) -> Self::Natural;        fn from_natural(n: &Self::Natural) -> Result<Self>;
    fn mean_params(&self) -> Self::Mean;       fn from_mean(m: &Self::Mean) -> Result<Self>;
    fn log_partition(n: &Self::Natural) -> Value;     // its gradient is the mean, its Hessian the covariance
    fn sufficient_stats(x: &Value) -> Value;   fn log_base_measure(x: &Value) -> Value;
}
// message algebra, defined once for every family:
fn product(a: &N, b: &N) -> N;  fn quotient(a: &N, b: &N) -> N;  fn power(a: &N, p: f64) -> N;
fn kl(p: &N, q: &N) -> Value;   fn project(moments: &Mean) -> Result<Natural>;   // moment matching
```

The users are: EP (cavity, tilted moments, projection), VMP, natural-gradient VI, conjugate updates and posterior
predictives, Bayesian GLM priors, the planner's conjugacy analysis, and the sampler initialisation from a fitted
approximation. Gaussian is the workhorse and exists in forms that convert exactly (moment, canonical, structured: diagonal,
block, low-rank plus diagonal). **To do in TypeScript before the port:** make `message-passing/core/family` and
`dists/exponential-family` one module, remove the five Gaussian algebras and the three copies of the conjugate updates.

## 6. Optimisation, the solver slot, and what it needs from differentiation

### 6.1 The problem types (capabilities, not a class hierarchy)

```rust
trait Objective          { fn value(&self, x: &Vector) -> f64; }
trait Gradient: Objective{ fn value_grad(&self, x: &Vector, g: &mut Vector) -> f64; }
trait HessVec: Gradient  { fn hvp(&self, x: &Vector, v: &Vector, out: &mut Vector); }       // from AD if not hand-written
trait Hessian: Gradient  { fn hessian(&self, x: &Vector, h: &mut Matrix); }
trait LeastSquares       { fn residual(&self, x: &Vector, r: &mut Vector); fn jvp(..); fn vjp(..); }  // Gauss-Newton, LM
trait Composite          { type Smooth: Gradient; fn prox(&self, v: &Vector, step: f64) -> Vector; fn l1(&self) -> Option<f64>; }
trait Constrained        { fn bounds(&self) -> Bounds; fn constraints(&self) -> Option<..>; }
trait Stochastic         { fn value_grad_batch(&self, x: &Vector, batch: &Batch, g: &mut Vector) -> f64; }
```

`Problem::from_fn(f)` builds `Gradient`, `HessVec`, `Hessian` and `LeastSquares` **from a differentiable function using the
tape** (reverse for gradients, forward-over-reverse for `hvp`, jvp and vjp for Gauss-Newton), and hand-written
implementations override it where a closed form exists. A parameter container (a `ParamSet`, below) maps named, shaped,
constrained leaves to the flat vector, so kernel parameters, guide parameters, neural-network weights and EP hyperparameters
all feed the same solvers.

### 6.2 Solvers declare what they need

| solver                                                                              | needs                         | for                                                    |
| ----------------------------------------------------------------------------------- | ----------------------------- | ------------------------------------------------------ |
| gradient descent, momentum, Adam, RMSprop, AdaGrad, SGD with schedules and clipping | `Gradient` or `Stochastic`    | large and stochastic problems, networks, VI            |
| nonlinear CG                                                                        | `Gradient`                    | large smooth problems                                  |
| BFGS, L-BFGS (strong Wolfe)                                                         | `Gradient`                    | smooth, medium                                         |
| OWL-QN                                                                              | `Gradient` plus an L1 weight  | L1-regularised smooth problems (CRFs, logistic, lasso) |
| Newton, Newton-CG, trust-region (Steihaug)                                          | `Hessian` or `HessVec`        | ill-conditioned smooth problems                        |
| Gauss-Newton, Levenberg-Marquardt                                                   | `LeastSquares`                | regression, calibration, nonlinear fits                |
| proximal gradient, FISTA, ADMM, coordinate descent                                  | `Composite`                   | sparse and structured penalties                        |
| active-set, interior point, SMO, dual coordinate descent                            | quadratic or linear structure | SVM, QP, LP                                            |
| projected and bounded methods, augmented Lagrangian                                 | `Constrained`                 | bounds and constraints                                 |
| derivative-free (Nelder-Mead, CMA-ES, DE, annealing)                                | `Objective`                   | rough or black-box                                     |

A function `solve(problem, SolveOptions)` negotiates: it reads the capabilities of the problem and the options and picks a
default (a `solver: auto` in the sklearn sense), and refuses with the reason if the named solver does not fit. This is the
`smoothSolvers` table already in the library, extended to the other problem types.

### 6.3 Do our solvers work everywhere? What I know and do not know

What I know: the library has these solvers, each tested on small, mostly convex problems; the fair-representation case showed
a real failure mode (line-search failure at a kink, ending as `failed`, with an answer that depended on the last bit of an
unrelated function). What I do not know is how they behave on a hard standard set. Before porting, build the **solver
matrix** (as the VI work did for inference): problem classes (Moré-Garbow-Hillstrom, ill-conditioned quadratics, Rosenbrock
at several dimensions, logistic regression on separable data, L1 problems, a CRF, a GP marginal likelihood, a kernel
hyperparameter fit, nonsmooth cases) against solvers and settings, recording success, iterations, evaluations, time and
failure reason, and fail CI on a regression. The Rust solvers are then written to pass the matrix, not only the unit tests.

Robustness features to specify in the Rust solvers, each testable on the matrix:
- strong-Wolfe line search with safeguards, a reported reason on failure, and a bracketing fallback;
- restart from steepest descent when the curvature pairs are bad; one automatic retry before reporting `failed`;
- scaling and diagonal preconditioning (from `hvp` or a diagonal estimate), because a badly scaled problem is the commonest
  cause of a stalled L-BFGS;
- detection of nonsmoothness (the line search failing with a tiny step and a large gradient change) and a clear message that
  names the cause, with the smoothing or an OWL-QN or proximal alternative suggested by `solve`;
- the same stopping rules everywhere (`Tol`, patience, divergence detection), written once;
- gradient checks (finite-difference) available as a debug option on every `Problem`.

### 6.4 Where the differentiation enters (your question)

- `hvp` by forward-over-reverse gives Newton-CG and trust-region without forming a Hessian.
- Gauss-Newton and Levenberg-Marquardt come from `jvp` and `vjp` of the residual.
- Natural-gradient steps use Fisher-vector products, from `expfam` for families and from AD for general models.
- Implicit differentiation (`custom_vjp` and the implicit-function rule that exists) gives hypergradients: derivatives of a
  validation loss through an inner solve, which is how kernel and regularisation hyperparameters can be optimised by
  gradient instead of by grids.
- A GP marginal likelihood is differentiated through `cholesky`, `solve` and `logdet` primitives, with the structured
  matrix types keeping that cheap.

### 6.5 CRFs and other log-linear models

A conditional random field is a log-linear model over a structure: its negative log-likelihood is the log partition (forward
algorithm or belief propagation, from `inference/exact`) minus the feature score, and its gradient is the difference between
empirical and expected feature counts. That is a `Gradient` problem; with an L1 penalty it is an OWL-QN problem; with
minibatches it is `Stochastic`. So a CRF is a recipe (`recipes/supervised/crf`): a structure from `pgm`, features, a solver
slot. The same `LogLinear` family covers maximum entropy models, softmax regression and Poisson regression, which are today
separate in `linear`. The point of writing the CRF early is that it exercises inference, differentiation and the L1 solver
at once.

### 6.6 Parameters, centralised

One `ParamSet` (a named, shaped, constrained pytree): flatten to a vector and back, constraint transforms
(log, softplus, logit, simplex, Cholesky factor), priors attached, and a `ParamSpec` that the `space` crate can turn into a
hyperparameter search space. It is the single container for GP kernel parameters, guide parameters, neural-network weights,
EP hyperparameter grids and estimator `get_params`. The TypeScript has the `VectorParams` and `pytree` pieces; the work is
to use them everywhere and remove the local flatten code.

## 7. The sklearn layer: copy the structure, be less clever

- Take scikit-learn's **surface** where an equivalent exists: `fit`, `predict`, `predict_proba`, `transform`,
  `score`, `get_params`, `set_params`, `clone`, `Pipeline`, `ColumnTransformer`-style composition, the splitter and scorer
  interfaces, the names of hyperparameters and of solver options (`solver="lbfgs" | "newton-cg" | "liblinear" | "saga"`,
  `penalty`, `C`, `alpha`, `max_iter`, `tol`, `random_state` becomes `key`). Users know them, and the Python oracle already
  generates goldens against scikit-learn.
- Keep the library's own principle underneath: the model is an objective and the solver is a slot. scikit-learn's `solver`
  argument is exactly that slot, so the sklearn names are the slot's option names.
- Linear models offer direct and iterative solvers as slot options (Cholesky, QR, SVD, `lsqr`, conjugate gradient, L-BFGS,
  Newton-CG, OWL-QN, coordinate descent, SAG and SAGA), and `solver: auto` chooses by size, conditioning and penalty as
  scikit-learn does. The exact solvers are the default for small problems because they are exact and fast.
- An `estimator_laws!` conformance suite, the equivalent of scikit-learn's `check_estimator`: parameters round trip, `fit`
  is deterministic for a key, `clone` is independent, shapes and error messages, sample-weight invariance where claimed,
  refit and warm start, and `describe()` returns its views.
- Where the library already goes beyond scikit-learn (sessions with tapes, solver slots, truth-carrying datasets), keep it,
  but the common surface should look familiar.

## 8. Hot paths and golden paths

### 8.1 Kernels, in the order the usage counts suggest

| kernel                                                                                       | used by                                        | design                                                                                                                                      |
| -------------------------------------------------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| elementwise arithmetic, `exp`, `log`, `log1p`, `expm1`, `sigmoid`, `softplus`, `erf`, `tanh` | everything                                     | SIMD vector math, one definition (section 9), in-place forms, fused chains for the common `exp(a - b)` and softmax shapes                   |
| reductions: sum, dot, norms, mean, variance, logsumexp, argmax                               | everything                                     | fixed-order blocked accumulation with a fixed virtual lane count, so results do not depend on SIMD width                                    |
| `axpy`, `gemv`, `gemm`, `syrk`                                                               | solvers, GP, nn, kernels                       | blocked and packed; split by rows and columns, never along the inner dimension; small-size paths for dimensions under about 16              |
| Cholesky, LU, QR, triangular solve, `eigh`, SVD                                              | GP, linear models, EP, Kalman, PCA             | blocked, deterministic; structured variants (4.3); small-matrix unrolled versions                                                           |
| tilted-moment quadrature                                                                     | EP, VMP, `ep-grid`                             | **batch API across rows** (plates): vectorise across the n rows and the nodes together, one window search per batch with a shared fast path |
| RNG block generation, normal and uniform draws                                               | NUTS, VI, SMC, bagging, dropout                | SIMD Philox, ziggurat or deterministic Box-Muller on vector math                                                                            |
| sort, argsort, histogram, quantile                                                           | stats, trees, metrics                          | radix and merge sorts with stable order; histograms with preallocated bins                                                                  |
| pairwise distance and Gram matrices                                                          | kernels, cluster, manifold, SVM                | `gemm`-based squared distance with norms; blocked; symmetric half                                                                           |
| gather, scatter, segment sum                                                                 | graphs, embeddings, plates                     | bounds-checked once per call                                                                                                                |
| FFT and convolution                                                                          | signal, ESS and autocorrelation, GP on grids   | one planner, power-of-two and mixed radix, real transforms                                                                                  |
| sparse matvec and solves                                                                     | graphs, large GPs, penalties                   | CSR, banded, Toeplitz                                                                                                                       |
| tree split search                                                                            | trees, forests, boosting                       | histogram-based, column-major, bit-packed binning, no per-split allocation                                                                  |
| SMO                                                                                          | SVM                                            | LRU kernel-row cache, second-order working-set selection, shrinking, SIMD kernel rows                                                       |
| k-nearest neighbours                                                                         | information estimators, manifold, anomaly, kNN | kd-tree and ball tree, batched queries                                                                                                      |
| graph search                                                                                 | search, planning                               | arena nodes, indexed priority queue                                                                                                         |

### 8.2 Golden paths: the workloads that decide the design

The kernels above are judged by these end-to-end workloads, run in CI against the TypeScript baseline and against their own
history. Each has a target the first time we measure it (to be set from the TypeScript timings, which are not collected for
most of them yet; this is a to-do).
1. GP regression with an RBF plus periodic kernel, n = 1,000 to 5,000, L-BFGS on the marginal likelihood.
2. Logistic regression with EP on a plate, 1e4 to 1e5 rows.
3. A hierarchical model with NUTS, dimension 50, four chains.
4. Mean-field and full-rank SVI with Adam, dimension 1,000, 1e4 steps.
5. A small MLP and a small convolutional network, a few thousand steps.
6. A random forest, 1e5 rows by 50 columns, 100 trees.
7. An RBF SVM with SMO on 1e4 samples.
8. An `ep-grid` run over 1,000 grid nodes (the batch-of-runs case).
9. k-means and a Gaussian mixture on 1e5 rows.
10. FFT-based filtering and spectral estimates on 1e6 samples.
11. An ODE solve (adaptive Runge-Kutta, and an implicit method with a Newton step) with sensitivities.
12. A CRF with OWL-QN on a chain of 1e4 positions.

A **profile of these in the TypeScript library** would give the first real hot-path list; it has not been done.

## 9. Determinism, SIMD and parallelism

### 9.1 Determinism rules

- **One maths library.** Transcendentals come from our own vector kernels (polynomial and rational approximations with
  range reduction), with a scalar entry that calls the same code with one lane. No `std` `f64::exp` in the numerical crates,
  because native and WebAssembly differ.
- **No fused multiply-add by accident.** Rust does not fuse on its own; use explicit `mul_add` or none. WebAssembly's baseline
  has no FMA, so for bit-identity across hosts the default policy is **no FMA**, and a `fast-fma` build feature trades
  cross-platform identity for speed on native. (Decision for you, section 13.)
- **Fixed reduction order.** Reductions use a fixed number of virtual lanes (8) and a fixed tree for combining them,
  independent of hardware vector width and of the thread count.
- **Parallel splits never cut a reduction.** Matrix products split along rows and columns, not the inner dimension; sums
  across tasks combine in task order. The same input gives the same bits on 1 or 16 threads.
- **Randomness by key.** A task's key is `fold_in(key, task_id)`, never a shared generator; each sampler documents the words
  it consumes.

### 9.2 SIMD

A portable abstraction (`std::simd` when stable, or a crate such as `wide` or `pulp`) for elementwise and reduction kernels,
with runtime dispatch on native (AVX2, AVX-512, NEON) and `simd128` on WebAssembly, all producing the same bits by 9.1. The
scalar fallback is the reference. SIMD matters most for elementwise math, the quadrature integrands and RNG blocks; for large
`gemm` a tuned inner kernel is needed, and a native-only optional route (Accelerate, OpenBLAS) can be offered as a non-
deterministic fast path, clearly labelled.

### 9.3 Parallelism

Three levels, in this order of preference:
1. **Task parallelism** over independent units: chains, restarts, trees of a forest, cross-validation folds, `ep-grid` nodes,
   particles, hyperparameter trials. Best scaling, simplest determinism.
2. **Data parallelism** inside a kernel: `gemm`, pairwise distances, histograms, tree-node histograms, large reductions with
   the fixed-order rule.
3. **SIMD** within a core.

An `Executor` trait (serial, `rayon`, a worker pool for WebAssembly) is passed to anything parallel, with a **parallel
budget**: the outer level owns the threads and the inner levels run serially, so nested parallelism does not oversubscribe.
Small inputs run serially (thresholds measured per kernel). WebAssembly defaults to one thread in a worker (shared memory
needs cross-origin isolation headers that GitHub Pages cannot set). Python releases the GIL during runs. Cancellation is a
token checked between steps.

## 10. The connections between the parts (dependencies by use case)

What each use case stands on, so a design decision in a kernel can be checked against everyone who uses it:

| use case                        | stands on                                                                                                                                             |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| neural networks                 | `Tensor` ops with broadcasting, batched matmul and convolution, reverse-mode AD, Adam and SGD with schedules, RNG (init, dropout), `ParamSet`, losses |
| Gaussian processes              | kernels and Gram matrices, Cholesky with structured types, `logdet`, AD through them, L-BFGS or Newton on hyperparameters, RNG                        |
| expectation propagation         | `expfam` algebra, small fixed matrices, tilted-moment quadrature (batched), special functions, damping and restarts, the factor graph                 |
| NUTS and other MCMC             | `LogDensity` with gradient (AD or hand), leapfrog (`axpy`), RNG, mass-matrix adaptation (small linear algebra), FFT for ESS                           |
| VI and SVI                      | AD, Adam and clipping, RNG, `expfam` (natural gradients), guides as `ParamSet`s, quadrature for small models                                          |
| SMC, ABC, importance            | RNG, resampling, `LogDensity`, `parallel` tasks, evidence estimators                                                                                  |
| SVM and SMO                     | kernel rows (SIMD), an LRU cache, QP structure, the `Problem` for the dual                                                                            |
| trees, forests, boosting        | sort and histogram, column-major data, RNG for bagging and feature sampling, task parallelism, loss gradients                                         |
| linear and GLM models           | `lstsq`, Cholesky, QR, `Problem` with L-BFGS, Newton-CG, OWL-QN, coordinate descent, families and links                                               |
| clustering, mixtures, manifolds | pairwise distances, `eigh` or SVD, `kd-tree`, EM as a stepper, RNG                                                                                    |
| information theory              | histograms, k-nearest neighbours, entropy estimators, coding tables, finite-field arithmetic                                                          |
| signal and time series          | FFT, convolution, filters, state-space and Kalman (Gaussian algebra), ODE solvers                                                                     |
| dynamics and ODE and PDE        | adaptive Runge-Kutta, implicit solvers (LU, Newton with `jacfwd`), sparse solves, sensitivities by AD                                                 |
| agents and RL                   | small networks with AD, RNG, environment step loops (not numeric-heavy: the hot path is simulation), replay buffers                                   |
| search and logic                | graph structures, priority queues, arena allocation, SAT and constraint solving (not numeric)                                                         |
| datasets and metrics            | RNG, generators with truth, sorting and counting, resampling                                                                                          |

The numerical core is consumed by every row; the inference and optimisation crates by about half; the recipes by one each.
Anything in the first two lists is worth a lot of design time; anything in the recipes is not.

## 11. Testing, which is your main reason

> **Revised:** fixtures and a conformance corpus are not part of the design (owner, 2026-11-14). Tests are property tests,
> in-process comparison with NumPy, SciPy, PyTorch and scikit-learn through the Python bindings, and the TypeScript library
> where it is a useful reference. The law suites below stay.
- **Per crate, fast.** `cargo nextest` runs unit tests, doc tests and property tests (`proptest`) in parallel in seconds for
  the numerical crates. The TypeScript slow tests were slow because of repeated quadrature and reference grids; in Rust those
  run an order of magnitude faster and can share a cached reference.
- **Law suites**, written once and applied to every implementer: `primitive_laws!` (finite-difference jvp and vjp, consistency,
  no input mutation), `distribution_laws!`, `algorithm_laws!` (resume, fork, determinism, probe purity: the trace review's
  harness), `solver_matrix` (section 6.3), `estimator_laws!` (section 7), `family_laws!` (natural and mean parameters
  round trip, product, quotient, KL).
- **The conformance corpus.** Before porting, record TypeScript inputs and outputs for every public function and every
  `@example` as JSON. The Rust and every host must reproduce it with the tiered tolerances. The oracle fixtures and the EP and
  VI digests are already part of this. It is the way to know the port is right without reading 777k lines twice.
- **Cross-host tests.** The same corpus runs in native Rust, in Python and in Node over WebAssembly. A failure in one host is
  a binding bug.
- **Bit-identity tests** across thread counts, SIMD widths (including a forced scalar run) and, once the deterministic maths
  is in, across native and WebAssembly. This replaces the arm64 against x64 tolerance workarounds.
- **Benchmarks** with `criterion` per kernel and for the golden paths, tracked over time.

## 12. Structural changes to make in the TypeScript now (so the port is a translation, not a redesign)

Ordered by value and by how little they depend on each other. Each is a change to the TypeScript library, behaviour-
preserving unless it is a bug fix.

| #   | change                                                                                                                                                                                                                               | why it helps the port                                                                   | size                               |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------- | ---------------------------------- |
| P1  | **Record the conformance corpus**: inputs and outputs of every public function and example, as JSON                                                                                                                                  | defines "correct" in a language-neutral way; makes every later step checkable           | medium, mostly mechanical (script) |
| P2  | **Finish the review fixes** (distributions and bijectors 33, trace and space 12, remaining autodiff and tensor items)                                                                                                                | the port must not copy bugs                                                             | medium                             |
| P3  | **Normalise names**: 13 spellings of the iteration budget, `seed` or `key`, `optimiser`, `clipNorm`, count-of-draws names, one `Status`, one `Evidence` shape                                                                        | a codemod; the Rust config structs then have one spelling                               | medium, mechanical                 |
| P4  | **`Stepper` split**: iterative numerics and optimisers become pure state machines; tracing is a wrapper (3.3)                                                                                                                        | cuts `numerics` and `optim` away from `trace`; defines the Rust trait                   | large                              |
| P5  | **One vector and matrix type story**: `Vector`/`Matrix` views as the type algorithm code uses, one set of row and column helpers, remove 5 matrix records, 50 `vec` makers, 23 `rowsOf`                                              | the 44 percent raw-array use gets a proper home; the Rust `Matrix` has callers to match | large                              |
| P6  | **De-duplicate to one owner each**: dense solve and inverse (25), tilted-moment quadrature (4), Gaussian algebra (5), EP (4), line search (4), optimiser loops (19), sigmoid and softplus (38), quantile, median, rank, binning, ACF | every duplicate removed is a thing not ported twice                                     | large, but incremental             |
| P7  | **`expfam` as one module** with the family trait and message algebra (5.3)                                                                                                                                                           | the single most reused probabilistic abstraction                                        | medium                             |
| P8  | **`Problem` capabilities and solver negotiation**, `ParamSet` everywhere, `solve(problem)` with `auto`                                                                                                                               | defines the optimisation traits; removes local flatten code                             | medium                             |
| P9  | **The solver matrix** (6.3) and the robustness features it finds missing                                                                                                                                                             | decides whether the existing solvers are good enough to port as they are                | medium                             |
| P10 | **Distribution contract**: one trait, log-space tails, `distribution_laws`, edge-case table                                                                                                                                          | the first law suite; fixes what the review found                                        | medium                             |
| P11 | **Estimator surface and `estimator_laws`** (section 7), aligned with scikit-learn names                                                                                                                                              | gives the recipes one shape                                                             | medium                             |
| P12 | **Document the RNG consumption order** of every sampler and pin it with tests                                                                                                                                                        | the Rust must match it exactly while both exist                                         | small                              |
| P13 | **Delete the unused**: `defineTrainer`, `defineAgentMethod`, `sweepMethod`, the legacy status forms, the abandoned copies                                                                                                            | nothing to port                                                                         | small                              |
| P14 | **Make the API surface machine-readable** (signatures, boundary types, knobs) beyond `api-surface.txt`                                                                                                                               | prepares the registry that generates the bindings                                       | small to medium                    |
| P15 | **Profile the golden paths** in the TypeScript and write the first targets                                                                                                                                                           | the real hot-path list; sets the performance bar                                        | small                              |

The first four to do are P1, P15, P12 and P13: they are cheap, they change no behaviour, and they give measurement. P4 and P5
are the two large structural refactors and the ones that change the most code; they are where the plan pays off or fails,
so they come with a pilot on one domain each (a root finder and one solver for P4; `linalg` and `kernels` for P5) before they
are applied everywhere.

## 13. Decisions I need from you

1. **Packages** (3.2): the eight bundles and their dependency order, or a different split?
2. **Three sizes of linear algebra** (4.2): `Small` (const generics) plus `Vector`/`Matrix` plus `Tensor`, or only the last two?
3. **Generic over the scalar** only at the bottom (4.5), or everywhere (more flexible, bigger binaries)?
4. **FMA policy** (9.1): no FMA by default for cross-host identical bits, with a fast native feature, or FMA where it helps?
5. **WebAssembly threads**: single-threaded worker by default (my recommendation), or require cross-origin isolation?
6. **Stepper split** (3.3 and P4): do it in TypeScript first, or define it in Rust and port the optimisers into it directly?
7. **Scikit-learn alignment** (7): follow its names and conventions wherever an equivalent exists?
8. **Solver matrix first** (6.3 and P9) before porting any solver?
9. **Order**: TypeScript preparation (section 12) then Rust, or start the Rust foundation crates in parallel with the
   preparation (the base crates have the fixtures already)?
10. **Which of these `poc/` choices to keep or drop** (its no-std WebAssembly bump allocator, the handle-based C ABI, its own
    math). I have not evaluated them.

## 14. Phases and gates

(Phase names assume the layers of 3.1, which are a hypothesis. Add a phase **R-1: derive the structure** (section 16) before
R1; its output is the capability table and the dependency graph. The phases then follow that graph.)


| phase | work                                                                                                                       | gate                                                                                                        |
| ----- | -------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| R0    | TypeScript preparation: P1, P15, P12, P13, then P2, P3; the solver matrix (P9)                                             | corpus recorded; targets set; review fixes merged; naming codemod done                                      |
| R1    | Rust base: `core`, `tensor` (types, kernels, fast paths), `rand`, `special`, vector math                                   | the corpus for these domains passes in native, Python and Node; bit-identity across threads and SIMD widths |
| R2    | `linalg` (structured types), `quad`, `roots`, `fourier`, `interp`; the `ad` crate with the primitive laws                  | linear algebra and AD corpora pass; GP-like golden path measured                                            |
| R3    | `space`, `trace` with `Stepper`; `dist`, `expfam`, `gauss`; `opt` with `Problem` and the solver matrix                     | distribution laws and the solver matrix pass; EP and VI digests reproducible from Rust for the atoms        |
| R4    | Inference: `infer-core`, `model`, `density`, `posterior`, then NUTS, EP and SVI side by side                               | the three share one driver; digests and validation campaigns pass                                           |
| R5    | `data`, `datasets`, records; `estimator`; first recipes: linear and GLM, GP, SVM with SMO, k-means, trees and forests, CRF | `estimator_laws` pass; scikit-learn goldens pass; golden paths 1, 6, 7, 9, 12 measured                      |
| R6    | `nn` layers and training; `signal`, `dynamics`, `stochastic`, `timeseries`                                                 | MLP and convolution golden paths; ODE sensitivities                                                         |
| R7    | Agents, search, logic, text, vision, as wanted                                                                             | per domain                                                                                                  |

Parallel work is possible after R1: the inference and the recipes teams depend on the base, not on each other. The critical
path is `tensor`, `ad`, the `Stepper` split and `opt`: those four decide the shape of everything above them.

Effort (guess, to be replaced after R0 and R1): R0 is the largest piece of cleaning and is useful whether or not the port
goes ahead; R1 to R3 are the design-heavy foundation; R4 and R5 are the largest in volume; R6 and R7 are the long tail.

## 15. Risks

| risk                                                               | mitigation                                                                                                  |
| ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| The tensor and AD design is wrong and everything stands on it      | pilot on two real workloads (GP, EP plate) before applying it widely; keep the `Value` boundary replaceable |
| Two codebases drift for a long time                                | the corpus and digests as shared tests; retire a TypeScript module when its Rust version passes             |
| Determinism costs speed (no FMA, fixed lanes)                      | measure the cost on the golden paths; the `fast` feature is the escape hatch                                |
| Generic and dynamic dispatch overhead on tiny problems             | the `Small` types and tape-free paths for the hot small cases                                               |
| The solver matrix shows the existing solvers are weaker than hoped | then the port is a chance to fix them; this is why the matrix comes first                                   |
| WebAssembly size and no threads                                    | per-package modules; single-threaded worker; measure early                                                  |
| Scope: 777k lines                                                  | P3 domains may never move; each phase ships something usable                                                |
| Compile times on the laptop                                        | crates per domain, `cargo check`, caching, a fast linker, one heavy build at a time                         |

## 16. Method: deriving the structure instead of inheriting it

The old layout grew by application area (a folder for SVMs, one for trees, one for time series). The question for a Rust
core is different: **which capabilities exist, who needs them, and what must be below what.** The method, in order:
1. **Inventory the capabilities from the requirements, not from the folders.** One list of things the library must be able to
   do (section 17 starts it), each as a verb plus an object: "factorise a symmetric matrix", "draw from a gamma", "differentiate
   a function twice", "minimise a smooth function with an L1 penalty", "compute the tilted moments of a likelihood",
   "split a node by histogram". Merge the old domains' contents into this list and mark where several old files did the same
   thing (the redundancy audit's findings). The list will show capabilities that have no folder today.
2. **For each capability record four facts:** its inputs and outputs (the data types that cross), whether it is a
   _kernel_ (a pure computation), a _state machine_ (iterates; a `Stepper`), a _structure_ (a data type with operations), or
   a _composition_ (built from others); its hot-path status (golden paths, usage counts); and its determinism needs.
3. **Build the dependency graph between capabilities** (not between files): an edge when one needs the other. Then find the
   strongly connected parts. Anything that appears in a cycle is really one capability or has a missing abstraction
   (`numerics` needing `trace` was such a case: the missing abstraction was `Stepper`).
4. **Cut by stability and by change.** Things that change together and are used by the same callers stay together; things
   that many others depend on and that rarely change go low (arrays, scalar functions, linear operators); things with
   one user go with that user. A crate boundary is justified by one of: a different dependency weight (someone wants it
   without the rest), a different hot path or build profile (SIMD kernels), a different determinism contract, or a
   compile-time unit worth isolating. Otherwise it is a module.
5. **Group by capability families, not by application.** A first cut of the families (still a hypothesis):

   | family                     | what it is                                                                          |
   | -------------------------- | ----------------------------------------------------------------------------------- |
   | arrays                     | dtypes, storage, views, elementwise and reduction kernels, gather, sort             |
   | functions                  | scalar special functions with derivatives, vector math                              |
   | linear operators           | dense, structured, sparse operators; factorisations; solves; logdet                 |
   | transforms and integrals   | quadrature, FFT, interpolation, ODE and PDE steppers, root finding                  |
   | differentiation            | values and tapes, primitives and their rules, jvp, vjp, hvp, implicit rules         |
   | randomness                 | keys, generators, samplers, sequences, resampling                                   |
   | parameters and spaces      | parameter containers, constraints, hyperparameter spaces                            |
   | probability objects        | distributions, exponential families, bijectors, conjugacy, Gaussian algebra         |
   | objectives and solvers     | problem capabilities, optimisers, constraint and QP solvers, line search, stopping  |
   | stateful runs              | `Stepper`, runs, tapes, resume and fork, records and the contracts that cross hosts |
   | models and inference       | model IR and views, MCMC, message passing, variational, population, exact, planner  |
   | statistical learning parts | losses, kernels, splits, impurity, linkage, metrics, estimator traits               |
   | discrete structure         | graphs, trees, heaps, search, constraints, logic, finite fields and coding          |
   | applications               | the named methods and systems that compose the families above                       |

   Whether "applications" are crates, a folder, or just configurations in a registry is **open**: you suggested "recipes"; if
   recipes define no numerics, they could be data and examples and need no crates at all.
6. **Validate by dry runs.** Take each use case of section 10 and each golden path of 8.2, list the capabilities it uses, and
   check that (a) each capability has exactly one owner, (b) the use case needs nothing that sits above it, (c) no capability
   is needed by something that cannot depend on it. Any failure is a layout bug found on paper.
7. **Name by what a thing is.** Folder and crate names come last, after the families settle, and are reviewed once for
   consistency.

What would change my answer: if step 1 shows that a "learner" is mostly a loss, a solver and a data structure assembled, the
application layer is thin and the crates are the families; if it shows large algorithm-specific kernels (SMO, tree building,
CRF inference), those become their own capability crates with the application only choosing parameters.

Output of this step: a one-page capability table (capability, kind, inputs and outputs, dependencies, hot path, owner), and a
dependency graph drawn from it. It can be made by a read-only pass over the TypeScript (the import graph and the audit are
the raw material), and it should be reviewed by you before any crate exists.

## 17. A starting inventory of requirements (to be extended, not a scope)

Taken from your message, the library's current contents and gaps I can see. Items in **bold** were not in your list.
- Arrays and numerics: tensors and their operators, dtypes (f64, f32, i32, bool, complex), broadcasting, reductions, sorting,
  linear algebra and its structured forms, sparse, special functions, quadrature, root finding, interpolation and splines,
  FFT and convolution, distances and kernels, **number-theoretic and finite-field arithmetic (coding)**.
- Differentiation: reverse and forward mode, higher order, implicit differentiation, checkpointing, batching,
  **sensitivities of ODE solves and of fixed points**.
- Randomness: keys, generators, samplers, sequences, resampling, **quasi-random and low-discrepancy sets, random matrices**.
- Probability: distributions, exponential families and natural parameters, bijectors, conjugacy, Gaussian algebra,
  **copulas, mixtures and truncation as combinators, point-process and random-measure families**.
- Inference: NUTS and other MCMC, expectation propagation and message passing, variational and stochastic variational, SMC,
  ABC, Laplace, EM, exact methods, **evidence estimation, calibration and diagnostics, amortised inference**.
- Optimisation: smooth (gradient, quasi-Newton, Newton-type), composite and sparse (OWL-QN, proximal), constrained
  (QP, LP, SMO, conic), stochastic (Adam and friends), derivative-free and global, **multi-objective, integer and assignment
  problems**, hyperparameter and kernel-parameter optimisation.
- Learning: linear and generalised linear models, GAMs, kernel methods and SVMs, trees and forests and boosting, nearest
  neighbours, clustering, mixtures, decompositions, manifold methods, covariance estimation, survival, time series,
  conditional random fields and structured prediction, **online and streaming learners, active and federated learning**.
- Neural networks: layers, attention, convolution, recurrence, training, **sparse and structured networks, Kolmogorov-Arnold
  networks, neural ODEs and operators, Bayesian networks of weights**.
- Decision-making: agents, environments, reinforcement learning, **bandits, planning, game solving**, search, constraint
  satisfaction, logic and production systems.
- Signal, systems and information: filters, wavelets, spectral estimation, state space, Kalman, dynamics and control,
  stochastic processes, **information theory (entropy, mutual information, rate-distortion), coding, compression, sketches**.
- Cross-cutting machinery: runs and tapes (resume, fork, seek), records and contracts shared between hosts, hyperparameter
  spaces, **serialisation of models, states and runs (a stable format with versioning)**, **error and status model**,
  **cancellation and time budgets**, **memory budgets and workspaces**, **determinism and RNG-compatibility versioning**,
  **interop (DLPack, Arrow, NumPy, typed arrays)**, **parallel execution policy**, **a hardware-backend abstraction so a GPU
  backend can be added later**.
- Data and evaluation: datasets with truth, splitters and resampling, losses, metrics, statistical tests and effect sizes,
  **fairness and explanation methods that need model gradients or counterfactual evaluation**.

Gaps to find in step 1 of section 16: anything that appears in the TypeScript but is not on this list (the symbolic algebra,
text and vision, for example, which have not been classified), and anything you want that the library does not yet have.

## 18. Propagation: one structure under differentiation, message passing, MCMC, VI and dynamic programming

> **Superseded in part (2026-11-14, see `CORE-v2.md`).** The owner did not mean one master engine. The table in 18.2 is kept
> as background on what methods share in kind. The `Pass`, graph IR and single-engine design (18.4 to 18.7) is withdrawn:
> engines are specific to a paradigm (EP, VI, MCMC, gradient-based, analytic, neural training), with a shared vocabulary only.

(Added after your idea that `trace` could be generalised. It is a design idea to test, not a decision. It also does not
assume any folder layout.)

### 18.1 Your observation, checked against the code

You are right that the same machinery is written many times. Today there are at least six separate implementations of
"visit the nodes of a graph in some order, pass a value along each edge, and keep the intermediate results":

| where                                           | what it propagates                                                                                             |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `autodiff/graph.ts`, `reverse.ts`, `forward.ts` | tangents forward and adjoints backward over the operation graph                                                |
| `message-passing/engine/*`                      | EP, VMP, BP messages over a factor graph, with schedules, cavities, projections, restarts                      |
| `pgm/inference/*`                               | belief propagation, junction tree, elimination, chain, Gaussian BP, **its own EP**, variational, graph-cut MAP |
| `pgm/structured/*`                              | CRF forward-backward and graph oracles, decoding, structured SVM                                               |
| `dynamics/filtering/*`                          | Kalman, particle, change-point, hazards (forward filters and backward smoothers)                               |
| `probprog/*`                                    | five separate compilations of one model into the form each method wants; MCMC sweeps; SVI gradient flow        |

Dynamic programming in `rl`, `search` and `logic` (Bellman backups, alpha-beta, constraint propagation) is the same kind of
thing again.

### 18.2 What is the same, precisely

Each of these is a computation over a **graph** in which **messages** carry values in some **algebra** along edges, under a
**schedule**, with **projections** between representations, and every visit produces **intermediate data** that someone may
want to observe. The known identities that make the claim more than an analogy:

| method                                              | graph                                        | algebra (what a message is)                        | schedule                            | projection                     |
| --------------------------------------------------- | -------------------------------------------- | -------------------------------------------------- | ----------------------------------- | ------------------------------ |
| forward-mode AD                                     | operation DAG                                | tangent (a Jacobian-vector product)                | topological, forward                | none                           |
| reverse-mode AD                                     | operation DAG                                | adjoint (a vector-Jacobian product)                | reverse topological                 | none                           |
| forward-backward, inside-outside                    | chain, tree, grammar                         | sum-product, log-sum-product                       | forward then backward               | none                           |
| Viterbi, MAP, shortest path                         | chain, tree, DAG                             | max-product, tropical (max, +)                     | forward, then traceback             | none                           |
| Kalman filter and smoother                          | chain                                        | Gaussian (canonical or moment form)                | forward then backward               | none (exact)                   |
| junction tree                                       | tree of cliques                              | sum-product on clique potentials                   | upward then downward                | marginalise clique to variable |
| loopy BP                                            | cyclic factor graph                          | sum-product                                        | flooding, damped, residual-priority | none (approximate by schedule) |
| EP                                                  | factor graph                                 | exponential-family messages                        | sweeps with cavities                | moment matching to the family  |
| VMP, mean-field                                     | factor graph                                 | expected natural parameters                        | sweeps                              | KL(q, p) projection            |
| Gibbs sampling                                      | Markov blanket graph                         | a sample from a conditional                        | sweep over nodes or blocks          | none                           |
| HMC, NUTS                                           | log joint over the graph                     | gradient of the log joint (so reverse AD)          | leapfrog in time                    | none                           |
| SVI, ELBO                                           | model and guide graphs                       | a sampled value and its score or pathwise gradient | forward pass, then backward         | guide family                   |
| value iteration, Bellman                            | state graph                                  | (max, +) or expectation over transitions           | sweeps                              | function approximation         |
| alpha-beta, A*, search                              | implicit graph                               | bounds, costs                                      | priority order, pruning             | none                           |
| soft decision tree, hierarchical mixture of experts | tree                                         | path probability (product of gates)                | root to leaves, leaves to root      | none                           |
| influence diagram, decision network                 | factor graph with decision and utility nodes | (sum, max, product) mixed                          | elimination order                   | none                           |

Three of these identities do real work:
- **Reverse-mode AD is message passing** in the algebra of Jacobian products. The differentiation engine and the BP engine
  are the same engine with different algebras.
- **Marginals are the gradient of the log partition function** with respect to the log potentials. So a forward-only
  `log Z` pass differentiated by the reverse engine gives the full inside-outside or forward-backward result, and the gradient
  of a CRF likelihood (expected features) falls out. Each can check the other: the explicit backward pass and the AD of the
  forward pass must agree, which is a strong test.
- **Semirings** (sum-product, max-product, tropical, expectation, log, counting) are one parameter of a generic engine. This
  is the generalised distributive law, and it covers HMMs, trees, grammars and CRFs with one implementation.

### 18.3 Three things are called "trace"

The word does three jobs, and keeping them apart is most of the answer:
1. **Capture** (a verb): run a function and record what it did into a graph. JAX and our AD "tracer" mean this; Pyro's
   model trace is the same idea (sites with values and log-probs). Output: a graph.
2. **Evaluation by schedule**: walk the graph, passing messages. This is the forward and backward passes, BP sweeps, an
   MCMC sweep. Output: values on nodes and edges.
3. **Record** (a noun): the append-only tape of what happened during a run, with a schema, a policy, probes, resume, fork and
   seek. This is the current `lib/trace`.

`lib/trace` is (3), and it is already generic: it does not care what produced the events. What is repeated is (1) and (2):
five compile paths and six schedulers. So the generalisation is not "a bigger trace"; it is a shared layer **under** the
tape: a graph IR with capture, and an engine that evaluates it. The tape stays what it is and observes any engine.
Because of that, `trace` is perhaps best renamed (`tape` or `record`) and the word "trace" kept for capture, but the
rename can wait.

### 18.4 The decomposition

Five parts, each replaceable, plus the tape:

| part           | what it is                                                                                                                                                                 | examples                                                                                                 |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| **Graph**      | nodes, edges or hyperedges (factors), with a node kind and shape; may be a DAG, a tree, cyclic, or implicit (generated on demand); may be nested (a node contains a graph) | operation DAG, factor graph, junction tree, chain, state graph, search space                             |
| **Algebra**    | what a message is, how messages combine and marginalise: a semiring, a tangent or adjoint space, or an approximation family                                                | sum-product, max-product, tropical, expectation, Jacobian products, Gaussian, exponential family         |
| **Schedule**   | the order and direction of visits, and when to stop                                                                                                                        | topological, reverse, forward-backward, flooding, damped, residual-priority, Gibbs sweep, priority queue |
| **Projection** | maps between representations: exact to family (moment matching, KL), cluster to variable (marginalise), structured to unstructured                                         | EP projection, VMP, clique-to-variable marginal, region graphs                                           |
| **Capture**    | building the graph: from a traced function, a model spec, a program, a decomposition (elimination order, junction tree construction)                                       | AD tracer, `ModelSpec` compile, triangulation                                                            |
| (the tape)     | observes any engine run: visits, messages, residuals, intermediate data                                                                                                    | `trace` today                                                                                            |

A sketch in Rust, only to show the shape:

```rust
trait Algebra {                       // what a message is
    type Msg: Clone;
    fn combine(&self, a: &Self::Msg, b: &Self::Msg) -> Self::Msg;          // product of incoming messages
    fn marginalise(&self, m: &Self::Msg, onto: &Scope) -> Self::Msg;       // sum, max, project out
    fn identity(&self) -> Self::Msg;
}
trait Schedule<G: Graph> {            // which message next, and when to stop
    fn next(&mut self, g: &G, st: &PassState) -> Option<Visit>;            // a node, an edge, a factor, a block
}
trait Projection<A: Algebra> { fn project(&self, m: &A::Msg) -> A::Msg; }  // identity for exact methods

struct Pass<G, A, S, P> { graph: G, algebra: A, schedule: S, projection: P }
impl<..> Stepper for Pass<..> { /* one visit per step; state = messages; probes = marginals, residuals */ }
```

A pass is a `Stepper` (section 3.3), so the tape, resume, fork, the anytime budget and cancellation all apply to every method
without any method writing its own. The exact methods (junction tree, forward-backward, Kalman, backprop) are passes with a
fixed schedule and an exact algebra; the approximate ones (loopy BP, EP, VMP) differ in the schedule and in the projection.

### 18.5 What each use gets

- **Autodiff** becomes the pass over the capture graph with a tangent or adjoint algebra. `hvp`, `jacfwd` over `jacrev` and
  checkpointing are schedules. The tape of operations (L3) and the tape of events (L4) are no longer confused.
- **Message passing** keeps its algebra (exponential families), its projections and its schedules, but on the shared engine
  and graph IR. `pgm/inference`'s own EP disappears into it.
- **Exact inference** (junction tree, elimination, forward-backward, Viterbi, Kalman) is the same engine with an exact algebra
  and a tree schedule, with the decomposition as capture. "Exact where possible, project back out where not" is a
  planner decision on one structure, as you described: junction tree or loopy BP on the same graph, then the projection from
  clique marginals to variables.
- **MCMC** uses the same graph for its conditionals (Gibbs sweeps are a schedule with a sampling algebra) and for its log joint
  and gradient (HMC consumes the reverse pass). Its tape is the chain.
- **VI and SVI** are a forward pass (sample and evaluate) and a backward pass (gradient), with the guide as a projection.
  A new variational method adds an algebra or an estimator; it does not add a trace.
- **Dynamic programming** (Bellman, Viterbi, parsing, shortest path) is the same engine with a tropical or expectation algebra.
- **Decisions.** Influence diagrams and MDPs are factor graphs with (sum, max) mixed algebras. Soft decision trees and
  hierarchical mixtures of experts (your infinite-trees idea) are tree graphs with a path-probability algebra, so their
  inference and gradients come from the same engine. Learning a tree by recursive partitioning is a different thing (the
  graph itself grows by greedy search); it uses the engine to evaluate candidate structures, not to build them.
  Game-tree search is a schedule (priority and pruning) over an implicit graph.

### 18.6 Limits, so this is not oversold

- **Granularity differs.** The AD graph has fine-grained tensor operations (thousands to millions of nodes); a factor graph has
  coarse nodes with tensor messages (tens to thousands). The same abstraction should apply to both, with **nesting**: a factor
  node can contain an AD graph for its log potential. The engine must not pay per-node overhead on the fine graphs that
  the coarse ones can afford.
- **Fast paths are still needed.** A Kalman filter, a chain forward-backward, an HMC leapfrog loop and a Gaussian BP on a
  tree are far faster as dedicated kernels. The generic engine **recognises** these structures and dispatches to the
  specialised kernel (the planner's job), and the generic path is the reference the fast path is tested against.
- **Not everything is a pass.** Fixed-point methods with global restarts, learning that changes the graph, and nested
  methods (`ep-grid`, parallel tempering) are compositions of passes by an outer stepper.
- **Approximate methods are not functions of the forward pass.** EP and loopy BP have no clean AD story; differentiating
  through their fixed points needs the implicit rule (which exists).
- **Over-general engines get slow and hard to read.** The test is the paper dry run of section 16: express the table above in
  the five parts and check that nothing needs an escape hatch in more than a few cases.
- **The word.** "Pass", "propagation" and "flow" all fit part of it. "Trace" is overloaded. Candidates for the shared layer:
  _propagation_ (precise for BP, EP and AD, weaker for search), _flow_ (short, general, but collides with max-flow in the graph
  code), _graph program_ (the structure and its evaluation together). My pick for now is **graph program** for the IR and
  **pass** for one evaluation, with the tape keeping its job. Decide the name last.

### 18.7 What it changes in this plan

- `Stepper` (3.3) stays the base; `Pass` is the main family of steppers.
- The inference area (the inference review's tree) loses its separate engines: `mp`, the `pgm` inference, the Kalman and
  forward-backward code and the model compile paths become algebras, schedules, projections and captures over one graph IR.
  The review's `Model` views (log density, factor graph, conditionals, simulator, state space, enumerable) become **captures
  of the same graph** instead of five compilations.
- The `ad` crate is the same engine with the Jacobian algebras plus the tape of primitives and their rules.
- The structure of section 16 should be derived with this idea as a candidate: a family "graphs and passes" between the
  linear-operator and model families.

### 18.8 How to test the idea before building anything

1. A **paper dry run**: write each row of the table in 18.2 in the five-part form (graph, algebra, schedule, projection,
   capture), including the awkward ones: EP with restarts, junction tree construction, HMC, an SVI guide, alpha-beta.
2. A **read-only inventory of the six existing implementations** (18.1): what each owns that the others do not (cavities and
   restarts, elimination orders, damping, clique marginalisation, schedules), and what is plain duplication.
3. A **pilot in TypeScript** on four instances with one engine: reverse-mode AD, forward-backward on a chain, Kalman, and sum-
   product on a tree. If the same schedule and algebra code runs all four and the existing tests pass, the idea works; if
   the engine needs special cases for each, it does not.
4. The identities as tests: gradient of `log Z` equals the marginals; the explicit backward pass equals the AD of the forward
   pass; tropical gives Viterbi; Gaussian algebra on a chain gives the Kalman smoother.

### 18.9 Decisions for you

1. Is "the graph program, its algebra, schedule and projection, plus the tape" the right decomposition, or do you see the
   centre of it differently?
2. Should capture (building the graph) also be generalised, so that a model, a traced function and a decomposition all produce
   the same IR?
3. How far should decisions and search go in: influence diagrams and MDPs as passes (my recommendation), tree learning and game
   search only as clients of the engine?
4. Rename `trace` now or later? (Later.)
5. Run the paper dry run and the inventory (18.8, steps 1 and 2) next, read-only?

## 19. Observability: typed, defined once, and not publish-and-subscribe

> **Superseded in part (2026-11-14, see `CORE-v2.md` section 2).** The design is now: an observer is a value passed into an
> engine, with typed hooks (`on_init`, `on_step`, `on_event`, `on_done`); cadence is a wrapper (`Every(10, observer)`); the
> default observer captures the final state; controllers that can stop or steer a run are separate from observers. The typed
> schema and the consumer-requirement rule below stay; the snapshot-first machinery is optional, as one kind of observer.

(Added after your note on the tape. A design idea to test; it assumes no folder layout.)

### 19.1 What the current system does, and what you disliked

Today the contract names what a method can log by **string paths** (`training/loss`, `model/params/**`, `**/loss`), grouped into
channels (metrics, tensors by role, messages, frames, checkpoints). A caller subscribes with a `TracePolicy` or a `logs:`
list of paths and glob patterns, and what is not subscribed is not recorded. Parts of it are typed (a method's path union
checks `ctx.log` and `logs:` keys), but a `Pattern` is any string with a `*` in it, "the type does not check a pattern
against the contract's paths, the resolver does". Problems this causes, from the trace review and from use:
- paths are strings, so a typo or a rename is a runtime matter;
- a caller can turn off what the run itself needs (an early-stopping rule that reads the objective, a page that plots it);
- derived paths are treated as channels, so `logs: 'all'` or any subscription reaching a derived path that throws on the
  initial state aborts the session (review finding F2: seven estimators);
- every method declares its own names for the same ideas (the inference review found `objective`, `elbo`, `loss`, `energy`
  for what a page wants as "the objective");
- adding something to observe means editing the contract, the policy defaults, the page and the docs separately;
- a quiet default (nothing is recorded unless asked for) means the first question about a run is often unanswerable after the
  fact;
- the tape stops at a million events without saying so (F7).

You do not want an MQTT-like system where a consumer subscribes to named channels and otherwise gets nothing. I agree, and
the design below does not subscribe by name.

### 19.2 What should be observable

Everything that explains a run, in five kinds. The point of one list is that every method answers the same questions:

| kind                    | what                                                              | examples                                                                                                |
| ----------------------- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| **parameters**          | the internal state the run is changing and the knobs it was given | weights, kernel hyperparameters, guide parameters, messages' natural parameters, step size, temperature |
| **intermediates**       | values created inside a step                                      | line-search trials, cavities, tilted moments, leapfrog positions, proposals and accept decisions        |
| **effects**             | what the parameters cause                                         | objective, residual, log evidence, gradient norm, predictions, downstream node values, diagnostics      |
| **relations**           | how an effect depends on a parameter                              | gradients and sensitivities, Jacobian entries, influence of a parameter on an observable                |
| **provenance and cost** | where the run came from and what it spent                         | configuration, key, versions, density and gradient evaluations, time, memory                            |

"Trace the internal parameters and the effects of those parameters everywhere" then means: every parameter is observable by
construction; every effect is observable by construction; and the relation between them is a first-class thing, not something
a page reassembles.

### 19.3 Three design moves

**Move 1: record state, derive views.** A stepper's state is `Clone + Serialize` (section 3.3). Instead of logging every
quantity at run time, the run keeps **state snapshots** at a cadence (the policy decides how often, with log-spaced and
on-change options already in the library). Anything that is a pure function of the state is a **probe**, computed from a
snapshot **after the fact**, for any step, with nothing to subscribe in advance. This is the "log richly, show selectively"
rule: the tape holds the states and a page chooses which views to compute. It also removes the failure above: probes are not
channels, so a probe that throws on the initial state fails on that one request, not the whole session. What must be emitted
at run time is only what is **not** recoverable from state: intermediates inside a step.

**Move 2: typed schema, no strings.** Each method defines its observables once, as Rust types:

```rust
#[derive(Observable)]
struct LbfgsObs {
    #[param]    x: Vector,
    #[effect]   objective: f64,
    #[effect]   grad_norm: f64,
    #[relation] gradient: Vector,                // d objective / d x
    #[inter]    line_search: LineSearchTrial,    // emitted inside a step, only if someone wants it
    #[cost]     evaluations: u64,
}
```

The derive generates, from that one declaration: the typed record; **typed field handles** (`LbfgsObs::GRAD_NORM` is a
value of type `Field<LbfgsObs, f64>`, not a string); the schema header written with every tape; the TypeScript and Python
types and generated enums (so a host writes `run.tape.gradNorm` or `Lbfgs.fields.gradNorm`, with completion, and a typo does
not compile or type-check); and the documentation line. Strings exist only in the generated schema as display names and for
stable file formats, and they are validated at generation time. Adding something to observe is adding one field in one
place. Standard concepts that every method shares (objective, residual, step size, evidence, effective sample size,
work counters) are **shared types in the contracts crate** (`Objective { value, direction, bound }`, `Residual`, `Evidence`),
and a method says it provides one by implementing a small capability trait (`ReportsObjective`, `ReportsResidual`,
`ReportsEvidence`, `ReportsParams`). A page asks for "the objective of whatever this is" by trait, not by a method-specific
name; the planner and the inference review's "objective path" problem go away.

**Move 3: an observation request is a value, built from handles.** There is no channel to subscribe to. A request is built in
code from the typed handles and combinators:

```rust
let want = Watch::standard::<Lbfgs>()                       // the method's declared default set
    .add(LbfgsObs::GRADIENT, Every(10))                     // a typed field and a cadence
    .add(LbfgsObs::LINE_SEARCH, OnChange)                   // an intermediate, only when it changes
    .detail(Detail::Summary);                               // full tensors or summaries
```

The request is checked at construction: it cannot name a field that does not exist. It is then **resolved** against two
other sets:
- what the run's own **consumers require**: a stopping rule, a page or a diagnostic declares the fields it reads
  (`NoImprovement { on: LbfgsObs::OBJECTIVE }`); the resolver takes the union of the caller's request and the consumers'
  requirements, so a needed observable cannot be turned off, and the resolution is reported;
- the **budget**: memory limits, with an explicit marker on the tape when something is dropped (never a silent cap).

### 19.4 Cost: zero when not observed

Observation points are typed events (an enum of the points in a step). A stepper is generic over the observer:

```rust
fn step<O: Observer<Self::Obs>>(&self, st: &mut State, ws: &mut Workspace, obs: &mut O) -> Outcome;
```

With the no-op observer the calls compile away entirely; with a real one, intermediates the resolver did not ask for are
skipped by a bit-set lookup on the typed field id (not a string compare). Hosts use the erased form (`DynObserver`) with the
same typed ids. Observations travel as **columnar batches** (one batch per field, step numbers and values), as in section 4
of the contracts.

### 19.5 Parameters and their effects, in particular

- Parameters live in a `ParamSet` (section 6.6): named, shaped, constrained leaves. Every leaf is observable by default (value
  in both constrained and unconstrained form, its gradient, its update), so "observe all parameters" is one request and
  needs no per-method list.
- A **relation** observable is derived, not stored. Given a snapshot, a **sensitivity probe** computes how any effect
  changes with any parameter, using the differentiation core: `sensitivity(objective, param)` is a Jacobian-vector or
  vector-Jacobian product at that state. The generic way to say "what did this parameter do" is a probe over the AD engine,
  which a pure tape of events could never offer.
- Configuration is itself observable: the resolved `Config` (every knob, with defaults filled in) is recorded as provenance,
  so runs can be compared across hyperparameter settings (the effect of a knob is a comparison between runs, which the
  sweep and the solver matrix already produce).
- In a **graph program** (section 18) every node and edge value is observable by construction: parameters are node state,
  messages are edge values, effects are downstream nodes. A request can name a node or a node _kind_ by typed handle, and the
  schedule's visit is the typed event (`Visit { node, inputs, output, residual }`). That is what "trace everywhere" means in
  that setting, and it is the same machinery as the rest.

### 19.6 Nodes, directed edges and the shared solver

Your description of the construction: different use cases choose their own nodes, we define the direction of the edges, and a
shared solver walks them. In typed form, a node declares typed **ports**:

```rust
trait Node {
    type Params: ParamSet;
    fn ports(&self) -> Ports;                    // typed inputs and outputs, with direction
    fn eval(&self, inputs: &PortValues, p: &Self::Params) -> PortValues;       // forward
    fn vjp(&self, ...) ; fn message_to(&self, port: PortId, ...) -> Msg;        // the algebra's operations, as the use case needs
}
```

An edge joins an output port to an input port and is **checked at construction** (types, shapes, dtypes and, for message
passing, families must match). Direction can be fixed (a dataflow edge) or free (a factor-graph edge carrying messages both
ways). The use case chooses the node kinds (a linear layer, a Gaussian factor, a likelihood, a kernel, a split node); the
shared solver (a pass, section 18) supplies the schedule. A node's `Params` and `Obs` types give its observables for free,
by the same derive.

### 19.7 What it fixes and what it costs

Fixes: strings and glob patterns; turning off what is needed; derived values treated as channels; per-method names for the
same idea; the silent cap; adding an observable in four places. Gains: after-the-fact views (so no "I should have logged
that"), parameter-effect relations from differentiation, and one vocabulary for pages and agents.

Costs and risks:
- **Storage.** State snapshots can be large (a network, a particle set). Mitigation: cadence by policy, summaries, delta
  encoding for slow-changing leaves, and recompute-from-checkpoint (the run already supports seek by replay).
- **Recompute.** A probe at step t costs a replay from the nearest snapshot if the run is stochastic. The key discipline of
  section 9 makes replay exact; the cost is bounded by the snapshot interval.
- **Static types against runtime selection.** The planner picks methods at run time, so the erased interface has to carry the
  same typed ids; generated host types hide this, but it is the part of the macro work that needs care.
- **Schema evolution.** Tapes outlive code: adding a field is compatible, renaming or removing needs a version bump and a
  migration table. The schema header makes tapes self-describing.
- **A derive macro is another thing to build.** It is the same registry machinery as the bindings; build them together.

### 19.8 What would be done first (read-only for now)

1. **Inventory today's channels**: every path in every method's contract, grouped by meaning (objective, step, residual,
   parameters, messages, diagnostics, cost), to see the real vocabulary and how many names mean the same thing.
2. **Inventory the consumers**: which pages, hooks, stopping rules and diagnostics read which paths; this is the
   "required fields" table the resolver needs, and it shows which of today's subscriptions are really needs.
3. **Paper design of the typed schema** for three methods that differ most (L-BFGS, NUTS, EP), checking that the five kinds
   in 19.2 cover them and that the shared concept types are enough.
4. **Pilot** in TypeScript: typed field handles over the existing contract for one method, with the resolver that unions
   consumer requirements, to see whether the typed form is as pleasant as the string form.

### 19.9 Decisions for you

1. Record states and derive views by default (move 1), with run-time emission only for intermediates?
2. Typed handles generated from one declaration per method (move 2), with shared concept traits for the common observables?
3. Consumer requirements that cannot be switched off (move 3), with the resolution reported?
4. Is parameter sensitivity through the differentiation core the right meaning of "effects of parameters", or do you mean
   something else (for example, effects across runs)?
5. May I run the two inventories (19.8 steps 1 and 2), read-only?

## 20. What I did not examine

- Runtime profiles (only import counts and the EP baseline were used).
- The benchmark results and the design details of your `poc/`.
- Python and TypeScript host ergonomics (deferred with the DSL).
- Whether `faer`, `wide` or `pulp` meet the determinism rules (they are candidates, not choices).
- Domains outside the numerical core in detail (text, vision, logic, symbolic).
