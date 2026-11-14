# TOC: tiers base/ and math/ (complete tree)

Written 2026-11-14 by the base-math agent. Scope: the 18 TypeScript domains `base`, `context`, `space`, `trace`,
`exposition`, `scene`, `tensor`, `numerics`, `distances`, `foundations`, `autodiff`, `random`, `dists`, `stats`,
`information`, `sketches`, `optim`, `graph` (533 files). Every file is mapped in `map/<domain>.tsv`.
Counts in brackets are TypeScript files mapped into the module (split files count once per piece).
`[NEW]` = not in the TypeScript, required by the plan. `+n via hints` = files of other domains that land here
(see `map/_hints-for-other-agents.tsv`). Paths are `tier/group/crate/folder/file.rs`; `toc/base-math.paths.txt` lists
every module path, one per line. `depends on:` lists direct crate dependencies (transitive ones are implied).
Group order inside a tier follows the crate DAG, which has no cycles (checked by script).

## Overview

```
base/  what everything stands on
  foundation/  base~, scene, contracts, params~, step~, run
  array/  vmath*, small~, matrix*, tensor~
  numerics/  special*, linalg~, sparse~, quad~, roots*, transform~, interp~, geometry~, calculus~, ode~, discrete
  diff/  ad~
  random/  rand~
math/  the mathematics of inference and optimisation
  prob/  dist~, glm~
  optimise/  problem, linesearch, smooth, composite, lsq, constrained, firstorder~, global, combinatorial, solver_matrix
  stats/  describe, estimate, hypothesis, nonparam, design
  information/  info, coding, sketch
  graph/  structure, network
```
`*` = every module is in the first branch [core-1]; `~` = some modules are; no mark = provisional.

## base/: what everything stands on

### base/foundation/: vocabulary, records, parameters, the Stepper, and the run machinery (depends on nothing above it)

#### core/base  [core-1: 14 of 18 modules]

The vocabulary every crate shares: one error type, one status and outcome vocabulary, tolerances, estimates and
intervals, constants, the dtype and shape enums, the counter-based Key with its Philox stream and hash mixers, JSON
for boundary values, registries and the one heap. Std and serde only. Key and Philox sit here (not in `rand`) so that
`step`, `params` and `run` can hold keys without depending on the samplers.
depends on: nothing
replaces: TS base (all 10 files); tensor/dtype and shape; random/key, philox; sketches/hashing; status words of
trace/events
laws: error_laws (codes round trip); json round trip incl. inf and NaN; key_laws (split and fold_in bit-identical to
the TypeScript library, compared in process)
golden paths: none directly (every golden path derives keys)

```
core/base/
  error.rs  OmaiError kinds and Result: the one error type  [1 ts file; core-1]
  check.rs  argument guards: invariant, finite, shape, index, non-finite scan  [3 ts files, 1 merged; core-1]
  status.rs  RunStatus and Outcome<T>: the one vocabulary; From impls for domain verdicts  [1 ts file; core-1]
  id.rs  typed ids for fields, methods and schema versions (no string channels)  [NEW]
  version.rs  the engine version recorded in every run  [1 ts file; core-1]
  json.rs  lossless JSON for boundary values (inf, NaN), serde helpers  [1 ts file; core-1]
  registry.rs  plain-data registries of named entries and text matching  [1 ts file]
  heap.rs  binary heap and bounded top-k: the one heap  [2 ts files]
  num/  number conventions
    consts.rs  EPS, LN_2PI, EULER_GAMMA: the one set of constants  [1 ts file; core-1]
    approx.rs  is_close and all_close (numpy sense), clamp, round-half-even  [1 ts file; core-1]
    float.rs  ulp, next_after, float32 / float16 / bfloat16 rounding emulation  [1 ts file; core-1]
    tol.rs  Tol { abs, rel } and solver x, f, g tolerances that say what they are relative to  [NEW; core-1]
    estimate.rs  Estimate (value, se, interval, level, method) and Interval  [1 ts file]
  vocab/  the vocabulary of arrays, shared by every layer
    dtype.rs  Dtype enum, promotion, weak scalars, casting and saturation rules  [1 ts file; core-1]
    shape.rs  Shape, strides, broadcasting, axis normalisation  [1 ts file; core-1]
  key/  counter-based randomness core
    key.rs  Key (two u32 words): split, fold_in, fold_in_name, named root keys, one uniform  [3 ts files, 1 merged;
          core-1]
    philox.rs  Philox4x32-10 block function and bit stream: the counter layout fixed once  [2 ts files, 1 merged;
          core-1]
    hash.rs  fmix32, FNV-1a, Murmur3, 64-bit pair, double hashing: the one set of mixers  [1 ts file, 1 merged;
          core-1]
```

#### core/scene

Drawings as data: the scene graph, builders, geometry of nodes, paints, 3-D scenes and the orbit camera, timelines,
structure descriptions (typed nodes, ports, plates), validation, and the headless software rasteriser (pixel
observations for RL, frames in Node). Separate from `contracts` so the rasteriser is optional. Drawing itself (SVG,
canvas, React) stays host-side in TypeScript.
depends on: base
replaces: TS scene (11 files); structure-shaped parts of foundations/linear-algebra (scene builders)
laws: scene_laws (every builder output passes validate_scene; JSON round trip; rasteriser agrees with the TypeScript
one)
golden paths: none (records, not a hot path); rasteriser feeds RL pixel observations

```
core/scene/
  types.rs  scene graph types: theme tokens, paints, styles, node kinds  [1 ts file]
  build.rs  constructors: shapes, text and TeX labels, raster images; argument checks  [2 ts files, 1 merged]
  geometry.rs  bounds, similarity transforms of groups, layout helpers  [1 ts file]
  paint.rs  light and dark palettes, theme tokens, parse_paint  [1 ts file]
  validation.rs  validate_scene: where a hand-built or parsed scene is not a drawing  [1 ts file]
  three_d.rs  3-D scenes as data: points, segments, faces, labels, surfaces z = f(x, y)  [1 ts file]
  projection.rs  orbit camera (matplotlib conventions), 3-D to 2-D projection  [1 ts file]
  timeline.rs  frames keyed by step, highlights, playback and export data  [1 ts file]
  structure.rs  graph-shaped descriptions: typed nodes, ports, edges, plates, annotations  [1 ts file]
  raster.rs  software rasteriser: scene to RGBA pixels without a browser  [1 ts file]
```

#### core/contracts

The records that cross hosts, with serde and generated TypeScript and Python types: results, typed columnar buffers
for the tape, and the exposition records (what a method returns beside its result so a view can explain it). Records
only: no view code, no numerics. The 63 TS exposition files become ten themed modules, one struct per record kind; the
computations that sat inside a few of them move to their owners.
depends on: base, scene
replaces: TS exposition (60 of 63 files), base/results (TestResult, MetricSpec, MetricResult)
laws: record_laws (property tests: serde round trip of arbitrary records, shape checks at construction)
golden paths: none (records)

```
core/contracts/
  result.rs  TestResult, MetricSpec, MetricResult and their formatting  [1 ts file]
  buffer.rs  typed columnar batches and tensor descriptions that cross hosts  [NEW]
  model_spec.rs  the model and distribution descriptions the engines read (filled by the infer agent)  [NEW]
  dataset.rs  Dataset and Truth records (filled by the workbench agent)  [NEW]
  exposition/  the exposition records, one struct per kind
    record.rs  the union of every record; shape checks; input rows behind a record  [3 ts files, 2 merged]
    inference.rs  model run, ELBO run, SBC, posterior comparison and pairs, chain diagnostics, ECDF band  [8 ts files]
    learning.rs  surfaces, thresholds, confusion, trust, linear paths, trees, ensembles, margins, clusters  [13 ts
          files]
    selection.rs  search trials, pipelines, Pareto fronts, curve races  [4 ts files]
    explain.rs  attributions, concepts, dependence, examples, rules, explanation quality  [6 ts files]
    fairness.rs  fairness audit, subgroup report, data bias  [3 ts files]
    sequential.rs  hidden-state sequences, episodes, agents, boards, populations, simplex  [6 ts files]
    dynamics.rs  vector fields, complex plane, epicycles, stability region, landscape slice  [5 ts files]
    structure.rs  structure, scene and point sets that follow a run; diagrams  [4 ts files]
    media.rs  audio, images, cells, sample grids, strips, transcripts, tables, equation fits  [8 ts files]
```

#### core/params  [core-1: 4 of 10 modules]

Parameters and options as data: the pytree, the ParamSet (named, shaped, constrained leaves that flatten to one vector
and back), constraint descriptors, hyperparameter spaces with sampling, encoding and conditional dimensions, option
tables, and the knob metadata that bindings and UIs read. The constraint maps themselves are the bijectors of `dist`;
this crate holds only descriptors.
depends on: base
replaces: TS space (6 files); tensor/pytree; base/options; optim/_knobs
laws: paramset_laws (flatten and unflatten round trip; constraint descriptors total); space_laws (samples are members)
golden paths: none directly (every estimator reads its knobs here)

```
core/params/
  tree.rs  generic pytree: flatten to leaves and structure, map, zip, rebuild  [1 ts file; core-1]
  paramset.rs  ParamSet and ParamSpec: named shaped leaves, flatten and unflatten, priors as descriptors  [NEW;
        core-1]
  constraint.rs  constraint descriptors (positive, unit, simplex, Cholesky, bounds); maps are in dist  [NEW; core-1]
  options.rs  shared option shapes: Reduction, Alternative, ConfidenceLevel and defaults  [1 ts file; core-1]
  table.rs  option tables: values as options, with knobs and defaults  [1 ts file]
  knob.rs  knob metadata and typed tolerance knobs; the derive that emits them  [1 ts file, 1 merged]
  space/  hyperparameter spaces
    types.rs  real and integer intervals, log scale, choices, dict, union and box spaces  [1 ts file]
    operations.rs  sample, membership, clip, defaults, neighbours  [1 ts file]
    encoding.rs  unit-cube encoding for search; enumerating grids  [1 ts file]
    active.rs  conditional dimensions and tagged-union parts shared by all space operations  [2 ts files, 1 merged]
```

#### core/step  [core-1: 5 of 10 modules]

The shared vocabulary of every iterative method, and nothing more: the Stepper lifecycle (init, step, done, probes; a
host can drive it step by step or let it run), the Observer trait (read-only hooks on_init, on_step with a typed state
view, typed events for intermediates, on_done; cadence is a wrapper on an observer, never a named channel; the default
observer keeps the final state), the Controller trait (callbacks that can stop or steer a run, kept apart from
observers), stop rules, budgets and cancellation, the workspace, the executor, and slot tables. There is no master
engine: each paradigm (optimiser, EP, VMP, variational, MCMC, closed form, training loop) has its own engine and
interface in its own crate and shares only this vocabulary.
depends on: base, params
replaces: TS trace/algorithm (the protocol), trace/modes, trace/logging (cadence); budget helpers of optim/minimize
laws: algorithm_laws (deterministic by key; resume equals uninterrupted; state serialises; probes are pure; observers
never change a run)
golden paths: all twelve (every iterative method is a Stepper)

```
core/step/
  stepper.rs  the Stepper trait: init, step, done, probes; step-by-step or run to the end  [1 ts file; core-1]
  observer.rs  Observer trait: on_init, on_step(state view), typed events, on_done; NoObserver; FinalState  [1 ts
        file; core-1]
  cadence.rs  wrappers on an observer: Every(n), LogSpaced, OnChange, NthFiring  [1 ts file]
  controller.rs  Controller trait: callbacks that can stop or steer a run; separate from observers  [NEW]
  stop.rs  stop rules as controllers: GradNorm, RelChange, Plateau, Budget: written once  [NEW]
  budget.rs  iteration, evaluation and time budgets, sliced runs, cancellation token  [2 ts files, 1 merged; core-1]
  workspace.rs  bump arena handed to steps so sweeps do not allocate  [NEW; core-1]
  executor.rs  Executor (serial, rayon, worker pool) and the parallel budget: outer level owns threads  [NEW]
  slot.rs  slot tables whose entries build steppers (solver, optimiser, kernel, search)  [1 ts file]
  laws.rs  algorithm_laws macro  [NEW; core-1]
```

#### core/run

Observers that keep things, and the ways to run an engine: a recorder that writes a typed tape (columnar batches), a
streaming observer that pushes typed events to the host as they happen, state snapshots with after-the-fact probes
(the default observer keeps the final state), checkpoints, resume, fork and replay, sessions that build a run from a
configuration and can be driven step by step, nesting, tracing of non-Stepper code, and the Context (seed with named
key derivation). Typed state views and events are generated from one declaration per engine; no string channels, no
glob patterns, no subscriptions. An observer is a value passed into an engine, read-only.
depends on: base, params, step, contracts
replaces: TS trace (18 files), context (3), exposition tape readers (2)
laws: tape_laws (round trip; replay equals live); observer_laws (observers never change a run; zero cost when absent)
golden paths: all twelve (every golden path runs under a session); #3, #4, #8 stress snapshots and cadence

```
core/run/
  tape/  what a recording observer writes
    event.rs  typed event vocabulary and tape records; schema header; status words live in base  [1 ts file]
    recorder.rs  the recording observer: cadence wrappers, detail level, columnar batches  [2 ts files]
    stream.rs  streaming observer: pushes typed events to a host as they happen (erased form)  [1 ts file]
    query.rs  read a tape: series, messages, episodes, frames, run tree, diff of runs  [1 ts file]
    replay.rs  export, parse, validate, replay and merge runs  [1 ts file]
    serialise.rs  state to and from JSON for checkpoints  [1 ts file]
    checkpoint.rs  store state every n steps; resume exactly; seek  [1 ts file]
  observe/  typed state views, snapshots and probes
    schema.rs  derive: the typed state view and event enums of an engine from one declaration  [2 ts files]
    snapshot.rs  snapshot observer: state at a cadence, delta encoding; the final-state default  [NEW]
    probe.rs  probes computed from a snapshot after the fact; sensitivity probe over ad  [NEW]
    concept.rs  shared concepts an engine can report: objective, residual, evidence, parameters  [NEW]
    tap.rs  typed intermediate values (activations, attention) that model code emits as events  [1 ts file]
    summary.rs  compact records of large tensors: moments, extremes, histogram, subsample  [1 ts file]
  session/  running and wrapping
    runner.rs  drive a Stepper with observers and controllers: to the end or one step at a time  [1 ts file]
    session.rs  Method (configuration to run) and Session (a run a host can drive)  [1 ts file]
    nest.rs  runs inside steps of runs  [1 ts file]
    instrument.rs  trace code that is not a Stepper: wrap a function, trace a call  [1 ts file]
    context.rs  Context: seed and named key derivation, default context, resolvers  [3 ts files, 2 merged]
    views.rs  records read from tapes (ELBO run, model run) as typed probes  [2 ts files]
  laws.rs  tape_laws and observer_laws macros  [NEW]
```

### base/array/: small, matrix and tensor types over one deterministic vector-math layer

#### numeric/array/vmath  [core-1]

One deterministic maths library for every numerical crate: portable SIMD lanes with runtime dispatch and a scalar
reference, vector exp, log, expm1, log1p, pow and trigonometric kernels (one definition, one-lane scalar entry), and
fixed-order reductions with a fixed virtual lane count so results do not depend on SIMD width or thread count. No std
transcendental calls in the numerical crates; no FMA unless the fast-fma feature is on. NEW.
depends on: base
replaces: Math.exp and friends inside every TS kernel; numbers.ts kahanSum and pairwiseSum (X03, section 9 of the
plan)
laws: vmath_laws (ulp bound against a reference table; bit-identical across lane widths and thread counts)
golden paths: #3 #4 #10 (elementwise and reductions are everyone's hot path)

```
numeric/array/vmath/
  simd.rs  lane abstraction, runtime dispatch (AVX2, AVX-512, NEON, simd128), scalar reference  [NEW; core-1]
  exp_log.rs  exp, expm1, log, log1p, pow, sqrt-family vector kernels  [NEW; core-1]
  trig.rs  sin, cos, tan, tanh, atan2 and inverses  [NEW; core-1]
  reduce.rs  fixed-order sum, dot, norms, extrema, argmax, mean, variance, Kahan and pairwise sums  [1 ts file;
        core-1]
  fma.rs  the FMA policy: none by default, fast-fma feature trades identity for speed  [NEW; core-1]
```

#### numeric/array/small  [core-1: 5 of 7 modules]

Const-generic stack vectors and matrices (dimensions up to about 8) with unrolled Cholesky, solve, inverse and closed-
form small eigen decompositions, no heap and no tape. Serves EP operators, Kalman steps and 2-D and 3-D geometry,
where the measured cost was many transcendental calls on tiny dense problems. Also the scalar complex number. NEW
except complex and the fixed tuples.
depends on: base, vmath
replaces: TS base/complex, base/vectors; the in-place small algebra of message-passing/numerics (hints)
laws: operator_laws on small (agree with matrix to 1e-14); derivative of small kernels by the generic finite-
difference test
golden paths: #2 #8 (EP operators); #11 (small implicit steps)

```
numeric/array/small/
  vec.rs  Small<N> vector: arithmetic, dot, norms, Index  [NEW; core-1]
  mat.rs  SmallMat<N, M>: product, transpose, trace, determinant for small sizes  [NEW; core-1]
  chol.rs  unrolled Cholesky, solve and log-determinant for SPD matrices of order 2 to 8  [+2 via hints; core-1]
  solve.rs  unrolled LU, solve and inverse with the shared jitter policy  [NEW; core-1]
  eig.rs  closed-form symmetric eigen decompositions for 2 and 3, Jacobi beyond  [NEW]
  complex.rs  Complex64: sums, products, quotients, exp, abs  [1 ts file; core-1]
  geom.rs  Vec2, Vec3, Vec4 aliases, cross and triple products  [1 ts file]
```

#### numeric/array/matrix  [core-1]

Vector, Matrix (owned) and strided views, rank 1 and 2, f64 and f32: the type every algorithm is written against, with
BLAS levels 1 to 3 as blocked kernels, split by rows and columns and never along the inner dimension. Replaces the
five dense-matrix records and the 50 local vec makers of the TS (X27, X28). A Matrix is a view onto a Tensor and back
for free.
depends on: base, vmath
replaces: TS numerics/linalg/blas (and the plain-number facades blas, lapack)
laws: operator_laws (kernels against naive loops, bit-identical across blockings and threads)
golden paths: #1 #5 #7 #9 (gemv, gemm, syrk)

```
numeric/array/matrix/
  vector.rs  Vector and VectorView: owned and strided, axpy-style methods  [NEW; core-1]
  matrix.rs  Matrix and MatrixView: row-major owner, views, row and column access  [NEW; core-1]
  view.rs  strides, sub-views, transposed and diagonal views  [NEW; core-1]
  blas1.rs  ddot, dnrm2, daxpy, dscal, dasum, idamax  [1 ts file; core-1]
  blas2.rs  gemv, ger, trsv  [1 ts file; core-1]
  blas3.rs  gemm, syrk, trsm with small-size paths under 16  [1 ts file; core-1]
  kernel.rs  blocked packed microkernels with fixed accumulation order  [NEW; core-1]
```

#### numeric/array/tensor  [core-1: 22 of 23 modules]

The n-dimensional array: dtype f64, f32, i32, bool and complex as pairs; reference-counted storage, strided views,
creation, elementwise, comparison, reductions, indexing, gather and scatter, sort and search, shape operations, matmul
and einsum, casting, formatting. Kernels only: derivative rules live in `ad`. A backend trait leaves room for a GPU
later. Dispatch by rank inside the ops (rank 0, 1, 2 contiguous fast paths), each tested bit for bit against the
generic route.
depends on: base, vmath, small, matrix
replaces: TS tensor (27 files; dtype, shape, pytree, primitive, traced, batching move out)
laws: tensor_laws (fast paths equal the generic route bit for bit; property tests of broadcasting; numpy compared in
process)
golden paths: #5 #10 (nn, signal); every kernel used by #3 #4

```
numeric/array/tensor/
  core/  the type and its ways in and out
    tensor.rs  Tensor: dtype, shape, storage, ways in and out  [1 ts file; core-1]
    view.rs  strided views, as_matrix, as_vector  [NEW; core-1]
    create.rs  zeros, ones, full, arange, linspace, eye, stack, random-free constructors  [1 ts file; core-1]
    cast.rs  casting kernels over the base rules; f16 and bf16 storage  [NEW; core-1]
    complex.rs  complex tensors as pairs of real arrays  [1 ts file; core-1]
    format.rs  numpy-style display and JSON  [1 ts file; core-1]
  backend/  where kernels run
    backend.rs  the kernel vocabulary a backend implements  [1 ts file; core-1]
    cpu.rs  the reference CPU backend  [1 ts file; core-1]
    device.rs  device abstraction so a GPU backend can be added later  [NEW]
  kernel/  CPU kernels
    elementwise.rs  unary and binary loops over vmath, in-place and out forms  [1 ts file; core-1]
    fused.rs  fused chains: exp(a - b), softmax shapes, logsumexp  [NEW; core-1]
    broadcast.rs  broadcast plans without index maps  [1 ts file; core-1]
    reduce.rs  reductions over axes with the fixed-order rule  [1 ts file; core-1]
    sort.rs  stable sort, argsort, top-k, searchsorted (NaN last)  [1 ts file; core-1]
    structure.rs  slice, take, scatter, pad, roll, concat  [1 ts file; core-1]
    util.rs  wrapping storage, flat index maps  [1 ts file; core-1]
  ops/  the operations on Tensor
    arith.rs  add, sub, mul, div, pow, mod, extrema, neg  [1 ts file; core-1]
    compare.rs  comparisons, logic, where, nan tests  [1 ts file; core-1]
    index.rs  slicing, take, gather, scatter, segment sums, sort ops  [1 ts file; core-1]
    linear.rs  matmul with batching, dot, outer, tensordot, einsum, kron  [1 ts file; core-1]
    math.rs  exp, log, sqrt, trig, hyperbolic, rounding methods on the type  [1 ts file; core-1]
    reduce.rs  sum, prod, mean, var, argmax, cumulative ops  [1 ts file; core-1]
    shape.rs  reshape, transpose, concat, stack, broadcast_to, sum_to_shape  [1 ts file; core-1]
```

### base/numerics/: special functions, linear algebra, quadrature, roots, transforms, interpolation, geometry, ODE and PDE

#### numeric/functions/special  [core-1]

Scalar special functions as f64 kernels, each shipped with its first and second derivative so the value and the
derivative use the same code and accuracy: error and normal functions, gamma family, incomplete gamma and beta with
their inverses and parameter derivatives, logistic and log-domain helpers (sigmoid, softplus, logsumexp, softmax),
zeta, Lambert W, exponential integrals, Bessel, elliptic, Fresnel, and the t, chi-square, F and Kolmogorov
distribution functions. Vector forms are thin loops over vmath; AD wrappers live in `ad`.
depends on: base, vmath
replaces: TS numerics/special (16 files) and the local copies of ndtr, erf, lgamma, sigmoid, logsumexp (X03, X09)
laws: special_laws (property tests; agreement with scipy within 1e-12 / 1e-10 compared in process; df against finite
differences; accuracy table)
golden paths: #2 #3 #4 (log-prob and tilted moments call these in every inner loop)

```
numeric/functions/special/
  erf.rs  erf, erfc, erfcx, erfinv, erfcinv  [2 ts files; core-1]
  normal.rs  ndtr, log_ndtr, ndtri, density, Owen's T; the one normal CDF  [2 ts files; core-1]
  gamma.rs  gamma, lgamma, digamma, polygamma, beta, lbeta  [2 ts files; core-1]
  incomplete.rs  regularised incomplete gamma and beta, log forms, inverses, parameter derivatives  [2 ts files, 1
        merged; core-1]
  logistic.rs  sigmoid, logit, softplus, log1mexp, logaddexp, logsumexp, softmax  [2 ts files; core-1]
  zeta.rs  Riemann and Hurwitz zeta, Lambert W, E_n and Ei  [1 ts file; core-1]
  bessel.rs  I, K, J, Y of real order, scaled forms, overflow-free log I  [2 ts files, 1 merged; core-1]
  elliptic.rs  complete and incomplete elliptic integrals, Carlson forms  [2 ts files, 1 merged; core-1]
  integrals.rs  sine and cosine integrals, Fresnel, Dawson  [1 ts file; core-1]
  cdf.rs  Student t, chi-square, F, Kolmogorov distribution functions in scipy naming  [1 ts file; core-1]
  accuracy.rs  the accuracy table: documented ulp or relative bound per function  [NEW; core-1]
```

#### numeric/linalg/linalg  [core-1: 37 of 44 modules]

Dense and structured linear algebra on Matrix and LinearOperator. One operator trait (apply, solve, logdet, diag,
trace) with Dense, Diagonal, Banded, Toeplitz and circulant, Kronecker, block, low-rank plus diagonal and composed
operators, so a Gaussian-process or Kalman solve picks the cheapest correct algorithm. Factorisations with one SPD
policy (fail, jitter ladder, eigen clip, modified Cholesky), least squares with weights and ridge, matrix functions,
Sylvester, Lyapunov and Riccati equations, pivoted Cholesky and Nystrom, and every iterative solver over an operator
(Krylov, stationary, multigrid, Krylov eigensolvers, regularising iterations). Iterative ones are Steppers. The
randomised algorithms (random projections, randomised SVD, Hutchinson) live in `rand`, which sits above this crate.
depends on: base, vmath, small, matrix, tensor (batching only), transform (FFT for Toeplitz and circulant)
replaces: TS numerics/linalg (23 files), numerics/sparse iterative parts, numerics/inverse, the X01 and X02 copies,
foundations/linear-algebra
laws: operator_laws (every operator agrees with its dense form on apply, solve, logdet, diag, trace); algorithm_laws
on iterative
golden paths: #1 (Cholesky, solves, logdet, structured Gram matrices) #5 #7 #9 #11

```
numeric/linalg/linalg/
  operator/  the LinearOperator trait and the structured types
    operator.rs  LinearOperator trait; Factored wrapper; asOperator for any matrix-free form  [1 ts file; core-1]
    dense.rs  Dense operator and structure detection (the assume option)  [NEW; core-1]
    diag.rs  Diagonal  [NEW; core-1]
    banded.rs  banded and tridiagonal storage, banded LU, O(n) solves  [2 ts files; core-1]
    toeplitz.rs  Toeplitz, circulant, Hankel: Levinson solve, FFT matvec  [1 ts file; core-1]
    kron.rs  Kronecker products and solves  [1 ts file; core-1]
    block.rs  block-diagonal and block operators  [1 ts file; core-1]
    lowrank.rs  low-rank plus diagonal: Woodbury, determinant lemma  [NEW; core-1]
    compose.rs  sum, product, inverse and transpose of operators  [NEW; core-1]
  factor/  factorisations
    cholesky.rs  Cholesky, cho_solve, log-determinant; blocked  [2 ts files; core-1]
    lu.rs  LU with partial pivoting, solve, inverse, packed factor  [2 ts files; core-1]
    qr.rs  Householder QR, Givens, reduced and full  [2 ts files; core-1]
    ldl.rs  LDL^T and Bunch-Kaufman for symmetric indefinite  [NEW; core-1]
    svd.rs  one-sided Jacobi and Golub-Kahan-Reinsch, with step records as a Stepper  [3 ts files, 1 merged; core-1]
    eigh.rs  symmetric eigen: tridiagonal QL and Jacobi  [2 ts files; core-1]
    eig.rs  general eigen: Hessenberg, real Schur by Francis QR, complex results  [2 ts files, 1 merged; core-1]
    orth.rs  classical and modified Gram-Schmidt, orthonormalisation  [1 ts file; core-1]
    update.rs  rank-one Cholesky and QR update and downdate  [NEW; core-1]
    policy.rs  SPD policy: Fail, Jitter ladder, EigenClip, Modified (Nocedal and Wright 3.3)  [1 ts file; core-1]
  solve/  solves and equations
    triangular.rs  triangular solves and inverses  [2 ts files; core-1]
    lstsq.rs  least squares: QR, SVD, normal equations; weights, ridge, covariances  [2 ts files, 1 merged; core-1]
    pinv.rs  pseudo-inverse, minimum-norm solutions  [NEW; core-1]
    equation.rs  Sylvester, Lyapunov, continuous and discrete Riccati, matrix sign  [1 ts file; core-1]
    tikhonov.rs  spectral regularisation: SVD filter factors, Tikhonov solutions  [1 ts file]
    param_choice.rs  L-curve, GCV, discrepancy principle  [1 ts file]
  func/  functions and measures of matrices
    matfun.rs  expm with Frechet derivative, sqrtm, logm, funm  [1 ts file; core-1]
    measure.rs  det, slogdet, norms, condition number, rank, matrix power, symmetry tests  [1 ts file; core-1]
  lowrank/  deterministic low-rank approximation
    pivoted.rs  pivoted partial Cholesky  [NEW; core-1]
    nystrom.rs  Nystrom approximation of kernel matrices  [NEW; core-1]
  iterative/  solvers and eigensolvers over operators
    cg.rs  conjugate gradients  [1 ts file; core-1]
    minres.rs  MINRES  [1 ts file; core-1]
    gmres.rs  restarted GMRES  [1 ts file; core-1]
    bicgstab.rs  BiCGSTAB  [1 ts file; core-1]
    lsq.rs  LSQR, CGLS, Landweber: regularising iterations  [1 ts file; core-1]
    stationary.rs  Jacobi, Gauss-Seidel, SOR over a row-access trait that CSR implements  [2 ts files, 1 merged]
    multigrid.rs  geometric multigrid: Poisson matrices, prolongation, V and W cycles  [1 ts file]
    precond.rs  Jacobi, incomplete Cholesky, operator preconditioners  [1 ts file; core-1]
    eigen.rs  Lanczos, Arnoldi, eigsh, svds, thick restart  [3 ts files, 1 merged; core-1]
    power.rs  power, inverse and Rayleigh iteration, subspace iteration  [2 ts files; core-1]
  elementary/  linear algebra with every step recorded (teaching)
    elimination.rs  row echelon, rref, solve by elimination, LU steps, determinants by cofactors  [1 ts file]
    subspaces.rs  fundamental subspaces, bases, projections, least-squares projection  [1 ts file]
    quadratic.rs  characteristic polynomial, small eigen, diagonalise, quadratic forms  [1 ts file]
  batch.rs  apply a kernel over leading axes of a Tensor  [1 ts file; core-1]
  guard.rs  symmetry and finiteness checks shared by all routines  [2 ts files, 1 merged; core-1]
```

#### numeric/linalg/sparse  [core-1: 4 of 7 modules]

Sparse matrix formats and direct methods: CSR, CSC and COO with conversions and arithmetic, sparse Cholesky and LU
with fill-reducing orderings. Iterative solvers over sparse and other operators live in `linalg::iterative`. Most of
this crate is NEW; the TS had only CSR.
depends on: base, matrix, linalg (operator trait)
replaces: TS numerics/sparse/csr
laws: operator_laws (sparse against dense); ordering laws (permutation validity, fill bound on grids)
golden paths: #1 (large Gram operators), #11 (sparse Jacobians in implicit steps)

```
numeric/linalg/sparse/
  csr.rs  CSR: construction, matvec, matmat, transpose, add, diagonal  [1 ts file; core-1]
  csc.rs  CSC and column access  [NEW; core-1]
  coo.rs  coordinate format and duplicate summing  [NEW; core-1]
  ops.rs  sparse arithmetic, slicing, Kronecker, conversions to dense  [NEW; core-1]
  cholesky.rs  sparse Cholesky (supernodal where it pays)  [NEW]
  lu.rs  sparse LU with partial pivoting  [NEW]
  order.rs  fill-reducing orderings: minimum degree, reverse Cuthill-McKee  [NEW]
```

#### numeric/calculus/quad  [core-1: 5 of 11 modules]

Integration: Gauss rules (Legendre, both Hermite conventions, Laguerre, Jacobi, with a probabilists' rule and a
normal-expectation helper so nobody rescales by hand), adaptive Gauss-Kronrod and tanh-sinh, Newton-Cotes, multi-
dimensional and cubature rules, and the tilted-moment integrator of EP: window profiles, panelled rules with zoom,
moments, product rules and a batch API across plates. The one owner of every integrator that message passing wrote
four times (X05).
depends on: base, vmath, small, special, linalg
replaces: TS numerics/quadrature (4 files); message-passing/numerics (hints); the trapezoid and Hermite copies (X04,
X06)
laws: quad_laws (exactness degree, honest error estimates); tilted moments against dense-grid references
golden paths: #2 #8 (tilted moments per row and per grid node)

```
numeric/calculus/quad/
  rules.rs  Gauss-Legendre, Hermite (both), Laguerre, Jacobi; cached nodes  [2 ts files; core-1]
  adaptive.rs  adaptive Gauss-Kronrod (QAG, QAGS), tanh-sinh, infinite ranges  [1 ts file; core-1]
  newton_cotes.rs  trapezoid, Simpson, Romberg, cumulative forms  [1 ts file; core-1]
  multi.rs  iterated adaptive integration, cubature rules  [1 ts file; core-1]
  normal.rs  gauss_hermite_normal, normal_expectation: the one Gaussian-expectation wrapper  [+1 via hints; core-1]
  tilted/  the tilted-moment integrator
    window.rs  where the mass of a cavity lives: reach, clamp, window profiles  [+1 via hints]
    panel.rs  panelled rules, node grids, zoom loop  [+2 via hints]
    moments.rs  mass, mean, covariance of a Gaussian cavity times a site  [+2 via hints]
    product.rs  product rules and joint sites over a few coordinates  [+2 via hints]
    rule.rs  the TiltedRule slot: quadrature, Hermite, unscented, sample, Laplace  [+1 via hints]
    batch.rs  batch API: vectorise across plate rows and nodes, one window search per batch  [NEW]
```

#### numeric/calculus/roots  [core-1]

Root finding and one-dimensional search: bracketing and open scalar methods, systems of equations (damped Newton,
Broyden, fixed points), continuation, and 1-D minimisers (bracket, golden section, Brent, bounded). All are Steppers;
the scalar form is run(stepper). Jacobians come in as closures so the crate does not need `ad`.
depends on: base, step, linalg
replaces: TS numerics/roots (5 files), optim/scalar, stats/_optimise, the 1-D minimiser copies (X07, X08 in numerics)
laws: algorithm_laws; root_laws (residual below tol, bracket preserved, same status vocabulary)
golden paths: #11 (Newton in implicit ODE steps)

```
numeric/calculus/roots/
  bracket.rs  bisection, Brent, Ridders, TOMS 748  [2 ts files; core-1]
  open.rs  Newton, Halley, secant  [2 ts files; core-1]
  slot.rs  the scalar-root option table with knobs  [1 ts file; core-1]
  system.rs  fsolve (damped Newton with Armijo), Broyden, fixed point, Anderson  [1 ts file; core-1]
  continuation.rs  Newton homotopy and continuation  [1 ts file; core-1]
  minimise1d.rs  bracket a minimum, golden section, Brent, bounded Brent  [2 ts files, 1 merged; core-1]
```

#### numeric/transform/transform  [core-1: 8 of 14 modules]

Fourier and related transforms and convolution: FFT (radix-2, Bluestein, mixed radix) with one planner, real and
Hermitian forms, 2-D and N-D, DCT and DST, non-uniform FFT, direct and FFT convolution, deep-learning convolution with
stride, padding, dilation and groups, padding modes, and window functions.
depends on: base, vmath, matrix, tensor, special
replaces: TS numerics/fourier (6 files), numerics/convolution (3), signal/windows (hints)
laws: transform_laws (round trips; Parseval; against the direct DFT; numpy.fft compared in process); conv adjoint test
golden paths: #10 (filtering and spectra), #5 (conv layers)

```
numeric/transform/transform/
  fft.rs  complex, real and Hermitian FFT; 2-D and N-D  [1 ts file; core-1]
  kernel.rs  radix-2, Bluestein and mixed-radix kernels  [1 ts file; core-1]
  plan.rs  planner and cache keyed by length and kind  [NEW; core-1]
  helpers.rs  fftfreq, fftshift, next_fast_len, DFT matrix  [1 ts file; core-1]
  trig.rs  DCT and DST types 1 to 4  [1 ts file; core-1]
  nufft.rs  non-uniform DFT types 1 and 2, Gaussian gridding  [1 ts file]
  convolve.rs  direct and FFT convolve and correlate, full, same, valid  [1 ts file; core-1]
  conv_nd.rs  convolution over any spatial axes: stride, padding, dilation, groups  [1 ts file; core-1]
  pad.rs  numpy.pad and ndimage border modes  [1 ts file; core-1]
  window/  window functions
    cosine.rs  cosine-sum family: Hann, Hamming, Blackman, Nuttall  [+1 via hints]
    shapes.rs  Kaiser, Gaussian, Tukey, Bartlett, and the rest  [+1 via hints]
    dpss.rs  Slepian sequences and their tridiagonal eigenproblem  [+2 via hints]
    lookup.rs  get_window by name and parameters  [+2 via hints]
    metrics.rs  equivalent noise bandwidth, scalloping loss  [+1 via hints]
```

#### numeric/approximation/interp  [core-1: 14 of 17 modules]

Interpolation and approximation: grids and scattered data, cubic, shape-preserving, smoothing and B-splines, Bezier
curves, polynomial families (power, orthogonal, rational), Chebyshev, Remez and Pade approximation, and the spline
bases and difference penalties that smoothing, GAMs and Tikhonov all use once. B-spline derivatives and the AD form of
the basis share one definition (X24).
depends on: base, matrix, linalg, special, roots
replaces: TS numerics/interpolate (7 files), numerics/polynomial (4), numerics/approximation (5),
stats/smoothing/bases, penalties, basis-derivatives
laws: interp_laws (reproduces polynomials, continuity order, knot insertion); agreement with scipy.interpolate
compared in process
golden paths: #1 (spline-penalty and basis work in GAM-style fits)

```
numeric/approximation/interp/
  grid.rs  piecewise linear, interp1d kinds, regular grid interpolation  [1 ts file; core-1]
  scatter.rs  RBF with polynomial tail, Shepard, natural neighbour  [1 ts file; core-1]
  spline/  splines
    cubic.rs  cubic Hermite and cubic splines (not-a-knot, natural, clamped, periodic), least-squares splines  [1 ts
          file; core-1]
    shape.rs  PCHIP and Akima  [1 ts file; core-1]
    smoothing.rs  Reinsch smoothing spline, FITPACK-style smoothing  [2 ts files; core-1]
    piecewise.rs  PPoly: evaluate, differentiate, integrate, roots  [1 ts file; core-1]
    bezier.rs  Bernstein, de Casteljau, split, derivative, degree elevation  [1 ts file; core-1]
  poly/  polynomials
    power.rs  Horner, Vandermonde, polyfit, polynomial roots  [2 ts files, 1 merged; core-1]
    orthogonal.rs  Legendre, Chebyshev, Hermite, Laguerre, Jacobi series; Clenshaw  [1 ts file; core-1]
    rational.rs  partial fractions, residue and residuez  [1 ts file; core-1]
    interpolate.rs  barycentric, Lagrange, Newton interpolation  [1 ts file; core-1]
  approx/  approximation
    chebyshev.rs  Chebyshev expansions and adaptive fitting  [1 ts file; core-1]
    remez.rs  Remez exchange for minimax polynomials and rational functions  [3 ts files; core-1]
    pade.rs  Pade approximants and continued fractions  [1 ts file; core-1]
  basis/  bases and penalties
    bspline.rs  B-spline basis elements and exact derivatives (value and AD form together)  [2 ts files, 1 merged]
    penalised.rs  P-splines, natural, cyclic, thin-plate and tensor-product bases (mgcv)  [1 ts file]
    penalty.rs  difference and integrated-derivative penalties: the one set  [2 ts files]
```

#### numeric/geometry/geometry  [core-1: 2 of 21 modules]

Euclidean geometry and spatial search: vectors, lines and planes, coordinates and trigonometry; rotations (one
Rotation type: quaternion, matrix, Euler in all 24 conventions) and rigid, affine and projective transforms; polygons,
hulls, triangulation, contours; curves and surfaces with their differential geometry; the one pairwise distance module
(squared-Euclidean fast path) with the distance and similarity registries; and spatial indexes (brute force, KD, ball
and VP trees, HNSW, LSH, product quantisation).
depends on: base (Key and its uniform draws), small, matrix, linalg, calculus, special
replaces: TS numerics/geometry (6 files), numerics/spatial (6), distances (3), foundations coordinates, curves,
rotations, surfaces, trigonometry, vectors
laws: geometry_laws (rotation round trips, hull and Delaunay invariants); metric axioms for true metrics; kNN against
brute force; scipy.spatial in process
golden paths: #7 #9 (pairwise and Gram, kNN)

```
numeric/geometry/geometry/
  euclid/  vectors, lines, planes, coordinates, trigonometry
    vector.rs  dot, cross, projections, lines, planes, intersections, distances to them  [1 ts file]
    coord.rs  Cartesian, polar, cylindrical, spherical, geographic, homogeneous, barycentric, bases  [1 ts file]
    trig.rs  angles, wrapping, quadrant inverses, trig equations, solving triangles  [1 ts file]
    segment.rs  closest point, ray hits, moving circle against segments  [1 ts file]
  rotation/  rotations and transforms
    rotation.rs  Rotation: quaternion, matrix, rotation vector, 24 Euler conventions, slerp, means  [2 ts files, 1
          merged]
    transform.rs  affine, homography, normalised points, fundamental matrix  [1 ts file]
    procrustes.rs  orthogonal Procrustes, Kabsch  [1 ts file]
  shape/  planar and solid shapes
    polygon.rs  2-D and 3-D hulls, area, centroid, clipping, Minkowski sum  [1 ts file]
    triangulation.rs  Delaunay, in-circle predicates, barycentric lookup  [1 ts file]
    contour.rs  marching squares, nice levels, Gaussian ellipses  [1 ts file]
  diffgeom/  curves and surfaces
    curve.rs  arc length, curvature, torsion, Frenet frame, evolute, implicit curves, conics  [1 ts file]
    surface.rs  fundamental forms, curvatures, Christoffel symbols, geodesics  [1 ts file]
  distance/  distances and similarities
    metric.rs  the scipy metric set plus haversine, scalar and batched  [1 ts file; core-1]
    pairwise.rs  the one pairwise and Gram builder: squared-Euclidean fast path, blocked, symmetric half  [1 ts file;
          core-1]
    registry.rs  named distances and similarities with knobs and true-metric flags  [2 ts files, 1 merged]
    evaluate.rs  distance, similarity, pairwise and matrix entry points  [1 ts file]
  spatial/  spatial indexes
    brute.rs  exact neighbours by all distances, bounded top-k  [1 ts file]
    tree.rs  KD tree, ball tree, vantage-point tree  [1 ts file]
    hnsw.rs  HNSW approximate neighbour graphs  [2 ts files]
    lsh.rs  locality-sensitive hashing: hyperplane, p-stable, MinHash and banding  [2 ts files, 1 merged]
    quantise.rs  k-means codebooks, product quantisation  [1 ts file]
```

#### numeric/calculus/differentiate  [core-1: 4 of 8 modules]

Numerical and worked calculus: finite differences and Ridders extrapolation, sequence acceleration (Richardson,
Aitken, Wynn, Shanks), single-variable and vector calculus with every step recorded, series and convergence tests,
complex analysis, truncated Taylor series (the jet shared by AD and the Taylor ODE stepper), and a Differentiable
trait whose derivatives default to finite differences and are overridden by `ad`, so this crate never imports it.
depends on: base, matrix, linalg, special, interp
replaces: TS numerics/differentiate, numerics/approximation/acceleration, foundations calculus, series, multivariable,
complex, _extrapolate
laws: calculus_laws (stencil orders; Ridders error bound; jet arithmetic against closed forms)
golden paths: #11 (jets in Taylor steps); finite-difference checks serve every primitive

```
numeric/calculus/differentiate/
  finite_diff.rs  stencils, Ridders, gradient, finite-difference Jacobian and Hessian  [1 ts file; core-1]
  extrapolate.rs  Richardson, Aitken delta-squared, Wynn epsilon, Shanks  [2 ts files, 1 merged; core-1]
  single.rs  limits, difference quotients, Riemann sums, Taylor, critical points (steps recorded)  [1 ts file]
  vector.rs  gradient, Jacobian, Hessian, Lagrange multipliers, div, curl, line and surface integrals  [1 ts file]
  complex.rs  polar form, Mobius and conformal maps, contour integrals, residues, winding number  [1 ts file]
  series.rs  partial sums, convergence tests, radius of convergence, Fourier coefficients, recurrences  [1 ts file]
  jet.rs  truncated Taylor series algebra  [NEW; core-1]
  field.rs  the Differentiable trait: value, Jacobian, Hessian with finite-difference defaults  [NEW; core-1]
```

#### numeric/calculus/ode  [core-1: 5 of 22 modules]

ODE and PDE steppers: explicit and adaptive Runge-Kutta, implicit (Radau, BDF, SDIRK), multistep, symplectic,
exponential, Taylor, DAE, boundary value problems by shooting and collocation, and PDE by finite differences,
elements, volumes, spectral methods, method of lines and Fokker-Planck, with stability and convergence analysis. All
Steppers. Sensitivities are in `ad`. TS sources are the `dynamics` domain (mapped through hints).
depends on: base, step, linalg, sparse, roots, interp, calculus
replaces: TS dynamics/ode (23 files) and dynamics/pde (11) (hints); exposition/stability-region computation
laws: algorithm_laws; ode_laws (order of accuracy by convergence study; event location; dense output continuity)
golden paths: #11 (adaptive RK and implicit with Newton, with sensitivities)

```
numeric/calculus/ode/
  ivp/  initial value problems
    problem.rs  vector fields, IVP, events, dense output, stepper bookkeeping  [+3 via hints; core-1]
    explicit.rs  fixed-step Runge-Kutta from Butcher tableaux  [+1 via hints; core-1]
    adaptive.rs  embedded pairs, DOP853, initial step heuristic  [+2 via hints; core-1]
    implicit.rs  Radau IIA, variable-order BDF, SDIRK, Newton with LU  [+4 via hints; core-1]
    multistep.rs  Adams-Bashforth, Adams-Moulton, PECE  [+1 via hints]
    symplectic.rs  symplectic integrators for separable Hamiltonians  [+1 via hints]
    exponential.rs  exponential integrators for semilinear stiff problems  [+1 via hints]
    taylor.rs  Taylor-series stepper over jets  [+1 via hints]
    dae.rs  differential-algebraic equations  [+1 via hints]
    solve.rs  solve_ivp front doors, flows as steppers, event handling  [+2 via hints; core-1]
  bvp/  boundary value problems
    shooting.rs  shooting methods and their option table  [+2 via hints]
    collocation.rs  Lobatto collocation with residual control; block-banded sparse LU  [+2 via hints]
  pde/  partial differential equations
    grid.rs  grids, boundary conditions, discrete operators  [+1 via hints]
    operators.rs  pointwise differential operators by differentiation  [+1 via hints]
    finite_difference.rs  heat, wave, transport, Poisson by theta methods  [+3 via hints]
    finite_element.rs  1-D and triangle elements: assembly, solve  [+1 via hints]
    finite_volume.rs  conservation laws, fluxes, shocks  [+1 via hints]
    spectral.rs  Fourier and Chebyshev spectral methods  [+1 via hints]
    mol.rs  method of lines  [+1 via hints]
    fokker_planck.rs  Scharfetter-Gummel Fokker-Planck  [+1 via hints]
  analysis/  analysis of methods
    convergence.rs  order conditions over rooted trees, observed orders, stability functions  [+1 via hints]
    stability.rs  stability regions of ODE methods, von Neumann analysis of PDE schemes  [1 ts file; +1 via hints]
```

#### structures/discrete/discrete

Number theory (gcd, modular arithmetic, primality, factorisation, CRT, continued fractions), combinatorics (exact
counts, ranking and unranking, Stirling, Bell, partitions), bit utilities, and finite-field arithmetic (GF(2),
GF(2^m), prime fields, polynomials over them) for the codes in `coding`.
depends on: base
replaces: TS foundations number-theory, combinatorics; information/_gf2 and the field of reed-solomon; base/numbers
gcd, factorial, popcount
laws: discrete_laws (field axioms, ranking round trips, known sequences)
golden paths: none (feeds coding)

```
structures/discrete/discrete/
  number_theory.rs  Euclid, extended Euclid, modular inverse and power, Miller-Rabin, Pollard rho, CRT  [2 ts files]
  combinatorics.rs  exact factorials and binomials, permutations, combinations, Stirling, Bell, partitions  [2 ts
        files]
  bits.rs  popcount and bit-set utilities  [1 ts file]
  field/  finite fields
    gf2.rs  linear algebra over GF(2) on bit arrays  [1 ts file]
    gf2m.rs  GF(2^m): tables, multiply, inverse  [1 ts file]
    prime.rs  prime fields  [NEW]
    poly.rs  polynomials over finite fields  [NEW]
```

### base/diff/: automatic differentiation: values, tapes, primitives, rules, higher order, implicit uses

#### numeric/diff/ad  [core-1: 24 of 26 modules]

Automatic differentiation for tensors: a Value that is concrete or traced (no tape and no overhead outside a
transform), an arena tape with an op enum, primitives with kernel, jvp, vjp and batch rule written in public Value
operations so derivatives of derivatives work, forward and reverse mode, vmap, Taylor mode (jets), checkpointing,
custom rules, Jacobians, Hessians, Hessian-vector products, Gauss-Newton and Fisher-vector products, implicit
differentiation and sensitivities of fixed points and ODE solves, and the finite-difference primitive check. It has
its own fine-grained tape; it is not a graph engine shared with inference.
depends on: base, tensor, special, linalg, transform, calculus
replaces: TS autodiff (11 files); tensor primitive, traced, batching; derivative rules scattered through numerics;
optim/implicit
laws: primitive_laws (finite-difference vjp and jvp, vjp/jvp consistency, no input mutation: the generic
checkPrimitive); higher-order laws
golden paths: #1 (through Cholesky, solve, logdet) #3 #4 #5 (reverse mode at scale) #11 (sensitivities)

```
numeric/diff/ad/
  core/  values, tapes, primitives
    value.rs  Value: Concrete(Tensor) or Traced(Var); abstract shapes; no_grad is a type  [1 ts file; core-1]
    primitive.rs  primitives: kernel, jvp, vjp, batch rule; derive for unary and binary elementwise  [2 ts files;
          core-1]
    level.rs  depth of nested transformations  [1 ts file; core-1]
    validate.rs  checks of tangents and cotangents crossing a transform boundary  [1 ts file; core-1]
    tape.rs  reverse mode: arena tape of node records and the backward sweep  [1 ts file; core-1]
    dual.rs  forward mode: dual numbers, tangent propagation  [1 ts file; core-1]
    graph.rs  the computation graph of a function as data, for display  [1 ts file]
  transform/  the transforms
    grad.rs  vjp, grad, value_and_grad, grad_and_aux, jvp, linearize  [1 ts file; core-1]
    vmap.rs  vectorisation by batching traces  [1 ts file; core-1]
    batching.rs  helpers for batch rules: move and align batch axes  [1 ts file; core-1]
    jet.rs  Taylor mode: truncated series through a function and its rules  [2 ts files, 1 merged; core-1]
    custom.rs  custom_vjp, custom_jvp, stop_gradient  [1 ts file; core-1]
    checkpoint.rs  rematerialisation  [1 ts file; core-1]
  rules/  derivative rules of every primitive family
    elementwise.rs  arithmetic, math, comparison and where  [3 ts files; core-1]
    reduce.rs  sums, products, extrema, cumulative ops, variance  [1 ts file; core-1]
    shape.rs  reshape, transpose, concat, gather, scatter, segment sums  [2 ts files; core-1]
    linear.rs  matmul, einsum, tensordot, kron  [1 ts file; core-1]
    special.rs  special functions, incomplete gamma and beta partials  [10 ts files; core-1]
    linalg.rs  Cholesky, LU, QR, SVD, eigh, eig, triangular, matrix functions; repeated-eigenvalue cases  [9 ts files;
          core-1]
    transform.rs  FFT, trigonometric transforms, convolution  [4 ts files; core-1]
  derivative/  uses of differentiation
    jacobian.rs  Jacobians by either mode, Hessians  [1 ts file; core-1]
    hvp.rs  Hessian-vector products by forward-over-reverse  [NEW; core-1]
    gauss_newton.rs  Jacobian-vector and vector-Jacobian products of residuals; Fisher-vector products  [NEW; core-1]
    implicit.rs  implicit differentiation of roots, fixed points and minimisers  [1 ts file; core-1]
    sensitivity.rs  sensitivities of ODE solves and fixed points; the continuous adjoint  [+1 via hints]
  check.rs  finite-difference gradient and adjoint (dot-product) checks used by primitive_laws  [1 ts file; core-1]
```

### base/random/: counter-based randomness: samplers, permutations, sequences

#### numeric/random/rand  [core-1: 4 of 10 modules]

Samplers and sequences over the Key of `base`: uniform and normal draws on the deterministic vector math, continuous
and discrete samplers (each documenting how many 32-bit words it consumes and in what order), permutations and
selections, particle resampling schemes, Sobol, Halton, Latin hypercube and Poisson disk sequences, random matrices
and randomised linear algebra (JL projections, range finder, randomised SVD, Hutchinson trace, stochastic Lanczos
logdet), Monte Carlo and randomised quasi-Monte Carlo integration, and a stateful Generator convenience. Tasks derive
keys with fold_in(key, task_id); there is no shared generator.
depends on: base, vmath, small, matrix, tensor, special, linalg
replaces: TS random (13 files), numerics/quadrature/monte-carlo, numerics/linalg/randomized; private Box-Muller, LCG
and resampling copies (X14, X15)
laws: sampler_laws (words consumed as documented; Kolmogorov-Smirnov and moments; bit-identical across platforms);
permutation laws
golden paths: #3 #4 #6 #9 (draws in chains, bagging, k-means starts)

```
numeric/random/rand/
  uniform.rs  bits to uniform arrays (53 bits), integer ranges  [2 ts files; core-1]
  continuous.rs  normal, truncated normal, exponential, Laplace, logistic, gamma, beta, chi-square, t, and the rest
        [2 ts files; core-1]
  discrete.rs  Bernoulli, categorical, multinomial, Poisson, binomial, alias tables  [2 ts files; core-1]
  permutation.rs  Fisher-Yates, choice with and without replacement, bootstrap indices  [1 ts file; core-1]
  resample.rs  multinomial, stratified, systematic, residual resampling from uniforms  [+2 via hints]
  sequences.rs  Sobol (Joe-Kuo directions), Halton, Latin hypercube, Poisson disk  [3 ts files, 2 merged]
  integrate.rs  Monte Carlo, randomised quasi-Monte Carlo and importance integration  [1 ts file]
  matrix.rs  Gaussian, Haar and JL random matrices, random projections  [1 ts file]
  lowrank.rs  range finder, randomised SVD, Hutchinson trace, stochastic Lanczos logdet  [1 ts file]
  generator.rs  numpy-style stateful wrapper that holds a key and splits it per call  [1 ts file]
```

## math/: the mathematics of inference and optimisation

### math/prob/: distributions, bijectors and the natural parameterisation

#### probability/dist/dist  [core-1: 32 of 51 modules]

The Distribution trait (log_prob, log_cdf, log_sf, ppf, isf, sample, moments, entropy, support), every family
continuous, discrete and multivariate, copulas, composition (independent, transformed, truncated, censored, mixtures,
conditionals, finite spaces), bijectors with flows, closed-form divergences, and `natural/`: the natural
parameterisation of every exponential-family member (`Normal::from_natural(..)`, `.natural()`, mean parameters, log
partition and its derivatives, product, quotient and power of members, KL, projections, Fisher information, conjugate
updates, and structured Gaussian forms with the Kalman step arithmetic). EP, VMP, natural-gradient VI and the
conjugacy analysis define nothing of their own: they call `natural`. All tails are computed in log space.
depends on: base, tensor, special, linalg, quad, roots, ad, rand
replaces: TS dists (35 files); foundations/probability; message-passing/core families, truncated, priors, Gaussian
parts (hints); pgm/gaussian-factor; Kalman arithmetic (hints); conjugacy copies in probprog and pgm
laws: distribution_laws (normalisation, cdf-ppf round trip, log-prob against integration, support edges, sampler KS,
gradient against finite differences); natural_laws (round trips, A'(eta) = mean, A'' = covariance, product and
quotient identities)
golden paths: #2 #3 #4 (log-prob, natural parameters in EP, VI and NUTS)

```
probability/dist/dist/
  core/  the trait and shared machinery
    distribution.rs  the Distribution trait, batch and event shapes, support  [1 ts file; core-1]
    validate.rs  relational parameter checks (low < high, symmetric covariance)  [1 ts file; core-1]
    numeric.rs  numerical fallbacks: Newton quantiles, modes by search, moments by tanh-sinh  [1 ts file; core-1]
    sample.rs  sampling as primitives with the reparameterisation rule  [1 ts file; core-1]
  continuous/  univariate continuous families
    normal.rs  normal, half-normal, log-normal, truncated normal, skew-normal  [1 ts file; core-1]
    gamma.rs  gamma, Erlang, exponential, inverse gamma, chi-square, Weibull, inverse Gaussian  [1 ts file; core-1]
    bounded.rs  uniform, beta, Kumaraswamy, triangular, logit-normal  [1 ts file; core-1]
    heavy.rs  Student t, Cauchy, Laplace, asymmetric Laplace, logistic, Pareto and relatives  [1 ts file; core-1]
    extreme.rs  Gumbel, GEV, Frechet, Weibull limit laws  [1 ts file; core-1]
    sampling.rs  F, noncentral chi-square, F and t  [1 ts file]
    studentised_range.rs  studentised range  [1 ts file]
    random_matrix.rs  Marchenko-Pastur and spectral laws  [1 ts file]
  discrete/  discrete families
    support.rs  integer supports and shared log-pmf helpers  [1 ts file; core-1]
    binary.rs  Bernoulli, binomial, beta-binomial  [1 ts file; core-1]
    categorical.rs  categorical, one-hot, discrete uniform, ordinal  [1 ts file; core-1]
    counts.rs  Poisson, geometric, negative binomial, hypergeometric, zero-inflated  [1 ts file; core-1]
  multivariate/  multivariate families
    normal.rs  multivariate normal (covariance, precision, Cholesky), conditioning, marginals  [1 ts file; core-1]
    matrix.rs  Wishart, inverse Wishart, LKJ  [1 ts file; core-1]
    simplex.rs  Dirichlet, multinomial, Dirichlet-multinomial, logistic-normal  [1 ts file; core-1]
    directional.rs  von Mises, von Mises-Fisher and relatives  [1 ts file]
  copula/  dependence structures
    copula.rs  the Copula contract; Gaussian and Student copulas  [1 ts file]
    archimedean.rs  Clayton, Gumbel, Frank  [1 ts file]
    fit.rs  pseudo-observations, Kendall tau matrix, fit  [1 ts file]
  compose/  distributions built from distributions
    structure.rs  independent, transformed, truncated, censored, and relatives  [1 ts file; core-1]
    mixture.rs  finite mixtures of arbitrary or batched components  [1 ts file; core-1]
    conditional.rs  p(y | x): linear-Gaussian, GLM, mixture density heads  [1 ts file]
    finite.rs  finite probability spaces: products, conditioning, Bayes, PMF transforms  [1 ts file]
  bijector/  invertible maps with log-determinants
    bijector.rs  the Bijector contract  [1 ts file; core-1]
    elementwise.rs  exp, softplus, sigmoid, tanh, affine, power, normal CDF, and relatives  [1 ts file; core-1]
    structured.rs  ordered, simplex (stick-breaking), Cholesky factor, correlation; coupling blocks  [1 ts file;
          core-1]
    flows.rs  planar, radial, ActNorm, invertible linear layers  [1 ts file; core-1]
    unconstrain.rs  bijector_for_support, the maps behind params::Constraint  [1 ts file; core-1]
  natural/  the natural parameterisation, defined once
    family.rs  ExpFamily: natural, from_natural, mean_params, from_mean, sufficient stats, base measure  [1 ts file;
          core-1]
    partition.rs  log partition and its derivatives: mean, covariance, third cumulant  [1 ts file; core-1]
    convert.rs  natural, mean and standard parameters; domain checks; improper members  [NEW; core-1]
    algebra.rs  product, quotient, power and damping of members in natural space  [NEW; core-1]
    kl.rs  KL, entropy and cross entropy between members from the partition  [NEW; core-1]
    project.rs  moment matching, KL and alpha-divergence projection onto a family  [NEW]
    fisher.rs  Fisher information, natural gradient, Fisher-vector products  [NEW]
    conjugate.rs  the conjugate-pair table, posterior and predictive updates, in natural form  [1 ts file]
    families/  natural and mean parameter types of each family
      scalar.rs  normal, gamma, beta, Bernoulli, Poisson, exponential, normal-gamma and relatives  [+1 via hints;
            core-1]
      vector.rs  multivariate normal in precision form, discrete log weights, Dirichlet  [+1 via hints; core-1]
      matrix.rs  Wishart and inverse Wishart  [+1 via hints; core-1]
    gaussian/  Gaussian algebra, once
      canonical.rs  information form: product, divide, marginalise, reduce, named variables  [+1 via hints]
      moment.rs  moment form and exact conversions  [NEW]
      structured.rs  diagonal, block and low-rank plus diagonal forms  [NEW]
      condition.rs  conditioning and the one jitter and symmetrisation rule  [NEW]
      kalman.rs  Kalman predict, update, RTS step arithmetic, information-form versions  [+1 via hints]
      truncated.rs  moments of a Gaussian truncated to an interval; Mills-ratio tilts  [+1 via hints]
  divergence.rs  closed-form KL, Hellinger, Bhattacharyya, Renyi between family pairs  [1 ts file; core-1]
  relaxed.rs  relaxed Bernoulli and one-hot categorical (Concrete)  [1 ts file]
```

#### probability/dispersion/dispersion  [core-1: 1 of 6 modules]

The distribution families of generalised regression: link functions, exponential dispersion families with their unit
deviances (the one owner of deviance formulas), distributional (GAMLSS) families, extended families whose log-
likelihood comes with derivatives in several linear predictors, and the log-linear family (maximum entropy, softmax,
Poisson, CRF scores). Models and solvers that use them live in `methods`.
depends on: base, tensor, special, ad, dist
replaces: TS dists/families (5 files)
laws: family_laws (variance function, link inverse round trip, deviance against log-likelihood, derivatives against
finite differences)
golden paths: #2 #12 (logistic and log-linear objectives)

```
probability/dispersion/dispersion/
  link.rs  identity, log, logit, probit, cloglog, power and the inverse links  [1 ts file]
  dispersion.rs  Gaussian, binomial, Poisson, gamma, inverse Gaussian, negative binomial, Tweedie  [1 ts file]
  deviance.rs  unit deviances shared by metrics and losses  [1 ts file; core-1]
  distributional.rs  GAMLSS families: a link per parameter  [2 ts files, 1 merged]
  extended.rs  extended families with derivatives in the linear predictors  [1 ts file]
  loglinear.rs  the log-linear family over structures: expected feature counts as gradient  [NEW]
```

### math/optimise/: problem capabilities, solver negotiation and the solvers, by what a problem offers

#### engines/optimise/problem

What a problem offers, and the negotiation with solvers. Capability traits (Objective, Gradient, HessVec, Hessian,
LeastSquares, Composite, Constrained, Stochastic, plus the discrete kinds), Problem::from_fn that builds the
derivative capabilities from a differentiable function through `ad` (reverse for gradients, forward-over-reverse for
hvp, jvp and vjp for Gauss-Newton) with hand-written overrides, flat views of parameter trees through ParamSet,
analytic objectives, and solve(problem, options): it reads the capabilities, picks a default (solver: auto), and
refuses with the reason when a named solver does not fit. A model is an objective; the solver is a slot.
depends on: base, params, step, matrix, linalg, ad
replaces: TS optim solvers, slot, bounded-solvers, minimize/objective, analytic, landscape, _knobs, minimize/_shared
laws: algorithm_laws on solvers; negotiation laws (refusal names the missing capability); finite-difference gradient
check on every Problem
golden paths: #1 #4 #12 (problems that name their capabilities)

```
engines/optimise/problem/
  capability.rs  Objective, Gradient, HessVec, Hessian, LeastSquares, Composite, Constrained, Stochastic traits  [NEW]
  from_fn.rs  Problem::from_fn: derivatives from a differentiable function via the tape  [NEW]
  objective.rs  flat objectives over parameter trees, bounds, result and outcome vocabulary  [2 ts files]
  analytic.rs  objectives with hand-written gradient and Hessian  [1 ts file]
  negotiate.rs  solve(): capability matching, solver tables, solver: auto, refusal reasons  [3 ts files]
  landscape.rs  probes of a problem: slices, filter-normalised directions, sharpness  [1 ts file]
  check.rs  gradient and Hessian checks available on every Problem as a debug option  [NEW]
```

#### engines/optimise/linesearch

Line searches: Armijo backtracking with cubic interpolation, strong Wolfe with safeguards and a bracketing fallback,
More-Thuente and Hager-Zhang interval searches. Each is a Stepper (one trial per step) and reports the reason on
failure instead of failing silently. The only owner of backtracking in the library (X08).
depends on: base, step, roots
replaces: TS optim line-search (5 files); the six backtracking copies (X08)
laws: algorithm_laws; wolfe_laws (the accepted step satisfies the conditions or the reason says why not)
golden paths: #1 #12 (L-BFGS and OWL-QN line searches)

```
engines/optimise/linesearch/
  backtrack.rs  Armijo backtracking, cubic and quadratic interpolation, Hager-Zhang approximate Wolfe  [2 ts files]
  wolfe.rs  strong Wolfe search with safeguards and bracketing fallback  [1 ts file]
  interval.rs  More-Thuente (dcsrch) and Hager-Zhang interval searches  [2 ts files]
  common.rs  the line function, results, shared bracketing machinery  [1 ts file]
  table.rs  the line-search slot table with knobs  [1 ts file]
```

#### engines/optimise/smooth

Smooth unconstrained minimisation: gradient descent with line searches, Barzilai-Borwein and fixed steps, nonlinear
conjugate gradients, coordinate descent, BFGS and L-BFGS, SR1, Newton and Newton-CG, trust region with dogleg,
Steihaug-Toint and near-exact subproblems, and IRLS as the solver mode specific to GLM-structured problems. Restart
from steepest descent on bad curvature, one retry before failing, and a named message when a kink is suspected (with
OWL-QN or a proximal method suggested). Each is a Stepper.
depends on: base, step, matrix, linalg, linesearch, problem
replaces: TS optim/minimize gradient, quasi-newton, sr1, newton, trust-region, trust-subproblems; the solver part of
optim/glm
laws: algorithm_laws; solver_matrix rows; descent laws (objective non-increasing where promised)
golden paths: #1 (L-BFGS on a marginal likelihood) #4 #12

```
engines/optimise/smooth/
  gradient.rs  gradient descent: line search, fixed rate, Barzilai-Borwein  [1 ts file]
  cg.rs  nonlinear conjugate gradients (Fletcher-Reeves, Polak-Ribiere, Hager-Zhang)  [1 ts file]
  coordinate.rs  coordinate descent: exact, Newton or gradient coordinate update  [1 ts file]
  quasi_newton.rs  BFGS and L-BFGS with the inverse-Hessian update exposed  [1 ts file]
  sr1.rs  SR1 and direct BFGS approximations for trust regions  [1 ts file]
  newton.rs  Newton and Newton-CG with the SPD policy of linalg  [1 ts file]
  trust_region.rs  trust-region minimisation, radius control  [1 ts file]
  trust_subproblem.rs  dogleg, Steihaug-Toint, near-exact subproblem solvers  [1 ts file]
  irls.rs  iteratively reweighted least squares for GLM-structured problems  [1 ts file]
```

#### engines/optimise/composite

Smooth plus nonsmooth, and L1: OWL-QN, proximal operators and projections (L1, group lasso, nuclear norm, simplex,
box, PSD, total variation), ISTA and FISTA, Chambolle-Pock, ADMM and consensus ADMM, subgradient and mirror descent,
Frank-Wolfe, and sparse recovery (matching pursuit, OMP, CoSaMP, hard thresholding, basis pursuit, lasso coordinate
descent, coherence bounds). Owns every proximal operator.
depends on: base, step, matrix, linalg, linesearch, problem, smooth
replaces: TS optim owlqn, proximal, splitting, admm, convex, frank-wolfe, sparse, total-variation, dictionary
(coherence part)
laws: algorithm_laws; prox_laws (Moreau identity, firm non-expansiveness); recovery on known sparse signals
golden paths: #12 (OWL-QN on a chain CRF)

```
engines/optimise/composite/
  owlqn.rs  OWL-QN: L-BFGS on the pseudo-gradient within an orthant  [1 ts file]
  prox.rs  proximal operators and projections  [1 ts file]
  tv.rs  total-variation proximal operator in 1-D (Condat) and 2-D  [1 ts file]
  splitting.rs  ISTA, FISTA, Chambolle-Pock  [1 ts file]
  admm.rs  ADMM, lasso form, consensus form  [1 ts file]
  convex.rs  projected subgradient, mirror descent, nonsmooth convex first-order methods  [1 ts file]
  frank_wolfe.rs  conditional gradient with linear minimisation oracles  [1 ts file]
  pursuit.rs  matching pursuit, OMP, CoSaMP, hard thresholding, basis pursuit, lasso CD, coherence  [2 ts files]
```

#### engines/optimise/lsq

Nonlinear and linear least squares from the LeastSquares capability: damped Gauss-Newton and the curve-fit front end,
Levenberg-Marquardt (MINPACK), trust-region reflective, dogbox for bounds, non-negative and bounded linear least
squares, and the robust loss functions with their derivatives.
depends on: base, step, matrix, linalg, problem, ad
replaces: TS optim/minimize least-squares (6 files), levenberg-marquardt, _least-squares
laws: algorithm_laws; lsq_laws (exact on linear problems in one step; robust losses against closed forms)
golden paths: none directly (calibration and nonlinear fits)

```
engines/optimise/lsq/
  gauss_newton.rs  damped Gauss-Newton, curve_fit front end, method selection  [2 ts files]
  levenberg_marquardt.rs  Levenberg-Marquardt on the scaled trust region  [1 ts file]
  trf.rs  trust-region reflective with bounds  [1 ts file]
  dogbox.rs  dogbox for bounded least squares  [1 ts file]
  linear.rs  NNLS (Lawson-Hanson) and bounded-variable linear least squares  [1 ts file]
  robust.rs  robust loss functions (huber, soft L1, Cauchy, arctan) with derivatives  [1 ts file]
```

#### engines/optimise/constrained

Problems with bounds, constraints or structure: convex QP (active set, interior point), LP (simplex, interior point on
the homogeneous self-dual embedding, standard form), conic programs by barrier (second-order cone, LMI), SQP (SLSQP),
penalty, barrier and augmented Lagrangian, projected gradient, L-BFGS-B, COBYLA, and the dual solvers of SVMs: SMO and
its nu variant, dual coordinate descent for classification and regression, and the six SVM duals as QP statements.
depends on: base, step, matrix, linalg, sparse, linesearch, problem, smooth
replaces: TS optim quadratic, qp-_, linear-programming, lp-_, conic, smo*, dual-cd*, minimize slsqp, penalty,
constrained, lbfgsb, cobyla
laws: algorithm_laws; kkt_laws (KKT residuals at the answer); lp and qp against known optima
golden paths: #7 (SMO on 1e4 samples)

```
engines/optimise/constrained/
  qp/  quadratic programs
    problem.rs  QuadraticProgram type and the solver entry  [1 ts file]
    active_set.rs  primal active-set method  [1 ts file]
    interior.rs  primal-dual interior point, Mehrotra predictor-corrector  [1 ts file]
  lp/  linear programs
    problem.rs  LinearProgram in scipy's form and standard-form conversion  [3 ts files, 2 merged]
    simplex.rs  two-phase simplex with duals  [1 ts file]
    interior.rs  Mehrotra on the homogeneous self-dual embedding  [1 ts file]
  dual/  SVM duals
    problems.rs  the six SVM duals stated as quadratic programs  [1 ts file]
    smo.rs  SMO and nu variants: working-pair selection, cache, shrinking  [3 ts files, 2 merged]
    dual_cd.rs  dual coordinate descent for linear SVM and SVR  [2 ts files, 1 merged]
  conic.rs  barrier method for SOC and LMI programs  [1 ts file]
  sqp.rs  sequential quadratic programming (SLSQP)  [1 ts file]
  penalty.rs  quadratic penalty, log barrier, augmented Lagrangian  [1 ts file]
  projected.rs  constraints in scipy form and projected gradient  [1 ts file]
  bounded.rs  L-BFGS-B: generalised Cauchy point, subspace minimisation  [1 ts file]
  cobyla.rs  derivative-free constrained linear approximations  [2 ts files, 1 merged]
```

#### engines/optimise/firstorder  [core-1: 5 of 12 modules]

Stochastic and online first-order methods. Gradient transformations in the optax design (init and update with threaded
state, chain, masked, multi-transform): SGD with momentum and Nesterov, RMSprop, Adagrad, Adadelta, Rprop, Adam,
AdamW, AMSGrad, Adamax, NAdam, RAdam, Lion, LAMB, Adafactor, clipping and decay; learning-rate schedules;
preconditioned and natural-gradient methods (K-FAC, Shampoo); sparse updates; variance-reduced SAG, SAGA, SVRG; the
one minimiser loop and the batch loop; online convex optimisation and experts. The only place that drives a gradient
transformation by hand (X17).
depends on: base, params, step, matrix, linalg, ad, problem, dist (natural gradient)
replaces: TS optim transform, first-order, adaptive, preconditioned, sparse-updates, variance-reduced, schedules,
tables, minimizer, stochastic, online, online-experts
laws: algorithm_laws; transform_laws (chain associativity, state round trip); schedule laws; regret bounds for online
methods
golden paths: #4 (Adam on SVI) #5 (training steps)

```
engines/optimise/firstorder/
  transform/  gradient transformations
    chain.rs  GradientTransformation, chain, apply_updates, clipping, decay, masked, multi-transform  [1 ts file;
          core-1]
    first_order.rs  SGD, momentum, Nesterov, RMSprop, Adagrad, Adadelta, Rprop  [1 ts file; core-1]
    adaptive.rs  Adam, AdamW, AMSGrad, Adamax, NAdam, RAdam, Lion, LAMB, Adafactor  [1 ts file; core-1]
    precondition.rs  natural gradient, K-FAC, Shampoo, diagonal preconditioning  [1 ts file]
    sparse.rs  sparse Adam, lazy Adagrad, truncated gradient, FTRL-proximal  [1 ts file]
    table.rs  the optimiser option table with knobs  [1 ts file]
  schedule.rs  learning-rate schedules and their table  [2 ts files, 1 merged; core-1]
  loop/  loops that drive transformations
    minimizer.rs  the bridge from a transformation to a minimiser (the one loop)  [1 ts file; core-1]
    batch.rs  gradient descent over batch objectives  [1 ts file]
    variance_reduced.rs  SAG, SAGA, SVRG  [1 ts file]
  online/  online learning
    online.rs  online gradient descent, FTRL, Hedge, exponentiated gradient, online Newton  [1 ts file]
    experts.rs  prediction with expert advice: weighted majority, fixed share, EXP4  [1 ts file]
```

#### engines/optimise/global

Derivative-free and global search, and multi-objective: Nelder-Mead, Powell, pattern search, CMA-ES, differential
evolution, particle swarm, simulated annealing, basin hopping, dual annealing, Pareto dominance and fronts,
hypervolume, NSGA-II. A Genome trait lets the discrete searches of `search` (bit strings, permutations, trees) reuse
the same loops (X23, to confirm when that code is read).
depends on: base, step, rand, matrix, linalg, problem, roots
replaces: TS optim/minimize derivative-free, powell, pattern-search, cmaes, differential-evolution, particle-swarm,
global, dual-annealing, optim multiobjective, nsga2
laws: algorithm_laws; global_laws (finds known optima of standard test functions within budget); Pareto laws
golden paths: none directly

```
engines/optimise/global/
  local/  local derivative-free methods
    nelder_mead.rs  downhill simplex  [1 ts file]
    powell.rs  conjugate directions by Brent line minimisation  [1 ts file]
    pattern.rs  Hooke-Jeeves and compass search  [1 ts file]
  population/  population methods
    cmaes.rs  CMA-ES  [1 ts file]
    differential_evolution.rs  differential evolution  [1 ts file]
    particle_swarm.rs  particle swarm  [1 ts file]
    genome.rs  Genome trait shared with discrete evolutionary search  [NEW]
  anneal/  annealing methods
    annealing.rs  simulated annealing  [1 ts file]
    basin.rs  basin hopping  [1 ts file]
    dual_annealing.rs  dual annealing  [1 ts file]
  multi/  multi-objective
    pareto.rs  dominance, non-dominated sort, crowding, hypervolume, scalarisations  [2 ts files, 1 merged]
    nsga2.rs  NSGA-II with SBX and polynomial mutation  [1 ts file]
  common.rs  box bounds, evaluation budget, local search shared by the global methods  [2 ts files, 2 merged]
```

#### engines/optimise/combinatorial

Discrete optimisation that does not need a graph: linear assignment (Hungarian, auction), mixed-integer linear
programs by branch and bound with Gomory cuts, knapsack and set cover, and optimal transport between histograms
(transportation simplex, Sinkhorn balanced and unbalanced, entropic loss). Min-cost flow, matching and stable matching
are owned by `graph::structure::flow`, which sits above this group.
depends on: base, step, matrix, linalg, constrained, problem
replaces: TS optim assignment, integer, transport
laws: algorithm_laws; optimality certificates (duals, bounds) checked at the answer
golden paths: none directly

```
engines/optimise/combinatorial/
  assignment.rs  Hungarian and auction algorithms  [1 ts file]
  integer.rs  MILP branch and bound, Gomory cuts, knapsack, set cover  [1 ts file]
  transport.rs  transportation simplex, Sinkhorn, unbalanced Sinkhorn, entropic transport loss  [1 ts file]
```

#### engines/optimise/solver_matrix

The solver matrix: a standard problem set (More-Garbow-Hillstrom, Rosenbrock at several dimensions, ill-conditioned
quadratics, logistic regression on separable data, L1 problems, a CRF, a GP marginal likelihood, a kernel
hyperparameter fit, nonsmooth cases) run against every solver and setting, recording success, iterations, evaluations,
time and failure reason, with a regression gate. Rust solvers are written to pass it. NEW.
depends on: base, step, problem, linesearch, smooth, composite, lsq, constrained, firstorder, global
replaces: nothing in the TS (the VI solver-matrix idea applied to optimisers; plan section 6.3)
laws: the matrix is the law: no solver regresses on a problem it solved before
golden paths: #1 #12 (hard instances come from these paths)

```
engines/optimise/solver_matrix/
  problems.rs  the standard problem set with known optima  [NEW]
  harness.rs  run solver x problem x settings; record outcomes  [NEW]
  record.rs  result records and baselines  [NEW]
  gate.rs  regression gate over the records  [NEW]
```

### math/stats/: descriptive statistics, tests, estimation, nonparametrics, experimental design

#### probability/stats/describe

Descriptive statistics and resampling, one implementation each: moments, weighted forms, quantiles by the nine
Hyndman-Fan definitions, ranks with ties, histograms and binning, running (one-pass) statistics, robust estimates,
transforms, ECDF and its simultaneous band, correlation measures, the autocovariance and ACF (direct and FFT), and
bootstrap, permutation and jackknife loops that other crates call with closures.
depends on: base, step, rand, matrix, linalg, special, transform, dist
replaces: TS stats descriptive, quantiles, ranks, histograms, running, robust, transforms, periodic, correlation,
resampling; the quantile, rank, ACF, bootstrap copies (X10, X11, X16)
laws: describe_laws (numpy and scipy.stats agreement compared in process; weighted equals replicated); resample laws
(bootstrap coverage on known cases)
golden paths: #6 #9 (sorting, histograms, quantiles)

```
probability/stats/describe/
  summary/  one-sample summaries
    descriptive.rs  mean, variance, moments, skewness, kurtosis, weighted forms  [1 ts file]
    quantile.rs  quantile (nine definitions, weights), median, IQR, percentile rank  [2 ts files]
    rank.rs  rankdata with tie rules; plain-number ranking kernels  [2 ts files, 1 merged]
    histogram.rs  bin edges by rule, 1-D and 2-D histograms, binned statistics, digitize  [1 ts file]
    running.rs  Welford and Pebay updates, P2 quantile, EWM  [1 ts file]
    robust.rs  trimmed and winsorised statistics, M-estimates, RANSAC  [1 ts file]
    transform.rs  Box-Cox, Yeo-Johnson, standardise  [1 ts file]
    periodic.rs  wrapping and periodic copies for circular data  [1 ts file]
    ecdf.rs  ECDF and the simultaneous band of an ECDF-difference plot  [1 ts file]
  association/  association measures
    correlation.rs  Pearson, Spearman, Kendall, partial, point-biserial, distance correlation  [1 ts file]
    acf.rs  autocovariance, ACF, integrated autocorrelation time: direct and FFT  [NEW]
  resample/  resampling
    bootstrap.rs  percentile, basic and BCa intervals; generic resample(n, key, statistic)  [1 ts file]
    permutation.rs  permutation and Monte Carlo tests of any statistic  [1 ts file]
    jackknife.rs  jackknife estimates  [1 ts file]
```

#### probability/stats/estimate

Estimators that fit something: maximum-likelihood fitting of a distribution or any log-likelihood through the solver
slot (score and Hessian from `ad`), extreme-value fits (GEV, GPD, peaks over threshold, return levels), James-Stein
and empirical-Bayes shrinkage, covariance estimators (empirical, shrunk, Ledoit-Wolf, OAS), and missing data
diagnostics with Little's MCAR test.
depends on: base, linalg, special, dist, ad, problem, smooth, describe
replaces: TS stats fit, extremes, shrinkage, covariance, missing
laws: estimator laws on known samples; consistency checks; compared with scipy.stats and scikit-learn in process
golden paths: none directly

```
probability/stats/estimate/
  fit.rs  maximum likelihood by Newton or any smooth solver; observed information; fit_distribution  [1 ts file]
  extremes.rs  GEV and GPD fits, peaks over threshold, return levels, mean excess  [1 ts file]
  shrinkage.rs  James-Stein, positive-part, empirical Bayes normal means  [1 ts file]
  covariance.rs  empirical, shrunk, Ledoit-Wolf, OAS covariance  [1 ts file]
  missing.rs  missingness profiles and Little's MCAR test  [1 ts file]
```

#### probability/stats/hypothesis

Hypothesis tests and the shape of their results: tests of means, nonparametric rank tests, two-sample tests,
contingency tables, proportions, multivariate tests, ANOVA, equivalence (TOST), goodness of fit, kernel tests (MMD,
HSIC), time-series tests, Bayes factors, multiple-testing corrections, sequential tests, effect sizes with intervals,
and distribution-free concentration bounds. The null distributions (Kolmogorov, Cramer-von Mises, MacKinnon, Shapiro-
Wilk) live together. Independence tests that need information measures sit in `info`.
depends on: base, matrix, linalg, special, dist, describe, nonparam
replaces: TS stats tests (22 files), effect-size, concentration, anova of design
laws: test_laws (p-values uniform under the null on simulated data; agreement with scipy.stats and statsmodels
compared in process)
golden paths: none directly

```
probability/stats/hypothesis/
  result.rs  the TestResult helpers: assumption checks, intervals, formatting  [1 ts file]
  effect.rs  effect sizes with confidence intervals  [1 ts file]
  concentration.rs  Markov, Chebyshev, Chernoff, Hoeffding, Bernstein, Bennett, McDiarmid; DKW band  [1 ts file]
  bayesian.rs  Bayes factors, Bayesian A/B comparison  [1 ts file]
  compare/  comparing groups, tables, proportions
    means.rs  t, z, one-way and Welch ANOVA, Tukey  [1 ts file]
    anova.rs  one-way and two-way ANOVA tables  [1 ts file]
    nonparametric.rs  Mann-Whitney, Wilcoxon, Kruskal-Wallis, Friedman  [1 ts file]
    two_sample.rs  KS, Cramer-von Mises, Anderson-Darling, Epps-Singleton, k-sample  [1 ts file]
    multivariate.rs  Hotelling T-squared, MANOVA, Box's M  [1 ts file]
    equivalence.rs  TOST  [1 ts file]
    proportions.rs  proportion intervals and tests  [1 ts file]
    contingency.rs  chi-square, G, Fisher exact, McNemar, Cochran Q  [1 ts file]
  gof/  goodness of fit and dependence in series
    distribution.rs  chi-square and power divergence, KS, Shapiro, Anderson-Darling  [1 ts file]
    kernel.rs  MMD and HSIC tests  [1 ts file]
    timeseries.rs  Ljung-Box, Durbin-Watson, ADF and unit-root tests  [1 ts file]
  adjust/  many hypotheses, data over time
    multiple.rs  FWER and FDR corrections  [1 ts file]
    sequential.rs  SPRT, alpha spending, group sequential  [1 ts file]
  null/  null distributions
    kolmogorov.rs  exact and asymptotic Kolmogorov-Smirnov distributions  [1 ts file]
    cvm.rs  Cramer-von Mises null  [1 ts file]
    mackinnon.rs  response surfaces for unit-root and cointegration tests  [1 ts file]
    shapiro.rs  Shapiro-Wilk W and its p-value (Royston)  [1 ts file]
```

#### probability/stats/nonparam

Nonparametric density and regression: kernel density estimation in any dimension with boundary handling, bandwidth
selection (Scott, Silverman, cross-validation) in one place, local regression (LOWESS, LOESS, local linear, running
statistics), and Nadaraya-Watson. Smoothing splines are in `interp`.
depends on: base, matrix, linalg, special, describe
replaces: TS stats density, smoothing/smoothers; the KDE bandwidth copy in information (X13)
laws: nonparam_laws (KDE integrates to one; local fits reproduce polynomials); scipy.stats.gaussian_kde and
statsmodels compared in process
golden paths: none directly

```
probability/stats/nonparam/
  kde.rs  Gaussian KDE in any dimension, weights, boundaries  [1 ts file]
  bandwidth.rs  Scott and Silverman factors, cross-validation criteria  [1 ts file]
  local.rs  LOWESS, LOESS, local linear, running mean and median  [1 ts file]
  kernel_reg.rs  Nadaraya-Watson and kernel regression  [1 ts file]
```

#### probability/stats/design

Experimental design and online experimentation: randomisation (simple, permuted block, stratified, Pocock-Simon
minimisation, matched pairs), factorial and fractional factorial designs with alias structure, Latin squares, power
and sample-size calculations for the common tests, and variance-reduced experiment estimators (CUPED, post-
stratification, delta method, cluster randomisation, switchback).
depends on: base, rand, matrix, linalg, special, dist, describe, hypothesis
replaces: TS stats design, power, experiments
laws: design_laws (balance and allocation properties; power agrees with simulation)
golden paths: none directly

```
probability/stats/design/
  randomisation.rs  randomisation schemes and minimisation  [1 ts file]
  factorial.rs  full and fractional factorial, alias structure, Latin squares  [1 ts file]
  power.rs  power and sample size for t, proportions, ANOVA, chi-square; simulated power  [1 ts file]
  experiment.rs  CUPED, post-stratification, regression adjustment, delta method, cluster, switchback  [1 ts file]
```

### math/information/: information measures, coding and compression, sketches

#### probability/information/info

Information measures: entropies and divergences from probability tables (the one place entropy of counts and mutual
information live), f-divergences and Renyi, estimators from samples (plug-in with Miller-Madow, KDE and k-nearest-
neighbour: Kozachenko-Leonenko, Kraskov), independence tests that use them; channel capacity, rate-distortion
(Blahut), the information bottleneck, minimum description length, compression-based complexity; and Wasserstein
distances, barycentres and Gromov-Wasserstein on top of the transport solvers.
depends on: base, special, dist, describe, nonparam, geometry, combinatorial
replaces: TS information (10 of 25 files), optim wasserstein and gromov, stats/tests/independence; the entropy and MI
copies (X20)
laws: info_laws (non-negativity, chain rule, data processing; estimators converge on known distributions)
golden paths: none directly (kNN estimators use #9 machinery)

```
probability/information/info/
  measure/  measures and estimators
    discrete.rs  Shannon, joint, conditional, cross entropy, KL and MI from tables; label coding  [2 ts files, 1
          merged]
    divergence.rs  f-divergences, Renyi, Jensen-Shannon, chi-square families on tables  [1 ts file]
    estimator.rs  plug-in and Miller-Madow, KDE-based estimators, sample helpers  [2 ts files, 1 merged]
    neighbour.rs  Kozachenko-Leonenko, Kraskov-Stoegbauer-Grassberger  [1 ts file]
    dependence.rs  distance covariance, Hoeffding D, MI permutation and conditional independence tests  [1 ts file]
  theory/  information theory of systems
    channel.rs  channel capacity (Blahut-Arimoto), noisy channels  [2 ts files, 1 merged]
    rate_distortion.rs  rate-distortion function  [1 ts file]
    bottleneck.rs  the information bottleneck  [1 ts file]
    mdl.rs  minimum description length, model selection by code length  [1 ts file]
    complexity.rs  normalised compression distance, compression-based measures  [1 ts file]
  transport/  distances between distributions by transport
    wasserstein.rs  1-D by quantile matching, sliced, barycentres, free support  [1 ts file]
    gromov.rs  Gromov-Wasserstein and its entropic form  [1 ts file]
```

#### structures/coding/coding

Coding and compression: prefix codes (Kraft, Sardinas-Patterson, Huffman), arithmetic and range and ANS stream coders,
universal integer codes, dictionary coders (LZ77, LZ78, LZW), DEFLATE with zlib and gzip containers, binary block
codes, convolutional codes, LDPC and Reed-Solomon over the finite fields of `numerics::discrete`, and sources with
known entropy.
depends on: base, discrete, rand, matrix, info
replaces: TS information coding files (13 of 25)
laws: coding_laws (encode then decode is the identity; lengths against entropy bounds; DEFLATE agrees with zlib
compared in process)
golden paths: none

```
structures/coding/coding/
  prefix.rs  Kraft sums, prefix codes, Huffman, Shannon-Fano, unique decodability tests  [1 ts file]
  stream.rs  arithmetic and range coding, rANS  [1 ts file]
  integer.rs  Elias, Golomb, Rice, and other universal integer codes  [1 ts file]
  dictionary.rs  LZ77, LZ78, LZW and their option table  [2 ts files]
  deflate.rs  DEFLATE, zlib, gzip  [2 ts files, 1 merged]
  block.rs  linear block codes, syndrome decoding  [1 ts file]
  convolutional.rs  convolutional codes and Viterbi decoding  [1 ts file]
  ldpc.rs  LDPC construction, Tanner graph, belief-propagation decoding  [1 ts file]
  reed_solomon.rs  Reed-Solomon encoding and decoding  [1 ts file]
  sources.rs  memoryless and Markov sources with their true entropy  [1 ts file]
```

#### structures/sketch/sketch

Streaming sketches with one Sketch trait (update, merge, query, serialise) and mergeability laws: HyperLogLog, Count-
Min and Count sketches with heavy hitters, Bloom filters, streaming quantile sketches (Greenwald-Khanna, KLL,
t-digest), and reservoir sampling. Hashing is `base::key::hash`; MinHash and LSH are `geometry::spatial::lsh`; the
skip list is a data structure in `graph::structure`.
depends on: base, rand
replaces: TS sketches (6 of 9 files)
laws: sketch_laws (merge equals sketching the union; error bounds hold on streams; deterministic by key)
golden paths: none

```
structures/sketch/sketch/
  sketch.rs  the Sketch trait and its laws  [NEW]
  cardinality.rs  HyperLogLog  [1 ts file]
  frequency.rs  Count-Min, Count sketch, heavy hitters  [1 ts file]
  membership.rs  Bloom filter and variants with optimal sizing  [1 ts file]
  quantile.rs  Greenwald-Khanna, KLL, t-digest and the quantile option table  [2 ts files]
  reservoir.rs  uniform and weighted reservoir sampling  [1 ts file]
```

### math/graph/: graph structure, processes on networks, and the graph-program engine

#### structures/graph/structure

Graph types and algorithms over integer-indexed graphs with CSR adjacency: construction, matrices (adjacency,
incidence, Laplacians), generators, traversal, components, shortest paths, spanning trees, maximum flow, minimum cut,
min-cost flow, bipartite and stable matching, colouring, cliques, isomorphism, elimination orders and decompositions,
centrality, community detection, measures, spectral analysis and resistance; plus the shared data structures (union-
find, indexed queue, skip list). `core/worklist.rs` is the one small helper that traversal, shortest paths and flows
share (visit orders and worklists). It is a utility, not an engine: inference engines stay in their own crates.
depends on: base, step, rand, matrix, linalg, sparse
replaces: TS graph (27 of 35 files); union-find, heap-like and Viterbi-trellis copies elsewhere (X21); the string-
keyed graph of pgm
laws: graph_laws (against brute force on small graphs; max-flow equals min-cut; MST weight invariant)
golden paths: #12 (chain structures), #9 (neighbour graphs)

```
structures/graph/structure/
  core/  the graph type and its construction
    graph.rs  Graph and DiGraph: labels, weights, CSR adjacency both ways  [1 ts file]
    build.rs  assembly, neighbour sets ignoring direction and self-loops  [2 ts files, 1 merged]
    matrix.rs  adjacency, incidence, degree, Laplacians, transition matrices  [1 ts file]
    generate.rs  NetworkX-style generators  [1 ts file]
    worklist.rs  visit orders and worklists (FIFO, LIFO, priority, topological, level-synchronous)  [NEW]
  ds/  data structures
    union_find.rs  disjoint sets with path compression and union by rank  [1 ts file]
    indexed_queue.rs  priority queue with decrease-key by index  [1 ts file]
    skip_list.rs  probabilistic skip list  [1 ts file]
  traverse/  reaching nodes
    bfs_dfs.rs  breadth-first and depth-first search, orders, edge classes  [1 ts file]
    components.rs  connected, strong and biconnected components, bridges, condensation  [2 ts files, 1 merged]
    paths.rs  Dijkstra, Bellman-Ford, A*, Floyd-Warshall, Johnson, Yen  [4 ts files, 2 merged]
    tree.rs  spanning trees (Kruskal, Prim, Boruvka), rooted trees, Euler tour, LCA  [2 ts files, 1 merged]
  flow/  flows and matchings
    max_flow.rs  Dinic and Edmonds-Karp, minimum cut, min-cost flow, residual networks  [3 ts files, 2 merged]
    matching.rs  Hopcroft-Karp bipartite matching, Gale-Shapley stable matching  [3 ts files, 1 merged]
  combinatorial/  combinatorial structure
    colouring.rs  greedy colouring orders, independent sets  [2 ts files, 1 merged]
    clique.rs  maximal and maximum cliques  [1 ts file]
    isomorphism.rs  graph isomorphism  [1 ts file]
    order.rs  elimination orders, min-degree and min-fill, tree decomposition  [NEW]
  analysis/  measures and analysis
    centrality.rs  degree, closeness, betweenness, eigenvector, PageRank  [1 ts file]
    community.rs  modularity, Louvain, Leiden, label propagation, Girvan-Newman  [2 ts files, 1 merged]
    measure.rs  density, diameter, clustering, assortativity, conductance, Cheeger  [1 ts file]
    spectral.rs  graph Fourier, filters, wavelets, spectral embedding  [1 ts file]
    resistance.rs  effective resistance from the Laplacian pseudoinverse  [1 ts file]
```

#### recipes/network/network

Processes on networks, as Steppers with known truth: growth models (Erdos-Renyi, preferential attachment) and their
phase transitions, epidemic and cascade spreading (SIR, SIS, SEIR, Gillespie), opinion dynamics (voter, DeGroot,
Friedkin-Johnsen), percolation with union-find, influence maximisation, and graph sampling for scale (neighbour fan-
out, random walks, node2vec, layerwise importance). Application-shaped; the owner may prefer to move it to
methods/time (see Notes).
depends on: base, step, rand, structure
replaces: TS graph growth, spreading, opinion, percolation, influence, sampling
laws: algorithm_laws; known-limit laws (threshold of percolation, voter fixation probability)
golden paths: none

```
recipes/network/network/
  growth.rs  Erdos-Renyi by edge, preferential attachment, small-world growth  [1 ts file]
  spreading.rs  SIR, SIS, SEIR by Gillespie; independent cascade and linear threshold  [1 ts file]
  opinion.rs  voter model, DeGroot averaging, Friedkin-Johnsen  [1 ts file]
  percolation.rs  site and bond percolation with cluster tracking  [1 ts file]
  influence.rs  influence maximisation: greedy, CELF  [1 ts file]
  sample.rs  neighbour fan-out sampling, random walks, node2vec, layerwise sampling  [1 ts file]
```

## Placements outside tiers base/ and math/

Files of the 18 domains whose capability belongs to a higher tier. The module path is proposed; the owning agent
should adopt or rename it.

```
recipes/learn/decomposition/completion.rs                     matrix completion: ALS, SGD, soft-impute  [1 ts file]
recipes/learn/decomposition/sparse_coding/convolutional.rs    convolutional sparse coding and dictionary learning  [1 ts file]
recipes/learn/decomposition/sparse_coding/dictionary.rs       sparse coding, K-SVD, MOD, online dictionary learning  [1 ts file]
recipes/learn/linear/glm/fit.rs                               GLM objective and fit through the solver slot  [1 ts file]
```

## Notes

Totals: 45 crates, 572 modules, 533 TypeScript files mapped; 77 splits, 57 merges, 10 drops, 25 new-shape; 224 of 572 modules are [core-1].

### The corrections of 2026-11-14 and where they show

- **No master engine.** `math/graph/propagate` is withdrawn. `math/graph` has `structure` and `network` only. What
  graph algorithms share is one small utility, `structure/core/worklist.rs` (visit orders and worklists: FIFO, LIFO,
  priority, topological, level-synchronous); it is a helper, not an engine. `autodiff/graph.ts` (a function's
  computation graph as data) becomes `ad/core/graph.rs`, a record for display. EP, VMP, variational, MCMC, closed form
  and training loops each get their own engine in `infer/` or `methods/`. They share the vocabulary in `core/step`
  and these building blocks of mine: `dist/natural` (families, algebra, projection, Fisher, conjugacy, structured and
  Kalman Gaussian forms), `quad/tilted` (the EP integrator), `structure/combinatorial/order.rs` (elimination orders and
  tree decompositions), `ParamSet`, `ad`, and the optimisers.
- **Observability.** `step` holds the Stepper lifecycle (init, step, done, probes; a host drives it step by step or
  lets it run), the read-only Observer (on_init, on_step with a typed state view, typed events, on_done), cadence as
  wrappers on an observer, and Controllers (stop or steer) kept apart. The default observer keeps the final state.
  `run` holds the observers that keep things: a recorder (typed tape, columnar), a streaming observer (typed events
  pushed to the host as they happen), snapshots with after-the-fact probes, checkpoints, sessions, `Context`. No string
  channels, globs or subscriptions anywhere. The old consumer-requirement resolver is gone: a controller reads the typed
  state view directly, so nothing it needs can be switched off.
- **No fixtures or conformance corpus.** `laws:` lines are property tests and in-process comparison with numpy, scipy,
  torch, scikit-learn and the TypeScript library. `exposition/samples.ts` (sample records for the TS contract test) is
  dropped: Rust generates arbitrary records.
- **First branch.** Modules marked `[core-1]`: tensors (vmath, small, matrix, tensor), numerics, autodiff, distributions
  with `natural/` and bijectors, linear algebra, the primitives a functional NN layer needs, basic optimisers (SGD,
  momentum, Adam, AdamW and relatives as gradient transformations, schedules, one minimiser loop). The NN functional layer
  itself (ops, activations, losses) is the methods agent's (`methods/nn`, `workbench/evaluate/loss`); it stands on
  `tensor/ops`, `special/logistic`, `transform/conv_nd`, `matrix/blas3`, `dist/divergence` and `glm/deviance` (so that
  one module is core-1). Inside `numerics/` the provisional modules are the teaching ones (`linalg/elementary`,
  `calculus/{single,vector,complex,series}`), the spatial indexes, the PDE and BVP solvers, window functions, NUFFT, the
  tilted-moment integrator, the sparse direct solvers and the discrete-maths crate.

Per-crate counts are in each crate heading (`[core-1: k of n modules]`); the overview block marks them with `*` and `~`.

### (a) TypeScript files that did not fit, and what I propose

1. **`foundations` (15 files) is a teaching domain** (worked solutions with every step recorded). It is placed by
   capability, not as a crate of its own: number theory and combinatorics to `discrete`; vectors, coordinates,
   rotations, trigonometry, curves and surfaces to `geometry`; limits, series, vector calculus and complex analysis to
   `calculus`; elementary linear algebra to `linalg/elementary`; finite probability spaces to `dist/compose/finite.rs`.
   Its dependence on forward-mode AD (gradients, Jacobians, curvature) is replaced by a `Differentiable` trait in
   `calculus/field.rs` with finite-difference defaults that `ad` overrides, so numerics never import `ad`. The step
   records are typed results; the scene builders in `foundations/linear-algebra.ts` (`linearMapScene`,
   `gridTransformation`) are drawing and stay host-side.
2. **`scene/raster.ts`** (a software rasteriser) and `scene/projection.ts` are code, not records. They sit in the
   separate `scene` crate so `contracts` stays records only. Alternative: `recipes/perception/graphics`.
3. **Exposition files that compute.** `ecdf-band.ts` (band computation to `describe/summary/ecdf.rs`) and
   `stability-region.ts` (to `ode/analysis/stability.rs`) are split; the records stay in `contracts`. Not split but
   flagged: `chain-diagnostics.ts` holds its own ESS and R-hat (a declared copy of `sampling` diagnostics, X11), and
   `posterior-pairs.ts` and `posterior-comparison.ts` compute distances inside the record constructor. The infer agent
   should own those computations. `elbo-run-tape.ts` and `model-run-tape.ts` read inference tapes by path; they become
   typed probes in `run/session/views.rs` but depend on the infer engines' state views, so the infer agent may want them.
4. **Application-shaped graph files** (`growth`, `spreading`, `opinion`, `percolation`, `influence`, `sampling`) are the
   crate `graph/network`. Proposal: move to `methods/time` (stochastic processes) if the owner prefers; nothing in
   `structure` depends on them.
5. **Learners that lived in `optim`** go out of tier (see "Placements outside tiers"): matrix completion, dictionary
   learning, convolutional sparse coding, and the GLM objective and fit (`optim/glm.ts`; its IRLS stays as a solver mode
   in `optimise/smooth/irls.rs`). `online.ts` and `online-experts.ts` stay in `firstorder/online`; they could be
   `methods/decide` (bandits, experts).
6. **`stats/tests/independence.ts`** goes to `info/measure/dependence.rs` because it needs mutual information, and
   `stats` must not import `information` (X13). 1-D Wasserstein (`stats/tests/two-sample.ts`) calls `info/transport`.
7. **`numerics/quadrature/monte-carlo.ts` and `numerics/linalg/randomized.ts`** go to `rand` (`integrate.rs`, `matrix.rs`,
   `lowrank.rs`): they need samplers and sequences, and `rand` sits above `numerics`. `quad` and `linalg` stay deterministic.
   The spatial indexes that need randomness (LSH, HNSW levels, k-means++ seeding) draw from `base::key` and `special::ndtri`
   directly, so `geometry` does not depend on `rand`.
8. **`stats/_linear.ts`** (OLS with classical, HC0, HC1 and cluster covariances) merges into `linalg/solve/lstsq.rs`
   for the solve; the covariance types belong to `recipes/learn/linear` (`ols_fit`, X02).
9. **`information/_deflate.ts` and `deflate.ts`** (1,300 lines, a port of zlib) are kept in `coding/deflate.rs`. They could
   become a dependency on an existing crate; the cost is bit-exact output equal to zlib.
10. **Dropped (10 files):** adapters and facades that exist only because the TypeScript has `TensorLike`, plain arrays
    and thrown convergence errors; list below.
11. **Out of my domains, landing in my crates** (`map/_hints-for-other-agents.tsv`, 62 files, proposed): `dynamics/ode`
    and `dynamics/pde` into `ode` (34), `signal/windows` into `transform/window` (7), `message-passing/numerics` into
    `quad/tilted`, `quad/normal` and `small/chol` (13), `message-passing/core` families and truncated Gaussian into
    `dist/natural` (4), `pgm/gaussian-factor` and `dynamics/filtering/kalman` into `dist/natural/gaussian` (2), resampling
    schemes of `sampling/smc` and `dynamics/filtering/particle` into `rand/resample.rs`. The conjugacy copies in
    `probprog` and `pgm` should merge into `dist/natural/conjugate.rs`; I did not list them (not read).

### Proposed drops (10 files)

```
exposition/samples.ts  sample records for the TS contract test; Rust uses property-test generators of arbitrary records
tensor/ops/_coerce.ts  TensorLike coercion adapters (X27); Rust uses Into<Tensor> and views
numerics/_vector.ts  boundary adapters between tensors and number arrays (X27)
numerics/linalg/lapack.ts  plain-array facade (dpotrf, dgesv, ...) over the same kernels; Rust factorisations take views (X01, X27)
dists/multivariate/_coordinates.ts  one-line coordinate helper; indexing in Rust
stats/_util.ts  readers and scalar views of special CDFs (X03, X27)
optim/_catch.ts  failures are Result values in Rust
optim/_programming.ts  dense conversions and local solves (X01, X27); linalg and views replace them
optim/_vector.ts  tensor-like readers (X27)
graph/_run.ts  state codec for stepped processes; run::tape::serialise covers it
```


### (b) Capabilities the plan needs that the TypeScript lacks (marked `[NEW]` in the tree)

- **Arrays:** `vmath` (deterministic SIMD maths, fixed-order reductions, FMA policy), `small` (const-generic stack
  algebra), `matrix` (Vector, Matrix, views, blocked BLAS levels 1 to 3), tensor views, fused kernels, device trait.
- **Linear algebra, GP-grade:** the `LinearOperator` trait with Kronecker, block, low-rank plus diagonal (Woodbury),
  Toeplitz (Levinson) and composed operators; LDL and Bunch-Kaufman; rank-one Cholesky update and downdate; the SPD policy
  (fail, jitter ladder, eigen clip, modified); pivoted Cholesky; Nystrom; Hutchinson and stochastic Lanczos logdet;
  preconditioners; CSC, COO, sparse Cholesky and LU with orderings.
- **Quadrature:** `normal.rs` (one Gaussian expectation) and the batch API of the tilted-moment integrator.
- **Differentiation:** `hvp`, Gauss-Newton and Fisher-vector products, sensitivities of ODEs and fixed points, `Value` as a
  type with `no_grad` a type; primitive derive for elementwise rules; finite-difference check as a library module.
- **Distributions:** `natural/` as a whole (convert, algebra, KL, projection, Fisher, structured Gaussians, Kalman steps);
  `glm/loglinear.rs`; the `deviance` owner.
- **Optimisation:** capability traits, `Problem::from_fn`, negotiation with refusal reasons and `solver: auto`, gradient
  checks on every problem, the Genome trait, the solver matrix (four modules).
- **Vocabulary:** `Controller`, `Executor`, `Workspace`, cancellation, `Observer`, snapshots and probes, the streaming
  observer, the status and outcome vocabulary in one place.
- **Small items:** prime fields and polynomials over finite fields, `Sketch` trait with merge laws, elimination orders and
  tree decompositions (`structure/combinatorial/order.rs`), `structure/core/worklist.rs`, `transform/plan.rs`.

### (c) Duplicates merged: family to single owner module

Files of my domains are listed in the `merged` counts of the tree. The audit's other copies (in domains owned by other
agents) must map to these owners:

```
X01 dense solve/inv/logdet copies      linalg/factor/cholesky.rs, lu.rs, policy.rs; linalg/solve/lstsq.rs
X02 least squares copies               linalg/solve/lstsq.rs (weights, ridge, method); covariances in methods linear
X03 scalar special function copies     special/normal.rs, gamma.rs, erf.rs, logistic.rs
X04 Hermite rescale wrappers           quad/normal.rs, quad/rules.rs
X05 four tilted-moment integrators     quad/tilted/* (window, panel, moments, product, rule, batch)
X06 trapezoid and Gauss-Legendre       quad/newton_cotes.rs, quad/rules.rs
X07 root finders and 1-D minimisers    roots/bracket.rs, open.rs, minimise1d.rs
X08 backtracking and step halving      linesearch/backtrack.rs, wolfe.rs; firstorder/loop/minimizer.rs
X09 sigmoid, softplus, logsumexp       special/logistic.rs
X10 quantile, rank, binning            describe/summary/quantile.rs, rank.rs, histogram.rs
X11 autocovariance and ACF             describe/association/acf.rs
X12 squared and pairwise distances     geometry/distance/pairwise.rs; kernel Gram is the methods agent's
X13 KDE bandwidth factors              nonparam/bandwidth.rs
X14 private RNGs and hash mixers       base/key/key.rs, philox.rs, hash.rs; rand/continuous.rs
X15 particle resampling                rand/resample.rs
X16 bootstrap and permutation loops    describe/resample/{bootstrap,permutation,jackknife}.rs
X17 hand-written optimiser loops       firstorder/loop/minimizer.rs
X18 Gaussian algebra in five forms     dist/natural/gaussian/{canonical,moment,structured,condition,kalman}.rs
X19 EP implemented four times          the engine is infer's; its numbers are dist/natural/* and quad/tilted/*
X20 entropy, MI, KL, Wasserstein, deviance
                                       info/measure/discrete.rs, dist/divergence.rs, info/transport/wasserstein.rs, glm/deviance.rs
X21 union-find, heaps, Viterbi         structure/ds/union_find.rs; base/heap.rs; trellis Viterbi is infer's
X22 D3 to D14 pairs                    minHash/LSH: geometry/spatial/lsh.rs; maximalCliques: structure/combinatorial/clique.rs;
                                       convexHull: geometry/shape/polygon.rs; sinkhorn: combinatorial/transport.rs;
                                       remez: interp/approx/remez.rs; alphaBeta, policyEvaluation, maze, point processes: not mine
X23 global optimisers and metaheuristics   global/* with global/population/genome.rs (to confirm when search is read)
X24 B-spline bases and penalties       interp/basis/bspline.rs and penalty.rs (the AD form is `ad` over the same code)
X27, X28 array adapters, five matrix records   matrix/matrix.rs and view.rs
X30 status vocabulary                  base/status.rs
X32 two trace-schema styles            run/observe/schema.rs (one declaration per engine)
X33 same name, different meaning       prefix by crate; no two `sinkhorn`, `gaussian_kl`, `mutual_information` at one level
```

### (d) Questions for the owner

1. **Group order inside `math/`.** I list `prob`, `optimise`, `stats`, `information`, `graph`; the skeleton listed `stats`
   before `optimise`. `stats/estimate` (maximum likelihood, extreme-value fits) minimises through `optimise`. The
   alternative that keeps the skeleton order is moving `estimate` into `optimise`. Which?
2. **`Key`, Philox and the hash mixers live in `base`, not `rand`,** so that `step`, `params` and `run` (all in `foundation/`)
   can hold keys without depending on the samplers. `rand` keeps the samplers. Agreed?
3. **`Dtype` and `Shape` live in `base/vocab`** (the plan's L0), so that `contracts` and `run` can describe buffers
   without the tensor crate. `tensor` re-exports them. Agreed?
4. **Derivative rules live in `ad/rules`,** not beside each numerical function, so `special`, `linalg`, `transform` and
   `quad` stay free of `ad`; they ship `f, f', f''` kernels and structured types, and `ad` wraps them. OK?
5. **Depth.** `dist/natural/families/` and `dist/natural/gaussian/` are one level deeper than tier/group/crate/folder/file,
   because you asked for everything natural under `dist/natural/`. Accept, or promote them to crate-level folders?
6. **Where do the step-recording teaching modules go** (`linalg/elementary`, `calculus/{single,vector,complex,series}`,
   `geometry/diffgeom`): numerics as drawn, or a `methods/teaching` area? They are provisional either way.
7. **Rasteriser in `scene`** (base), or in `recipes/perception/graphics`?
8. **`graph/network`** in `math/graph`, or moved to `methods/time`?
9. **Heap in `base`, union-find and skip list in `graph/structure/ds`.** The heap is needed below `graph` (Huffman, branch
   and bound); the others are not. Fine?
10. **Optimal transport split:** solvers (transportation simplex, Sinkhorn) in `optimise/combinatorial`, distances and
    barycentres in `information/info/transport`. Fine, or all of it in `information`?
11. **DEFLATE:** keep the zlib port, or depend on an existing crate?
12. **Controllers.** `Controller` can stop or steer; should `Stepper`s expose a typed steering interface (for example a
    step-size or learning-rate override) or only stop and checkpoint? I wrote stop and steer with the steering set left
    to each engine.
13. **Core-1 and the NN functional layer.** It is not in my domains. Please confirm it lives in `methods/nn/functional` (and
    losses in `workbench/evaluate/loss`) and that it may depend on `special/logistic`, `dist/divergence` and `glm/deviance`.
