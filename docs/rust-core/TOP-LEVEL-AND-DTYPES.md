# Top-level structure, op identity and dtypes

Written 2026-11-14 after your reaction to the TOC: the high-level table is off-putting, `math/prob/glm` is wrong ("GLM is a
model, not core maths"), "base math is dreadful", you do not want a static numeric id per op, and you asked whether we have
good methods for dtypes (bool, int, float, complex) and promotion. The module-level detail you said looks good, so the
proposal below only re-cuts the top two levels and does not touch the modules.

## 1. What is wrong with the top levels, honestly

The tiers `base/`, `math/`, `infer/`, `methods/`, `workbench/` came from `skeleton.md`, which I wrote to divide the work
among agents and to give a dependency order. They are not capabilities, and I told you the layout should not be assumed from
the old one. Specific problems:

| where                                           | problem                                                                                                                                                                                                                                                                           |
| ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `base/` versus `math/`                          | the split is arbitrary: why is `numerics` in `base/` but `optimise` and `stats` in `math/`? "base" also holds `foundation`, which contains `scene` (rendering records) next to `step` (the stepper)                                                                               |
| `base/foundation/base`                          | a grab bag: errors, status, keys, hash mixers, JSON, a registry, a heap, constants, float emulation                                                                                                                                                                               |
| `math/prob/glm`                                 | a GLM is a model (an objective plus a solver). Its parts belong elsewhere: link functions with the scalar functions, exponential-dispersion families, variance functions and deviance with the distributions, and the model and its IRLS and other solvers with the linear models |
| `math/graph/network`                            | growth, spreading, opinion, percolation and influence are network-science models, not core maths                                                                                                                                                                                  |
| `math/information/coding`                       | LDPC, Reed-Solomon and deflate are applications of information theory, not core                                                                                                                                                                                                   |
| `math/stats`                                    | descriptive statistics, resampling and density estimation are core; much of tests and designs is a method area                                                                                                                                                                    |
| `base/foundation/scene`                         | rendering records (host-facing) in the foundation                                                                                                                                                                                                                                 |
| `infer/contract`, `infer/family`, `infer/suite` | names that say nothing; the suites (oracles, atoms, validation campaigns) are test material, not a library group                                                                                                                                                                  |

## 2. A re-cut that follows your own vocabulary

Your words for what a run is: model, engine, data, observer; and "recipes" for the named methods built on the core. Eight
top-level directories, named by what is in them:

```
core/          the shared vocabulary and the lifecycle
numeric/       everything that computes numbers; the kernel set of the first branch
probability/   distributions (with the natural parameterisation), statistics, information measures
structures/    discrete structures: graphs, number theory and finite fields, sketches, coding
engines/       the ways of solving: optimisation, analytic, MCMC, EP and message passing, variational, SMC, exact,
               neural training, search, planning, reinforcement learning
recipes/       the named methods: linear models and GLMs, GAMs, SVMs, GPs, trees, clustering, decompositions, time series,
               networks, agents, symbolic and logic, text, vision (a recipe is model + engine + data, no new numerics)
workbench/     evaluation and selection (splits, metrics, validation, tuning), data and datasets
surface/       the registry and the bindings
```

Groups and crates below them (the crates are the ones the agents already wrote; this table only says where they sit):

| new place                                                                                        | crates (from the current tree)                                                                                                                                                                                                                                                                                                                                        |
| ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `core/`                                                                                          | `base` (errors, status, outcome, tolerances, estimate), `key` (Key, Philox stream, hash mixers, split out of `base`), `params` (parameter containers, constraints, spaces), `step` (stepper, observers, controllers, budgets, stop rules), `run` (recorders, sessions, snapshots), `contracts` (records that cross hosts, including scene and structure descriptions) |
| `numeric/array/`                                                                                 | `dtype` (the dtype system, section 4: new), `tensor`, `small`, `view` (the vector and matrix views), `vmath`                                                                                                                                                                                                                                                          |
| `numeric/linalg/`                                                                                | `dense`, `structured`, `sparse`, `factor` (factorisations), `solve` (the current `linalg` crate split by capability)                                                                                                                                                                                                                                                  |
| `numeric/functions/`                                                                             | `special` (gamma and beta families, error functions, Bessel, Lambert W, polygamma, elliptic), `link` (logit, probit, complementary log-log, and the other link functions)                                                                                                                                                                                             |
| `numeric/calculus/`                                                                              | `quad` (integration rules, adaptive, the tilted-moment integrator, cubature), `ode` (ODE and PDE steppers), `differentiate` (finite differences), `roots` (root finding and systems)                                                                                                                                                                                  |
| `numeric/transform/`                                                                             | a group of crates named by transform family (section 5): `fourier`, `convolution`, `window`, `wavelet`, `orthogonal`, `integral`, `timefreq`                                                                                                                                                                                                                          |
| `numeric/approximation/`                                                                         | `interp` (interpolation, splines, bases), `poly` (polynomials, Chebyshev and minimax approximation)                                                                                                                                                                                                                                                                   |
| `numeric/geometry/`                                                                              | `distance`, `hull`, `spatial` (kd-tree, ball tree), `curves`                                                                                                                                                                                                                                                                                                          |
| `numeric/diff/`                                                                                  | `ad`                                                                                                                                                                                                                                                                                                                                                                  |
| `numeric/random/`                                                                                | `rand`                                                                                                                                                                                                                                                                                                                                                                |
| `numeric/functional/`                                                                            | NEW, first branch: activations, convolution, pooling, attention and normalisation as functions, initialisers, functional losses (from `nn/functional` and `losses`)                                                                                                                                                                                                   |
| `probability/dist/`                                                                              | `dist` with `natural/`, `bijector`, `compose`, `conjugacy`, exponential-dispersion families and deviance (from `glm`)                                                                                                                                                                                                                                                 |
| `probability/stats/`                                                                             | `describe`, `resample`, `density` (KDE), `estimate`, `hypothesis`, `nonparam`, `design`                                                                                                                                                                                                                                                                               |
| `probability/information/`                                                                       | `info` (entropy, mutual information, divergences from tables, transport distances)                                                                                                                                                                                                                                                                                    |
| `structures/`                                                                                    | `graph` (from `graph/structure`), `discrete` (number theory, combinatorics, finite fields), `sketch`, `coding`                                                                                                                                                                                                                                                        |
| `engines/optimise/`                                                                              | `problem`, `linesearch`, `smooth`, `composite`, `lsq`, `constrained`, `first_order` (SGD, Adam, AdamW and the rest, first branch), `global`, `combinatorial`, `solver_matrix`                                                                                                                                                                                         |
| `engines/infer/`                                                                                 | `exact`, `mcmc`, `message` (EP, VMP, BP), `variational`, `point`, `population`, `evidence`, plus the shared vocabulary (`model`, `density`, `posterior`, `diagnostics`, `planner`)                                                                                                                                                                                    |
| `engines/neural/`                                                                                | the neural training engine (trainer, callbacks as controllers and observers, data loaders)                                                                                                                                                                                                                                                                            |
| `engines/decide/`                                                                                | `search`, `plan`, `bandit`, `rl`, `deep_rl` engines                                                                                                                                                                                                                                                                                                                   |
| `recipes/learn/`                                                                                 | `linear` (OLS, ridge, lasso, **GLMs**, ordinal, multinomial, robust), `gam`, `svm`, `kernel`, `gp`, `tree`, `ensemble`, `cluster`, `mixture`, `decomposition`, `manifold`, `covariance`, `survival`, `structured` (CRFs), and so on                                                                                                                                   |
| `recipes/nn/`                                                                                    | layers, modules, models                                                                                                                                                                                                                                                                                                                                               |
| `recipes/time/`, `recipes/decide/`, `recipes/reason/`, `recipes/perception/`, `recipes/network/` | the application areas: signals and time series, environments and games, logic and symbolic, text and vision, network science                                                                                                                                                                                                                                          |
| `workbench/evaluate/`                                                                            | `split`, `metrics`, `score`, `validate`, `tune`, `calibrate`, `fairness`, `explain`, `causal`                                                                                                                                                                                                                                                                         |
| `workbench/data/`                                                                                | `schema`, `dataset`, `generate`, `real`, `prepare`                                                                                                                                                                                                                                                                                                                    |
| `workbench/suites/`                                                                              | test material shipped separately: oracles, EP atoms, VI suite, validation campaigns                                                                                                                                                                                                                                                                                   |
| `surface/`                                                                                       | `registry`, `bindings`                                                                                                                                                                                                                                                                                                                                                |
| `teaching/`                                                                                      | the step-recording teaching modules (`linalg/elementary`, `calculus/single`, `series`, `geometry/diffgeom`), kept apart from the numerics                                                                                                                                                                                                                             |

What this fixes: no `base`/`math` split; GLM is a recipe (its families and links sit with distributions and special
functions); network science, coding and teaching modules sit outside the core; the suites are not in the library groups; and
the first branch is easy to see: `core/`, `numeric/`, `probability/dist`, `engines/optimise/first_order`.

What it does **not** settle: whether `recipes/` is a set of crates or data and examples only (if recipes define no numerics,
they could be a registry of configurations). It also does not remove the layering problem the workbench agent found
(`metrics` and `loss` are imported from low tiers): the fix there is that losses and per-sample scoring functions are part of
`numeric/functional`, and `workbench/evaluate` holds the evaluation machinery above them.

The rewrite of paths is mechanical (a prefix table applied to the maps and trees) and I can do it after the methods agent
finishes and you have chosen.

## 3. Op identity: no static numeric ids

You do not want `exp = 1, log = 2`, and I agree. The POC's contract table (op codes in `schema.json`) is the thing to avoid,
because every number is another table to keep equal in three languages.
- **In Rust, an op is a type, not a number.** The built-in operations are a Rust `enum Op` (or one struct per primitive
  implementing a `Primitive` trait). The in-memory discriminant is an implementation detail that no host, file or contract
  ever sees.
- **Open set for extension.** The tape node is `Builtin(Op)` or `Custom(Box<dyn Primitive>)`, so a user (or a Rust plugin) can
  add a primitive with its forward, jvp and vjp rules without touching a central table.
- **Across hosts, ops are functions.** Python calls `omai.exp(x)`, TypeScript `exp(x)`; a host never passes an op number. The
  bindings are generated from the registry, so the list of functions is one declaration.
- **If a graph or tape has to be serialised** (exporting a traced function, saving a run), it is written with **stable
  names** (`"exp"`, `"matmul"`) generated from the enum by a derive, with a schema version in the header. A name is
  self-describing and readable; a number is neither.
- **Typed ids elsewhere** (fields of observation schemas, methods in a registry) are generated handles, never hand-numbered.

## 4. dtypes, kinds and promotion

What the TypeScript library does today: four dtypes (float64, float32, int32, bool; complex in a few files), with the full
16-pair promotion table checked in the tensor review, weak scalars, and casts with explicit saturation rules. What the
references do (from memory, to be checked against their docs before we copy a rule):

| system                 | rule for mixed kinds                                                                                                                                                                         | notes                                                                                    |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| **NumPy**              | promote to a type that holds both: int32 with float32 gives float64                                                                                                                          | NumPy 2 makes Python scalars "weak", so `float32_array + 3.0` stays float32              |
| **JAX**                | a lattice with kind order bool, ints, floats, complex; an int with a float gives the float, width kept: int64 with float16 gives float16                                                     | Python scalars are "weak"; no value-based casting; default float is f32 unless x64 is on |
| **PyTorch**            | three categories (bool, integer, floating, complex): the higher category wins and keeps its dtype; dimensioned tensors outrank zero-dimensional ones and Python scalars of the same category | similar to JAX for int with float                                                        |
| **Array API standard** | defines promotion within a kind; mixed int and float is left unspecified                                                                                                                     | the common subset                                                                        |

### 4.1 Internal representation

- **A dtype is `(kind, width)`:** kinds are `Bool`, `UInt`, `Int`, `Float`, `Complex`; the supported set is a small enum
  (`Bool, U8, I32, I64, F32, F64, C64, C128`, with `F16` and `BF16` as storage types computed in f32 later). The enum has
  `kind()`, `bits()`, `is_float()`, `to_real()` (c128 to f64) and `to_complex()`. No numbers are exposed.
- **Storage is an aligned byte buffer plus a dtype tag**, as in NumPy and Arrow, and typed views are taken by
  `bytemuck`-style casts. This avoids a 12-variant storage enum, and it is what DLPack, NumPy and typed arrays expect.
- **Kernels are generic over an `Element` trait** (`f64`, `f32`, `i32`, `i64`, `u8`, `bool`, `Complex<f32>`,
  `Complex<f64>`) with sub-traits `Float`, `Integer`, `ComplexLike`. One macro dispatches once per op on the dtype tag and
  calls the monomorphised kernel; the inner loops know their type.
- **Complex numbers are interleaved `(re, im)` pairs** (the layout of NumPy, FFT libraries and LAPACK), with kernels over
  `Complex<T>`. Autodiff for complex follows one documented convention (the one JAX and PyTorch use: gradients of real
  losses with respect to complex inputs are conjugate-Wirtinger).

### 4.2 Promotion

- **Result dtype of a binary op = the join in the kind lattice, width kept from the higher kind** (the JAX and PyTorch rule):
  bool < integer < float < complex; two operands of one kind take the wider width; operands of different kinds take the higher
  kind with that operand's width, except that a complex result is at least as wide as the float it contains (f64 with c64 gives
  c128). This departs from NumPy only for int with float (int32 with float32 stays float32 here, float64 in NumPy). It is the
  rule that does not silently widen float32 networks, and the departure is documented and tested.
- **Weak scalars:** a host number (a Python or JavaScript number, a literal in Rust) has no dtype of its own and takes the
  other operand's (a float literal with an int tensor gives the library's default float, f64). The library already has this.
- **Default float is f64** (not configurable per call; a context setting for networks that want f32).
- **Each op declares its signature rule from a small set**, as data in its definition, never as a table of ids:

  | rule                        | examples                                | result                                                                                                                                                                    |
  | --------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | arithmetic                  | `add`, `sub`, `mul`, `maximum`          | promoted dtype; bool with bool in `add` and `mul` is to be decided (NumPy gives logical or and logical and, and rejects subtraction; promoting to int is the alternative) |
  | true division               | `div`                                   | float (ints become the default float)                                                                                                                                     |
  | integer division and modulo | `floor_div`, `mod`                      | promoted dtype, integer stays integer                                                                                                                                     |
  | float function              | `exp`, `log`, `sin`, `erf`              | float of the input's width; ints and bools become the default float                                                                                                       |
  | comparison                  | `less`, `equal`                         | bool, inputs promoted                                                                                                                                                     |
  | logical                     | `and`, `or`, `not`                      | bool only                                                                                                                                                                 |
  | bitwise and shifts          | `bitand`, `shl`                         | integers and bool                                                                                                                                                         |
  | reduction                   | `sum`, `prod`, `mean`                   | sum and prod keep integer width with wrapping (documented); mean is float; accumulation of floats in float64 internally (as the tensor fix already does for float32)      |
  | complex only                | `conj`, `real`, `imag`, `abs` (to real) | defined by kind                                                                                                                                                           |

- **Mixed kernels are not written.** Inputs are cast to the promoted dtype by one cast kernel and the same-type kernel runs
  (with fused versions only where a profile shows the cast cost). This avoids the N-squared growth of mixed-type kernels.
- **Casts are specified once** (`cast.rs`): float to int truncates and saturates with NaN to zero (the NumPy-on-arm64 and JAX
  convention chosen in the tensor fixes), int to smaller int wraps, to bool is `!= 0`, complex to real is an explicit `real`.
- **Overflow:** integer arithmetic wraps (two's complement), tested against NumPy; float overflow is infinity.

### 4.3 What the hosts see

| host       | dtypes                                                                                                                                                                                                                                                                                                                                                      |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Python     | all, through NumPy dtypes and DLPack                                                                                                                                                                                                                                                                                                                        |
| TypeScript | `Float64Array`, `Float32Array`, `Int32Array`, `Uint8Array` (bool and u8); complex as interleaved `Float64Array`; `i64` is awkward (WebAssembly passes it as a `BigInt`, `BigInt64Array`) so it is an internal and Python dtype, with index arguments passed as i32 or f64 in the browser; `Float16Array` is a recent addition to JavaScript (check support) |

### 4.4 Questions

1. Is the JAX and PyTorch promotion rule (kind lattice, width kept) acceptable, given that it departs from NumPy for int with
   float? The alternative is NumPy's rule, which widens float32 networks when mixed with int64 indices.
2. Which dtypes are in the first branch: `Bool, I32, I64, F32, F64, C128` (and `U8`, `C64`)? F16 and BF16 as storage only?
3. Is f64 the default float for everything, with f32 chosen explicitly in the neural code?
4. Op identity: enum plus custom primitives, names on serialisation, no numeric tables. Agreed?

## 5. Transforms, precisely (your question)

You are right that "transform" says more than the crate holds. Today the numerics have only the Fourier family (FFT in its
variants, DCT and DST, a non-uniform FFT), convolution and padding; window functions are in `signal`; wavelets (DWT, SWT, CWT,
denoising) and the time-frequency tools (short-time Fourier, Gabor, Wigner, constant-Q, cepstrum) are in `signal`; the Laplace
and z transforms exist only as tables of transform pairs and rational-function evaluators in `systems`; Chebyshev spectral
methods are inside `dynamics/pde`. I found no numerical Laplace inversion, Hankel, Mellin or Radon transform, and I did not
find a dedicated Hilbert transform (check `signal`).

What a transform is, for our purposes: **a linear map with a fast algorithm, an inverse and an adjoint**. That definition
sorts the cases, and it gives the crate a shared shape:

```rust
trait LinearTransform {
    fn forward(&self, x: &Tensor, axes: &[isize], norm: Norm) -> Tensor;       // Norm: Backward, Forward, Ortho (NumPy's convention)
    fn inverse(&self, x: &Tensor, axes: &[isize], norm: Norm) -> Tensor;
    fn adjoint(&self, ct: &Tensor, axes: &[isize], norm: Norm) -> Tensor;       // so the vjp rule is not written per transform
    fn plan(&self, shape: &[usize]) -> Plan;                                    // cached by shape and kind
}
```

Because every transform is linear, its derivative rule is its adjoint, so reverse-mode differentiation through any of them
comes from the trait, not from a hand-written rule each. One `Norm` enum replaces the several conventions.

Precise crates (all under `numeric/transform/`):

| crate         | contents                                                                                                                                                                                                                                       | status                                                                                                                                |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `fourier`     | complex, real and Hermitian FFT; N-D; DCT and DST types 1 to 4; non-uniform FFT; Hartley; fractional Fourier later                                                                                                                             | first branch for FFT, DCT, DST                                                                                                        |
| `convolution` | direct, FFT and overlap-add convolution and correlation; the deep-learning convolution with stride, padding, dilation and groups; padding modes (convolution is not a transform, but it lives next to the FFT because it is implemented by it) | first branch                                                                                                                          |
| `window`      | window functions (cosine sum, Kaiser, Gaussian, Tukey, DPSS), equivalent noise bandwidth                                                                                                                                                       | first branch                                                                                                                          |
| `wavelet`     | DWT, inverse DWT, stationary and packet transforms, CWT, the filter families (Daubechies, symlets, coiflets, biorthogonal); thresholding and denoising stay in `signal`                                                                        | second branch (exists in TypeScript)                                                                                                  |
| `orthogonal`  | fast Walsh-Hadamard, Haar, Chebyshev and Legendre polynomial transforms and the fast Chebyshev transform used by spectral PDE methods                                                                                                          | second branch (pieces exist)                                                                                                          |
| `timefreq`    | short-time Fourier, Gabor, Wigner-Ville, constant-Q, cepstrum, spectrogram kernels (the analysis methods stay in `recipes/time/signal`)                                                                                                        | second branch (exists in `signal`)                                                                                                    |
| `integral`    | NEW: numerical inverse Laplace (Talbot, Gaver-Stehfest, Euler and de Hoog), characteristic-function inversion (Gil-Pelaez), Hankel and Mellin transforms, the Hilbert transform through the FFT, Radon and its inverse                         | later; useful for distributions with no density but a Laplace or characteristic function (sums of lognormals, queues, Lévy processes) |

What stays out of `numeric/transform/`:
- the Laplace and z transform **as rational-function algebra** (poles, zeros, transfer functions, tables of pairs): that is
  system theory and stays in `recipes/time/systems`;
- learned orthogonal transforms (PCA, ICA, NMF, dictionary learning): decompositions, in `recipes/learn`;
- the number-theoretic transform: a finite-field algorithm, in `structures/discrete`.

Questions: is this split (precise crates, a shared `LinearTransform` shape, only the Fourier family and convolution and windows
in the first branch) what you meant? Should `timefreq` and `wavelet` kernels live in `numeric/transform` (my suggestion, since
they are fast linear transforms) or stay with the signal methods?
