# Plan: a Rust core for omai, with Python and TypeScript (WebAssembly) bindings

Written 2026-11-14. It consolidates the two earlier side-quest notes (`ep-on-the-gpu.md`, `ep-native-core-rust-cpp.md`, both
kept) and your message of the same day. This folder is ignored by git. The companion file is `DSL/README.md` (the language
question). Nothing here is decided or started. Statements marked (guess) are estimates to be measured, and statements marked
(memory) are things I recall about outside tools and have not checked this session.

## 0. Summary, and where I would change the proposal

What you described: all numerical work lives in Rust; Python and TypeScript are bindings over it (WebAssembly for the
browser); shared "contracts" say what crosses between functions and languages; a single description of the library
generates the wrappers so that nothing is written twice; rendering stays local to each host.

I agree with the shape. Four places where I would push back or sharpen it:
1. **Port whole computations, not single operations.** A WebAssembly tensor backend that the TypeScript engine calls
   operation by operation would win very little, because each call crosses the JavaScript/WebAssembly boundary and copies
   or wraps a buffer. The engine already has a backend seam (`tensor/backend.ts`, the kernel vocabulary), and it is tempting
   to start there. I would not. The gain comes when a whole run (an EP sweep, an L-BFGS solve, an MCMC chain, a training
   loop) happens inside Rust and only the results and the tape come back. So the unit of porting is a domain with its
   tensors and autodiff inside it, and the host calls at the level of "run this algorithm".
2. **Not two libraries; two tiers plus one description.** Pure core crates that know nothing about Python or JavaScript;
   one **contracts** crate they all share; and **one surface description** (a registry of everything exported) from which the
   Python and WebAssembly wrappers, the type stubs, the documentation and the cross-language tests are generated. You would
   never write a wrapper by hand, so there are never two flavours to keep in step.
3. **The DSL question has three different answers for three different needs** (section 6 and `DSL/README.md`): the API
   description is best done as Rust attributes (the Rust is the source); recipes (a Gaussian process is a kernel plus a
   likelihood plus a solver) are best done as schema-checked data, which the library already half has; and a text _model
   language_ in the style of Stan is worth building only for probabilistic models, where the syntax earns its keep. A single
   universal DSL that generates code in every language is the part I would not build first.
4. **Do not port everything, but datasets and the description of what to draw are core, not optional.** About 555k of the 777k lines of TypeScript source are numerical or inference code worth
   moving (table in section 2). The rest (rendering views, scenes, the site, text, symbolic algebra, GOFAI) should stay in
   TypeScript until there is a reason to move it. The TypeScript engine stays as the specification and the test oracle while
   each module is ported, and is retired module by module as parity is proven.

The reward is more than speed: results that are bit-identical between Python, the browser and native, because Rust can use
one deterministic maths library everywhere (section 8). The CI failure on arm64 against x64 earlier in this project came
from exactly that difference in the JavaScript engines' `Math.exp`.

## 1. Principles

- **The behaviour lives in Rust, once.** Host wrappers only convert arguments, give keyword and option ergonomics, and
  expose handles. If a wrapper contains an `if` that matters, it belongs in Rust.
- **Contracts are data or traits, not conventions.** Every thing that crosses a boundary is either a plain function signature
  or a schema-checked type from the contracts crate (section 4).
- **The existing tests are the specification.** The golden fixtures (made by the Python oracle with numpy and scipy), the EP
  and VI digests, and the `@example` outputs are language neutral. Each ported module must reproduce them before the
  TypeScript version of that module is retired.
- **Port in the order of the dependency graph**, bottom up, with the layering check carried over (no cycles).
- **Render is local, its description is shared.** Figures, React and the site stay in TypeScript and consume typed records and `describe()` results that Rust produces (section 1.1).
  A Python user gets the same records and draws them with a Python plotting library, if and when that is wanted.
- **Light on the machine.** Rust builds are heavy. The agents' rules (one heavy process at a time, niced, limited jobs) apply
  to `cargo` too (section 12).

## 1.1 Datasets and the way every model is shown (added after your note)

You pointed out that datasets should be in the core too, so that every model has the same options for how it is rendered, and
that this is one case of the general rule: everything is in the new way of thinking. I agree, and it changes two things in this
plan.
- **Datasets and data move early (P0), not late.** A dataset in omai is a parameterised generator whose knobs are a `Space`
  and which carries its _truth_ (the true posterior, the Bayes error, the true changepoints). Every estimator, inference
  method, metric and figure takes one, and a Python user needs the same datasets with the same seeds as the browser. So `data`
  (schemas, splitters, the generator contract) and `datasets` (the registry of generators with tags) go in the foundation
  layer, right after `random` and `space`. The same key gives the same data in every host, bit for bit (section 8).
- **The description of what to show is core.** The render code stays local to each host (a figure is domain specific and
  differs between a browser, matplotlib and a terminal). What must be shared is the _description_: for a dataset, a model or a
  fitted method, a typed answer to "what are your natural views?". Concretely, the contracts crate holds the exposition records,
  the `Scene` and `Structure` types and a `describe()` function on `Dataset`, `Model`, `Fitted` and `Algorithm` that returns the
  list of views it offers (a scatter of the data with its truth, the posterior over the parameters, the loss curve from a trace
  path, a factor graph) with the paths and fields each reads. Every host then draws the same set of views from the same
  description, and a new model gets the standard views by implementing `describe()` once.

This is the existing contract 13 (`Scene`, `Structure`, `describe()`) and the `exposition` contract, moved from "TypeScript
types the render package reads" to "contracts every host reads". The drawing is not ported.

## 2. What moves and what stays

Line counts are non-test TypeScript source in `packages/engine/src/lib` today (rounded). Tests add about 245k lines, most of
which become fixtures and property tests that are reused rather than rewritten.

| priority                    | domains (lines of source)                                                                                                                                                                           |      about | note                                                                                                                                                                                                            |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------: | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P0 foundation               | base, tensor 8k, autodiff 3k, random 2k, numerics 32k, trace 4k, space, context, **data 7k and datasets 22k**                                                                                       |        79k | everything else stands on these. The hard design is here (section 5)                                                                                                                                            |
| P1 maths and inference      | dists 13k, optim 35k, kernels 4k, gp 5k, linear 12k, sampling 12k, probprog 91k, message-passing 23k, information 9k, stochastic 11k, dynamics 33k, pgm 30k, stats 19k                              |       296k | the heaviest users of compute. Where the speed shows                                                                                                                                                            |
| P2 learning and signals     | learn 41k, nn 37k, trees, ensembles, svm, cluster, decomposition, manifold, covariance, kernel-methods, gam, survival, timeseries 12k, signal 21k, losses, metrics 12k                              |       180k | large, regular, and mostly built on P0 and P1                                                                                                                                                                   |
| P3 later, or maybe never    | agents, rl, environments, worlds, games, logic 18k, symbolic 12k, search, graph 15k, text 15k, vision 13k, explain, fairness, causal, tune, systems, fields, sketches, rules, patterns, foundations | about 180k | port when a use needs the speed or the Python access                                                                                                                                                            |
| records move, drawing stays | exposition 9k, scene 3k, graphics 6k                                                                                                                                                                |            | the typed _descriptions_ (exposition records, `Scene`, `Structure`, `describe()`) move to the contracts crate and the core; the drawing code (render, React, the site, pocs, showcase, meta) stays in each host |

Splines and distances live inside `numerics`, `gam`, `kernels` and `signal` today; they move with their domains. I would add
a small `omai-distance` crate early (pairwise distances are a kernel and a hot loop, and every clustering, GP and manifold
method uses them).

## 3. Architecture

```
                         hosts (written once each, thin)
   +---------------------+  +---------------------+  +----------------------+
   | Python package      |  | npm package         |  | native Rust users    |
   | omai (PyO3 module,  |  | omai-engine (wasm,  |  | (examples, benches,  |
   | .pyi stubs, numpy,  |  | .d.ts, typed arrays,|  | CLI)                 |
   | DLPack)             |  | worker helpers)     |  |                      |
   +----------+----------+  +----------+----------+  +----------+-----------+
              |   generated from the surface registry (one source)  |
   +----------v------------------------v-------------------------------v-----+
   | omai-surface: registry of exported functions, estimators, algorithms,   |
   |   models; attribute macros; generators for pyo3, wasm-bindgen, stubs,   |
   |   docs, examples, conformance tests                                     |
   +-----------------------------------+-------------------------------------+
                                       |
   +-----------------------------------v-------------------------------------+
   | core crates (pure Rust, no binding code), one per domain, no cycles:    |
   |  base  tensor  autodiff  random  numerics  distance  dists  optim       |
   |  kernels  gp  trace  space  probprog  message-passing  learn  nn  ...   |
   +-----------------------------------+-------------------------------------+
                                       |
   +-----------------------------------v-------------------------------------+
   | omai-contracts: the shared language (Tensor, Key, Space, TraceSchema,   |
   |   trace events, Distribution descriptors, ModelSpec graph, Exposition   |
   |   records, Estimate, Error). serde + schemars derive, TS and Python     |
   |   types generated from here                                             |
   +-------------------------------------------------------------------------+
```

Repository layout (a Cargo workspace beside the existing packages):

```
crates/
  omai-contracts/   omai-base/   omai-tensor/   omai-autodiff/   omai-random/   omai-numerics/
  omai-dists/   omai-optim/   omai-kernels/   omai-gp/   omai-trace/   omai-space/
  omai-probprog/   omai-mp/   omai-learn/   omai-nn/   ...         (one crate per lib/ domain)
  omai-surface/     the registry and the macros
  omai-py/          the PyO3 module (generated shims plus a little hand-written glue)
  omai-wasm/        the wasm-bindgen module (same)
packages/engine/    becomes a facade over omai-wasm, then shrinks
```

Why a crate per domain: it mirrors the library's folders, keeps compile times local (a change in `gp` rebuilds `gp` and
what depends on it), and lets a WebAssembly build include only the domains a page needs (section 7).

## 4. Contracts

You asked what the shared language is and where it is needed. The answer has three tiers.

**Tier 0: the signature is the contract.** A pure numerical function (`logsumexp`, `cholesky`, `gammainc`, a distance)
takes tensors and numbers and returns tensors and numbers. Nothing more is needed; PyO3 and wasm-bindgen carry the types.
This covers most of numerics, tensor ops, distances and special functions.

**Tier 1: schema-checked data.** Things that are configurations or results and must mean the same in every language. They
are Rust structs and enums with `serde` and `schemars` derives in `omai-contracts`; the TypeScript types and the Python
types (pydantic models or dataclasses, plus `.pyi`) are generated from them, so a field cannot be renamed in one place only.

| contract                                 | what it holds                                                                                  | wire form                                                                                                              |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `Tensor`                                 | dtype, shape, buffer                                                                           | a handle in the host plus a zero-copy view: DLPack or the buffer protocol in Python, a typed-array view in WebAssembly |
| `Key`, `Context`                         | Philox key, named derivation                                                                   | two u32 words and a string path; plain data                                                                            |
| `Space`                                  | hyperparameter kinds, bounds, `when` rules, `union` modes                                      | JSON-like tree                                                                                                         |
| `Recipe` / `Config`                      | a chosen point in a `Space`: the slots and knobs of an estimator or algorithm                  | JSON-like tree, validated against the Space                                                                            |
| `TraceSchema`, `TraceEvent`              | the paths an algorithm can record, and the recorded values                                     | schema as a tree; events as columnar batches (below)                                                                   |
| `DistributionDesc`                       | family name and parameters                                                                     | tagged enum                                                                                                            |
| `ModelSpec` (the factor graph)           | variables, plates, factors, operators, data                                                    | the JSON graph the EP engine already reads                                                                             |
| `Exposition` records                     | what an explanation needs: beliefs, evidence, curves, tables                                   | tagged enums, the same ones the render layer consumes                                                                  |
| `Dataset`, `DatasetGenerator`, `Truth`   | a generator (its `Space` of knobs, a key, the data tensors) and what is known to be true of it | schema plus tensors; `Truth` as queryable records                                                                      |
| `Scene`, `Structure`, `describe()`       | what views an object offers and what each reads (paths, fields, tensors)                       | tagged enums; drawing stays in each host                                                                               |
| `Estimate`, `TestResult`, `MetricResult` | uncertainty-carrying results                                                                   | structs                                                                                                                |
| `OmaiError`                              | kind, message, cause                                                                           | maps to a Python exception hierarchy and to JavaScript `Error` subclasses                                              |

**Tier 2: behavioural contracts, as Rust traits with laws.** The things that have a _behaviour_ beyond their data.

```rust
/// An iterative method: the contract of everything that emits a tape.
pub trait Algorithm {
    type Config: Contract + Default;                    // a point in the algorithm's Space
    type State: Clone + Serialize + DeserializeOwned;   // Clone and serde give resume, fork and seek by construction
    fn schema(cfg: &Self::Config) -> TraceSchema;       // what can be recorded
    fn init(cfg: &Self::Config, key: Key, out: &mut Emit) -> Result<Self::State>;
    fn step(cfg: &Self::Config, s: &mut Self::State, t: u64, out: &mut Emit) -> Result<Status>;
    fn probes() -> &'static [ProbeSpec];                // pure functions of the state
}
```

Other Tier-2 traits: `Distribution` (log_prob, cdf, ppf, sample, entropy, and the exponential-family form where it exists),
`Bijector`, `Estimator`/`Fitted`, `FactorOperator` (EP rules), `Kernel`, `SmoothProblem` (the objective that a solver slot
takes), `Env`/`Agent`, `SearchProblem`.

Two things follow from putting these in the type system:
- The trace review found that the properties that matter (deterministic runs, identical tape on resume, fork independence,
  probes that do not change the state) held for the 232 sessions it checked, and that they broke at the edges (a throwing
  step leaves the session inconsistent; a fork loses the scheduler's counters; a fork shares live state). In Rust, `State:
  Clone` removes the aliasing class by construction, a step returning `Result` forces the rollback decision to be written
  once in the runner, and the checked properties become a generic law test, `algorithm_laws!(MyAlgorithm)`, applied to every
  implementer. The scratch harness from that review is the starting point.
- Traits cannot cross the language boundary. What does cross is the **registry**: a table from a string name to "build this
  from a `Config`", so a host writes `omai.algorithm("lbfgs", config)` and gets back a session handle. That is also how the
  existing library already works (slots filled from tables of options).

**What does not need a contract:** anything internal to one crate; anything a plain signature covers; and anything about
drawing. Rendering is where a contract would be both large and domain-specific. The one thing the render side needs is
the typed records (Tier 1), and a short statement of what a TraceSchema path means (name, type, shape, meaning), which the
schema already carries.

**Trace events in detail** (the contract most worth getting right). Events are appended to a tape owned by the session.
For efficiency a host pulls them in **columnar batches**, one batch per path: arrays of step numbers and arrays of values
with a shared dtype and shape, instead of one object per event. A million-step run then costs a few buffers. Hooks and
early-stopping rules run inside Rust. Hosts get `session.run(steps)`, `session.read(path, from, to)` and
`session.state_at(t)`.

**Host callbacks.** Sometimes a host function is an argument: a user's loss function, a custom likelihood, an objective for
an optimiser. Two routes:
1. a **callback** contract, `HostFn`: Rust calls the host with tensors and gets tensors back (works in Python and in
   JavaScript; it costs a boundary crossing per call, fine for an expensive function, bad for a cheap one); and
2. a **graph** route: build the function as data (a `ModelSpec` or a tensor expression graph) using the host's builder, so
   the whole run stays inside Rust. The EP engine already works this way.

The DSL question (section 6) is largely about making route 2 pleasant.

## 5. Tensor and autodiff in Rust: the central design

This is the part that decides whether the rest goes smoothly, so it should be designed before anything else is ported.
- **Ownership.** Rust owns buffers; hosts hold handles. In Python the handle is an object that also exposes DLPack and the
  buffer protocol, so numpy, torch and jax can view the memory without a copy. In WebAssembly the handle is an object with an
  explicit `free()` plus a `FinalizationRegistry` backstop, and a method that returns a typed-array view into linear
  memory (valid until memory grows; the wrapper hides that). The alternative (host owns the buffer, Rust borrows per call)
  is simpler but forces copies when a whole run lives in Rust.
- **Representation.** dtype enum (the 16-pair table from the tensor review carries over), shape, strides (the TypeScript
  tensors are contiguous; strides plus views would be new and could wait), a reference-counted storage. Own the broadcasting,
  reduction, gather and sort kernels, with the fast paths that the review checked against the generic route, so both routes
  stay bit-identical (the review's 55,900-comparison harness ports directly into a Rust property test).
- **Autodiff as in the TypeScript engine.** `Value` is concrete or traced; primitives carry `jvp`/`vjp` rules;
  `grad`, `jvp`, `vjp`, `jacfwd`, `jacrev`, `hessian`, `vmap`, `checkpoint`, `customVjp` are transforms that run the function
  with tracers. This works in Rust because the _operations_ are the dispatch point, the same as in JAX and in the current
  TypeScript. A Rust closure `Fn(&[Value]) -> Value` can be transformed. The review findings (closed-over tracers, escaped
  tracers, checkpoint Hessians, cotangent validation) become type-level or runner-level checks.
- **Higher-order functions across the boundary.** `grad(f)` with `f` written in Python or JavaScript works through the
  callback route: `f` calls tensor operations, those operations are Rust calls that record onto the active tracer. This is
  how PyTorch works. It costs a call per operation, and it is fine for model definitions; it is not how the inner loops of
  the library work, because those are Rust all the way down.
- **Reverse mode inside native loops.** Every `SmoothProblem` (objective for a solver) has a Rust implementation with a
  hand-written or derived gradient, so solvers never call back to the host in the common cases.
- **Special matrices.** The autodiff review recommended rank dispatch, exact diagonal and triangular detection with an
  `assume` option, and banded kernels. In Rust, an enum of structured matrix types (`Dense`, `Diagonal`, `Triangular`,
  `Banded`, `Symmetric`) as _return types_ of the constructors, with `solve`, `logdet` and `chol` dispatching on them, is the
  natural form and answers your earlier `Tensor1D/Tensor2D` idea at the places it pays (not as a tag on every tensor).
- **Linear algebra.** Options: `faer` (pure Rust, fast, compiles to WebAssembly (memory)), `nalgebra`, bindings to LAPACK
  (not available in WebAssembly, and platform-dependent results), Accelerate on macOS (native only). For the
  bit-identical promise, use pure Rust (`faer` or our own ports of the algorithms the numerics review just fixed) as the
  default and offer Accelerate or OpenBLAS as an opt-in fast path for native only.

## 6. The DSL, in short

Full discussion with examples is in `DSL/README.md`. The short version: three needs, three tools.

| need                                                                                                                 | tool                                                                                                                                                                                | status                                         |
| -------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| Describe what the library exports once, and generate Python, TypeScript, stubs, docs and tests                       | Rust attribute macros that fill a registry (the Rust is the source of truth). The pandoc analogy fits here: one internal description (the registry, our "AST") with several writers | build in phase 0, spike first                  |
| Describe an estimator as a composition (a Gaussian process is a kernel, a likelihood, a solver and priors; a recipe) | schema-checked data (`Space` plus `Config`), with a small expression syntax for kernels (`rbf(ls=1) * periodic(p=7) + white(0.1)`)                                                  | the library already does most of this; port it |
| Write a probabilistic model as equations                                                                             | a Stan-like text language that compiles to the `ModelSpec` graph, plus embedded builders in Python and TypeScript that produce the same graph                                       | phase 5, after the engines run                 |

I would not build a single DSL for all three at the start. They have different users (the library author, the estimator
user, the modeller) and different pitfalls.

## 7. WebAssembly specifics

(All from memory; verify before relying.)
- f64, SIMD (128-bit) and 32-bit linear memory (4 GB limit, in practice less) are available in current browsers. 64-bit
  memory is coming but not widely available.
- Threads need `SharedArrayBuffer`, which needs the page to be cross-origin isolated (COOP/COEP headers). GitHub Pages does
  not let you set headers; a service-worker shim works around it. So plan for **single-threaded WebAssembly in a worker** by
  default, and use native threads (rayon) only on native and in Python.
- No dynamic linking and no system BLAS: pure Rust numerics only, which is the same decision as in section 5.
- **Bundle size.** A whole 500k-line library compiled to one `.wasm` file could be many megabytes. Plan feature-gated builds:
  one module per area (core + distributions + optim; probprog; nn; ...) loaded on demand, and `wasm-opt` plus `twiggy` to find
  the heavy parts. Each wasm-bindgen module carries its own copy of Rust's std, so a few larger modules beat many small ones.
- Calls from JavaScript to a long run block the thread: run sessions in a worker and stream batches back, which the showcase
  already does ("press play, the computation runs in a worker").
- A WebAssembly build also makes the _existing_ TypeScript library faster for browser users, since the facade can route the
  kernels to the module.

## 8. Determinism and numerical policy

- **One maths library everywhere.** Rust's `std` `f64::exp` calls the platform's libm natively and a bundled libm in
  WebAssembly, so results differ. Use the `libm` crate (pure Rust, deterministic) or our own implementations (the special
  functions are already ours) for every transcendental. Then the same input gives the same bits in Python, the browser and
  native. (memory: confirm `libm` accuracy is adequate, about 1 ulp, and which functions it has.)
- **No fused multiply-add surprises.** Rust does not contract `a*b+c` into an FMA by itself, so results do not change with the
  target's FMA support; do not enable fast-math flags. Use an explicit `mul_add` only where wanted, and consistently.
- **Summation order is part of the contract.** Fixed chunk boundaries for reductions, so results do not depend on the thread
  count or on SIMD width. (This is the decision to take at design time, as in the native-core note.)
- **Keys.** Philox is already integer arithmetic and bit-stable; the continuous samplers (normal, gamma, beta, von Mises)
  differ by an ulp between engines today only because of `exp`/`log`/`sin`/`cos`, which the previous point fixes. The review
  of random generation measured 1 to 20 percent of draws differing; in Rust it would be none, across platforms.
- Tolerance policy stays: 1e-12 exact kernels, 1e-10 special functions and direct linear algebra, 1e-6 to 1e-8 iterative,
  parity with scipy as the goal.

## 9. Python specifics

- PyO3 with maturin; wheels for macOS arm64 and x64, Linux, Windows built with cibuildwheel in CI (memory); abi3 wheels so one
  wheel covers several Python versions.
- Zero-copy NumPy in and out through the `numpy` crate and DLPack; release the GIL during runs; `uv` is already the Python
  tool in the repo.
- Exceptions: `OmaiError` kinds become a Python exception hierarchy.
- Sessions are Python iterators and context-managed objects; the tape is read as NumPy arrays or Arrow tables (maybe) per
  path.
- Type stubs generated (`pyo3-stub-gen`, memory) or by our own generator from the registry.
- The Python oracle (numpy, scipy, torch, sklearn) stays independent and is never replaced by the bindings.

## 10. Testing and parity

1. **Golden fixtures.** The oracle's fixtures (`packages/engine/fixtures`) are JSON; a Rust test runner reads them with the same
   tier tolerances.
2. **Digests.** `ep-digest.json` and `vi-digest.json` record beliefs and evidence for 246 and 2,697 items at full precision;
   the Rust engines must match (1e-10 relative where the algorithm is identical, bit-equal once everything is deterministic
   and the TypeScript side is regenerated from Rust).
3. **Differential tests during migration.** For each ported function, random inputs (proptest) run through the TypeScript
   and the Rust versions in one harness, in CI, until the TypeScript version is removed.
4. **Law tests** per trait (`algorithm_laws!`, `distribution_laws!`: normalisation, cdf-ppf round trip, log-prob against
   numerical integration of the density, sampler Kolmogorov-Smirnov). The random/distribution review's harnesses are the
   source.
5. **Conformance across hosts.** One suite of case files (inputs, expected outputs) run by native Rust, by Python and by
   Node on the WebAssembly build. A failure in only one host is a binding bug.
6. **Doc examples.** TSDoc `@example` blocks become Rust doctests, and the registry generates the same example for Python and
   TypeScript and runs it in each host.
7. **Benchmarks** with criterion against the TypeScript engine, one table per phase.

## 11. Migration strategy

A strangler pattern, domain by domain, keeping the library working all the time.
1. **Phase 0: skeleton and spikes.** Workspace, CI for Rust, `omai-contracts`, the registry macro, the fixture runner, one
   function (`logsumexp`) from Rust to Python and WebAssembly and docs. A conformance harness that already runs the
   TypeScript side. Measure real costs: boundary crossing, wasm size, compile times on this laptop.
2. **Phase 1: P0 foundation.** base, tensor, autodiff, random, numerics, trace, space, data and datasets, and the `describe()` contracts. The design decisions of section 5
   are settled here. The TypeScript `omai-engine` gets a facade for these domains: the same exports, backed by WebAssembly,
   switched by a flag, with the TypeScript implementation kept until parity.
3. **Phase 2: dists, optim, kernels, gp, linear, sampling.** The first user-visible speed-ups (solvers and sampling run
   fully in Rust).
4. **Phase 3: probprog engines, message-passing (EP, VMP), variational, MCMC, SMC.** The EP digest and the VI digest are the
   acceptance tests. The graph language (`ModelSpec`) is the contract.
5. **Phase 4: pgm, dynamics, stochastic, information, stats.**
6. **Phase 5: the model language and embedded builders** (the DSL's third part).
7. **Phase 6: learn, nn, signal and the P2 estimators.**
8. **Phase 7: P3, as wanted.**

Retirement rule: a TypeScript module is deleted only after its Rust version passes the same fixtures and digests and has been
used by the site for a release. The package `omai-engine` then keeps only the facade, the type re-exports and the
React-facing helpers.

Rough effort (guess, to be replaced by measurement after phase 0 and 1): phase 0 two to three weeks of evenings; phase 1 one to
two months and about 40 percent of the design risk; phases 2 and 3 the largest single blocks; phases 6 and 7 the longest
tail. With agents doing the translation under the existing test gate, the limit is verification and design decisions, not
typing; plan on the owner's attention as the scarce resource. Expect the Rust to be about the same size as the TypeScript, so
roughly 500k to 600k lines for P0 to P2.

## 12. Working on the owner's laptop

- `cargo check` while iterating, not `cargo build`; `-j 4`; `nice -n 19`; incremental on; `sccache` (memory) and a fast linker
  (`lld`, or Apple's new linker) to cut link times.
- One workspace-wide build or test at a time. Same rule as the agents: never two heavy jobs.
- Keep the `target` directory out of git and out of the pnpm and vitest watchers.
- Feature-gate heavy crates in the default `cargo test` so a normal run is minutes, not tens of minutes.

## 13. Risks

| risk                                                                                         | mitigation                                                                                                                            |
| -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Two codebases drift during a long migration                                                  | the TypeScript is the spec; differential tests in CI; each domain has a flag and a deadline                                           |
| The tensor and autodiff design is wrong and everything stands on it                          | design it first, spike on one real workload (EP plate, an L-BFGS solve), keep the ability to change it before phase 2                 |
| Generated bindings feel foreign (not idiomatic Python or TypeScript)                         | thin hand-written layers above the generated ones for the 20 percent that matter (sessions, plotting helpers), generated for the rest |
| Rust's compile time slows the agents and the owner                                           | feature gates, `cargo check`, crates per domain, caches                                                                               |
| WebAssembly size and the lack of threads                                                     | per-area modules, worker execution, native threads only where available                                                               |
| Host callbacks are slow                                                                      | prefer the graph route; keep hot inner loops in Rust                                                                                  |
| Scope: 777k lines                                                                            | priorities; P3 may never move; each phase ships something                                                                             |
| Bit-equality cannot be promised for every call (a host's own sorting, platform BLAS opt-ins) | the promise is limited to the pure-Rust path, stated in the docs                                                                      |

## 14. Decisions I need from you

1. **Granularity:** are you happy with "port whole domains, no op-by-op WebAssembly backend"?
2. **Ownership model:** Rust-owned tensor handles (my recommendation) against host-owned buffers.
3. **Contract language:** Rust types are the source of truth (my recommendation) against an external schema language
   (protobuf, FlatBuffers, Cap'n Proto, a custom `.omai` interface file).
4. **Linear algebra:** pure Rust only by default (bit-identical across hosts) with native fast paths as opt-ins.
5. **The TypeScript engine's future:** facade over WebAssembly (my recommendation) against keeping a pure TypeScript build as
   a supported fallback.
6. **Scope:** P3 domains deferred indefinitely, yes or no.
7. **When:** after the current review and fix programme, or in parallel in a separate worktree.

## 15. First spikes (about a week of evenings in total)

- **S1:** `logsumexp` and `gammainc` in Rust, exported through a first version of the attribute macro to Python (maturin) and to
  WebAssembly (wasm-bindgen), with generated stubs and a conformance case file run in all three. Measures boundary and size.
- **S2:** an `Algorithm` (L-BFGS on a smooth problem) with `TraceSchema`, columnar events, resume and fork laws, read from
  Python and from a Node worker.
- **S3:** the plated logistic factor from the native-core note, scalar and vectorised, against the TypeScript EP engine.
- **S4:** a recipe (Gaussian-process regression as a `Config`) built from Python, TypeScript and a JSON file, giving the same
  result.
- **S5:** a `ModelSpec` written in a tiny model language and parsed to the graph (see `DSL/README.md`).

Each spike ends with a one-page note of what it showed, and the plan above is revised with those numbers.

## 16. Tools to look at (memory; check before relying)

PyO3, maturin, `numpy` crate, `pyo3-stub-gen`; `wasm-bindgen`, `wasm-pack`, `wasm-opt`, `tsify` or `ts-rs` or `specta` for
TypeScript types; `serde`, `schemars`; `faer`, `nalgebra`, `ndarray`; `libm`; `rayon`; `proptest`, `criterion`, `insta`;
`inventory` (a registry collected at link time); `syn` and `quote` for macros; UniFFI and Diplomat (generators of
multi-language bindings from one description, to evaluate before writing our own); `cibuildwheel`; `dlpack`.
