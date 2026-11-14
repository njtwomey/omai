# A native core for EP (Rust or C++), with Python bindings

Second swing at the side quest, after `ep-on-the-gpu.md`. Not part of the repository (this folder is ignored by git). Written
2026-11-14. This is the middle ground: a CPU-native core first, Python bindings on top, hand-tuned SIMD and even assembly for the
hottest loops, and a GPU port later from the same plan. Where a statement comes from memory and not from the repo, it says so.

## 1. Why this is a better entry point than the GPU

|                                      | GPU first                                            | native CPU core first                                  |
| ------------------------------------ | ---------------------------------------------------- | ------------------------------------------------------ |
| Double precision                     | no on Apple GPUs and WebGPU, slow on consumer NVIDIA | yes, full speed                                        |
| Agreement with the TypeScript engine | about 1e-4 in f32                                    | about 1e-12, same algorithms                           |
| Debugging                            | hard (shaders, barriers, no printf)                  | normal tools (debugger, sanitizers, `perf`)            |
| One small model                      | slower (launch cost)                                 | faster than V8                                         |
| Many rows or many models             | much faster                                          | faster, scales with the 10 cores                       |
| What you learn                       | compute shaders                                      | data layout, SIMD, threads, the FFI boundary, assembly |
| Reuse later                          |                                                      | the plan and buffers map straight onto a GPU           |

The native core also gives you things the GPU route does not: a deterministic reference you can compare against the TypeScript
engine to full precision, and a library that Python, Rust, C and (through WebAssembly) the browser can all call.

Honest expectations from our own numbers (`docs/probprog/ep-perf.md`, M1 Pro, node): the shared grid integrator costs 27 to 179 ns
per integrand call and 28 µs to 5 ms per integral. A native kernel with a vectorised `exp`/`erf` can plausibly reach 2 to 10 ns per
call, which is 5x to 30x on the integrator. That is a guess to be measured in step 3 of the ladder. On top of that, 10 cores.
Do not expect SIMD alone to give more than about 2x on this machine (see section 5).

## 2. What `ep-grid` is (and why you do not need it)

`ep-grid` is not part of EP. It is an outer loop that sits around ordinary EP.
- EP handles variables whose messages are exponential-family (Gaussian, Gamma, Beta...). Some model parameters are not like that:
  the length scale of a Gaussian-process kernel, for example, enters the model through a function of the inputs, so there is no
  message to send for it.
- For those parameters (the "hyperparameters" a custom function reads) `ep-grid` puts a grid of values on them. At each grid
  node it conditions the model on that value, runs plain EP, and takes EP's estimate of the log evidence. The nodes are then
  weighted by that evidence, and the final posterior is the weighted mixture. Over several axes it walks the lattice from the best
  node outwards (`order: 'walk'`) so cost follows the posterior volume.
- It is the same idea as INLA (integrated nested approximations: a grid over hyperparameters with a fast inner approximation),
  with EP as the inner approximation. In the repo it is the method `epGridMethod`; the benchmark GP models use it.
- `ep-multistart` is a similar outer wrapper: EP from several starts of the discrete messages, weighted by evidence.

So: the core of EP (messages, cavity, tilted moments, damping) never needs it. You can ignore it for the native core. Its relevance
is only that it is the best case for parallel hardware: every grid node is an independent EP run, so it is a free batch dimension.
Build the core first, then batching over runs later.

## 3. Language choice

|                                      | Rust                                                              | C++                              | C                              |
| ------------------------------------ | ----------------------------------------------------------------- | -------------------------------- | ------------------------------ |
| Python bindings                      | PyO3 + maturin (excellent)                                        | nanobind or pybind11 (excellent) | ctypes or cffi (plain, manual) |
| SIMD                                 | `std::simd` (nightly), `wide`, `pulp`, raw `std::arch` intrinsics | xsimd, Highway, raw intrinsics   | raw intrinsics                 |
| Linear algebra                       | `faer`, `nalgebra`, `ndarray`                                     | Eigen, Armadillo                 | LAPACK                         |
| Threads                              | `rayon` (very pleasant)                                           | OpenMP, TBB, std::thread         | pthreads, OpenMP               |
| WebAssembly build                    | first class (`wasm-bindgen`, `wasm-pack`)                         | Emscripten                       | Emscripten                     |
| Safety                               | memory-safe by default                                            | you manage it                    | you manage it                  |
| Tooling                              | cargo: tests, benches, docs in one tool                           | CMake, more setup                | Make                           |
| Learning value for SIMD and assembly | high                                                              | high                             | highest (nothing hidden)       |

Recommendation: **Rust core, PyO3 bindings, maturin to build.** The reasons are the tooling (one `cargo` for tests and benchmarks),
`rayon` for the plate and batch parallelism, and the WebAssembly target. The WebAssembly point matters for this repo: the same
core compiled to WASM could run behind the TypeScript engine's kernels, so the browser library gets faster too, not only Python.
Choose C++ if you want to learn through `xsimd` and Eigen, and C if you want nothing between you and the instructions. The
design below is the same in all three.

## 4. Architecture

Layers, each its own crate (or library), each testable alone:
1. **`omai-math`**: scalar and vector special functions: `exp`, `log1p`, `erf`, `erfc`, `lgamma`, `digamma`, the log-normal-CDF.
   Port the algorithms that the numerics review just fixed (`docs/numerics-review.md`), and reuse its literal test values
   (mpmath at 50 digits). Accuracy target: below 2 ulp for the vectorised versions.
2. **`omai-families`**: the natural-parameter algebra of each family: conversion between natural and moment parameters, add and
   subtract, validity checks. Start with `gaussian`, `gamma`, `beta`, `bernoulli`.
3. **`omai-quad`**: Gauss-Hermite and Gauss-Legendre nodes and weights (the TypeScript `gaussLegendre` was just made O(n²)),
   fixed-size grids, the shifted log-sum-exp, and the tilted-moment kernels, one per likelihood.
4. **`omai-plan`**: the graph in structure-of-arrays form: variables, factors grouped by (operator, shape), edges sorted by
   variable (CSR layout), index arrays for gathers and scatters, the schedule.
5. **`omai-engine`**: the sweep loop: cavities, tilted moments in batches, damping, the improper-message policy, accumulation,
   convergence, restarts. Threads over rows and over graphs.
6. **`omai-py`**: the Python extension module (PyO3): graph description classes that build a plan, `run_ep(graph, ...)` returning
   NumPy arrays of beliefs without copies.
7. **`omai-wasm`** (optional later): the same engine through `wasm-bindgen`.

Two design rules:
- **The TypeScript engine is the specification.** Operator names, family names, option names and the JSON graph format match
  `message-passing/` (`FactorSpec { operator, args, params, power?, start? }`). The compiler stays in TypeScript for now: it
  produces the JSON graph, and the native core reads it. Rewriting the 40 mapping tables is not the goal.
- **No allocation inside a sweep.** Allocate every buffer when the plan is built. The sweep is a loop over preallocated slices.
  (The TypeScript engine uses a memo per call, which is part of why it is slower.)

### Data layout

```rust
/// One variable family group: natural parameters laid out as structure of arrays.
pub struct Beliefs {
    pub p: usize,              // parameters per variable in this group (2 for gaussian)
    pub data: Vec<f64>,        // [v * p + k], 64-byte aligned in practice
}

pub struct Edges {
    pub var: Vec<u32>,         // which variable each edge ends at, sorted ascending
    pub factor: Vec<u32>,      // which factor each edge belongs to
    pub msg: Vec<f64>,         // [e * p + k]: the message on each edge
    pub start: Vec<u32>,       // CSR offsets: edges of variable v are start[v]..start[v+1]
}

pub struct Group {             // factors of one operator and one shape
    pub op: OpId,
    pub rows: usize,
    pub params: Vec<f64>,      // constants and data, row-major
}
```

Sorted edges give a deterministic segment sum and contiguous reads. The sort is done once in `omai-plan`.

## 5. SIMD, honestly

On the M1 Pro the SIMD unit is NEON, 128 bits: 2 lanes of f64 or 4 of f32. On an x86 laptop with AVX2 it is 4 lanes of f64.
WebAssembly SIMD is 128 bits as well (from memory). So for f64, SIMD alone gives about 2x on this machine, and the larger wins
come from elsewhere:
- **Not being in JavaScript:** no boxing, no bounds checks you did not choose, no allocation, predictable inlining.
- **Vectorising the transcendentals**, which dominate quadrature: a polynomial or rational `exp` evaluated on a whole vector of
  nodes. A scalar libm `exp` costs about 10 to 20 ns; a vector version costs about 1 to 2 ns per lane (a guess; measure).
- **Threads:** 10 cores. Plates and batches split into chunks per thread.
- **Cache:** the structure-of-arrays layout streams memory.

A free speed-up before any assembly: on macOS the **Accelerate** framework has tuned vector math (`vvexp`, `vvlog`, `vDSP`) and
BLAS and LAPACK. Call it first, measure, and only write your own kernel if it is not enough (from memory: `vvexp` is
vectorised and accurate to a couple of ulp).

The hot loop: tilted moments of a logistic factor, scalar and then vectorised.

```rust
/// Moments of N(f; mu, s2) * sigmoid(y f) by n-point Gauss-Hermite quadrature. Scalar reference.
pub fn logistic_tilted(mu: f64, s2: f64, y: f64, z: &[f64], w: &[f64]) -> (f64, f64, f64) {
    let s = s2.sqrt();
    let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
    for (zi, wi) in z.iter().zip(w) {
        let f = mu + s * zi;
        let l = wi / (1.0 + (-y * f).exp());
        a += l; b += l * f; c += l * f * f;
    }
    (a, b / a, c / a)           // normaliser, mean of f, second moment of f
}
```

The vector version evaluates `exp` for 2 or 4 nodes at once and accumulates in lanes, then adds the lanes. With the `wide` crate
(`f64x4`) or `std::arch::aarch64` intrinsics (`vld1q_f64`, `vfmaq_f64`, ...). Keep the scalar reference: it is the test oracle for
the fast version (they must agree to a few ulp over a grid of inputs), and for the TypeScript engine (to 1e-12).

### Assembly

You can go below intrinsics, as a learning exercise:
- Look first at what the compiler produces for the scalar loop (`cargo asm`, `objdump -d`, or `cc -S`). Often it is already
  vectorised.
- Write the same kernel with intrinsics. That is usually all you need.
- Write it in AArch64 assembly (`core::arch::asm!` in Rust, or a `.S` file linked in): load nodes with `ld1`, fused multiply-add
  with `fmla`, the polynomial for `exp` as a chain of `fmla`, the horizontal add with `faddp`. It teaches registers, latency and
  throughput (use a table of instruction latencies for the chip, or measure with `perf`-like counters; Apple does not document
  all of them, from memory). The gain over intrinsics is small and the cost is maintainability: keep the assembly as an
  optional fast path behind a feature flag with the intrinsic version as fallback, and test them against each other.
- Apple's AMX matrix coprocessor is undocumented; Accelerate uses it. Do not target it by hand.

## 6. Parallelism and the schedule

The same schedule question as on the GPU (`ep-on-the-gpu.md`, section 5), with an easier answer on a CPU:
- **Serial schedule** (the TypeScript default): fine for small graphs. Keep it as the reference path.
- **Plates**: the rows of a plate share only the global variables. Compute the row messages in parallel (`par_chunks` over rows),
  then update the globals once from the sum of the changes. With damping this is the parallel update; check that it reaches the
  same fixed point as the serial schedule on the atoms.
- **Colouring**: factors with disjoint variables update in parallel with exactly serial semantics.
- **Determinism**: sum the per-thread partial sums in a fixed order (fixed chunk boundaries, not work stealing for the
  reduction), so the same input gives the same bits on any number of threads. This is a design decision you make now.
- **Batch over runs**: a hyperparameter grid, multi-start, simulation-based calibration, 40 seeds. One run per thread. The simplest
  and best-scaling parallelism, and what makes `ep-grid` cheap.

## 7. The Python layer

The graph description types from the first doc stay the same (`Range`, `Plate`, `Node`, `Data`, `Parent`, `Factor`, `Scan`,
`Graph`). They are plain dataclasses that serialise to the JSON graph, and `run_ep` hands the plan to the native module:

```python
import numpy as np
import omai_ep as ep                  # the PyO3 extension module built by maturin

row, feat = ep.Range("row", 150), ep.Range("feat", 3)
w = ep.Node("w", "gaussian", dims=[feat], prior={"mean": 0.0, "sd": 3.0})
X = ep.Data("X", [row, feat], X_values)             # NumPy arrays are read without copying
y = ep.Data("y", [row], y_values)
g = ep.Graph(nodes=[w],
             factors=[ep.Factor("logistic-plate", [ep.Parent(w), ep.Parent(X), ep.Parent(y)],
                                plate=ep.Plate(row))])
post = ep.run(g, damping=0.2, tol=1e-8, threads=8)
post["w"].mean, post["w"].sd                        # NumPy arrays
```

The Rust side (sketch):

```rust
use pyo3::prelude::*;
use numpy::{PyReadonlyArray1, PyArray1};

#[pyfunction]
fn run<'py>(py: Python<'py>, graph_json: &str, data: Vec<(String, PyReadonlyArray1<f64>)>,
            damping: f64, tol: f64, threads: usize) -> PyResult<Posterior> {
    let plan = omai_plan::build(graph_json, &data_views(&data))?;      // validate and group, once
    py.allow_threads(|| Ok(omai_engine::run(&plan, &Options { damping, tol, threads })))  // release the GIL
}

#[pymodule]
fn omai_ep(m: &Bound<'_, PyModule>) -> PyResult<()> { m.add_function(wrap_pyfunction!(run, m)?) }
```

Zero-copy reads of NumPy arrays and releasing the GIL during the run are the two things that make a native module feel native.
`maturin develop` builds and installs it into the virtual environment (`uv` is the Python tool in this repo).

A second way in: build the graph in TypeScript with `defineModel` (the existing compiler), write the JSON, and run it in the
native core from Python or Rust. That keeps all 74 operators' compile-time logic in one place while you port the runtime.

## 8. WebAssembly, the bonus

Rust compiles to WebAssembly with `wasm-bindgen`. The TypeScript engine's kernels (the grid integrator, the family algebra) could
call the WASM module through the same interface they use now, and the whole `omai-engine` could run in a worker. WASM SIMD
and threads (through `SharedArrayBuffer`) exist in current browsers (from memory; check support). This is the route by which a
native core helps the existing library and the showcase, not only a Python user.

## 9. A learning ladder

Each step is small, benchmarked, and tested against the TypeScript engine.
0. **Set up**: a Rust workspace, `maturin`, one function callable from Python (`add_one`), `cargo bench` with `criterion`.
1. **Vectorised `exp`**: scalar libm, then a polynomial approximation (range reduction, degree 11 minimax, scale by 2^k), then NEON.
   Measure ns per element and the maximum error in ulp over 1e7 random inputs. Compare with Accelerate `vvexp`.
2. **Gaussian family and one exact sweep**: natural parameters, add, subtract. A normal-normal model with N rows is exact in one
   sweep. Compare with `atom/normal-normal`.
3. **The plated logistic factor**: the kernel above. Scalar, then SIMD, then threads. Benchmark 1e3 to 1e6 rows against the
   TypeScript engine's `logistic-plate`. This is the first real speed result.
4. **The plan**: parse the JSON graph, group factors, sort edges, build the CSR index. Run a global plus per-row locals.
5. **Schedules and damping**: serial, parallel with damping, colouring. Compare fixed points on the atoms.
6. **The improper policy and restarts**: masks and fallbacks; port the logic from `engine/_restart.ts` and the repair code.
7. **Batch over runs**: a leading run dimension, one run per thread. Time 1,000 runs against the TypeScript `ep-grid` method.
8. **A scan**: a Gaussian chain (Kalman-like). Sequential in time, or an associative scan for parallelism.
9. **The Python wrapper**: the graph types, `run`, NumPy in and out. Then `pip install` from a wheel.
10. **Operators**: add them in the order of how much time they take in `ep-perf.md` (the plated likelihoods first, then the
    scale factors, then the Wishart and correlation groups). Ten to fifteen cover most models.
11. **WASM build** and a call from TypeScript behind an existing kernel interface.
12. **Hand-written assembly** for the single hottest kernel, behind a feature flag, with the intrinsic version as fallback.
13. **GPU port** from the same plan buffers (see `ep-on-the-gpu.md`): the native engine becomes the reference and the fallback.

## 10. Correctness

The TypeScript engine produces `docs/probprog/ep-digest.json`: for 246 atoms, models and programs it records the graph hash,
beliefs and evidence at full precision, and the repo has closed-form or grid references for most atoms. Use both:
- A parity test per operator: run the native engine on the graph JSON and compare beliefs and evidence with the digest. Target
  1e-10 relative for operators whose algorithm is identical (the transcendental functions differ in the last bits, so not bit
  equality). Track the worst error per item.
- An accuracy test per kernel against mpmath (the literals from the numerics review are the starting set).
- Property tests: serial and parallel schedules agree to the tolerance on convergent problems; the same input gives the same bits
  for 1, 2 and 8 threads.

## 11. Effort and risks

- Steps 0 to 3: a weekend or two. You will have the first measured speed-up on a plate and a Python call.
- Steps 4 to 7: a few weeks of evenings. The batch step is where it becomes useful.
- Steps 8 to 10: weeks to months, and not all needed.
- Assembly and GPU: optional, any time after step 3.

Risks:
- **Two implementations to keep in step.** Mitigation: the TypeScript engine is the specification, the digest is the shared test,
  and new operators are added to both with the same literals.
- **The speed-up on small models may disappoint**, because the setup and the Python call have fixed costs. Measure a plate of 1e4
  rows and a batch of 1,000 runs, not a 10-row example.
- **Portability of the fast paths**: the NEON code does not run on x86 and the AVX2 code does not run on the M1. Use a SIMD
  abstraction (`wide`, `pulp`, `xsimd`) for the main path and keep architecture-specific code behind feature flags.
- **Floating-point agreement**: different `exp` implementations differ in the last bit. Never test for bit equality across
  implementations; this library's own CI just failed on exactly that (arm64 against x64).

## 12. Reading (from memory, check before relying)

- The Rust book and the Rustonomicon (unsafe); PyO3 and maturin user guides; the `wide`, `pulp` and `faer` crate docs; `rayon`.
- Agner Fog's optimisation manuals and instruction tables (x86); the Arm Neon intrinsics reference and the Arm Cortex-A
  optimisation guides for the AArch64 side; Apple's Accelerate documentation (vForce, vDSP, BLAS/LAPACK).
- "What every computer scientist should know about floating-point arithmetic" (Goldberg). SLEEF and Cephes for vectorised math
  routines and their accuracy tables; Muller, "Elementary Functions".
- Minka (2001) EP; Gelman et al. (2014) "Expectation propagation as a way of life"; Li, Hernandez-Lobato, Turner (2015) SEP.
- The omai notes: `docs/probprog/ep.md`, `ep-perf.md`, `ep-status.md`, `numerics-review.md`.

## 13. Open questions to answer by trying

1. What does a vectorised `exp` really cost on this chip, and does it beat Accelerate's `vvexp`?
2. How much of an EP run is the integrator, as opposed to bookkeeping, for the plated models? (Profile the TypeScript engine
   first, then decide what to port.)
3. Does the parallel schedule with damping reach the serial fixed point on the atoms, and in how many sweeps?
4. Is f32 with compensated sums good enough to use the wider SIMD (4 lanes) for the quadrature kernels?
5. Would the WASM build of the integrator speed up the TypeScript library enough to be worth shipping on its own?
