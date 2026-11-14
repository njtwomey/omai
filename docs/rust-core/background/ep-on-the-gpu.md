# Expectation propagation on the GPU, with a Python wrapper

A side quest, for learning. Not part of the repository (this folder is ignored by git). Written 2026-11-14 from the omai code and its
own measurements. Where a statement is from memory and not from the repo, it says so.

## 1. The idea in one paragraph

omai's EP is a loop over a factor graph. Each factor reads the messages around it, computes a "tilted" distribution, matches its
moments, and writes a new message. Most of that work is small, regular arithmetic on arrays of natural parameters, repeated for many
factors of the same kind. That is the shape of work a GPU likes. The plan is to keep the graph description explicit (plates, factors,
nodes, parents, ranges, scans), compile it into batches of same-kind factors, and run each batch as one GPU kernel. A Python wrapper
describes the graph and drives the runtime. The TypeScript library stays the reference.

## 2. What one EP sweep computes, as array operations

The engine is in `packages/engine/src/lib/message-passing/`. A message is the natural parameters of an exponential family
(`gaussian`: two numbers, `gaussian-mv`: a vector and a matrix, `gamma`, `beta`, `discrete`, `dirichlet`, `normal-gamma`, `wishart`,
`normal-wishart`). A variable's belief is the sum of its prior and all messages into it (`Family.additive`: a plain sum for the
non-discrete families). One factor update is:
1. **Cavity.** Subtract the factor's own message from the belief of each variable it touches. Two gathers and a subtraction.
2. **Tilted moments.** Compute the moments of cavity times the factor's likelihood. This is the expensive step. Some factors have a
   closed form (Gaussian likelihoods, conjugate pairs). The others use quadrature (`numerics/_grid.ts`, `_tilted.ts`, `_windows.ts`,
   `_bartlett.ts`, `_node-grid.ts`, `_vector-site.ts`).
3. **Projection.** Convert the moments back to natural parameters of the family.
4. **New message.** New message = projected tilted parameters minus cavity parameters (divided by the power for fractional EP).
5. **Damping and repair.** Mix with the old message by `damping`. If the result is not a proper belief (a negative precision), apply the
   improper policy: `skip`, `damp`, `reset` or `error`.
6. **Accumulate.** Add the change into the belief of each variable.

Then repeat until no belief moves more than `tol`. Options that change the loop: `schedule` (serial, flooding, tree, residual,
custom), `granularity` (sweep, factor, message), `damping`, `restarts`, `warmup`, `power`.

The compiler (`probprog/model/factors.ts` and `model/factor-graph/`) already does the hard front-end work. A regression over a plate
becomes one plated factor. Normal latents are packed into joint Gaussian vectors. Row-wise lookups become `multiclass-row` and
`gplvm-row` factors. So the graph that reaches the engine is already grouped by plate.

## 3. Where the time goes today, and what a GPU can and cannot fix

From `docs/probprog/ep-perf.md` (Apple M1 Pro, node, medians):
- The shared grid integrator costs 27 to 179 ns per integrand call. One integral takes 28 microseconds (an 8-class softmax line) to
  5 ms (a three-axis Student-t grid, 35,000 integrand calls).
- The slowest single message calls are small dense-matrix rules, not quadrature: `mvn-wishart` 72 ms for a 4x4 case,
  `mvn-sd-corr-group` about 20 ms, `logistic-plate` 5 to 7 ms for 150 to 180 rows.
- A whole atom or model run is milliseconds to tens of seconds.

What this means:
- A GPU does **not** help one small model. Launch overhead and data transfer swamp a 20-microsecond integral.
- A GPU helps when there is a lot of **independent, identical** work:
  1. **Many rows in a plate.** Thousands of observation factors of the same type, each needing a 1-D quadrature. This is the best
     single-model case.
  2. **Wide quadrature.** The `gplvm-row` node grids (241 nodes, or 61 x 61, then a second pass) and the three-axis grids. Many nodes
     per factor, and the integrand is a simple function.
  3. **Many models at once.** The grid over hyperparameters (`ep-grid`), `ep-multistart`, simulation-based calibration (hundreds of
     replications), recovery tests over 40 seeds. These are independent EP runs. Make "which run" a batch dimension. This is the
     easiest and likely the largest win, and it avoids the schedule problem in section 5.
- Things that stay on the CPU, at least at first: the improper-message repair logic with its branches, restarts, and anything with
  adaptive window search (`findWindow` scans and then zooms).

## 4. The GPU-shaped formulation

### Data layout (struct of arrays)

| buffer         | shape             | meaning                                                                               |
| -------------- | ----------------- | ------------------------------------------------------------------------------------- |
| `belief`       | `[V, P]`          | natural parameters of each variable, padded to the largest family size P in the group |
| `msg`          | `[E, P]`          | the message on each edge (one edge = one factor-variable port)                        |
| `edgeVar`      | `[E]`             | which variable each edge ends at                                                      |
| `edgeFactor`   | `[E]`             | which factor each edge belongs to                                                     |
| `factorParams` | per operator type | constants and data: outcomes, design rows, kernel hyperparameters                     |
| `prior`        | `[V, P]`          | the prior part of each belief                                                         |
| `delta`        | `[V]`             | change of each belief in this sweep, for convergence                                  |

Group factors by (operator, shapes). Each group becomes one batched kernel. The compiler already knows the operator name and port
families, so this grouping is a sort plus a prefix sum, done once.

### Kernels

| kernel                   | work                                                                            | notes                                                           |
| ------------------------ | ------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| K1 cavity                | gather `belief[edgeVar[e]]`, subtract `msg[e]`                                  | memory bound                                                    |
| K2 tilted moments        | one thread group per factor, threads over quadrature nodes, workgroup reduction | compute bound; the main kernel                                  |
| K3 project, damp, repair | per edge, branch-free with masks                                                | produce a `valid` flag per edge                                 |
| K4 accumulate            | segment sum of message changes into `belief`                                    | by sorted edges (deterministic) or atomics (fast, order varies) |
| K5 convergence           | max of `delta` over variables                                                   | a reduction                                                     |
| K6 evidence              | sum of per-factor log normalisers                                               | only when asked                                                 |

A synchronous sweep is K1, K2, K3, K4, K5 in order, with a device-side convergence flag so the host does not read back every sweep.

### An example of K2: a logistic factor over a plate

For each row, the cavity of the linear predictor is a normal with mean `mu` and variance `s2`. The tilted moments of
`N(f; mu, s2) * sigmoid(y * f)` are found by Gauss-Hermite quadrature with 20 nodes. In WGSL (f32), one workgroup per row, one
thread per node:

```wgsl
struct Row { mu: f32, s2: f32, y: f32, pad: f32 };
@group(0) @binding(0) var<storage, read>       rows: array<Row>;
@group(0) @binding(1) var<storage, read>       nodes: array<f32, 20>;    // Gauss-Hermite z_k
@group(0) @binding(2) var<storage, read>       weights: array<f32, 20>;  // w_k, sum to 1
@group(0) @binding(3) var<storage, read_write> out: array<vec3<f32>>;    // Z, E[f], E[f^2]

var<workgroup> zsum: array<f32, 20>;
var<workgroup> m1:   array<f32, 20>;
var<workgroup> m2:   array<f32, 20>;

@compute @workgroup_size(20)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = rows[wg.x];
  let k = lid.x;
  let f = r.mu + sqrt(r.s2) * nodes[k];
  let lik = 1.0 / (1.0 + exp(-r.y * f));
  let w = weights[k] * lik;
  zsum[k] = w; m1[k] = w * f; m2[k] = w * f * f;
  workgroupBarrier();
  // tree reduction over the 20 values (pad to 32 in a real kernel)
  if (k == 0u) {
    var z = 0.0; var a = 0.0; var b = 0.0;
    for (var i = 0u; i < 20u; i = i + 1u) { z += zsum[i]; a += m1[i]; b += m2[i]; }
    out[wg.x] = vec3<f32>(z, a / z, b / z);
  }
}
```

A real version reduces in log space with a shift, handles `y` signs, and moves the 20-node sum into a warp-level reduction. The
point is the structure: a batch dimension (rows), a small inner integral (nodes), and a reduction. Compare against
`packages/engine/src/lib/message-passing/operators/lifts/plates.ts` and the numeric rules.

## 5. The hard parts

1. **The serial schedule.** The default EP schedule updates factors one after another and each update sees the newest beliefs.
   Updating all factors at once (flooding, Jacobi style) can oscillate or diverge. Options, in order of simplicity:
   - Parallel updates with damping. The engine already has `damping` and `schedule: 'flooding'`. Check how well it converges on
     the atoms before building anything.
   - Graph colouring. Factors of one colour share no variable, so they can update in parallel with exactly serial semantics
     (Gauss-Seidel by colour). Few colours for plated models: all rows share only the global variables, so each row is its own
     colour class for the row-local variables, and the globals are updated once per sweep from the sum.
   - Stochastic or partitioned EP: update from the sum of row messages with a learning rate (SEP, Li, Hernandez-Lobato, Turner
     2015; partitioned variational inference, Bui et al. 2018; from memory). This is the natural fit for plates.
2. **Precision.** EP subtracts natural parameters (belief minus message) and so loses digits when the cavity precision is small
   compared with the belief's. The CPU code is double precision. Apple GPUs have no double precision at all, WebGPU has no f64,
   and consumer NVIDIA cards run f64 at 1/32 to 1/64 of f32 speed. Choices:
   - f32 throughout, with compensated or double-float (two f32 values) sums for the belief accumulation. Cheap, needs care.
   - f32 for the quadrature kernels (K2) only, f64 for belief and cavity arithmetic on the CPU or in emulated double-float.
   - A real f64 backend (CUDA, or NVIDIA Warp) when exact agreement matters.
     Expect agreement with the CPU to about 1e-4 relative at best in f32, not the 1e-12 the digest uses.
3. **Improper messages and branches.** The repair policy, restarts and warm-up are control flow. On a GPU use masks (`valid`
   flags, `select`) and run the policy as a separate small kernel or on the CPU between sweeps. Keep the hot loop branch-free.
4. **Adaptive numerics.** `findWindow` scans to locate a narrow peak and then zooms the grid. A GPU kernel wants fixed work per
   thread. Replace it with a fixed-size window computed from the cavity (mean and standard deviation) plus a safeguard pass for the
   cases where the likelihood moves the mass away from the cavity. Accept that a few factors fall back to the CPU.
5. **Reduction order.** Floating-point sums depend on order. Atomics give run-to-run variation in the last digits. Sorted
   segment reductions are deterministic and almost as fast. For learning, start with atomics and see the variation, then fix it.
6. **Irregular shapes and families.** The discrete families (`discrete`, `dirichlet`) renormalise rather than add, matrices have
   different sizes, and some operators have per-factor graphs of their own (`gaussian-chain`, `gplvm-row`). Start with the
   scalar Gaussian and gamma families and the simplest likelihoods, and bucket by shape for the rest.
7. **Small dense matrices.** The slowest CPU messages are 3x3 and 4x4 matrix rules (Wishart). A GPU does these well as a batch
   (one thread per matrix, registers only), but they need hand-written Cholesky and inverse for fixed small sizes.

## 6. Backend options (you are on a Mac)

| backend                               | f64                                     | language                       | notes                                                                                                                                                             |
| ------------------------------------- | --------------------------------------- | ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| WebGPU via `wgpu-py` or Dawn          | no                                      | WGSL                           | portable (Metal, Vulkan, D3D12), works from Python and from the browser, so the TypeScript library could use the same kernels. Best for learning compute shaders. |
| Metal directly (PyObjC or Swift)      | no                                      | MSL                            | the most control on Apple Silicon, unified memory, no portability.                                                                                                |
| MLX                                   | no on GPU (CPU only)                    | Python, `mx.fast.metal_kernel` | Apple's array library; lazy; you can drop in a custom Metal kernel for K2 and keep the rest as array ops. Good middle path.                                       |
| PyTorch with MPS                      | no                                      | Python                         | easy for the array parts (K1, K3, K4, K5). No custom kernels without extra work.                                                                                  |
| JAX                                   | CPU only on Metal (experimental plugin) | Python                         | `vmap` over graphs is natural; `jit` fuses K1 to K5. Metal support is experimental (from memory).                                                                 |
| CUDA (NVIDIA) via CuPy, Numba, Triton | yes                                     | Python                         | the only route with fast f64 and the richest tooling; needs another machine or a cloud GPU.                                                                       |
| NVIDIA Warp                           | yes                                     | Python kernels                 | Python-syntax kernels compiled to CUDA or CPU; a gentle way into hand-written kernels with f64.                                                                   |

Suggestion for learning on a Mac: write K2 by hand in WGSL through `wgpu-py` (you learn workgroups, buffers and barriers, and
it can later run in the browser), and do the plumbing (K1, K3, K4, K5) as array operations first in MLX or PyTorch. Move the
plumbing into hand-written kernels as a second step.

## 7. The graph description types

The current TypeScript builder (`defineModel`) already has the right concepts: `m.range('row')` for a named size, `m.latent`,
`m.data`, `m.observe`, `m.derived`, and dimensions on a node (`dims: [row]`). The compiler turns this into a `FactorGraphSpec`
(factors as `{ operator, args, params, power?, start? }`). The Python side should expose the same vocabulary as explicit types and
serialise to the same JSON, so the TypeScript compiler and engine remain the reference and the test oracle.

```python
from dataclasses import dataclass
from typing import Literal, Sequence

Family = Literal["gaussian", "gaussian-mv", "gamma", "beta", "bernoulli",
                 "discrete", "dirichlet", "normal-gamma", "wishart", "normal-wishart"]

@dataclass(frozen=True)
class Range:            # a named size: how many rows, time steps, classes
    name: str
    size: int

@dataclass(frozen=True)
class Plate:            # a Range used as a batch dimension of nodes and factors
    range: Range

@dataclass(frozen=True)
class Node:             # a random variable
    name: str
    family: Family
    dims: Sequence[Range] = ()            # shape, as ranges
    prior: dict | None = None             # parameters of the prior, or None for a flat start

@dataclass(frozen=True)
class Data:             # an observed array bound to dims
    name: str
    dims: Sequence[Range]
    values: object                        # numpy array

@dataclass(frozen=True)
class Parent:           # one port of a factor: which node, with which index map
    node: Node | Data
    index: Sequence[Range] | None = None  # e.g. group[row]: gather by a data array

@dataclass(frozen=True)
class Factor:           # a likelihood or constraint over parents
    operator: str                         # the registry name, e.g. "logistic-plate", "gaussian-sum"
    parents: Sequence[Parent]
    plate: Plate | None = None            # replicate over a range
    params: dict | None = None
    power: float | None = None            # fractional EP

@dataclass(frozen=True)
class Scan:             # a chain over a range: state at t depends on state at t-1
    over: Range
    state: Node
    step: "Graph"                         # a graph fragment with 'prev' and 'next' ports
    init: Node | None = None

class Graph:
    def __init__(self, nodes, factors, scans=()): ...
    def to_spec(self) -> dict: ...        # the same JSON as FactorGraphSpec
```

An example, logistic regression with a plate over rows:

```python
row, feat = Range("row", 150), Range("feat", 3)
w   = Node("w", "gaussian", dims=[feat], prior={"mean": 0, "sd": 3})
X   = Data("X", [row, feat], X_values)
y   = Data("y", [row], y_values)
g   = Graph(nodes=[w],
            factors=[Factor("logistic-plate", [Parent(w), Parent(X), Parent(y)], plate=Plate(row))])
posterior = run_ep(g, backend="wgpu", damping=0.2, tol=1e-5)
posterior["w"].mean, posterior["w"].sd
```

Design rules:
- **Explicit, serialisable, no tracing.** A `Graph` is data. No Python function is traced, so the graph hashes and caches.
- **Same names as the TypeScript registry.** `operator` is the name in `message-passing/operators/names.ts`, so every graph the
  TypeScript compiler produces can be loaded into Python and the other way round.
- **Two ways in.** Hand-built graphs (as above) for learning, and later a Python port of the model builder that calls the
  TypeScript compiler through JSON, so you do not rewrite 40 mapping tables.
- **Plates are ranges on factors, not copies.** The runtime sees one factor with a batch size, never 150 copies. That is what makes
  K2 a single launch.

## 8. The compile pipeline

1. Build the `Graph` in Python, or load a `FactorGraphSpec` JSON produced by the TypeScript compiler.
2. **Validate**: families match ports, shapes match ranges, every node has at least one factor or a prior. (The TypeScript
   `compileGraph(spec, registry)` does this; mirror it.)
3. **Plan**: group factors by (operator, shapes, plate size), assign edge and variable indices, sort edges by variable for
   deterministic reductions, choose a schedule (colouring or flooding), allocate buffers.
4. **Emit**: one kernel per group (K2) plus the shared kernels (K1, K3, K4, K5).
5. **Run**: loop on the device until the convergence flag is set or the sweep cap is reached, then read back the beliefs.
6. **Read back**: convert natural parameters to means and standard deviations in the family's own terms (a small CPU step).

## 9. A learning ladder

Each step has an exercise and a test against the TypeScript engine.
1. **One Gaussian node, N Gaussian observations.** EP is exact here: one sweep gives the closed-form posterior. Write K1, K3, K4 as
   array operations (NumPy, then MLX). Check against `atom/normal-normal`-style results (`docs/probprog/ep-status.md` lists the
   atoms).
2. **Add a probit or logistic plate.** Write K2 in WGSL (section 4). Compare with the numeric rule on the same rows; the cavity
   moments must match to 1e-4. Time N = 1e3 to 1e6 rows against the TypeScript engine.
3. **A global plus per-row locals** (the radon-style hierarchy, or `random-intercepts`). Now the schedule matters: try flooding
   with damping, then colouring. Watch the convergence curve.
4. **A mixture or gate.** Discrete messages and `select` factors: the first non-additive family. Try the warm-up rule
   (`docs/probprog/ep.md`, the symmetric fixed point).
5. **Batch over models.** Add a leading batch dimension to every buffer and run 1,000 independent graphs (different data or
   different hyperparameters). Time against the CPU grid method (`ep-grid`). This is where the GPU should clearly win.
6. **A scan.** A Gaussian chain (`gaussian-chain` operator) or Kalman-like state space. Sequential in time: parallel scan
   (associative combine of Gaussian messages) is the GPU-native way, and a good exercise in itself.
7. **Quadrature-heavy factors.** A three-axis grid factor or `gplvm-row`. Fixed-size node grids in K2.
8. **Precision study.** Run the same graphs in f32, double-float and f64 (CPU) and plot the error against iteration count.

## 10. Checking correctness

The EP digest (`docs/probprog/ep-digest.json`, `make ep-digest-check`) records graph hashes, beliefs and evidence for 246 items at
full precision. It is the oracle. A GPU run cannot match 1e-12, so compare per item with a tolerance (start at 1e-4 relative on
means and 1e-3 on standard deviations for f32) and track the worst error per atom. The atoms with references (closed forms and
grids) give you the true answer independently of the CPU engine. Keep a table: atom, GPU error, CPU error, sweeps, time.

## 11. Effort, honestly

- Steps 1 and 2 of the ladder: a weekend. You will learn the tooling and see the first speed-up on a plate.
- Steps 3 to 5 (schedules, batching over models): a few weeks of evenings. The batching step is the one that makes the project
  worthwhile.
- Covering the 74 operators: months, and not needed. Ten to fifteen operators cover most plated models (Gaussian, Gamma,
  Bernoulli, probit, logistic, Poisson, softmax rows, a few scale factors).
- The trace and session layer: skip. Return final beliefs and an optional per-sweep convergence array.

Risks:
- A 10x claim on one small model will not hold. Measure with batches.
- f32 may be the real limit for the precision-sensitive operators. Keep a CPU fallback per operator and let the plan say which one runs where.
- The parallel schedule changes the fixed point's path, and sometimes which fixed point is reached (mixtures). Compare results, not iteration counts.

## 12. Reading (from memory, check before relying)

- T. Minka, "Expectation propagation for approximate Bayesian inference" (2001) and "Divergence measures and message passing" (2005).
- A. Gelman et al., "Expectation propagation as a way of life" (2014): EP across data partitions, which is the plate case.
- Y. Li, J. M. Hernandez-Lobato, R. Turner, "Stochastic expectation propagation" (2015).
- T. Bui et al., "Partitioned variational inference" (2018).
- Infer.NET documentation on message-passing schedules and parallelism.
- The omai notes: `docs/probprog/ep.md` (design), `ep-perf.md` (where time goes), `ep-status.md` (what runs).
- Compute shader tutorials: "Learn WGPU" and the WGSL spec; the MLX docs for `mx.fast.metal_kernel`; NVIDIA Warp docs.

## 13. Open questions to answer by trying

1. How well does fully parallel (flooding) EP with damping converge on the plated atoms, compared with the serial schedule?
2. Is f32 enough for the 20-node and 241-node quadrature kernels with log-shifted sums?
3. What fraction of real models is plates over a handful of operator types? (Count from the digest: which operators carry the time.)
4. Can the browser run the same WGSL kernels, so the showcase could run EP on the GPU of whoever opens the page?
5. Is the batch-over-models case better served by JAX `vmap` on the CPU of a many-core machine than by custom GPU kernels?
