# The Rust core: engines, hooks and the first branch (revised after your correction)

Revised 2026-11-14. This replaces the first version of this file. Where it disagrees with `PLAN-core-design.md` (sections 18
and 19, and the spikes and fixtures in sections 11, 12 and 14), this file wins.

## 0. What I had wrong

1. **One master engine.** You said it feels like the same kind of thing in structure; I took that as "build one engine that
   runs reverse AD, belief propagation, Kalman, EP and the rest" (plan section 18). That is not what you meant and I am
   withdrawing it. You want **specific engines for specific cases**, each with its own interface and fields, and a shared
   **vocabulary** between them (section 1).
2. **Too much hedging.** I proposed spikes with kill criteria and a conformance corpus of fixtures as the first step. You
   pointed out that the TypeScript library is already the instantiation of most of these ideas: we have seen what works and
   what does not, we have the reviews, and we have external references (NumPy, SciPy, PyTorch, scikit-learn, Stan). I agree.
   The design starts from the anti-patterns we found (section 5) and the references, and is built properly. Fixtures stay out
   of the plan; tests are property tests, in-process comparison with the external references, and the TypeScript library
   where it is a useful reference.
3. **Observability as snapshots first.** Your description is simpler and better: an observer is passed in, it says what it
   wants and how often, and a default captures the final state (section 2).

## 1. Model, engine, data

**An engine is a philosophy for how to solve a problem.** Each paradigm that comes to a solution is an engine, with its own
interface, state and fields. A run is always the combination **model + engine + data (+ observer)**:

| engine                                       | what it takes                                            | what is specific to it                                                                                                                    |
| -------------------------------------------- | -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| **analytic** (closed form)                   | model, data                                              | one pass: normal equations, conjugate update, exact Gaussian; no iteration                                                                |
| **gradient-based** (solver slot)             | an objective from a model and data                       | a solver (L-BFGS, Newton, Adam, OWL-QN), a line search, stopping rules; "a logistic regression with L-BFGS" is the model plus this engine |
| **neural training** (the Lightning-like one) | a module (network, loss, optimiser setup), a data loader | epochs and batches, schedules, callbacks; uses the gradient machinery itself, automatically                                               |
| **expectation propagation**                  | a model as a factor graph, data                          | cavity distributions, tilted moments, damping, schedules; messages are natural parameters                                                 |
| **variational and stochastic variational**   | a model, a guide, data                                   | guides, ELBO estimators, optimiser, stopping                                                                                              |
| **MCMC and NUTS**                            | a log density with gradient, data                        | kernels, adaptation, chains                                                                                                               |
| **search, planning, reinforcement learning** | a problem or environment                                 | their own state and fields                                                                                                                |

The engines do not share an interface beyond the common vocabulary. They share:
- the **lifecycle** (the `Stepper`, hooks and observers, section 2) and the status words;
- the **way a method states its requirements** (what it needs from a model: a gradient, a factor graph, a simulator);
- **building blocks that really are identical**: natural parameters and Gaussian algebra, `ParamSet`, automatic
  differentiation, optimisers, linear operators, quadrature, random keys.

Rust sketch of the point: three engines with three different signatures, one shared lifecycle.

```rust
// each engine has its own configuration and its own state; only the lifecycle trait is shared
struct Lbfgs  { problem: Box<dyn Gradient>, cfg: LbfgsConfig }          // model as objective, solver as engine
struct Ep     { graph: FactorGraph, cfg: EpConfig }                     // cavities, damping, schedule
struct Svi<G: Guide> { model: Model, guide: G, cfg: SviConfig }         // guides and estimators

trait Stepper { type State: Clone; fn init(&self, key: Key) -> Self::State;
                fn step(&self, s: &mut Self::State, obs: &mut dyn Observe) -> Flow; }
```

## 2. The stepper, observers and hooks

You said the stepper is the really important idea: it is how the host and the engine go back and forth, so that
intermediate computations can be reported as they are computed, instead of everything arriving at the end. The modes to
support:

| mode                         | what happens                                                                                                                                                  |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **step by step**             | the host calls `step` and gets control back each time (a browser frame loop, a debugger, a "press play" page)                                                 |
| **run to the end**           | the engine loops; the host waits for the result (a batch job, a script)                                                                                       |
| **streaming**                | the engine runs and each step or event is pushed to the host as it happens (a JavaScript callback or event, a Python callback)                                |
| **budgeted** (anytime)       | run for a number of steps or a time, then return the current best, and continue later                                                                         |
| **early or lazy evaluation** | work done once up front (compiling a model, building a graph, validating) is separate from the steps, and a run can be created, checked and only then started |

**Observers.** An observer is a value passed into the run:

```rust
trait Observe {
    fn on_init(&mut self, v: &StateView) {}
    fn on_step(&mut self, t: u64, v: &StateView) {}            // typed view of the state, cheap to ignore
    fn on_event(&mut self, e: &Event) {}                       // typed intermediates inside a step
    fn on_done(&mut self, status: Status, v: &StateView) {}
}
```

- **Cadence is a wrapper, not a subscription**: `Every(10, observer)`, `LogSpaced(observer)`, `OnChange(observer)`. "Capture
  every 10 steps" is `Every(10, Collect::new())`. There are no named channels to subscribe to.
- **The default observer captures the final state** (and a small summary). That is the "maybe it is all we need to do" case,
  and it costs nothing during the run.
- **Observers are typed.** Events and state views are Rust types; the host gets generated types, never strings. Observers
  compose: collect, stream to the host, print, write a file, compute a diagnostic.
- **Zero cost when absent**: with the no-op observer the calls compile away.
- **Controllers are separate from observers.** A controller can stop or steer a run (early stopping, a learning-rate change,
  a pruner in a hyperparameter search) and says what it needs to read; an observer can never change a run. Requirements a
  controller declares cannot be switched off by the caller.

**Lightning as an analogy, not a name.** PyTorch Lightning has a module (what to compute), a trainer (the engine), callbacks
and loggers (hooks) and a data loader. The mapping to ours is model, engine, controllers and observers, data. The neural
engine can look like that without the vocabulary being forced on the others.

## 3. The first branch: the real core

What gets done first, and done very well. Everything else is built on it and none of it needs models:
1. **Tensors**: dtypes, views, broadcasting, reductions, gather and scatter, sorting, operators with in-place forms and
   methods for the elementary functions (`exp`, `expm1`, `log1p`, `softplus`, ...), the three sizes (small, vector and
   matrix, n-d).
2. **Numerics**: special functions, linear algebra (dense, structured, sparse, factorisations, solves), quadrature, root
   finding, FFT, interpolation and splines, distances.
3. **Automatic differentiation**: values and tapes, primitives with rules, forward and reverse, higher order, Hessian-vector,
   implicit rules, checkpointing, `vmap`.
4. **Distributions and bijectors**, robust in the tails, with gradients flowing through them, and **the natural
   parameterisation as part of the distribution**: `Normal::from_natural(eta1, eta2)`, `.natural()`, `.mean_params()`,
   `.log_partition()`, `.sufficient_stats()`, product, quotient and power of members, KL. In Python this is a class method
   (`Normal.from_natural(...)`), which is the natural place for it. EP, VMP, natural-gradient VI and conjugate updates then
   define no types of their own.
5. **A functional neural-network layer**: activations, convolution, pooling, attention and normalisation as functions,
   initialisers, and the losses. No models.
6. **Basic optimisers**: SGD, momentum and Nesterov, Adam, AdamW, RMSprop, AdaGrad, schedules, clipping; the solver
   interface that the gradient-based engine uses.
7. **The shared lifecycle** these need in order to exist: `Stepper`, observers and controllers, `ParamSet`, `Key`, status,
   and the typed events (section 2).

Out of the first branch: probabilistic models, the inference engines, estimators, evaluation and selection, applications.
They come after, as engines on this core, in roughly this order: the gradient-based and neural engines (they use only the
first branch), analytic regression and the closed-form engines, then EP and the variational and sampling engines (they use
the distribution layer's natural parameters).

The TOC's crates for this branch are marked `[core-1]`; everything else is provisional.

## 4. Backends and profiles (kept from the first version)

Every kernel has a readable reference implementation, deterministic and identical on every host, and fast implementations
selected by a backend (portable SIMD, AVX or NEON, `simd128`, an optional system BLAS or LAPACK, threads, later a GPU). A
profile says what the caller wants: `Reproducible` (reference kernels, bit-identical across hosts), `Fast` (best backend,
identical within tolerance) or `Native` (everything the machine has, which is what a locally compiled Python build can use).
The profile is reported to the observer so a result says how it was computed. The reference implementations are also the
teaching code.

## 5. Anti-patterns in the TypeScript library, and the rule that replaces each

You suggested looking at what we find wrong and fixing it by design. From the five reviews and the audits:

| anti-pattern found                                                                                                                                                          | the rule in the Rust core                                                                                                                        |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| log channels named by strings and glob patterns; derived values treated as channels; the caller can turn off what a run needs                                               | typed events and state views, observers as values, cadence wrappers; controllers' needs cannot be disabled                                       |
| a misspelled knob runs on defaults (F1); an unknown option tag selects the default option (F6)                                                                              | typed configs; unknown fields and unknown variants are errors                                                                                    |
| the tape silently stops at a million events (F7)                                                                                                                            | no silent caps; a dropped event leaves an explicit marker                                                                                        |
| a throwing step leaves the session inconsistent (F3); a fork shares live state (F8) or loses hook state (F5)                                                                | `State: Clone` (no aliasing), step returns a `Result`, rollback decided once in the runner, observers' and controllers' state is part of the run |
| 13 names for the iteration budget, `seed` and `key`, `optimiser` and `optimizer`, `clipNorm` and `maxGradNorm`                                                              | one name per concept, enforced by a derive on every config                                                                                       |
| statuses thrown as errors in 64 places, five ways of reporting a partly run state                                                                                           | one status vocabulary, returned                                                                                                                  |
| two styles of iterative method (registered algorithm and plain loop)                                                                                                        | one: the `Stepper`                                                                                                                               |
| the same helper written locally 25 times (dense solve), quadrature four times, Gaussian algebra five times, EP four times, line search four times, optimiser loops 19 times | one owner per capability; a registry and a CI check                                                                                              |
| `number[]` and `Float64Array` and `Tensor` for the same data (44 percent of files drop to raw arrays)                                                                       | `Vector` and `Matrix` views for algorithm code, `Tensor` for n-d, small fixed-size types                                                         |
| three log-density types and five compile paths from one model                                                                                                               | a model states the views it offers; each engine asks for the one it needs, compiled once                                                         |
| defaults that lose the tails (`1 - cdf`, `isf = ppf(1 - q)`); entropies by quadrature that is mis-sized; `logProb(0)` NaN for gamma(1)                                      | log-space tails in every family; a distribution law suite; edge cases tabulated                                                                  |
| L-BFGS ends silently at a kink or a stalled line search                                                                                                                     | solvers report why they stopped; a solver matrix; the problem declares smoothness                                                                |
| abstractions with no users (`defineTrainer`, `defineAgentMethod`, `sweepMethod`)                                                                                            | not carried over; abstractions appear after two real users                                                                                       |
| float32 accumulated in float32, int32 products losing bits, casts that wrap                                                                                                 | specified dtype semantics, tested against NumPy                                                                                                  |
| a result that depends on the last bit of `exp` (CI on arm64 against x64)                                                                                                    | one maths library, deterministic reference kernels, profiles                                                                                     |

## 6. What this changes in the notes and in the running TOC work

- The three TOC agents were told: no master engine (the planned `math/graph/propagate` is withdrawn), engines are per
  paradigm, observers and controllers as above, fixtures are out, the first branch is the list in section 3.
- `PLAN-core-design.md` sections 18 and 19 are partly superseded; their headings now say so. The useful part of 18 is the
  list of what is **shared in kind** between methods (the table), kept as background, not as a design. The useful part of 19 is
  the typed schema and the consumer rule; the observer design here replaces its subscription and snapshot machinery.
- The five spikes are dropped as a gate. The riskiest bit I would still build first is the boundary of `Value`, the tape and
  the handles across hosts, because every engine sits on it; but that is building, not a trial.

## 7. Questions

1. Is the first-branch list in section 3 right, in scope and order? In particular: is the functional neural-network layer
   (without models) in the first branch as you said, and do the optimisers include the solver interface for L-BFGS-style
   methods or only the stochastic ones to start?
2. Is "model + engine + data + observer" the right sentence for what a run is?
3. Observers and controllers: are those the hooks you want, or are there others (for example a hook that sees a gradient,
   or one that can veto a step)?
4. Which engine should be the first built after the core: the neural one, or the gradient-based solver?
