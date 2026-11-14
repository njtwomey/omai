# One interface for inference methods: what the TypeScript does, and the Rust design

Read-only review, 2026-11-14. Nothing was run (no tests, tsc, make). Paths are relative to
`packages/engine/src/lib/` unless they start with `docs/` or `apps/`. Lines were read in the working tree.

## 0. The short answer

- The TypeScript already has one run shape for every method: `InferenceMethod` = a trace `Method` (knobs as a
  `Space`, typed tape, `make` giving an `Algorithm`) plus `family`, `check` and `posterior`
  (`probprog/inference/method.ts:61`), a table of makers `methodKinds` (`probprog/inference/models.ts:124`) and a
  union-of-knobs builder `methodSpace` (`probprog/inference/method-space.ts:68`). A page can already run NUTS, EP or
  SVI the same way.
- What is NOT shared is everything under that shape: how the model is compiled for each method (five different
  compile paths), the log-density type (three), the knob names, the budget, the status of a partly run state, the
  evidence packaging, the names of the tape paths, the two capability vocabularies. The pocs pages carry per-method
  switches to hide this (`apps/pocs/src/examples/example-method.ts:67-84,236-270`).
- Recommended shared structure: `Model` (compiled once into several _views_) -> `InferenceMethod` (config, state,
  step) -> `Posterior` (one enum plus a query trait) + `Evidence` + `Diagnostics` + `Status`, all driven by one
  generic `Run<M>` (init, step, snapshot, clone, seek, fork). Three families keep their own _slots_ (kernel and
  adaptation; projection, schedule, damping; guide, estimator, optimiser). The state types and units of work stay
  different. That is essential, not accidental.
- This does not contradict decision 2 of `docs/probprog/PLAN.md:62-76` ("no single entry point"). The user still
  chooses the method; what is added is one _shape_ so the choice is a value (`MethodChoice`), not a code path.

## A. What is already common, and what is not

### A.1 Shared today (with where)

| concept                                                                                           | where it is shared                                              | evidence                                                        |
| ------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | --------------------------------------------------------------- |
| `Algorithm` = `init`, `step`, `done`, `observe`, `serialise`, `snapshot`                          | every iterative method, MCMC, EP, SVI, SMC                      | `trace/algorithm.ts:116`                                        |
| step key = fold of run key and `t`                                                                | the stepper, so pause/resume reproduces a run                   | `trace/algorithm.ts:29-40`                                      |
| `RunStatus` = completed, converged, diverged, stopped, failed                                     | numeric routines, EP verdict, SVI driver                        | `trace/events.ts:28`                                            |
| `Method` (knobs `Space`, typed contract, defaults, hooks)                                         | all methods                                                     | `trace/session.ts:43`                                           |
| `Session` (advance, seek, fork, probe, project)                                                   | all methods                                                     | `trace/session.ts:152`                                          |
| budget and snapshot knobs `budgetMs/Steps`, `snapshotEveryMs/Steps`                               | added by `withAnytime` to every inference method                | `probprog/inference/method.ts:79,125`                           |
| `runAnytime` (budget, cadence, cancel)                                                            | all methods on `session`                                        | `probprog/inference/method.ts:234`                              |
| `check(analysis) -> Verdict{applies, reason, missing, hint}`                                      | every method of `methodKinds`                                   | `probprog/inference/method.ts:46`                               |
| `Posterior` (form, marginal, sample, mean, quantiles, logProb, logEvidence, diagnostics, summary) | every engine and method                                         | `probprog/posterior.ts:56`                                      |
| `ModelSpec`, `bind`, ids                                                                          | NUTS, EP, SVI, Gibbs all read the same bound spec               | `probprog/model/spec.ts:235`                                    |
| the kernel contract `MCMCKernel{init, step(key,state)} -> {state, info}`                          | 14 samplers on one driver                                       | `sampling/chains.ts:60`, `probprog/inference/_mcmc-driver.ts:1` |
| `LogDensity` on unconstrained reals (value, value-and-grad, constrain)                            | all kernels, Laplace, Pathfinder, SVGD, nested                  | `sampling/target.ts:42`                                         |
| the id convention (a site name = a node = a variable id)                                          | spec, factor graph, tape, picture                               | `message-passing/core/types.ts:15-40`                           |
| a per-node belief record `NodeState` (mean, sd, interval, probs, rhat, ess)                       | `modelRun` view for any method                                  | `exposition/model-run.ts:19-40`                                 |
| registries with typed entries and load-time checks                                                | operators (`defineOperator`), VI (`defineGuide/Estimator/Init`) | `probprog/variational/registry/define.ts:1-11`                  |

### A.2 Could be shared, is not

1. **Three "target" types.** `LogDensity` on a flat vector (`sampling/target.ts:42`); a prior plus likelihood pair
   for tempered SMC, nested and bridge (`probprog/engines/smc.ts:319-347`, `temperedProblem`); the program itself
   (a closure) for SVI, whose estimator takes `(key, model, guide, data, params)`
   (`probprog/variational/estimators/elbo.ts:50-61`). VI could use `LogDensity` plus a bijector; AdvancedVI and TFP
   do exactly that (`docs/probprog/svi-survey.md:155-157`).
2. **Five compile paths from one spec.** `toProgram` (closure), `potentialEnergy` (`probprog/density.ts:321`),
   `temperedProblem`, `toFactorGraph` via `prepare` (`probprog/inference/_support.ts`), and `analyseSpec`. Each method
   calls its own. Nothing caches a compiled model across methods.
3. **Two analyses and two applicability vocabularies.** `SpecAnalysis` (static, `probprog/model/analysis.ts:126`)
   against `ProgramAnalysis` (one traced run), joined as `ModelAnalysis` (`probprog/inference/model-input.ts`). The
   old planner asks `applies -> Feasibility{quality, cost}` (`probprog/engines/engine.ts:29,53`); the methods ask
   `check -> Verdict`; EP also has `mpVerdict` and `factorGraphVerdict`.
4. **Four taxonomies of "what kind of answer".** `MethodFamily` (`method.ts:30`), `EngineQuality`
   (`engines/engine.ts:17`), `PosteriorForm` (`posterior.ts:32`), `Bound` (`variational/registry/define.ts:32`).
5. **Two `runAnytime`.** One for any session (`probprog/inference/method.ts:234`), one for EP graphs only with its
   own status word set `RunStatus | 'budget' | 'cancelled'` (`message-passing/algorithms/anytime.ts:36,75`).
6. **Hand-written exact versions kept beside the general ones** (`pgm/inference`, `gp/approximations`,
   `mixture/variational`, `decomposition/lda`: `docs/probprog/PLAN.md:524-526`). In Rust these should be tests of the
   general engine, not second implementations.
7. **Diagnostics are free-form JSON.** `Posterior.diagnostics: Record<string, Json>` (`posterior.ts:66`). The keys
   differ per method (B.2), so no generic code can read "did it work".

## B. Where the three families really differ

### B.1 Essential differences (keep them, give them a place in the design)

| aspect                       | MCMC                                                                                                                               | message passing (EP, VMP, BP)                                                                          | VI / SVI                                                                                                 |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------- |
| what the model must offer    | density and gradient on R^d (`sampling/target.ts:42`)                                                                              | a factor graph of exp-family variables with operators per factor (`message-passing/core/types.ts:271`) | density and gradient, a guide, often reparameterisation; structure for discrete sites                    |
| state                        | per chain: position, log density, momentum-free kernel state, tuned step size and mass matrix (`inference/nuts-method.ts:134-147`) | one message per edge plus cursor, damping, restart counters (`message-passing/engine/state.ts:73`)     | guide parameters, optimiser state, ELBO monitor, restart bookkeeping (`variational/engines/_monitor.ts`) |
| unit of work                 | one transition of every chain                                                                                                      | one sweep, factor or message (`granularity`)                                                           | one gradient step on a Monte Carlo ELBO estimate                                                         |
| parallelism                  | across chains (independent)                                                                                                        | across factors only if flooding; serial schedules are sequential                                       | across MC samples and minibatch rows                                                                     |
| noise                        | stochastic transitions                                                                                                             | deterministic given the start (EP, VMP)                                                                | stochastic gradient                                                                                      |
| representation of the answer | draws with chain structure                                                                                                         | exp-family beliefs per variable, plus factors' messages                                                | a distribution (guide) with parameters                                                                   |
| evidence                     | not produced by NUTS (bridge, stepping stone are separate methods)                                                                 | EP energy or Bethe, an approximation with no error bar (`message-passing/engine/evidence.ts:74`)       | ELBO, a bound (lower, upper or surrogate: `Bound`)                                                       |
| asymptotics                  | exact as draws grow                                                                                                                | none (fixed point of a different objective)                                                            | none (best member of the family)                                                                         |
| warm-up                      | adaptation phase with its own state machine (`warm`, `chain`, `tuned`)                                                             | optional damped warm-up and restarts (`state.ts:25-58`)                                                | optional warm-up and restarts (`loopKnobs`, `variational/registry/knobs.ts:79`)                          |

The other methods fit these columns: SMC, nested, importance, ABC and the particle filter have a _population_
state and a weighted-draws answer with a consistent evidence estimate; Laplace and EM have a _point plus curvature_
state; exact methods have no iteration.

### B.2 Accidental differences, with the variants found

| aspect                         | variants found (cite)                                                                                                                                                                                                                                                                                                                | proposal                                                                                                |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------- |
| how the model is handed over   | `nutsMethod(model)` closes over a spec or a closure (`nuts-method.ts:300`); EP refuses closures and compiles in `prepare` (`mp.ts` `specMethod`); SVI takes `options.guide`; a worker uses `inferenceMethodFor(registry, kind, name, data)` (`models.ts:209`)                                                                        | one `Model` value; each method asks for a view                                                          |
| size of the run                | MCMC: knobs `numWarmup`, `numDraws`, `thin`, session `steps` is only a cap (`nuts-method.ts:149-161,280-298`); SVI: session `steps` or a `steps` knob a page adds (`example-method.ts:206`); EP: `maxSweeps` and `tol`; Laplace, Pathfinder: `maxIterations`                                                                         | `RunSpec.budget` (steps, work) separate from method knobs; methods keep only what changes the algorithm |
| count of draws or particles    | `numDraws` (NUTS, Gibbs, Pathfinder), `numSamples` (importance, ABC rejection: `importance-method.ts:54`, `abc-methods.ts:208`), `numParticles` (SMC, ABC-SMC), `particles` (SVGD: `svgd-method.ts:79`), `numLive` (nested)                                                                                                          | `n_chains`, `n_draws`, `n_particles` only; one name per meaning                                         |
| tolerance                      | `tol` (EM, SVI, SVGD, EP), `tolerance` (nested: `nested-method.ts:63`)                                                                                                                                                                                                                                                               | `tol`                                                                                                   |
| `numSteps`                     | leapfrog steps (HMC `mcmc-methods.ts:279`, tempering `tempering-method.ts:104`), SVI steps (`svi.ts:785`, pocs page)                                                                                                                                                                                                                 | `n_leapfrog`; steps are the run's                                                                       |
| `restarts`                     | EP: damped restarts of a stalled run (`state.ts:51`); VI: several optimiser starts (`knobs.ts:124`)                                                                                                                                                                                                                                  | same word, two meanings: rename (`damped_restarts`, `n_starts`)                                         |
| objective on the tape          | `mcmc/logDensity`, `gibbs/logJoint`, `em/objective`, `svi/elbo`, `pathfinder/elbo`, `laplace/logDensity`, `svgd/logDensity`, `mp/evidence`, `mp/elbo`, `smc/logEvidence`, `importance/logEvidence`                                                                                                                                   | one `run/objective` plus its kind; keep method paths for detail                                         |
| snapshot path                  | `mcmc/snapshot`, `svi/snapshot`, `gibbs/snapshot`, `smc/snapshot`, `mp/posterior` (`mp.ts`)                                                                                                                                                                                                                                          | one `run/posterior`                                                                                     |
| status of a state read mid-run | `stopped` (importance `importance-method.ts:116`, SMC `smc-methods.ts:114`, nested `nested-method.ts:111`); `diagnostics.partial` (NUTS `nuts-method.ts:324`); `failed` with "no draws yet" (NUTS) or "fewer than two draws" (importance); SVI `completed` or `stopped` by whether the ELBO still rises                              | `Status::Running` plus a `Phase`                                                                        |
| evidence packaging             | `Estimate{value, standardError, method: string}` (`base/results.ts:17`): se 0 for exact, NaN for SMC and particle filter (`engines/smc.ts:265,422`), absent for EP when undefined (`diagnostics.evidenceUndefinedAt`), the kind of bound hidden in a free `method` string (`'collapsed-bound (...)'`, `'ep-energy (rows expanded)'`) | `Evidence{value, kind, se, method}` with `kind` an enum                                                 |
| capability check               | `check -> Verdict`; `applies -> Feasibility`; `mpVerdict`; `epRoute` picks plain EP or EP in a grid (`ep-route.ts:43`)                                                                                                                                                                                                               | one `Requirements` set plus an optional refusal sentence                                                |
| partial posterior              | each method builds its own (`posterior(state, config)`) and each catches its own "not ready" case                                                                                                                                                                                                                                    | one rule: a posterior is always readable once `init` ran                                                |
| defaults                       | per method knob defaults, then `exampleStarting` and `FIXED` per method in the pocs (`example-method.ts:67-77`)                                                                                                                                                                                                                      | defaults live in the method's `ConfigSpace`; pages never override per method                            |
| result wrapper                 | `Posterior` for programs; `Chains` for MCMC; `FactorGraphPosterior` read-back (`model/factor-graph/readback.ts`); `NodeState` for pictures                                                                                                                                                                                           | one `Posterior` enum                                                                                    |
| diagnostics keys               | NUTS: `divergences`, `stepSizes`, `partial`, `iterations`; SVI: `finalElbo`, `fit`, `statusReason`; EP: `improper`, `sweeps`, `change`; SMC: its own                                                                                                                                                                                 | typed `Diagnostics` (C.7)                                                                               |
| the page must know the method  | `isVariational`, `hasStepsKnob`, `exampleObjective` (`example-method.ts:80-84,264-270`)                                                                                                                                                                                                                                              | `Method::objective_path()` and `expected_steps()` on the trait                                          |

## C. The shared structure

### C.1 Nouns

| noun                | meaning                                                                        | exists in TS as                                          |
| ------------------- | ------------------------------------------------------------------------------ | -------------------------------------------------------- |
| `Model`             | a value with static info and several compiled views                            | `ModelSpec`, `BoundModel`, `Model` closure               |
| `Target` / view     | what a method needs from a model (C.3)                                         | `UnconstrainedModel`, `TemperedProblem`, `CompiledGraph` |
| `Method` + `Config` | an algorithm and its knobs as data                                             | `InferenceMethod` + `Space`                              |
| `RunSpec`           | seed, budget, snapshot policy, trace policy; the same for every method         | `anytimeKnobs`, `AnytimeOptions`                         |
| `Setting`           | a choice in a slot table (kernel, projection, guide, estimator, optimiser)     | `defineGuide`, `projections`, `mcmcKernels`              |
| `State`             | all that is needed to continue (clone, serialise)                              | `Algorithm` state                                        |
| `Step`              | the smallest unit worth showing or cancelling                                  | `Algorithm.step`                                         |
| `Tape`              | typed records per step                                                         | `Contract`, `TraceSchema`                                |
| `Approximation`     | the object that stands for the posterior (guide, belief set, particles, chain) | guides, `Family`, `Chains`, `SMCState`                   |
| `Posterior`         | the read side of an approximation                                              | `Posterior`                                              |
| `Evidence`          | log p(data) with its kind and error                                            | `Estimate`                                               |
| `Diagnostics`       | typed health report                                                            | `Posterior.diagnostics` (JSON)                           |
| `Status`            | how the run stands                                                             | `RunStatus`                                              |

### C.2 The method trait

```rust
/// One method. Typed inside, erased at the edge by `DynMethod` (blanket impl below).
pub trait InferenceMethod: Send + Sync + Sized + 'static {
    type Config: MethodConfig;                   // serde, Clone, has a ConfigSpace; knobs only, no model
    type State: Clone + Serialize + DeserializeOwned + Send;
    type Needs: ModelView;                       // what it asks of the model, see C.3

    const NAME: &'static str;
    const FAMILY: Family;                        // Exact, MessagePassing, Variational, Mcmc, Smc, Nested, LikelihoodFree, Composite
    const GUARANTEE: Guarantee;                  // Exact, AsymptoticallyExact, Consistent, Approximate, LikelihoodFree

    fn config_space() -> ConfigSpace;            // knobs with defaults, labels, units (the TS Space)
    fn requirements(cfg: &Self::Config) -> Requirements;   // flags: GRAD, HVP, SUBSAMPLE, FACTOR_GRAPH, ...
    fn schema(cfg: &Self::Config) -> TapeSchema; // paths, kinds, shapes (the TS contract)

    /// Build the method on a model. Refusal carries the verdict (the TS: check and init say the same).
    fn build(model: &Model, cfg: Self::Config) -> Result<Self, Refusal>;
    fn init(&self, key: Key, start: Start<'_>) -> Result<Self::State, Failure>;
    fn step(&self, st: &mut Self::State, cx: &mut StepCx<'_>) -> StepReport;
    fn status(&self, st: &Self::State) -> Status;
    fn posterior(&self, st: &Self::State) -> Posterior;     // readable at any state after init
    fn observe(&self, st: &Self::State, tape: &mut dyn TapeWriter);

    /// What a page needs without knowing the method.
    fn objective(&self) -> Option<ObjectiveInfo> { None }    // path, name, direction, bound kind
    fn expected_steps(&self) -> Option<u64> { None }
}

pub struct StepCx<'a> {
    pub t: u64,
    pub key: Key,                 // fold_in(run_key, t): same at step t however the run was paused
    pub exec: &'a dyn Executor,   // par_map over chains or particles; deterministic by index
    pub work: &'a mut Work,       // density_evals, grad_evals, factor_updates, simulations
}
pub struct StepReport { pub work: Work, pub phase: Phase, pub done: Option<Status> }

pub enum Start<'a> { Default, Values(&'a [f64]), FromPosterior(&'a Posterior), Strategy(InitStrategy) }
```

Notes on the choices:
- `Start::FromPosterior` is the one new hook. It carries the "approximation as warm start" patterns of
  `docs/probprog/PLAN.md:556-557`: Laplace or Pathfinder gives the mass matrix or the start of NUTS; EP gives an SMC
  proposal.
- `step` takes `&mut State` (Rust-idiomatic, no copies). `Clone` is for fork and for kept frames; the TS `snapshot`
  hook (`trace/algorithm.ts:116`) becomes `Clone`.
- `build` replaces the TS closure `nutsMethod(model)`. Compilation to a view happens once, here, through `Model`
  (C.3), so a refusal is the same value in `check` and in `init`. This is the property the EP code already has
  (`docs/probprog/ep.md:175`).

### C.3 The model side: views, not a lowest common denominator

A method that needs only `LogDensity` is portable; one that needs factors is not. Do not hide that: give the model
one accessor per view and let a refusal be a value.

```rust
pub struct Model { /* IR (ModelSpec), bound data, ids, cached views */ }
impl Model {
    pub fn info(&self) -> &ModelInfo;                                   // = SpecAnalysis: sites, dims, features, plates
    pub fn log_density(&self) -> Result<Arc<dyn LogDensity>, Refusal>;  // unconstrained, enumerated sites summed out
    pub fn prior_lik(&self)   -> Result<Arc<dyn PriorLikelihood>, Refusal>;
    pub fn factor_graph(&self, o: &CompileOptions) -> Result<Arc<FactorGraph>, Refusal>;
    pub fn conditionals(&self)-> Result<Arc<dyn Conditionals>, Refusal>; // Gibbs, conjugate, collapse
    pub fn simulator(&self)   -> Result<Arc<dyn Simulator>, Refusal>;    // ABC, prior predictive, importance proposal
    pub fn state_space(&self) -> Result<Arc<dyn StateSpace>, Refusal>;   // particle filters, PMCMC, chains
    pub fn enumerable(&self)  -> Result<Arc<dyn Enumerable>, Refusal>;   // exact and EM E-step
}

bitflags! { pub struct DensityCaps: u8 { const GRAD; const HVP; const SUBSAMPLE; const FACTORISED; const BATCH; } }

pub trait LogDensity: Send + Sync {
    fn dim(&self) -> usize;
    fn names(&self) -> &[String];                                  // x[0], w[3]: map to site ids
    fn caps(&self) -> DensityCaps;
    fn logp(&self, x: &[f64]) -> f64;                              // NaN reads as -inf
    fn logp_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64, Unsupported>;
    fn logp_grad_stoch(&self, key: Key, x: &[f64], g: &mut [f64]) -> Result<f64, Unsupported>; // minibatch plates
    fn hvp(&self, x: &[f64], v: &[f64], out: &mut [f64]) -> Result<(), Unsupported>;
    fn batch_logp(&self, xs: MatRef<'_>, out: &mut [f64]);         // ensembles, SMC, SVGD; also cuts wasm call cost
    fn transform(&self) -> &dyn Transform;                         // constrain, unconstrain, log-det Jacobian
    fn factors(&self) -> Option<&dyn Factorised>;                  // per-factor scope and value
}

pub trait PriorLikelihood: LogDensity {                            // temper: prior + beta * likelihood
    fn log_prior(&self, x: &[f64]) -> f64;
    fn log_lik(&self, x: &[f64]) -> f64;
    fn sample_prior(&self, key: Key) -> Vec<f64>;
}
pub trait Factorised: Send + Sync {
    fn n_factors(&self) -> usize;
    fn scope(&self, i: usize) -> &[usize];                         // coordinates it reads
    fn log_factor(&self, i: usize, x_scope: &[f64]) -> f64;        // the numeric fallback of EP
    fn operator(&self, i: usize) -> Option<&OperatorRef>;          // closed-form rule key, if any
}
```

Why these seven views, from the code:
- `LogDensity`: NUTS, HMC, RWM, MALA, Barker, slice, elliptical slice, SGLD, SGHMC, MCLMC, AIES, ChEES, parallel
  tempering, Laplace, Pathfinder, SVGD, DADVI, linear response, boosted VI (`probprog/variational/engines/*.ts` and
  `inference/mcmc-methods.ts` all call `potentialEnergy`).
- `PriorLikelihood`: tempered SMC, nested, bridge and stepping stone (`probprog/engines/smc.ts:319`).
- `FactorGraph`: EP, VMP, BP, `svi-graph`, collapsed VI, `ep-grid`, `ep-multistart` (`model/factors.ts`).
- `Conditionals`: Gibbs, `hybrid`, conjugate, collapse (`engines/gibbs.ts`, `model/collapse-plan.ts`).
- `Simulator`: ABC, importance from the prior, predictive checks.
- `StateSpace`: particle filter, PMCMC, forward-backward (`model/scan.ts`, `state-space-methods.ts`).
- `Enumerable`: enumeration, junction tree, EM's E-step, discrete sites inside NUTS (`nuts.ts` `inferDiscrete`).

`Needs` on a method is then `LogDensityView`, `FactorGraphView` and so on; `requirements()` lets the planner check
without building (C.9). `Model::info().features` becomes a bitset instead of the phrases
(`probprog/model/analysis.ts:162`).

### C.4 The approximation slot

An approximation is what a method iterates on, apart from the model. Four kinds exist, each with a write side
(parameters) and a read side (a `Posterior`).

```rust
pub trait Approximation: Send + Sync {
    type Params: Clone + Serialize + DeserializeOwned;          // the whole state of the approximation
    fn init(&self, d: &dyn LogDensity, key: Key, how: InitStrategy) -> Self::Params;
    fn log_prob(&self, p: &Self::Params, x: &[f64]) -> Option<f64>;   // None for particles, SVGD
    fn sample(&self, p: &Self::Params, key: Key, n: usize) -> DrawSet;
    fn posterior(&self, p: &Self::Params) -> Posterior;
}
pub trait Reparameterised: Approximation {                       // pathwise ELBO gradients
    fn rsample_vjp(&self, p: &Self::Params, key: Key, n: usize, f: &mut dyn FnMut(&[f64], &mut [f64]) -> f64) -> (f64, Self::Params);
    fn entropy(&self, p: &Self::Params) -> Option<f64>;
}
pub trait NaturalParams: Approximation {                         // natural-gradient SVI, VMP, EP
    fn to_natural(&self, p: &Self::Params) -> Vec<f64>;
    fn from_natural(&self, eta: &[f64]) -> Self::Params;
}
```

| approximation                                                               | `Params`                                             | read side                     | used by                                                |
| --------------------------------------------------------------------------- | ---------------------------------------------------- | ----------------------------- | ------------------------------------------------------ |
| Gaussian guide (mean-field, full-rank, low-rank), flow, mixture, structured | loc, scale, flow weights                             | `Posterior::Guide`            | SVI family, Laplace, Pathfinder, DADVI                 |
| exp-family message set                                                      | `eta` per edge (`message-passing/core/types.ts:80`)  | `Posterior::Beliefs`          | EP, VMP, BP, SEP, svi-graph                            |
| particle set                                                                | points, log weights, ancestors                       | `Posterior::Weighted`         | SMC, importance, ABC-SMC, SVGD (equal weights), nested |
| Markov kernel plus chain                                                    | position, kernel state, tuned parameters, kept draws | `Posterior::Draws`            | every MCMC                                             |
| point plus curvature                                                        | mode, Hessian                                        | `Posterior::Point` or `Guide` | MAP, Laplace, EM                                       |

The exp-family algebra is shared by two of these (`Family`: product, quotient, power, moments, from_moments, KL,
`message-passing/core/types.ts:80-125`): conjugate exact inference, natural-gradient SVI, VMP and EP all need it.

### C.5 The posterior

```rust
pub enum Posterior {
    Draws(DrawSet),                      // [chain, draw, ...dims], equal weights
    Weighted(DrawSet, LogWeights),       // importance, SMC, ABC
    Beliefs(BeliefSet),                  // exp-family marginals by site, joint blocks, messages
    Guide(Arc<dyn Approximation + Read>),
    Point(PointEstimate),                // mode, optional Hessian
    Mixture(Vec<(f64, Posterior)>),      // ep-grid, ep-multistart, parallel nodes
    Failed(Failure),                     // typed reason, never a bare string
}
pub trait PosteriorRead {
    fn sites(&self) -> &[SiteId];
    fn marginal(&self, s: &SiteId) -> Marginal;               // Dist(closed form) or Empirical
    fn mean(&self, s: &SiteId) -> Tensor;   fn variance(&self, s: &SiteId) -> Tensor;
    fn quantiles(&self, s: &SiteId, p: &[f64]) -> Tensor;
    fn draw(&self, key: Key, n: usize) -> DrawSet;            // joint draws
    fn log_prob(&self, x: &Named<Tensor>) -> Option<f64>;     // when it has a density
    fn log_evidence(&self) -> Option<Evidence>;
    fn diagnostics(&self) -> &Diagnostics;
    fn status(&self) -> Status;
    fn summary(&self, prob: f64) -> Vec<SummaryRow>;
}
```

This is the TS `Posterior` (`probprog/posterior.ts:56-98`) with `form` made a real sum type, `Mixture` added (it is
how `ep-grid` and `ep-multistart` report, `ep-grid.ts:590`) and the status and diagnostics typed.

### C.6 Evidence

```rust
pub struct Evidence { pub value: f64, pub kind: EvidenceKind, pub se: Option<f64>, pub method: &'static str }
pub enum EvidenceKind {
    Exact,                 // enumeration, conjugate, Kalman, forward-backward
    LowerBound,            // ELBO of a lower-bound estimator
    UpperBound,            // CUBO, chi bound (svi `bound: 'upper'`)
    Approximate,           // EP energy, Bethe, Laplace: no error bar, no guarantee
    Estimate,              // SMC, nested, bridge, importance: consistent, with se
}
```

`se: None` replaces both `0` (exact) and `NaN` (unknown), the two meanings the TS overloads
(`probprog/engines/smc.ts:265`, `engines/conjugate.ts:250`). When EP has no evidence the posterior says why in a typed
`Warning::EvidenceUndefined{factors}`, as `evidenceUndefinedAt` does today.

### C.7 Diagnostics and status

```rust
pub enum Status { Running, Completed, Converged, Stopped, Diverged, Failed }   // the TS five plus Running
pub enum Phase  { Init, Warmup, Adapting, Sampling, Sweeping, Fitting, Hessian, Recovering, Done }
pub enum Reason { Tolerance, BudgetSteps, BudgetWork, Cancelled, Stalled, NonFinite, Degenerate, ImproperMessage, NoDraws, Other(String) }

pub struct Diagnostics {
    pub status: Status, pub reason: Option<Reason>, pub phase: Phase,
    pub steps: u64, pub work: Work,
    pub objective: Option<Objective>,           // name, value, direction, kind: Bound | LogDensity | Energy | Evidence
    pub warnings: Vec<Warning>,                 // Divergences(n), HighKhat(k), LowEss(x), ImproperMessages(n), ...
    pub detail: Detail,
}
pub enum Detail {
    Chains   { rhat: Vec<f64>, ess_bulk: Vec<f64>, ess_tail: Vec<f64>, mcse: Vec<f64>, divergences: u64,
               bfmi: Vec<f64>, tree_depth_hits: u64, step_sizes: Vec<f64> },
    Messages { sweeps: u64, change: f64, improper: ImproperCounts, unresolved: u64, restarts: u32 },
    Variational { elbo_smoothed: f64, khat: Option<f64>, ess: Option<f64>, gap_to_iw: Option<f64>, starts: u32 },
    Particles { ess: f64, resamples: u64, acceptance: Option<f64>, temperature: Option<f64> },
    Optimiser { grad_norm: f64, iterations: u64 },
    Exact,
}
```

Status semantics to keep from the TS: `done` is asked at every step, the last included; `Completed` means the budget
ran out; an algorithm whose verdict fires at the last step ends with its own status (`trace/algorithm.ts:1-14`). The
new `Running` is for a snapshot of an unfinished run, replacing the five improvisations in B.2.

`Work` is new and is the comparable axis. A NUTS step, an EP sweep and an SVI step are not the same size; gradient
evaluations, factor updates and simulations are. Budget and the pages' progress bars can use it.

### C.8 The run (one generic driver)

```rust
pub struct Run<M: InferenceMethod> { method: M, spec: RunSpec, key: Key, t: u64, state: M::State, tape: Tape, ckpts: Vec<(u64, Vec<u8>)> }
impl<M: InferenceMethod> Run<M> {
    pub fn new(model: &Model, cfg: M::Config, spec: RunSpec, start: Start) -> Result<Self, Refusal>;
    pub fn advance(&mut self, b: Budget) -> Slice;                  // steps and work; wall clock is the host's
    pub fn status(&self) -> Status;
    pub fn posterior(&self) -> Posterior;
    pub fn state_at(&self, t: u64) -> M::State;                     // via checkpoints
    pub fn fork(&self, t: u64, over: Overrides) -> Self;
    pub fn probe(&self, path: &str, args: Json) -> Derived;
}
/// Erased form for registries, Python and wasm wrappers.
pub trait DynMethod: Send + Sync { /* new_run(model, json_cfg, spec) -> Box<dyn DynRun>; kind, family, config_space, requirements */ }
impl<M: InferenceMethod> DynMethod for M { /* blanket */ }
```

State sharing for fork: keep the kept draws in an append-only `Arc` segment list so `Clone` is cheap and fork shares
the prefix. A flat `Vec` of draws cloned at every checkpoint is the cost to avoid (`NutsChainState.kept`,
`nuts-method.ts:118-131`, is that today).

### C.9 Slots and tables

Each family keeps one table of options, as the TS does, but with the same `define_*` shape and load-time validation
(`variational/registry/define.ts:1-11`):

| family          | slot tables                                                                                                                                                                     | TS source                                                        |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| MCMC            | `Kernel` (rwm, mala, barker, hmc, nuts, slice, ess, sgld, sghmc, mclmc, ensemble, chees), `Adaptation` (dual averaging, windowed mass matrix, low-rank), `Integrator`, `Metric` | `engines/mcmc-options.ts:40`, `sampling/hamiltonian/*`           |
| message passing | `Projection` (moment, klqp, sum-product, alpha, numeric), `Schedule`, `Granularity`, `Regions`, `Improper`, `Power`, `Damping`, `Family` per variable                           | `message-passing/engine/projections.ts:79`, `schedules.ts:14-17` |
| VI              | `Guide`, `Estimator` (ELBO variants), `Init`, `Optimiser`, `Schedule`, loop safeguards                                                                                          | `variational/registry/*`, `optim/transform.ts:46`                |
| population      | `Resampler`, `Proposal`, `Tempering ladder`, `MoveKernel` (an MCMC kernel)                                                                                                      | `sampling/smc.ts`, `state-space-methods.ts`                      |

A config is a tagged enum (`MethodChoice { kind, config }` serialised as `{method: "nuts", ...knobs}`), exactly the
union space `methodSpace` already builds (`method-space.ts:68`).

### C.10 Existing methods mapped

Needs = view from C.3. "Gaps" = what does not map cleanly today.

| method                                                                                                           | config (main knobs)                                                        | state                                                     | one step                               | posterior                           | evidence                                                     | needs                                                          | gaps                                                                                 |
| ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- | --------------------------------------------------------- | -------------------------------------- | ----------------------------------- | ------------------------------------------------------------ | -------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| NUTS, HMC                                                                                                        | chains, warm-up, draws, thin, tree depth, target accept, dense mass        | per chain: warm-up or `HMCState`, tuned params, kept rows | one transition per chain               | `Draws` with R-hat, ESS             | none                                                         | LogDensity (GRAD)                                              | enumerated discrete sites recovered in a late stage (`nuts-method.ts:134`)           |
| RWM, MALA, Barker, slice, ESS, MCLMC, SGLD, SGHMC                                                                | as above plus own                                                          | same driver                                               | one transition per chain               | `Draws`                             | none                                                         | LogDensity (SGLD: SUBSAMPLE)                                   | none                                                                                 |
| AIES, ensemble slice, ChEES                                                                                      | walkers, ...                                                               | walker positions                                          | one ensemble move                      | `Draws`                             | none                                                         | LogDensity (BATCH helps)                                       | walkers are one chain with a population: `Executor` over walkers                     |
| parallel tempering                                                                                               | ladder, kernel                                                             | replicas, swap counts                                     | transition plus swaps                  | `Draws` (cold)                      | none                                                         | LogDensity                                                     | composite over a kernel                                                              |
| Gibbs, `hybrid`                                                                                                  | blocks, kernel per block                                                   | position, sweep                                           | one sweep over blocks                  | `Draws`                             | none                                                         | Conditionals (+ LogDensity)                                    | block target needs conditional densities; `Conditionals` view                        |
| EP, VMP, BP                                                                                                      | projection, schedule, granularity, damping, improper, tol, restarts, power | message per edge, cursor                                  | one sweep, factor or message           | `Beliefs`                           | EP energy (`Approximate`); VMP ELBO (`LowerBound`); BP Bethe | FactorGraph                                                    | closure programs refused (no graph); some operators have no rule: refusal names them |
| SVI family (`svi`, trace-graph, enum, STL, Renyi, structured, mixture, deterministic, forward KL, CUBO, relaxed) | guide, estimator, optimiser, lr, particles, clip, restarts, patience       | guide params, optimiser state, monitor                    | one optimiser step                     | `Guide`                             | ELBO by `Bound`                                              | LogDensity + Reparameterised (+ Enumerable for exact discrete) | TraceGraph needs dependency structure: a `Structure` view; score-function terms      |
| natural SVI, svi-graph, collapsed                                                                                | + schedule exponent, plate                                                 | graph messages (global, local)                            | one minibatch update                   | `Beliefs` or `Guide`                | ELBO                                                         | FactorGraph + partition                                        | between VI and message passing: use `NaturalParams` and the graph view               |
| Laplace                                                                                                          | optimiser, max iter, Hessian mode                                          | stage, iterate, L-BFGS state                              | one L-BFGS step; then one Hessian step | `Point` then `Guide`                | Laplace (`Approximate`)                                      | LogDensity (HVP)                                               | two stages in one state; a degenerate mode returns a failed posterior                |
| Pathfinder                                                                                                       | paths, iterations, memory, draws                                           | per-path L-BFGS                                           | one L-BFGS step per path               | `Weighted` (PSIS)                   | importance (`Estimate`)                                      | LogDensity                                                     | none                                                                                 |
| SVGD                                                                                                             | particles, kernel, bandwidth                                               | particles                                                 | one Stein move                         | `Draws`                             | none (`bound: none`)                                         | LogDensity (BATCH)                                             | none                                                                                 |
| tempered SMC                                                                                                     | particles, resampler, ESS threshold                                        | particles, temperature                                    | one temperature                        | `Weighted`                          | `Estimate` (se NaN today)                                    | PriorLikelihood                                                | needs a per-step MCMC move: composite over a kernel                                  |
| particle filter                                                                                                  | particles, scheme, proposal                                                | particles, step                                           | one observation                        | `Weighted` (filtering)              | `Estimate`                                                   | StateSpace                                                     | filtering posterior is per time step: `Posterior` has `time` axis                    |
| importance                                                                                                       | batch, draws                                                               | draws, log weights                                        | one batch                              | `Weighted`                          | `Estimate` with k-hat                                        | Simulator + LogDensity                                         | none                                                                                 |
| nested                                                                                                           | live points, tol                                                           | live points, dead points                                  | one replacement                        | `Weighted`                          | `Estimate`                                                   | PriorLikelihood                                                | none                                                                                 |
| ABC, ABC-SMC                                                                                                     | tolerance schedule, particles                                              | population                                                | one generation                         | `Weighted`                          | none                                                         | Simulator                                                      | distance and summary functions are user code (callbacks)                             |
| EM                                                                                                               | tol, SQUAREM                                                               | parameters, iteration                                     | one EM iteration                       | `Point` plus exact E-step marginals | log-lik                                                      | Enumerable (+ LogDensity)                                      | mixes point and marginals in one posterior: `Point` carries a `Beliefs` block        |
| exact: enumeration, conjugate, Gaussian, chain                                                                   | few                                                                        | none                                                      | one computation                        | `Beliefs`                           | `Exact`                                                      | Enumerable or Conditionals                                     | honest one-step (`one-step.ts:1`)                                                    |
| `ep-grid`, `ep-multistart`                                                                                       | grid, window, starts, merge                                                | list of inner EP states                                   | one node or one start                  | `Mixture`                           | `Approximate`, weighted                                      | FactorGraph                                                    | composite over inner runs (C.11)                                                     |
| bridge, stepping stone, TI                                                                                       | ladder, draws                                                              | ladder + chains                                           | one rung                               | `Weighted`                          | `Estimate`                                                   | PriorLikelihood                                                | evidence is the product, the posterior is secondary                                  |
| PMMH, particle Gibbs                                                                                             | particles, proposal scale                                                  | params + path                                             | one iteration                          | `Draws`                             | none                                                         | StateSpace with parameters                                     | model is a `StateSpaceFamily`, not a spec (`pmcmc-methods.ts:1-12`)                  |

### C.11 What does not fit, and the escape hatch

1. **Nested and composite runs** (`ep-grid`, `ep-multistart`, `hybrid`, parallel tempering, PMMH, SMC with an MCMC
   move). Their state contains other methods' states. Escape: `Composite<M: InferenceMethod>` combinators whose
   `State` is `Vec<M::State>` plus bookkeeping and whose posterior is `Posterior::Mixture`; inner runs are `Run<M>`
   values driven through the same `step`, so tapes nest as child runs (the TS does this: `trace/nesting.ts`).
2. **Methods with a callback model.** ABC distances, user kernels, a closure program. Escape: a `Callback` model view
   (`LogDensity`, `Simulator` implemented by the host); the planner marks methods needing `FACTOR_GRAPH` or
   `CONDITIONALS` as unavailable. This is the TS "opaque node" case (`SpecAnalysis.opaque`).
3. **Models outside the `Model` world** (Bayes by Backprop, SVGP, neural nets in `learn`/`gp`). They are fitted through
   `viExternalMethods` with a host fitter today (`docs/probprog/svi.md:165`). Escape: they implement `LogDensity`
   over weights (plus `SUBSAMPLE`) and run on the VI methods; SVGP stays a `learn` estimator that _returns_ a
   `Posterior`.
4. **Validation campaigns** (SBC, Geweke, agreement). They run methods; they are not methods. Escape: take
   `&dyn DynMethod` and a `Model` generator; produce `Posterior` comparisons.
5. **Posteriors over a time axis** (filtering, smoothing). Escape: `DrawSet` and `BeliefSet` have an optional named
   axis; `scan` nodes already name `<site>[t]` (`probprog/model/spec.ts:18-26`).
6. **Amortised guides** need features as input (`amortisedSviMethod(model, {sites, input})`, not in `methodKinds`,
   `docs/probprog/svi.md:160`). Escape: `Approximation::init` takes an optional `Features` argument; the config
   carries a feature reference, never data.

## D. Shared crates (what must exist once)

| crate                      | owns                                                                                                | used by                                                                                   | today in TS                                                                                   |
| -------------------------- | --------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `omai-rng`                 | counter-based `Key`, fold-in, distributions' samplers                                               | everything random; chain `i` = `fold_in(key, i)`                                          | `random/key.ts:21`                                                                            |
| `omai-tensor` (+ `linalg`) | dense array type, Cholesky, triangular solve, BLAS-like kernels                                     | all                                                                                       | `tensor/`, `numerics/linalg/blas.ts`                                                          |
| `omai-ad`                  | reverse-mode tape, jvp, hvp, finite-difference checker; the `GradProvider` the IR evaluator uses    | LogDensity of IR (HMC, VI, Laplace), ELBO pathwise gradients, EP Laplace rules            | `autodiff/transforms.ts:103,180,266,403,423`                                                  |
| `omai-model`               | the `ModelSpec` IR, `bind`, analysis, ids, the evaluator (logp, simulate, conditionals, per-factor) | all views                                                                                 | `probprog/model/*`                                                                            |
| `omai-bijectors`           | support to R maps with log-det, structured transforms                                               | unconstrain for MCMC, Laplace, guides, SMC prior; output `constrain`                      | `dists/bijectors/`                                                                            |
| `omai-expfam`              | `Family` algebra: natural and mean parameters, product, quotient, power, KL, partition, moments     | EP, VMP, BP, natural-gradient SVI, conjugate exact, Beliefs                               | `message-passing/core/*`, `dists/exponential-family.ts`                                       |
| `omai-quad`                | Gauss-Hermite, panelled grids, tilted-moment integrator, 1-3 D                                      | EP numeric rules, `ep-grid`, the grid oracle, Laplace marginal correction, INLA-like work | `message-passing/numerics/*` (kept as plain loops: `docs/probprog/ep-perf-tensor-study.md`)   |
| `omai-optim`               | gradient transformations (Adam, ...), schedules, L-BFGS, line search, smooth solvers                | SVI, Laplace/MAP, Pathfinder, EM M-step, SVGD, SGLD preconditioning                       | `optim/transform.ts:46`, `optim/solvers.ts:62`                                                |
| `omai-diag`                | ESS (bulk, tail), R-hat, MCSE, BFMI, autocorrelation, ECDF, PSIS k-hat, SBC ranks, HDI              | `Diagnostics` for all; `Posterior::summary`                                               | `sampling/diagnostics/*`, `sampling/importance.ts:367-416`, `variational/diagnostics/psis.ts` |
| `omai-posterior`           | `Posterior`, `DrawSet`, `BeliefSet`, weighted statistics, summaries, comparison                     | every method's output, pages                                                              | `probprog/posterior.ts`                                                                       |
| `omai-evidence`            | `Evidence`, bridge, stepping stone, TI, importance, harmonic-mean refusal                           | SMC, nested, importance, bridge methods                                                   | `sampling/evidence.ts`, `inference/evidence-methods.ts`                                       |
| `omai-trace`               | `Run`, tape, contract, schema, policy, checkpoint, seek, fork                                       | all                                                                                       | `trace/*`                                                                                     |
| `omai-infer-core`          | traits of C: `InferenceMethod`, `Model` views, `Approximation`, `Status`, `Work`, planner           | all method crates                                                                         | `probprog/inference/method.ts`                                                                |

Rules that stop redundancy:
- A method crate never implements a bijector, an ESS, an optimiser or a family. It imports them.
- `omai-expfam` is below both message passing and VI. Natural-gradient VI is where the two meet, so it must not live
  inside either crate.
- Exactly one `Evidence` constructor per kind; a method cannot fill `se: Some(0.0)` for "unknown".
- One `psis_khat`: Pathfinder, importance, VI diagnostics and LOO all call it (the TS has it behind `sampling/importance.ts`
  and wraps it in `variational/diagnostics/psis.ts`: keep that order).

## E. Module layout for the `inference` area

```
inference/
  core/                       (crate omai-infer-core)
    method.rs                 InferenceMethod, Family, Guarantee, Needs, build/init/step/status/posterior/observe
    run.rs                    Run<M>: advance, seek, fork, checkpoints, budget, cancellation
    dyn_method.rs             DynMethod/DynRun erasure, JSON config and state, registry
    config.rs                 ConfigSpace, MethodConfig, MethodChoice (tagged union), validation
    status.rs                 Status, Phase, Reason, Failure, Refusal, Verdict
    work.rs                   Work counters, Budget, SnapshotPolicy
    executor.rs               Executor trait: serial, rayon, worker pool (wasm), deterministic by index
    requirements.rs           Requirements flags, Capabilities, mechanical check
  model/                      (crate omai-model)
    spec.rs                   ModelSpec IR (serde), nodes, dims, ids, expressions
    bind.rs                   data binding, sizes, missing values
    analysis.rs               ModelInfo, features, conjugacy, linear-Gaussian blocks, structure report
    eval.rs                   IR evaluator: logp, simulate, conditionals, per-factor values; plan compilation
    views.rs                  Model::{log_density, prior_lik, factor_graph, conditionals, simulator, state_space, enumerable}
    factor_graph.rs           compile spec to factor graph, refusals as data
    custom.rs                 host-supplied functions by name (the TS `custom` expressions)
  density/
    log_density.rs            LogDensity, Factorised, PriorLikelihood, DensityCaps
    ad_density.rs             LogDensity from the IR evaluator plus omai-ad
    callback_density.rs       LogDensity from a host closure (Python, JS), batch-friendly
    transform.rs              constrain/unconstrain/log-det over omai-bijectors
    minibatch.rs              subsampled plates, stochastic gradient
  approx/
    approximation.rs          Approximation, Reparameterised, NaturalParams
    gaussian.rs               mean-field, full-rank, low-rank guides
    flows.rs  mixture.rs  structured.rs  amortised.rs
    messages.rs               exp-family message set (uses omai-expfam)
    particles.rs              weighted particle set, resamplers
  mcmc/
    kernel.rs                 Kernel trait, TransitionInfo, chain state
    driver.rs                 Mcmc<K,A>: chains, warm-up, draws, thinning, discrete recovery
    hmc.rs  nuts.rs  integrators.rs  metric.rs
    adaptation.rs             dual averaging, windowed mass matrix, low rank
    rwm.rs  mala.rs  barker.rs  slice.rs  elliptical.rs  mclmc.rs  sg.rs   (sgld, sghmc)
    ensemble.rs  chees.rs  tempering.rs
    gibbs.rs  hybrid.rs       blocks, conditionals, kernel per block
  message_passing/
    engine.rs                 one engine: sweeps, damping, restarts, improper policy
    projections.rs            moment, klqp, sum-product, alpha, numeric
    schedules.rs  regions.rs  stochastic.rs  amp.rs  consistent.rs
    operators/                one file per kind: gaussian, scales, likelihoods, links, discrete, lifts, kernel
    registry.rs               defaultOperators(), OperatorName, no import-time registration
    methods.rs                Ep, Vmp, Bp as InferenceMethod; ep_grid, ep_multistart as composites
  variational/
    estimators.rs             ELBO family: trace, mean-field, graph, enum, IW, STL, DReG, renyi, relaxed, VIMCO
    optimise.rs               the SVI loop: monitor, patience, restarts, averaging, clipping, divergence rule
    methods.rs                Svi, SviNatural, SviGraph, SviCollapsed, Dadvi, Svgd, Boosted
    registry.rs               define_guide/define_estimator/define_init tables
  point/
    laplace.rs  map.rs  pathfinder.rs  em.rs  linear_response.rs
  population/
    smc.rs  tempered.rs  particle_filter.rs  pmcmc.rs  importance.rs  nested.rs  abc.rs
  exact/
    enumeration.rs  conjugate.rs  gaussian.rs  chain.rs  junction_tree.rs
  evidence/
    estimators.rs             bridge, stepping stone, TI; harmonic mean refused with the reason
  posterior/
    posterior.rs              Posterior enum, PosteriorRead, DrawSet, BeliefSet, Mixture
    summary.rs                moments, quantiles, weighted statistics, HDI
    compare.rs                posterior comparison and distances
  diagnostics/
    chains.rs  variational.rs  messages.rs  particles.rs   typed Detail per family
    calibration.rs            SBC, Geweke, agreement
  planner/
    capabilities.rs           ModelInfo -> Capabilities
    available.rs              the methodSpace analogue: applicable, refused with reason
    suggest.rs                advisory ranking by Guarantee and cost; never automatic
    registry.rs               the table of methods by kind (methodKinds)
  tape/
    contract.rs  schema.rs    typed paths, common paths (run/objective, run/cost, run/posterior)
    writer.rs                 TapeWriter, policies, checkpoints
```

Reading order for an implementer: `core`, `model`, `density`, `posterior`, then one method per family (NUTS, EP,
SVI) before anything else. If those three share a driver, the others fall in.

## F. Planner and switching the method on one model

Today (cite):
- `methodSpace(model)` asks every kind's `check` and returns a union of the knobs of the applicable ones plus the
  refused with reasons (`method-space.ts:68-107`). A page draws applicable methods in a dropdown and refused ones
  disabled.
- `plan/infer` is an older planner over the 12 engines, ranking by `EngineQuality` then cost (`infer.ts:102`), kept
  by decision 2; `epRoute` chooses plain EP, EP in a grid or none (`ep-route.ts:43`).
- The page then calls `inferenceMethodFor(registry, kind, model)` and passes only knob values to a worker
  (`models.ts:209`).

Rust design:
1. `Capabilities` come from `ModelInfo` once (bitset, replaces the feature phrases). `Requirements` are declared
   by each method for a config (C.2). The mechanical check is `Requirements <= Capabilities`; a method adds a refusal
   sentence only for what flags cannot say (an operator with no rule, a rank condition).
2. `available(model) -> Vec<(MethodId, Verdict)>` is the `methodSpace` analogue; the union config space is built from
   the `ConfigSpace`s of the applicable methods.
3. `suggest(model, prefs) -> Vec<Suggestion>` ranks by `Guarantee` then estimated cost and says why. It is advice
   (decision 2): no automatic fallback across families. `Guarantee` replaces `EngineQuality` and `MethodFamily` as
   the one ranking axis.
4. `MethodChoice { kind, config }` is a value; `RunSpec` and `Model` are untouched when it changes. Switching NUTS to
   EP to SVI changes one value and keeps the seed, budget, snapshot cadence and trace policy.
5. Carry-over between methods: `Start::FromPosterior(&Posterior)`; a page can run Laplace, then NUTS started from it.
6. Comparison is `Posterior` against `Posterior` (`PosteriorComparison`), possibly against the grid oracle.
7. Pages stop special-casing methods: they read `Method::objective()`, `expected_steps()` and `Diagnostics`.

## G. Open design questions and risks

| #   | question or risk                                                                                                                                                                             | recommendation                                                                                                                                                                                                                                                                                                 |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | **Closure programs vs IR.** TS programs are closures with effect handlers; Rust cannot ship that to Python or wasm.                                                                          | IR (`ModelSpec`) is the model. Closures become `callback_density` / `Simulator` host callbacks with a capability flag. The effect-handler layer (`handlers.ts`) is re-expressed as IR transforms (`condition`, `do`, `collapse`, `reparam`), as `conditionSpec`, `doSpec` already are.                         |
| 2   | **`custom` expressions** in the spec name host functions.                                                                                                                                    | Register by name in the `Model`; they make the node opaque to message passing and conjugacy (as `SpecAnalysis.opaque` does). Gradients through a custom function need a host-supplied vjp or finite differences, flagged in `caps`.                                                                            |
| 3   | **Per-factor access for EP.** Closed-form rules need operator names, numeric fallback needs a per-factor density.                                                                            | The factor-graph view carries operator keys (`Factorised::operator`) and a numeric fallback; keep `message_passing/operators` in the IR crate's registry so a missing rule is data.                                                                                                                            |
| 4   | **AD in the Rust core.** The TS interprets the closure for every gradient: 2.4 to 3.8 ms per NUTS iteration, interpretive overhead named as the cost to watch (`docs/probprog/PLAN.md:590`). | Build the compiled evaluation plan the TS deferred, as the main path: a topologically sorted op list with preallocated buffers, hand or taped gradients, checked against finite differences and against the TS values. Keep the `GradProvider` trait so a host callback or an enzyme-like backend can plug in. |
| 5   | **Determinism across threads and platforms.**                                                                                                                                                | Key derivation by name and index, never by thread; chain `i` uses `fold_in(key, i)`; reductions in fixed order. Compare to the TS by tolerance, not bits (the repo's goldens are tiered: `CLAUDE.md`, `docs/structure.md` section 9).                                                                          |
| 6   | **Typed trait vs erased registry.** Associated types make `InferenceMethod` not object-safe.                                                                                                 | Typed core, blanket `DynMethod` with JSON config and state for wrappers; generated bindings call only `DynMethod`.                                                                                                                                                                                             |
| 7   | **Config as data.** Python and TS need the knob schema.                                                                                                                                      | Keep the `Space` model in Rust (`ConfigSpace`: ranges, defaults, units, choice, union with tag), serde both ways. It is already the single source of the pages' controls.                                                                                                                                      |
| 8   | **State size for fork and seek.** Kept draws and particles make clones expensive.                                                                                                            | Segmented append-only draw store (`Arc` chunks); checkpoints every k steps store the cheap part only and share the store.                                                                                                                                                                                      |
| 9   | **Over-unifying knobs.** "Almost identical" can mean "the same knobs", which is wrong.                                                                                                       | Identical: `Model`, `RunSpec`, `MethodChoice`, run verbs, `Posterior`, `Evidence`, `Diagnostics`, `Status`, tape's common paths. Not identical: the knobs, the state, the slot tables. Normalise names only where the meaning is the same (B.2).                                                               |
| 10  | **Step granularity differs 1000-fold** (one EP sweep vs one NUTS tree).                                                                                                                      | `Work` counters in every step; budgets and bars use them; `expected_steps()` on the method.                                                                                                                                                                                                                    |
| 11  | **Status for a partial state.** Five improvised ways today.                                                                                                                                  | `Status::Running` and `Phase`; one rule: `posterior()` is always readable after `init` and says "not enough yet" through `Diagnostics`, never through a failed posterior with a sentence.                                                                                                                      |
| 12  | **Evidence honesty.** Same `Estimate` shape for exact, bound and a noisy estimate.                                                                                                           | `EvidenceKind`; UIs and comparisons can refuse to rank an `Approximate` against an `Estimate`.                                                                                                                                                                                                                 |
| 13  | **Discrete latents.** NUTS enumerates inside the density; VI has four strategies (`DiscreteHandling`); EP has discrete messages.                                                             | Put enumeration in the model view (`Enumerable`, `LogDensity` with summed-out sites) and let each method declare what it does with the rest; do not add a discrete type to `Approximation` yet.                                                                                                                |
| 14  | **Wasm limits.** No threads by default, call overhead for host callbacks.                                                                                                                    | `Executor` is serial in wasm and a worker pool on request; `batch_logp` on callback densities; never call the host per scalar.                                                                                                                                                                                 |
| 15  | **Two analyses** (static spec, one traced run).                                                                                                                                              | In Rust only the static one exists, since the IR is the model; a callback model has a thin `ModelInfo` with flags set by the host.                                                                                                                                                                             |
| 16  | **Hand-written duplicates** (`pgm/inference`, `mixture/variational`, `gp/approximations`).                                                                                                   | Do not port them. They become regression tests for the general engine (as `PLAN.md` 5.5 says).                                                                                                                                                                                                                 |
| 17  | **Parity with the TS during the move.**                                                                                                                                                      | Run the TS golden digests (`make ep-digest-check`, `vi-digest-check` baselines) against the Rust build as a fixture source; the digests are already per-cell verdicts and numbers.                                                                                                                             |

## What I could not verify

- Nothing was executed. Claims about behaviour (for example "partial posterior reads as `stopped`") come from reading
  the code at the lines cited, not from runs.
- I did not read every method's file in full. Gibbs (`engines/gibbs.ts`), `hybrid.ts` (771 lines), `ep/` atoms,
  `pgm/inference`, `learn` Bayesian estimators and `docs/probprog/svi-audit.md` were only skimmed or not opened.
- The table in C.10 for SVI variants is by family from the registry and `svi-kinds.ts` headers, not row by row.
- Counts quoted in the docs (12 engines, 39 `methodKinds`, 72 VI settings) were not recounted. `methodKinds` has 32
  literal entries plus `...sviExtraKinds` (`models.ts:124-160`).
- The Rust signatures are a sketch. Lifetimes, `Send`/`Sync` bounds, object safety of `Approximation + Read`, and the
  exact `Executor` API were not checked by a compiler.
- Performance claims (compiled plan faster than the interpreter) rest on the TS measurements in
  `docs/probprog/PLAN.md:590` (Node, not a browser) and on no Rust measurement.
