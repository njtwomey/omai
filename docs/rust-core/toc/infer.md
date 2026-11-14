# Tier `infer/`: probabilistic inference (provisional)

Written 2026-11-14 by the infer agent. TypeScript domains: `probprog`, `message-passing`, `sampling`, `pgm` (517 files).
Every file is mapped exactly once in `map/{probprog,message-passing,sampling,pgm}.tsv`.

**Status: provisional.** The first branch of the port is only tensors, numerics, autodiff, distributions (with the
natural parameterisation and bijectors), linear algebra, a functional neural-network layer and basic optimisers.
Inference comes later. The tree below is complete so the file mapping is not redone later, but no crate here is
scheduled, and every crate line says `status: provisional`.

## What shape this tier has, and what it does not have

- There is no master engine. Each paradigm has its own engine with its own fields: MCMC (kernels, adaptation, chains), message passing (factor graph, cavities, projections, schedules), variational (guides, estimators, optimiser), exact and closed form (tables, trees, chains, conjugate updates), population methods (particles, resampling), point methods (mode, curvature, EM). An engine is model views plus engine config plus data.
- What the engines share is a vocabulary and a runner (`core`, `method`) and genuinely identical building blocks owned elsewhere: natural parameterisation and Gaussian algebra (`probability/dist/dist/natural`), `ParamSet` (`core/params`), AD (`numeric/diff/ad`), optimisers and solvers (`math/optimise`), tilted-moment quadrature (`numeric/calculus/quad`), graph structure, elimination orders and tree decompositions (`structures/graph/structure`), resampling (`numeric/random/rand`), and the diagnostics of this tier (`diagnostics`). A crate here never defines a family, an optimiser, a quadrature rule, an ESS or a bijector.
- The shared lifecycle is the `Stepper` of `core/step`: a host can drive a run step by step, let the engine run to the end (batch), or run it under a budget (anytime). `InferenceMethod` (crate `method`) is only the vocabulary an engine states itself in: its own config and state types, which model views it needs, what it reports.
- An observer is a value passed into an engine. Hooks are read-only: `on_init`, `on_step` (a typed state view), typed events for intermediates (a cavity, a leapfrog trajectory, a resampling), `on_done`. Cadence ("every 10 steps") is a wrapper around an observer, not a subscription to a named channel. The default observer keeps the final state. Streaming observers push events to the host as they happen. Controllers (callbacks that can stop or steer) are separate from observers. There are no string channels: each engine declares its state view and events as Rust types, and the shared concepts (objective, evidence, work, residual) are small types in `core/observe`. The traits `Observer`, `Controller` and the wrappers are `core/step`'s; this tier supplies the typed views and events.
- Tests are property tests, in-process comparison with external references (numpy, scipy, torch, scikit-learn, Stan, ArviZ) and the TypeScript library as a reference, and agreement of an engine with an independent oracle. Nothing in this tier is organised around stored fixtures or a conformance corpus. The "golden paths" lines name the end-to-end workloads of `PLAN-core-design.md` section 8.2 that exercise a crate (performance workloads, not expected outputs).

## Tier at a glance (dependency order, lowest first)

```
infer/contract/   What every method is given and what it gives back
  core/                  13 modules,   6 ts files
  diagnostics/           15 modules,  15 ts files
  posterior/             10 modules,   7 ts files
  density/               10 modules,   8 ts files
  approx/                24 modules,  25 ts files
  model/                 41 modules,  39 ts files
  method/                 6 modules,   5 ts files
  planner/                5 modules,   5 ts files
infer/family/   One crate per paradigm of inference; each engine has its own config, state and fields
  exact/                 12 modules,  16 ts files
  mcmc/                  33 modules,  46 ts files
  operator/              47 modules,  48 ts files
  factor_graph/          35 modules,  35 ts files
  message/               29 modules,  43 ts files
  variational/           24 modules,  41 ts files
  point/                  5 modules,   7 ts files
  population/            12 modules,  23 ts files
  evidence/               6 modules,   6 ts files
infer/graphical/   Graphical models as objects: structure, parameters, hidden Markov families, causal reasoning
  pgm/                   21 modules,  23 ts files
  causal/                 6 modules,   6 ts files
infer/suite/   Reference answers, example models and the checks that compare engines (data and tests, shipped)
  oracle/                12 modules,  13 ts files
  atoms/                 21 modules,  21 ts files
  models/                25 modules,  30 ts files
  vi_suite/              20 modules,  20 ts files
  validation/            19 modules,  20 ts files
```

Group order is dependency order: `contract` stands on `base` and `math` only; `family` stands on `contract`;
`graphical` on `family`; `suite` on all of them. Inside `contract`: core, diagnostics, posterior, density, approx,
model, method, planner. Inside `family`: exact, mcmc, operator, factor_graph, message, variational, point, population,
evidence (exact comes first because mcmc and variational sum discrete sites out through it). Inside `suite`: oracle, atoms, models, vi_suite, validation.

## What is shared between engines, and who owns it

```
shared piece                                  owner (never redefined in infer/)
natural parameterisation, product, quotient,  probability/dist/dist/natural (another agent)
  power, KL, projection, conjugacy
Gaussian algebra: canonical, moment,          probability/dist/dist/natural (structured Gaussian forms);
  structured, Kalman predict/update/RTS         exact/gaussian.rs and the message operators call it
elimination orders, tree decompositions,      structures/graph/structure (combinatorial/order.rs,
  cliques, flow, graph types                    clique.rs, flow/, core/graph.rs)
named discrete log tables                     engines/infer/exact/table.rs (helper of the exact algorithms)
tilted-moment integrator, windows, grids      numeric/calculus/quad (tilted/, normal.rs; the four message-passing
                                                quadratures merge there)
small fixed-size dense algebra                numeric/array/small
ParamSet, constraint transforms               core/params
reverse and forward AD, hvp                   numeric/diff/ad
optimisers, solvers, line search, StopRule    math/optimise
Stepper, Observer, Controller, Budget         core/step
autocorrelation                               math/stats (describe/association/acf.rs)
ESS, R-hat, MCSE, BFMI, PSIS k-hat            engines/infer_shared/diagnostics (the one owner)
resampling schemes, variance reduction        numeric/random/rand (resample.rs, integrate.rs)
temperature ladders                           engines/infer/mcmc/tempering/ladder.rs (the one owner)
Evidence, Status, Work, Diagnostics types     engines/infer_shared/core
```

## One model, three engines, with each engine's own config

(A sketch. The observer and wrapper types are `core/step` and `run`'s; the engine configs are each crate's own.)

```rust
let model = Model::build(spec, data)?;              // views compiled once, cached on the model
let key = Key::new(7);
let mut nuts = Run::new(&model, Nuts::config().n_chains(4).n_draws(1000), key, Start::Default)?;
let mut ep   = Run::new(&model, Ep::config().damping(0.5).max_sweeps(200), key, Start::Default)?;
let mut svi  = Run::new(&model, Svi::config().guide(FullRank).optimiser(Adam).learning_rate(0.01), key, Start::Default)?;

nuts.run(&mut Final::default())?;                   // batch: to the end, default observer keeps the final state
ep.advance(Budget::steps(50), &mut obs)?;           // anytime: under a budget
while !svi.status().is_done() { svi.step(&mut Every::steps(10, Stream::to(host)))?; }  // step by step, streamed
let posterior = svi.posterior();                    // readable at any state after init
```

`Needs` makes a refusal a value: `Ep::build(&model)` returns `Refusal` naming the operator without a rule;
`planner::available(&model)` lists what applies and why not. Changing the engine changes one value and keeps the key,
the budget and the observer.

## Group `infer/contract/`: What every method is given and what it gives back

### Crate `engines/infer_shared/core/`

- scope: The shared vocabulary of inference engines, with nothing that runs: status and phase, work and budget, `Evidence` with its kind, typed `Diagnostics`, `Family` and `Guarantee`, `Requirements` against `Capabilities` (what an engine needs from a model, what it reports), the knob names, the `define_*` table machinery, the site-id convention, and the typed state views and events that observers read. It is a vocabulary, not an engine: each paradigm (MCMC, message passing, variational, exact, population, point) keeps its own config, state and fields. Replaces five improvised statuses, four taxonomies of "what kind of answer" and free-form diagnostics keys.
- depends on: base/foundation (base, params, step), base/random
- replaces: probprog/inference/method.ts (types), engines/engine.ts, variational/registry/{define,checks}.ts, model/ids.ts, message-passing/core/errors.ts
- laws: `algorithm_laws!` (state clone and serialise round trip) on every state; NEW `vocabulary_laws!` (one constructor per EvidenceKind, se is None never 0 for unknown, knob names pass the allow-list)
- golden paths: none directly (every engine workload reads these types)
- status: provisional

```
engines/infer_shared/core/
  status.rs  Status, Phase, Reason, Failure, Refusal (Running added to the five TypeScript statuses)  [1 ts file]
  work.rs  NEW Work counters (density, gradient, factor, simulation), Budget, SnapshotPolicy
  evidence.rs  NEW Evidence { value, kind, se: Option, method }; EvidenceKind enum, one constructor per kind
  diagnostics.rs  NEW typed Diagnostics with a Detail per family (Chains, Messages, Variational, Particles)
  family.rs  Family and Guarantee: replace MethodFamily, EngineQuality, Bound  [1 ts file]
  requirements.rs  Requirements flags against Capabilities; refusal with a reason; Verdict  [1 ts file]
  config.rs  ConfigSpace, MethodChoice (tagged union), the one knob vocabulary, validation  [1 ts file]
  registry.rs  one define_* table machinery with load-time checks  [1 ts file]
  ids.rs  SiteId and the id convention: site name = node = variable id (spec, graph, tape, picture)  [1 ts file]
  draw_store.rs  NEW append-only segmented draw store: cheap clone, fork shares the prefix
  observe/  typed observability for inference (Observer and Controller traits are core/step's)
    concepts.rs  NEW shared concept types: Objective, Residual, EvidenceReport, WorkReport
    views.rs  NEW state-view traits (ReportsObjective, ReportsEvidence, ReportsParams)
    events.rs  NEW the engine-independent typed events: Init, Step { t, work, phase, status }, Done
```

### Crate `engines/infer_shared/diagnostics/`

- scope: Health of draws, weights and fitted guides, as computations only (the typed records are in core): split and rank-normalised R-hat, bulk and tail ESS, MCSE, BFMI, health checks, importance weights and the one PSIS k-hat, guide fit diagnostics and importance bounds, WAIC and PSIS-LOO. The ACF is math/stats's and is not redefined here.
- depends on: core, math/stats, numeric/transform/transform
- replaces: sampling/diagnostics/_, sampling/importance.ts (weights and k-hat), variational/diagnostics/_, probprog/criticism.ts
- laws: NEW `diagnostic_laws!` (ESS of iid draws near n; R-hat of identical chains near 1; k-hat of a known Pareto; agreement with ArviZ computed in-process)
- golden paths: 3 (R-hat and ESS of four NUTS chains), 4 (k-hat of a fitted guide)
- status: provisional

```
engines/infer_shared/diagnostics/
  chain/  diagnostics of Markov chains
    draws.rs  DrawView: [chain, draw] buffers, the input of every diagnostic  [1 ts file]
    convergence.rs  split and rank-normalised R-hat, bulk and tail ESS, MCSE, BFMI  [1 ts file]
    ess_curves.rs  ESS by quantile and by draw count (chart inputs)  [1 ts file]
    health.rs  sampler health checks: divergences, tree depth, step size, energy  [1 ts file]
  importance/  diagnostics of weighted draws
    weights.rs  log-weight normalisation, Kish ESS, self-normalised estimates  [1 ts file]
    psis.rs  Pareto-smoothed weights and the one k-hat owner  [1 ts file]
    weight_report.rs  importance weight report  [1 ts file]
  guide/  diagnostics of a fitted guide
    guide_ratios.rs  draws and log importance ratios of a fitted guide  [1 ts file]
    importance_bound.rs  importance-weighted evidence of a guide next to the ELBO  [1 ts file]
    chi_bound.rs  the chi upper bound (CUBO)  [1 ts file]
    fit.rs  one call: k-hat reading, ESS, bound gap  [1 ts file]
    psis.rs  the k-hat of a guide: wraps importance/psis.rs  [1 ts file]
  criticism/  model criticism, ArviZ style
    waic.rs  WAIC  [1 ts file]
    loo.rs  PSIS leave-one-out  [1 ts file]
    compare.rs  comparison table of models  [1 ts file]
```

### Crate `engines/infer_shared/posterior/`

- scope: The read side of every method: one `Posterior` enum (draws, weighted draws, beliefs, guide, point, mixture of runs, typed failure) and one `PosteriorRead` trait (marginal, mean, variance, quantiles, draws, log density, evidence, diagnostics, status, summary). A posterior is readable at any state after init; "not enough yet" is a Diagnostics value, never a failed posterior with a sentence.
- depends on: core, diagnostics, probability/dist/dist, math/stats
- replaces: probprog/posterior.ts, posterior-chains.ts, _discrete.ts, inference/_site-mixture.ts, sampling/chains.ts (draw helpers), sampling/diagnostics/{intervals,reports}.ts
- laws: NEW `posterior_laws!` (mean, variance and quantiles agree across the draw, weighted and belief forms of one distribution; mixture weights sum to one; thinning keeps order)
- golden paths: 2, 3, 4 (each ends in a Posterior)
- status: provisional

```
engines/infer_shared/posterior/
  posterior.rs  Posterior enum and the PosteriorRead trait  [1 ts file]
  draws.rs  DrawSet: [chain, draw, ...dims]; regroup by chain, thin, discard warm-up, time axis  [2 ts files]
  beliefs.rs  NEW BeliefSet: exp-family marginals by site, joint blocks, messages (natural parameters)
  weighted.rs  NEW weighted draws as one type (importance, SMC, ABC, nested, filtering)
  marginal.rs  Marginal: closed-form Dist or Empirical; integer supports from any low  [1 ts file]
  mixture.rs  evidence-weighted mixture of runs (ep-grid, multistart)  [1 ts file]
  compare.rs  NEW posterior against posterior: distances and agreement
  summary/  summaries
    moments.rs  NEW means, variances, quantiles, weighted statistics
    intervals.rs  HDI and credible intervals, multimodal discrete form  [1 ts file]
    report.rs  per-coordinate summary table  [1 ts file]
```

### Crate `engines/infer_shared/density/`

- scope: What a model offers to a numeric method: `LogDensity` on unconstrained reals (value, gradient, stochastic gradient, Hessian-vector product, batch) with capability flags, `PriorLikelihood` for tempering, `Factorised` for per-factor access, host callbacks, transforms over the bijectors of probability/dist/dist, minibatch plates and starting values. One log-density type replaces the three of the TypeScript (flat vector, prior pair, program closure).
- depends on: core, probability/dist/dist, numeric/diff/ad, core/params
- replaces: sampling/target.ts, probprog/density.ts (layout, init), variational/engines/_subsample.ts, sampling/langevin.ts (minibatch gradient)
- laws: NEW `density_laws!` (gradient against finite differences, batch against single, constrain and unconstrain round trip, log-det against numeric Jacobian)
- golden paths: 3, 4 (the density and its gradient are the hot loop)
- status: provisional

```
engines/infer_shared/density/
  log_density.rs  LogDensity: dim, names, caps, logp, gradient, stochastic gradient, hvp, batch, transform  [1 ts file]
  caps.rs  NEW DensityCaps flags: GRAD, HVP, SUBSAMPLE, FACTORISED, BATCH
  prior_lik.rs  NEW PriorLikelihood: prior plus beta times likelihood (SMC, nested, bridge)
  factorised.rs  NEW Factorised: per-factor scope, value and operator key
  from_fn.rs  LogDensity from a differentiable function or a distribution (target, unconstrainedTarget)  [1 ts file]
  callback.rs  NEW LogDensity from a host closure: batch calls, finite-difference flag, never per scalar
  transform.rs  constrain, unconstrain, log-det Jacobian over bijectors; latent layout and packing  [2 ts files]
  minibatch.rs  subsampled plates and stochastic gradient estimates  [2 ts files]
  init.rs  InitStrategy (sample, median, mean, uniform, feasible, value) and the start search  [1 ts file]
  proposal.rs  ChainProposal: proposals as distributions  [1 ts file]
```

### Crate `engines/infer_shared/approx/`

- scope: The objects a method iterates on besides the model: `Approximation` (init, log_prob, sample, posterior), `Reparameterised` (pathwise gradients) and `NaturalParams` (natural-gradient steps), with the guide families of variational inference: Gaussian, flows, mixtures, structured, hierarchical, discrete and amortised, their parameter containers and their tables. Natural parameters come from probability/dist/dist/natural; nothing bespoke is defined here.
- depends on: core, density, posterior, probability/dist/dist (natural, bijectors), numeric/diff/ad
- replaces: probprog/variational/{guides,params}/_, variational/registry/{guides,inits,_-entries}.ts
- laws: `distribution_laws!` on every guide with a density (normalisation, sample against log_prob by KS, gradient); NEW `approximation_laws!` (rsample gradient against finite differences, entropy against Monte Carlo)
- golden paths: 4 (mean-field and full-rank guides, dimension 1000)
- status: provisional

```
engines/infer_shared/approx/
  approximation.rs  NEW Approximation, Reparameterised, NaturalParams traits
  exp_family.rs  NEW a set of exp-family messages as an Approximation (natural parameters per edge)
  particles.rs  NEW a weighted particle set as an Approximation (log_prob is None)
  params/  parameter containers of guides
    guide_params.rs  GuideParams: per-site named tensors of one family, a ParamSet bound to a model  [1 ts file]
    spec.rs  declaration of a guide's parameters: shapes, constraints, inits  [1 ts file]
    draws.rs  rank check at the ELBO boundary: guide draws replayed into the model  [1 ts file]
  gaussian/  Gaussian guides
    mean_field.rs  mean-field normal on the unconstrained scale  [1 ts file]
    full_rank.rs  full-rank multivariate normal  [1 ts file]
    low_rank.rs  low-rank plus diagonal  [1 ts file]
    point_mass.rs  point mass (MAP)  [1 ts file]
    laplace_init.rs  guides started from a Laplace fit  [1 ts file]
  flow/  normalising-flow guides over the bijectors of probability/dist/dist
    parts.rs  the affine map that ends every flow and what flow guides share  [1 ts file]
    planar_radial.rs  planar and radial flows  [1 ts file]
    coupling.rs  RealNVP affine coupling  [1 ts file]
    maf.rs  masked autoregressive flow  [1 ts file]
    spline.rs  neural spline flow  [1 ts file]
  mixture/  mixtures
    mixture.rs  mixture of Gaussians over the flat unconstrained vector  [1 ts file]
    semi_implicit.rs  semi-implicit family  [1 ts file]
  structured/  guides that follow the model
    structured.rs  structured and AutoGaussian-style guides  [1 ts file]
    hierarchical.rs  global and local latents under plates  [1 ts file]
    discrete.rs  mean field with discrete sites  [1 ts file]
    amortised.rs  encoder networks (a features input, never data in the config)  [1 ts file]
  registry/  the tables
    guides.rs  the guides table: knobs, objective kind, discrete handling  [5 ts files]
    inits.rs  the inits table: random, Laplace  [1 ts file]
```

### Crate `engines/infer_shared/model/`

- scope: The model as a value: the `ModelSpec` IR (JSON-able, serde), its builder, binding of data, static analysis (one `ModelInfo` replaces the two analyses), pure spec transforms, and the views a method asks for. `Model` is compiled once and caches views: log density, prior and likelihood, conditionals, simulator, state space, enumerable; the factor-graph view is an extension trait from `factor_graph`. A closure program is a host callback with capability flags; the handler layer is kept as IR transforms and a trace interpreter. The enumerable view only names the finite discrete sites and their log factors; summing them out is `exact::sum_out`, which wraps the model's continuous density in an enumerated one. The model owns no engine.
- depends on: core, density, posterior, probability/dist/dist (+ natural for conjugacy), numeric/diff/ad, workbench/data (LOW layer: truth records, for generating.rs)
- replaces: probprog/model/* (except factor-graph/), probprog/{analysis,collapse,density,graph,handlers,lift,predictive,primitives,reparam,trace-ops,truth,_expand,_stack}.ts
- laws: NEW `model_laws!` (every view agrees on one model: log joint by the density view equals the sum of site log probs by the evaluator; simulate then logp finite; condition then do commute where they should); `primitive_laws!` for the evaluator plan against the taped gradient
- golden paths: 2, 3, 4, 8 (the model is compiled once and its views cached across engines)
- status: provisional

```
engines/infer_shared/model/
  spec/  the IR
    spec.rs  ModelSpec (nodes: data, latent, observed, derived, generated, factor, param, scan)  [1 ts file]
    expr.rs  expression forms and their text  [1 ts file]
    operators.rs  the closed operator registry over named dimensions  [1 ts file]
    families.rs  the closed family table mapped to probability/dist/dist  [1 ts file]
    event_dims.rs  a vector written as one event  [1 ts file]
    check.rs  static shape checks of a spec  [1 ts file]
    definition.rs  spec plus host functions registered by name (the `custom` expressions)  [1 ts file]
  build/  writing and binding models
    builder.rs  defineModel in the shape of Stan blocks and PyMC names  [1 ts file]
    var.rs  Var handles: checked expressions with named dimensions  [1 ts file]
    dists.rs  distribution constructors: normal(0, 5), normal(theta, sigma)  [1 ts file]
    compose.rs  conditionSpec, doSpec, include: pure spec transforms  [1 ts file]
    bind.rs  binding data: required nodes, ranks, sizes, missing values  [1 ts file]
    from_program.rs  best-effort lift of a callback program to a spec  [1 ts file]
  analysis/  static analysis, nothing run
    info.rs  ModelInfo: nodes, dims, families, parents, features as a bitset  [2 ts files]
    exprs.rs  operators, custom calls and distributions an expression uses  [1 ts file]
    graph.rs  Markov blankets and dependency structure  [1 ts file]
    linear_gaussian.rs  the largest jointly Gaussian sub-models  [1 ts file]
    conjugacy.rs  conjugate use of each latent, read through probability/dist/dist/natural  [1 ts file]
    structure_report.rs  what the structure lets a method exploit, as records  [1 ts file]
    collapse_plan.rs  which conjugate sites can be integrated out  [1 ts file]
    diagram.rs  plate-notation Structure records for the host to draw  [2 ts files]
  eval/  evaluation of the IR
    evaluator.rs  compiled plan: sorted op list, preallocated buffers, per-factor values  [1 ts file]
    gradient.rs  NEW taped and hand gradients of the plan via numeric/diff/ad, checked by finite differences
    log_joint.rs  log joint and site log probs  [1 ts file]
    plate.rs  broadcast a distribution over a plate  [1 ts file]
    predictive.rs  prior and posterior predictive, pointwise log-likelihood  [1 ts file]
    generating.rs  a dataset's generating program: exact row log densities, new rows, the truth  [1 ts file]
  view/  the seven views, compiled once and cached
    views.rs  NEW the seven Model::* view accessors; a refusal is a value
    log_density.rs  LogDensity from the evaluator plus AD (continuous sites; discrete ones through exact)  [1 ts file]
    prior_lik.rs  the PriorLikelihood view (temperedProblem of the TypeScript)  [1 ts file]
    conditionals.rs  NEW the Conditionals view: Gibbs, conjugate, collapse
    simulator.rs  NEW the Simulator view: ABC, prior predictive, importance proposals
    state_space.rs  the StateSpace view from scan nodes  [1 ts file]
    enumerable.rs  NEW the Enumerable view: finite discrete sites, supports and named log factors (the sum-out is exact/sum_out.rs)
  program/  the closure layer, kept for trace operations and user kernels
    primitives.rs  sample, observe, param, deterministic, plate, markov as verbs over the IR builder  [1 ts file]
    handlers.rs  handler stack; condition, substitute, replay, block, scale, mask, do, enumerate, scope  [2 ts files]
    trace.rs  site records and ProgramTrace  [1 ts file]
    trace_ops.rs  assess, propose, generate, regenerate, update (Gen's interface)  [1 ts file]
  transform/  IR transforms (handlers as rewrites)
    reparam.rs  location-scale, transformed, circular reparameterisers  [1 ts file]
    lift.rs  param sites to random variables  [1 ts file]
    collapse.rs  delayed sampling of conjugate sites  [1 ts file]
```

### Crate `engines/infer_shared/method/`

- scope: The shared lifecycle and the runner, not an engine. `InferenceMethod` is only the vocabulary an engine states itself in: a typed `Config` and `State` of its own, `Needs` (which model views it asks for), what it reports. An engine is model view plus engine config plus data. `Run<M>` lets a host drive any engine step by step, run it to the end (batch), or run it under a budget (anytime); an observer is a value passed in (hooks on_init, on_step with a typed state view, typed events for intermediates, on_done; cadence is a wrapper on the observer; the default observer keeps the final state; streaming observers push events as they happen); controllers that can stop or steer are separate. `DynMethod` is the erased form with JSON config and state; `MethodRegistry` is filled by each engine crate, so the planner depends on no engine. Stepper, Observer and Controller traits are core/step's.
- depends on: core, model, posterior, density, base/foundation (step, run), base/random
- replaces: probprog/inference/{method,one-step,_support}.ts, message-passing/algorithms/anytime.ts
- laws: `algorithm_laws!` for every registered method (resume equals uninterrupted; fork at t reproduces; pausing never changes draws; clone is cheap); NEW `method_laws!` (build refuses exactly what requirements say; posterior readable after init; status never goes back to Running)
- golden paths: 2, 3, 4, 8 (all four run under `Run<M>`)
- status: provisional

```
engines/infer_shared/method/
  method.rs  InferenceMethod: Config, State, Needs; build, init, step, status, posterior, observe  [1 ts file]
  start.rs  NEW Start: default, values, from a posterior, strategy
  run.rs  NEW Run<M>: step by step, batch or anytime; seek, fork by key, probe; takes observers and controllers
  dyn_method.rs  DynMethod and DynRun: erased form, JSON config and state; MethodRegistry that engines fill  [1 ts file]
  one_step.rs  the honest one-step adapter for exact methods  [1 ts file]
  anytime.rs  budget, observer cadence wrapper and cancellation: the one anytime runner  [2 ts files]
```

### Crate `engines/infer_shared/planner/`

- scope: Which methods suit this model, and the advice, never an automatic choice (decision 2 of the probprog plan). Turns `ModelInfo` into `Capabilities` once, answers `available(model)` (the union of knobs of the applicable methods and the refused ones with reasons), ranks by `Guarantee` and cost, explains, and holds the by-name factory a worker uses. It sees methods only through the `MethodRegistry`, so it depends on none of them.
- depends on: core, model, method
- replaces: probprog/infer.ts, inference/{method-space,models}.ts, engines/engine.ts (advice part)
- laws: NEW `planner_laws!` (a method listed available builds on the model; a refused method names a missing capability; ranking is stable and deterministic)
- golden paths: 2, 3, 4 (one model, three engines, the choice is one value)
- status: provisional

```
engines/infer_shared/planner/
  capabilities.rs  NEW ModelInfo to Capabilities (a bitset, replaces the feature phrases)
  available.rs  applicable methods, refused ones with reasons, union config space (methodSpace)  [1 ts file]
  suggest.rs  advisory ranking by Guarantee and cost; no fallback across families  [2 ts files]
  explain.rs  the ranking as a table with reasons  [1 ts file]
  catalog.rs  methodKinds and inferenceMethodFor: by-name factory over the registry, for workers  [1 ts file]
```

## Group `infer/family/`: One crate per paradigm of inference; each engine has its own config, state and fields

### Crate `engines/infer/exact/`

- scope: Engines that give the answer in one computation (no iteration) and say so: enumeration, variable elimination, junction tree, forward-backward and Viterbi, conjugate updates, linear-Gaussian conditioning with Kalman and RTS, MAP by max-product and by graph cut. They share helper code, not an engine: the named log table (product, marginalise, reduce, max) in `table.rs`, and `sum_out.rs`, which grounds the finite discrete sites of a model and sums them out of the log joint (an enumerated `LogDensity`, used by NUTS and by the enumerated ELBO). Elimination orders and tree decompositions are structures/graph/structure's; the Gaussian forms are probability/dist/dist/natural's. Each algorithm here has its own module and state. They run through the one-step adapter and are the references the approximate engines are compared against in-process.
- depends on: core, method, model, density, posterior, structures/graph/structure (orders, decompositions, flow), probability/dist/dist/natural
- replaces: probprog/_contract.ts, probprog/engines/{enumeration,chain,conjugate,gaussian}.ts, inference/exact-methods.ts, pgm/factor.ts, pgm/inference/{enumerate,elimination,junction-tree,chain,map,graph-cut-map,_binary-cut,_pairwise}.ts
- laws: NEW `exact_laws!` (junction tree, elimination and enumeration agree on random small models; gradient of log Z equals the marginals; forward-backward equals the junction tree on a chain; Gaussian conditioning on a chain equals Kalman and RTS)
- golden paths: 12 (forward-backward of a CRF chain of 1e4 positions feeds the OWL-QN fit)
- status: provisional

```
engines/infer/exact/
  table.rs  LogTable: named discrete log tables; product, marginalise, reduce, max (the shared helper)  [1 ts file]
  sum_out.rs  finite discrete sites grounded to tables and summed out of the log joint; EnumeratedDensity  [1 ts file]
  enumeration.rs  finite discrete programs: grounded graph, junction-tree calibration, exact draws; brute force  [2 ts files]
  elimination.rs  variable elimination, semiring as a choice (sum, max); orders from structures/graph/structure  [2 ts files]
  junction_tree.rs  junction tree from a tree decomposition, collect and distribute calibration  [1 ts file]
  chain.rs  forward-backward, Viterbi, forward filtering backward sampling on chains and HMMs  [2 ts files]
  conjugate.rs  closed-form conjugate updates and posterior predictive  [1 ts file]
  gaussian.rs  linear-Gaussian conditioning: dense, and Kalman and RTS on chains  [1 ts file]
  methods.rs  the exact engines registered as methods through the one-step adapter  [1 ts file]
  map/  most probable assignment
    max_product.rs  max-product MAP, iterated conditional modes with restarts  [1 ts file]
    graph_cut.rs  min-cut MAP for submodular binary models, roof duality (QPBO) otherwise  [2 ts files]
    pairwise.rs  pairwise-energy form of a discrete model  [1 ts file]
```

### Crate `engines/infer/mcmc/`

- scope: Markov chain Monte Carlo as one driver `Mcmc<K, A>` over a kernel slot and an adaptation slot: chains, warm-up phases, draws and thinning, one transition per step. Kernels: Hamiltonian (HMC, NUTS, Riemannian, ChEES), Metropolis, Langevin, Barker, slice, ensemble, tempering, Gibbs and its cluster moves. NUTS, HMC, MALA and the rest differ only in the kernel value. Gibbs is its own module over the model's Conditionals view. Models with finite discrete sites run through `exact::sum_out` (an enumerated log density), as NUTS does in the TypeScript.
- depends on: core, method, density, model, posterior, diagnostics, exact (enumerated density, discrete recovery)
- replaces: sampling/{chains,_mcmc,metropolis,barker,langevin,sghmc,mclmc,ensemble,gibbs,tempering,hamiltonian/_,adaptation-_}.ts, probprog/engines/{nuts,gibbs,mcmc-options}.ts, probprog/inference/{_mcmc-driver,_mcmc-families,mcmc-methods,nuts-method,chees-method,ensemble-methods,gibbs-method,hybrid,kernel,tempering-method}.ts, pgm/inference/cluster-updates.ts
- laws: `algorithm_laws!`; NEW `kernel_laws!` (invariance by Geweke joint-distribution test and by detailed balance on a Gaussian; step-size adaptation reaches target acceptance on a funnel-free target)
- golden paths: 3 (hierarchical model, NUTS, dimension 50, four chains)
- status: provisional

```
engines/infer/mcmc/
  kernel/  transition kernels (init, step(key, state) giving state and info)
    kernel.rs  Kernel trait, TransitionInfo, chain state  [1 ts file]
    accept.rs  accept or reject with a key; starting states  [1 ts file]
    metropolis.rs  MH rule, random walk, independence, adaptive Metropolis  [1 ts file]
    barker.rs  Barker proposal  [1 ts file]
    langevin.rs  MALA, ULA, SGLD with stochastic gradients  [1 ts file]
    sghmc.rs  stochastic gradient HMC  [1 ts file]
    mclmc.rs  microcanonical Langevin  [1 ts file]
    slice.rs  coordinate slice sampler  [1 ts file]
    elliptical.rs  elliptical slice  [1 ts file]
  hamiltonian/  Hamiltonian family
    hmc.rs  HMC with fixed leapfrog steps (n_leapfrog)  [1 ts file]
    nuts.rs  No-U-Turn sampler  [1 ts file]
    integrators.rs  leapfrog and friends  [1 ts file]
    metric.rs  Euclidean metrics (diagonal, dense, low-rank) and the U-turn criterion  [2 ts files]
    riemannian.rs  Riemannian manifold HMC, implicit generalised leapfrog  [1 ts file]
    chees.rs  ChEES-HMC for many chains with jittered trajectory length  [2 ts files]
  adapt/  warm-up
    adaptation.rs  Adaptation trait, typed adaptation observables, mass-matrix form table  [3 ts files]
    dual_averaging.rs  step-size dual averaging and the initial step search  [1 ts file]
    window.rs  Stan-style windowed mass-matrix adaptation  [1 ts file]
    random_walk.rs  random-walk scale adaptation  [1 ts file]
    plan.rs  window-adapted plans of the kernel families  [1 ts file]
  ensemble/  walkers that move together, no gradient
    stretch.rs  affine-invariant stretch move (AIES) and differential evolution  [2 ts files]
    ensemble_slice.rs  ensemble slice sampling  [2 ts files]
  tempering/  tempered chains
    ladder.rs  temperature ladders: power, linear, log-spaced; the one ladder owner  [2 ts files]
    parallel.rs  replica exchange as a composite over a kernel  [2 ts files]
  gibbs/  conditionals and blocks
    blocked.rs  blocked Gibbs: exact discrete, conjugate and mixture conditionals  [3 ts files]
    hybrid.rs  user-assigned blocks of sites to kernels, composite state  [1 ts file]
    discrete.rs  Gibbs on a discrete factor graph  [1 ts file]
    cluster.rs  Swendsen-Wang and Wolff moves for the Potts model  [1 ts file]
  driver/  the one driver
    driver.rs  Mcmc<K, A>: chains, warm-up phases, draws, thinning, one fine step per transition  [5 ts files]
    discrete_recovery.rs  late stage that recovers enumerated discrete sites (through exact/sum_out.rs)  [1 ts file]
    config.rs  kernel and warm-up option tables: n_chains, n_warmup, n_draws, thin, target_accept  [1 ts file]
    obs.rs  NEW typed observables: positions, log density, step size, divergences, energy, tree depth
  custom.rs  user-defined kernels on the trace operations; resimulation and random-walk examples  [1 ts file]
```

### Crate `engines/infer/operator/`

- scope: The factor operators of message passing, one module per kind of factor: for each, the closed-form message rules by projection (moment, KL, sum-product) and the numeric fallback. An operator is the rule by which a factor of that kind sends a message, written in the natural parameters of probability/dist/dist/natural; it defines no family. The registry is one explicit call and a missing rule is data (a refusal naming the operator), never an import-time effect.
- depends on: core, probability/dist/dist (natural, truncated), numeric/calculus/quad (tilted integrator, normal), numeric/array/small
- replaces: message-passing/operators/*, message-passing/core/{define,args,params,priors,_messages,types (operator part)}.ts
- laws: `family_laws!` (tilted moments of every site against brute-force quadrature); NEW `operator_laws!` (closed form against numeric rule on a grid of cavities; improper cavities handled by policy; no input mutated)
- golden paths: 2 (plated regression operators), 8 (one operator per grid node)
- status: provisional

```
engines/infer/operator/
  core/  what an operator is
    contract.rs  the factor-operator contract (rules by projection, ports, parameters)  [1 ts file]
    define.rs  defineOperator and the two kinds of rule  [1 ts file]
    args.rs  operator arguments as Gaussian moments; constants are zero-variance Gaussians  [1 ts file]
    params.rs  declared operator parameters and their validation  [1 ts file]
    messages.rs  the conventions every operator repeats (flat message, powered site)  [1 ts file]
    prior.rs  priors as factors with natural parameters  [1 ts file]
  registry.rs  defaultOperators() and the typed tuple of names  [2 ts files]
  gaussian/  Gaussian-family operators
    gaussian.rs  fixed prior, Gaussian with fixed or gamma precision, observations  [1 ts file]
    linear.rs  affine combinations, sum, difference, scaling, projection  [1 ts file]
    chain.rs  Gaussian chain with a shared random precision  [1 ts file]
    transition.rs  Gaussian transition between vectors: linear dynamical systems  [1 ts file]
    extremum.rs  max and min of two Gaussians  [1 ts file]
    log_scale.rs  observation with a random log scale  [1 ts file]
  covariance/  learned covariance
    covariance.rs  Wishart-precision Gaussian factors  [1 ts file]
    hierarchy.rs  group of vectors sharing a mean and a Wishart precision  [1 ts file]
    correlation.rs  bivariate normal with sd and correlation as variables  [1 ts file]
    correlation_group.rs  its group form  [1 ts file]
    group.rs  what the group factors share  [1 ts file]
    sdcorr.rs  the three parameter ports of the sd-correlation form  [1 ts file]
    sides.rs  what Gaussian-vector sites read their arguments through  [1 ts file]
  discrete/  discrete structure
    table.rs  tables over discrete variables: sum-product BP and its mean-field counterpart  [1 ts file]
    conjugate.rs  Bernoulli-beta, discrete-Dirichlet, Poisson-gamma and the rest  [1 ts file]
    gate.rs  gates of Minka and Winn: a discrete variable selects which factor holds  [1 ts file]
  scale/  scale hierarchies
    scale.rs  coefficients sharing one random precision multiplier  [1 ts file]
    gamma_scale.rs  gamma variables whose rate is another gamma  [1 ts file]
    concentration.rs  beta or Dirichlet with a random concentration  [1 ts file]
    function_scale.rs  coefficients scaled by functions of one latent  [1 ts file]
    stick_breaking.rs  stick-breaking weights of a Dirichlet-process mixture  [1 ts file]
  likelihood/  numeric and robust likelihoods
    likelihoods.rs  generic numeric likelihood of a Gaussian predictor: a registry of log densities  [1 ts file]
    numeric.rs  a factor given only by its log density  [1 ts file]
    pairs.rs  two-variable numeric sites  [1 ts file]
    triples.rs  three-variable numeric sites  [1 ts file]
    prior_sites.rs  numeric priors with no message family (half-normal, half-Cauchy, uniform)  [1 ts file]
    robust.rs  Student-t, Laplace and other robust sites  [1 ts file]
    functions.rs  unary functions of a Gaussian: exp, square, tanh, relu, softplus, abs, sigmoid  [1 ts file]
    gplvm_row.rs  latent-variable row with random Fourier features  [1 ts file]
    vmp_numeric.rs  non-conjugate VMP rules for factors with no closed-form expected log  [1 ts file]
  link/  links and truncations
    links.rs  logistic link  [1 ts file]
    truncation.rs  probit, comparison, interval tests (truncated-Gaussian moments from the dist crate)  [1 ts file]
    multiclass.rs  softmax and multinomial probit sites  [1 ts file]
    multiclass_row.rs  its plated row form  [1 ts file]
    multiclass_auxiliary.rs  tilted moments by reduction to one coordinate  [1 ts file]
    multiclass_variational.rs  its mean-field messages  [1 ts file]
    multiclass_scores.rs  what the multiclass sites share  [1 ts file]
    spin.rs  the spin factor of the Ising model  [1 ts file]
  lift/  plated lifts
    plates.rs  one factor for a whole plate of regression rows on a Gaussian weight vector  [1 ts file]
    rows.rs  a scalar link lifted to a Gaussian weight vector  [1 ts file]
```

### Crate `engines/infer/factor_graph/`

- scope: The factor graph of message passing and its compiler from a model. Owns the `FactorGraph` type (variables with their families, factors by operator name, edges) and the validation of a JSON `FactorGraphSpec` against the operator registry; compiles a model to it for EP, VMP, BP, graph SVI and collapsed VI. It recognises idioms (precision, known multiples, gates, chains, random Fourier features), maps each node through an ordered table of mappings, expands plates, and reads a run back in the spec's shapes. A refusal is a typed value with data fields (node, family, parameter), not a sentence. The `Model::factor_graph` view is an extension trait defined here.
- depends on: core, model, operator, probability/dist/dist/natural
- replaces: probprog/model/factor-graph/*, probprog/model/factors.ts, message-passing/core/graph.ts
- laws: NEW `compiler_laws!` (compiled graph computes the same log joint as the model evaluator at random points; every refusal names a node that exists; read-back keys are the spec's ids)
- golden paths: 2 (logistic regression on a plate: compile once, 1e4 to 1e5 rows), 8 (grid of 1000 nodes reuses one compile)
- status: provisional

```
engines/infer/factor_graph/
  graph.rs  FactorGraph: variables with families, factors by operator name, edges; JSON spec validation  [1 ts file]
  capture/  from a model to the graph
    compile.rs  toFactorGraph: the entry; expands plates into scalar and vector variables  [1 ts file]
    context.rs  state of one compilation  [1 ts file]
    builder.rs  the graph under construction, ids of auxiliary variables  [1 ts file]
    plan.rs  layout plan decided from the shape of the whole spec  [1 ts file]
    params.rs  node parameters as the mappings read them  [1 ts file]
  recognise/  idioms and structure
    idioms.rs  precision idiom, known multiples, transition rows  [1 ts file]
    known.rs  constants known before mapping  [1 ts file]
    chains.rs  unrolled scan chains with shared random precision  [1 ts file]
    fuse.rs  conjugate pairs inside gates  [1 ts file]
    gplvm.rs  random-Fourier-feature latent variable models  [1 ts file]
  symbolic/  values as affine forms over random scalars
    cells.rs  tensors of cells  [1 ts file]
    affine.rs  evaluator of expressions: registry where known, symbolic where random  [1 ts file]
    dims.rs  named dimensions and broadcasting  [1 ts file]
    functions.rs  product and apply factors of random values  [1 ts file]
    gates.rs  values chosen by a discrete variable  [1 ts file]
  mapping/  the ordered mapping tables (latent/ and observed/ hold the per-node mappings)
    mapping.rs  what a mapping is  [1 ts file]
    table.rs  the ordered tables: which mapping takes a node  [1 ts file]
    derived.rs  derived nodes  [1 ts file]
    matrix.rs  matrix nodes  [1 ts file]
    plates.rs  plated observations on a packed weight vector  [1 ts file]
  latent/  mappings of latent nodes
    discrete.rs  discrete latents and transition rows  [1 ts file]
    gaussian.rs  Gaussian latents, non-centred scales, precision idioms  [1 ts file]
    positive.rs  gamma, beta, normal-gamma  [1 ts file]
  observed/  mappings of observed nodes
    conjugate.rs  observations whose parameter is a conjugate latent  [1 ts file]
    gaussian.rs  observed Gaussians and their relatives  [1 ts file]
    numeric.rs  numeric likelihoods of the registries  [1 ts file]
    gates.rs  observed gates  [1 ts file]
    gate_families.rs  gates between different families  [1 ts file]
    gplvm.rs  latent-variable observations  [1 ts file]
  refusal/  refusals as data
    reasons.rs  the typed Refusal enum: one variant per reason with its data  [1 ts file]
    refusal.rs  the error a mapping returns  [1 ts file]
    types.rs  issues, site layouts, the compilation record  [1 ts file]
    verdict.rs  can EP, VMP or BP run this model, and exactly why not  [1 ts file]
  readback.rs  a run read back in the spec's shapes as a Posterior (BeliefSet keyed by site)  [1 ts file]
```

### Crate `engines/infer/message/`

- scope: The message-passing engine on a factor graph: expectation propagation, variational message passing and belief propagation. Its own fields: messages per edge in natural parameters (probability/dist/dist/natural), cavity distributions, a projection slot (moment, KL, sum-product, alpha, numeric), a schedule slot, damping, restarts and the improper policy. EP, VMP and BP are presets of this one engine because the TypeScript already runs them as one; alpha, power, stochastic and structured variants, AMP, expectation consistent, region graphs and LP-relaxation MAP are further slots or small algorithms with their own modules. `ep-grid` and `ep-multistart` are composites over inner runs and report `Posterior::Mixture`. The engine is not shared with exact, MCMC or variational engines.
- depends on: core, method, operator, factor_graph, posterior, probability/dist/dist/natural
- replaces: message-passing/{engine,algorithms}/*, probprog/ep/run.ts, probprog/inference/{mp,ep-knobs,ep-route,ep-grid,ep-multistart,_ep-grid-*,_relabel}.ts, pgm/inference/{ep,belief-propagation,gaussian-bp,variational,lp-relaxation-map}.ts
- laws: `algorithm_laws!`; `family_laws!` via operator; NEW `message_laws!` (EP on a tree of exact factors equals the junction tree of `exact`; VMP bound never decreases; BP on a tree equals forward-backward; the old EP copies agree with the TypeScript library as an in-process reference)
- golden paths: 2 (logistic regression with EP on a plate), 8 (ep-grid over 1000 nodes)
- status: provisional

```
engines/infer/message/
  engine/  the message-passing engine
    run.rs  MessagePass: the engine's Stepper; one step is a sweep, a factor or a message  [2 ts files]
    state.rs  settings, improper policy, messages per edge, cursor  [1 ts file]
    update.rs  one edge: operator arguments from cavities, proposal, damped resolution  [2 ts files]
    cavity.rs  cavities and raw beliefs used for the evidence  [1 ts file]
    belief.rs  beliefs, marginals by id, snapshots; builds the BeliefSet  [1 ts file]
    dispatch.rs  closed-form rule of the projection, else the numeric fallback  [1 ts file]
    restart.rs  stall test and damped restarts (damped_restarts)  [1 ts file]
    verdict.rs  converged, stalled, degenerate, diverged  [1 ts file]
    evidence.rs  EP and Bethe free energy, variational bound, with their EvidenceKind  [1 ts file]
    obs.rs  NEW typed observables: messages (natural parameters), change, improper counts, cavities
  projection/  what is matched
    projection.rs  the Projection slot: moment, klqp, sum-product, alpha, numeric  [1 ts file]
    numeric_rules.rs  which tilted rule the engine selects per numeric site (the rules are numeric/calculus/quad)  [1 ts file]
    alpha.rs  alpha-divergence projection  [1 ts file]
    power.rs  power and fractional EP  [1 ts file]
  schedule/  what order
    schedule.rs  serial, flooding, tree, residual; granularity  [1 ts file]
    regions.rs  region graphs and generalised BP (Kikuchi) with a parent-to-child schedule  [1 ts file]
  algorithm/  presets and variants
    ep.rs  EP preset (also discrete and Gaussian EP of pgm)  [3 ts files]
    vmp.rs  VMP preset (also mean field on discrete models)  [3 ts files]
    bp.rs  BP preset: sum-product, max-product, Gaussian BP, tree-reweighted  [5 ts files]
    structured_vmp.rs  VMP with some Gaussian variables kept together  [1 ts file]
    stochastic_vmp.rs  stochastic natural-gradient VI over a compiled factor graph (svi-graph)  [2 ts files]
    stochastic_ep.rs  stochastic and averaged EP  [1 ts file]
    amp.rs  approximate message passing for y = A x + w  [1 ts file]
    consistent.rs  expectation consistent and adaptive TAP  [1 ts file]
    dual_map.rs  MAP by LP relaxation: direct LP and AD3, dual message passing  [1 ts file]
  composite/  runs of runs
    grid.rs  ep-grid: EP over a lattice of hyperparameter nodes, walk order, warm starts  [3 ts files]
    multistart.rs  ep-multistart: starts weighted by evidence, relabelling of components  [2 ts files]
    route.rs  plain EP, EP in a grid, or none: the one place that chooses  [2 ts files]
  config.rs  the EP run knobs declared once (schedule, damping, improper, tol, max_sweeps, power)  [1 ts file]
```

### Crate `engines/infer/variational/`

- scope: Variational inference and stochastic variational inference as one generic method `Svi<G, E, O>` over a guide (from `approx`), an estimator (the ELBO family), an initialisation and an optimiser (math/optimise): the eight TypeScript wrappers become choices in one config. Natural-gradient SVI (conjugate families, natural parameters from probability/dist/dist/natural), deterministic ADVI, collapsed VI, SVGD and boosted VI are families beside it. Its own fields: a guide with parameters, an estimator, an optimiser and its state, a loop monitor.
- depends on: core, method, approx, density, model, factor_graph, exact (enumerated ELBO), math/optimise (+ diagnostics for the loop monitor)
- replaces: probprog/variational/{engines (except laplace, pathfinder, linear-response),estimators,methods,registry (estimators, kinds, checks)}/*, sampling/gradient-estimators.ts
- laws: `algorithm_laws!`; NEW `estimator_gradient_laws!` (unbiased on a closed-form ELBO; pathwise equals score function in mean; variance tooling reproduces); the VI matrix of `validation` as the solver-matrix analogue
- golden paths: 4 (mean-field and full-rank SVI with Adam, dimension 1000, 1e4 steps)
- status: provisional

```
engines/infer/variational/
  config.rs  the shared knobs: guide, estimator, init, optimiser, learning_rate, lr_schedule, n_mc, loop  [1 ts file]
  method.rs  the one Svi method over (guide, estimator, init, optimiser): replaces eight wrappers  [8 ts files]
  posterior.rs  Posterior from guide parameters; typed failure  [1 ts file]
  obs.rs  NEW typed observables: guide params, ELBO (Objective), gradient norm, variance reading
  loop/  the optimiser loop
    svi.rs  the SVI loop: step, monitor, patience, restarts, averaging, clipping, divergence rule  [1 ts file]
    monitor.rs  ELBO window and blow-up rule on top of the math/optimise StopRule  [1 ts file]
  estimator/  the ELBO family
    elbo.rs  standard ELBO, reparameterised and score-function gradients  [1 ts file]
    graph.rs  Rao-Blackwellised score-function ELBO with baselines (TraceGraph)  [1 ts file]
    enumerated.rs  discrete latents summed out exactly (TraceEnum)  [1 ts file]
    relaxed.rs  Concrete relaxation, straight-through, and the check that a program can relax  [3 ts files]
    divergence.rs  Renyi, chi and importance-weighted objectives  [1 ts file]
    sticking.rs  sticking the landing and DReG  [1 ts file]
    vimco.rs  VIMCO for discrete sites  [1 ts file]
    forward_kl.rs  forward-KL (wake-phi) estimator  [1 ts file]
    gradient.rs  score-function and pathwise gradient estimators of an expectation  [1 ts file]
    variance.rs  variance and signal-to-noise tooling for gradient estimators  [1 ts file]
  registry/  the tables
    estimators.rs  the estimators table: what the reported number is (bound), discrete handling  [3 ts files]
    kinds.rs  the table of named settings merged into the method catalog  [1 ts file]
    verdict.rs  verdicts for discrete latents and conjugacy, with the reason that breaks it  [2 ts files]
  family/  variational families beside the generic loop
    natural.rs  natural-gradient SVI (mean-field and full-rank, conjugate)  [2 ts files]
    deterministic.rs  DADVI: sample-average ELBO on fixed draws  [2 ts files]
    collapsed.rs  collapsed VI for Dirichlet-categorical latents  [2 ts files]
    svgd.rs  Stein variational gradient descent  [3 ts files]
    boosted.rs  boosted VI: a mixture grown one component at a time  [2 ts files]
```

### Crate `engines/infer/point/`

- scope: Methods whose answer is a point with curvature rather than a distribution: Laplace (two stages in one state: the optimiser to the mode, then the Hessian), MAP, Pathfinder (the path of a quasi-Newton optimiser as a variational fit), EM with exact E-step marginals, and linear-response covariances. The optimiser is a `solver` slot filled from the smooth solvers of math/optimise; a degenerate mode is a typed diagnostic. Posteriors are `Point` then `Guide`.
- depends on: core, method, approx, density, model, exact, math/optimise
- replaces: probprog/variational/engines/{laplace,pathfinder,linear-response}.ts, variational/methods/{laplace,pathfinder}-method.ts, probprog/engines/em.ts, inference/em-method.ts
- laws: `algorithm_laws!`; `solver_matrix` (the solver slot on the problem set); NEW `point_laws!` (Laplace of a Gaussian is exact; EM never decreases the likelihood; Pathfinder weights have k-hat below 0.7 on a Gaussian)
- golden paths: none of the 12; proposed: Pathfinder start feeding NUTS on path 3 (`Start::FromPosterior`)
- status: provisional

```
engines/infer/point/
  laplace.rs  Laplace: solver to the mode, then the Hessian, in two stages of one state  [2 ts files]
  map.rs  NEW MAP as a method: the mode on the unconstrained density, no curvature
  pathfinder.rs  Pathfinder: L-BFGS paths, best ELBO, Pareto-smoothed weights  [2 ts files]
  em.rs  EM and SQUAREM with exact E-step marginals; M-step through the solver slot  [2 ts files]
  linear_response.rs  LRVB covariances for a Gaussian fit  [1 ts file]
```

### Crate `engines/infer/population/`

- scope: Methods whose state is a population of weighted points: tempered SMC with MCMC moves, annealed importance sampling, particle filters and particle MCMC, importance sampling, nested sampling, ABC and ABC-SMC, direct samplers (rejection, ratio of uniforms). The four resampling schemes and variance reduction are base/random's (`rand`); SMC and the particle filters call them. SMC reuses the kernels of `mcmc` for its moves.
- depends on: core, method, density, model, posterior, mcmc, diagnostics
- replaces: sampling/{smc,importance,nested,pmcmc,rejection,rejection-options,exact}.ts, probprog/engines/{smc,importance,abc}.ts, probprog/inference/{smc-methods,importance-method,nested-method,pmcmc-methods,state-space-methods,abc-methods}.ts, pgm/inference/sampling.ts (rejection and likelihood weighting)
- laws: `algorithm_laws!`; NEW `population_laws!` (SMC evidence against the closed form of a conjugate model; ESS never above n)
- golden paths: none of the 12; proposed NEW workload 13: tempered SMC, 1e4 particles, a ten-dimensional bimodal target
- status: provisional

```
engines/infer/population/
  smc/  tempered SMC and annealing
    tempered.rs  adaptive tempering SMC on a PriorLikelihood view  [3 ts files]
    move_kernel.rs  MCMC moves inside SMC, adaptive random-walk move  [1 ts file]
    ais.rs  annealed importance sampling  [1 ts file]
  filter/  state-space populations
    particle_filter.rs  bootstrap and guided particle filters on a StateSpace view  [3 ts files]
    pmcmc.rs  pseudo-marginal Metropolis-Hastings, particle marginal MH and particle Gibbs  [2 ts files]
  importance/  importance and likelihood weighting
    importance.rs  importance sampling: likelihood weighting or a guide as proposal  [3 ts files]
    likelihood_weighting.rs  rejection sampling and likelihood weighting for discrete Bayes nets  [1 ts file]
  nested.rs  nested sampling: live points, evidence and posterior  [2 ts files]
  abc/  likelihood-free
    rejection.rs  rejection ABC  [2 ts files]
    smc.rs  ABC-SMC with a tolerance schedule  [2 ts files]
  direct/  independent exact draws
    rejection.rs  rejection under an envelope, adaptive rejection, ratio of uniforms  [2 ts files]
    textbook.rs  teaching versions that record their steps (inverse transform, Box-Muller, polar)  [1 ts file]
```

### Crate `engines/infer/evidence/`

- scope: Marginal-likelihood estimators from draws and from ladders, each with its honest `EvidenceKind` and standard error: bridge sampling, stepping stone, thermodynamic integration, with a Gaussian proposal fit; the harmonic mean is refused with the reason. `EvidenceMethod` runs any of them as an inference method over one estimator table. Exactly one `Evidence` constructor per kind lives in core; no estimator here fills `se: Some(0.0)` for unknown.
- depends on: core, method, density, posterior, mcmc (ladder), population (tempered SMC as an estimator), math/stats
- replaces: sampling/evidence.ts, probprog/inference/evidence-methods.ts
- laws: NEW `evidence_laws!` (each estimator against the closed-form evidence of the conjugate benchmarks within its stated se; kind matches the guarantee)
- golden paths: none of the 12; proposed: stepping stone against closed form (not hot)
- status: provisional

```
engines/infer/evidence/
  bridge.rs  bridge sampling from draws and ratios (Meng and Wong; Gronau)  [1 ts file]
  stepping_stone.rs  stepping-stone estimator on a ladder  [1 ts file]
  thermodynamic.rs  thermodynamic integration  [1 ts file]
  harmonic.rs  harmonic mean: computed only to refuse, with the reason  [1 ts file]
  proposal.rs  Gaussian fit and proposal for bridge sampling  [1 ts file]
  method.rs  EvidenceMethod over the estimator table (bridge, stepping stone, TI, importance, tempered SMC)  [1 ts file]
```

## Group `infer/graphical/`: Graphical models as objects: structure, parameters, hidden Markov families, causal reasoning

### Crate `recipes/graphical/pgm/`

- scope: Discrete and Gaussian graphical models as data (Bayes nets, Markov networks, factor graphs, dynamic nets, plate models, influence diagrams, linear-Gaussian nets), the hidden Markov family (HMM, factorial, Gaussian-mixture, input-output, semi-Markov, left-right) with Baum-Welch, and the learning of parameters and structure (Chow-Liu, PC, hill climbing, scores, conditional-independence tests, Markov equivalence). It runs no inference of its own: queries go to `exact` (junction tree, elimination, forward-backward) and `message` (BP, EP, VMP), samples to `mcmc` and `population`. Graph types and orderings are structures/graph/structure's; CRFs and decoding live in recipes/learn/structured.
- depends on: core, exact, message, structures/graph/structure, math/stats, probability/dist/dist
- replaces: pgm/{models,learning}/*, pgm/structure.ts, pgm/inference/_compiled.ts; the rest of pgm/inference/* is merged into its owners (see map)
- laws: `estimator_laws!` for the learners (consistency on simulated data; recovery of a known structure); NEW `pgm_laws!` (every discrete model gives the same marginals through exact and message engines; Baum-Welch never decreases the likelihood)
- golden paths: none of the 12 (feeds 12 through the chain engine); proposed: Chow-Liu and PC on 50 discrete variables
- status: provisional

```
recipes/graphical/pgm/
  model/  the model types
    bayes_net.rs  discrete Bayes nets as plain data: nodes, states, parents, CPTs  [1 ts file]
    markov_network.rs  undirected models: potentials on cliques  [1 ts file]
    factor_graph.rs  discrete factor graph over indexed variables and log tables  [2 ts files]
    dbn.rs  dynamic Bayes nets: 2TBN, unrolling, filtering  [1 ts file]
    plates.rs  plate models: templates, grounding, fitting  [1 ts file]
    influence.rs  influence diagrams: decision and utility nodes, solved by (sum, max) elimination  [1 ts file]
    linear_gaussian.rs  linear-Gaussian nets and linear dynamical systems  [2 ts files]
  hmm/  hidden Markov family
    hmm.rs  HMM with categorical or Gaussian emissions: chain potentials, sampling, DBN conversion  [1 ts file]
    baum_welch.rs  EM for HMMs, E-step by exact/chain  [1 ts file]
    factorial.rs  factorial HMM  [1 ts file]
    gmm_hmm.rs  Gaussian-mixture emissions  [1 ts file]
    io_hmm.rs  input-output HMM  [1 ts file]
    hsmm.rs  hidden semi-Markov with explicit durations  [1 ts file]
    variants.rs  left-right topology and Viterbi training  [1 ts file]
  learn/  learning parameters and structure
    data.rs  coding tabular data: discrete columns as state indices, continuous as numbers  [1 ts file]
    parameters.rs  counts, maximum likelihood and Dirichlet-prior estimates of CPTs  [1 ts file]
    scores.rs  decomposable scores: log-likelihood, BIC, AIC, K2, BDeu, BDs, Gaussian forms  [1 ts file]
    independence.rs  conditional-independence tests (chi-square, G, Fisher z, partial correlation)  [1 ts file]
    structure.rs  Chow-Liu, PC, hill climbing  [1 ts file]
    equivalence.rs  PDAGs, CPDAGs, Meek rules (also used by causal discovery)  [1 ts file]
  diagram.rs  any pgm model as a Structure record for the plate diagram  [1 ts file]
```

### Crate `recipes/graphical/causal/`

- scope: Structural causal models and the reasoning on causal graphs: SCMs (discrete tables or linear equations), the do-operator by graph surgery, counterfactuals (abduction, action, prediction), identification (back-door, front-door, adjustment sets and formulas) and causal discovery (GES, functional methods, FCI with hidden confounders). Treatment-effect estimation from data is workbench/evaluate/causal's, not this crate's.
- depends on: pgm, exact, structures/graph/structure, math/stats
- replaces: pgm/causal/*
- laws: NEW `causal_laws!` (do on a known SCM matches simulated intervention; identified formulas recover the truth on simulated data; FCI and GES recover small known graphs)
- golden paths: none of the 12 (not a hot path)
- status: provisional

```
recipes/graphical/causal/
  scm.rs  structural causal models: discrete tables or linear equations with independent noise  [1 ts file]
  intervention.rs  do-operator by graph surgery, interventional distributions  [1 ts file]
  counterfactual.rs  abduction, action, prediction  [1 ts file]
  identification.rs  back-door and front-door criteria, minimal adjustment sets and formulas  [1 ts file]
  discovery.rs  GES and functional causal discovery over Markov equivalence classes  [1 ts file]
  fci.rs  FCI with Zhang's orientation rules: hidden confounders and selection  [1 ts file]
```

## Group `infer/suite/`: Reference answers, example models and the checks that compare engines (data and tests, shipped)

### Crate `workbench/suites/oracle/`

- scope: Independent reference answers for posteriors and evidence: closed forms, grids in one to three dimensions, enumeration, a reference Gibbs sampler. An oracle may duplicate production code on purpose (its own log-gamma and normal CDF): that independence is its value. Used by example models, by the atoms and by the validation campaigns. They are computed answers that a test compares an engine with, in-process.
- depends on: core, model, density, math/stats
- replaces: probprog/validation/{oracle,exact,enumeration,grid}.ts, probprog/validation/references/*, variational/estimators/_discrete-reference.ts
- laws: NEW `oracle_laws!` (each oracle normalises; marginal moments agree between the closed form and the grid; cdf and quantile round trip)
- golden paths: none (used by tests and campaigns)
- status: provisional

```
workbench/suites/oracle/
  oracle.rs  MarginalOracle: mean, sd, cdf, quantile of one quantity; the shape of a reference  [1 ts file]
  marginal.rs  ExactMarginal: moments, density, plotting range; finite mixtures of normals  [1 ts file]
  special.rs  the scalar functions the references are written with, independent of the library's  [1 ts file]
  closed/  closed-form references
    exact.rs  conjugate posteriors and evidence: normal-normal, beta-binomial, gamma-Poisson  [1 ts file]
    conjugate.rs  gamma, inverse gamma, Student t, beta marginals and the prior setups  [1 ts file]
    gate.rs  exact posterior of a switch between Gaussian components  [1 ts file]
    clutter.rs  exact posterior of the clutter problem by quadrature over the unknowns  [1 ts file]
  numeric/  references by computation
    grid.rs  grid posterior of a program; one-dimensional grids; log-spaced positive hyperparameters  [2 ts files]
    grid3.rs  three-coordinate grids (covariance atoms)  [1 ts file]
    enumeration.rs  discrete parts summed out by enumeration (spike and slab and similar)  [1 ts file]
    sampler.rs  reference Gibbs sampler for gate atoms too wide for a grid  [1 ts file]
    discrete_mixture.rs  exact answers by enumeration for the discrete estimators  [1 ts file]
```

### Crate `workbench/suites/atoms/`

- scope: The expectation-propagation atoms: small setups, one family each (priors, likelihoods, ordinal, counts, scales, functions, gates, weights, nonparametric, covariance, kernels, composed), each with its reference answer, its knobs and a named tolerance tier. They are data that pages show and tests run through the message engine; no algorithm lives here. The atoms are the coverage unit of EP: a gap in the atoms is a gap in the engine.
- depends on: core, model, message, oracle, probability/dist/dist
- replaces: probprog/ep/_atoms/*, probprog/ep/{atom-types,ep-atom-list,ep-atoms,_define,_tolerance,_util}.ts
- laws: NEW `atom_laws!` (every atom builds, binds and runs; its answer meets its tolerance tier against its reference)
- golden paths: none of the 12 (supplies setups for path 2 and 8 variants)
- status: provisional

```
workbench/suites/atoms/
  core/  what an atom is
    atom.rs  EpAtom, AtomProblem: build, reference, presentation  [1 ts file]
    define.rs  defineAtom and its checks  [1 ts file]
    registry.rs  the registry of atoms  [1 ts file]
    reference.rs  reference answers (closed form or grid) and the run of an atom  [1 ts file]
    tolerance.rs  the named tolerance tiers  [1 ts file]
  basic/  one family at a time
    conjugate.rs  Gaussian mean, beta-Bernoulli, gamma-Poisson, bare and learned  [1 ts file]
    priors.rs  the prior atlas: one setup per prior  [1 ts file]
    likelihoods.rs  Student-t, Laplace, probit, logistic, Poisson-log, Weibull  [1 ts file]
    ordinal.rs  softmax, ordinal probit, quantile regression  [1 ts file]
    counts.rs  hurdle and zero-truncated counts  [1 ts file]
    scales.rs  random precision and scale hierarchies  [1 ts file]
    functions.rs  exp, tanh and other functions of a random value  [1 ts file]
  mixture/  switches and assignments
    gates.rs  gates with explicit switches  [1 ts file]
    weights.rs  gates whose weights have a prior  [1 ts file]
    nonparametric.rs  truncated Dirichlet-process mixture  [1 ts file]
  structured/  covariance and kernels
    covariance.rs  learned covariance matrices  [1 ts file]
    kernels.rs  Gaussian process with a random length scale  [1 ts file]
  composed/  several pieces in one small model
    composed.rs  softmax with linear scores, grouped coefficients  [1 ts file]
    chain.rs  chains of pieces  [1 ts file]
    gates.rs  gates with other pieces  [1 ts file]
    pairs.rs  mixtures with group means and precisions  [1 ts file]
```

### Crate `workbench/suites/models/`

- scope: The example models of the library as data, each a `ModelSpec` with its truth: the benchmark suite (conjugate, hierarchical, regression, latent, dynamic, and geometry targets with no data) and the method plans that run them. Pages, tests and agreement campaigns compose them; none contains an algorithm.
- depends on: core, model, oracle, probability/dist/dist
- replaces: probprog/models/* (models, plans, truth), message-passing/algorithms/clutter.ts, sampling/target.ts (funnel, banana)
- laws: NEW `model_data_laws!` (every model builds, binds and simulates; its truth normalises and agrees with the grid oracle)
- golden paths: supplies the models of 2 (glm), 3 (hierarchical), 4 (glm, gaussian_process), 8 (gplvm, gaussian_process)
- status: provisional

```
workbench/suites/models/
  benchmark/  the suite
    benchmark.rs  BenchmarkModel and defineBenchmark  [1 ts file]
    suite.rs  the suite as a list, selection by tag, the later additions  [2 ts files]
    plans.rs  MethodPlan builders: nutsPlan, sviPlan, laplacePlan and the rest  [1 ts file]
    truth.rs  grid truth, mixture and discrete oracles as a BenchmarkTruth  [2 ts files]
  classic/  textbook targets
    conjugate.rs  beta-Bernoulli, normal-normal, gamma-Poisson with closed forms  [1 ts file]
    geometry.rs  Neal's funnel, Haario's banana, two-mode mixture  [2 ts files]
    clutter.rs  Minka's clutter problem  [2 ts files]
  regression/  regression models
    glm.rs  logistic, probit, Poisson, negative binomial  [1 ts file]
    probit_classification.rs  probit classification on any labelled point set  [1 ts file]
    bayesian_gam.rs  penalised spline regression  [1 ts file]
    gaussian_process.rs  GP regression with an unknown length scale  [1 ts file]
    neural_network.rs  a small Bayesian neural network  [1 ts file]
  hierarchical/  hierarchical models
    schools.rs  eight schools, centred and non-centred  [1 ts file]
    radon.rs  radon regression  [1 ts file]
    radon_counties.rs  radon with unequal counties  [1 ts file]
    irt.rs  item response theory scoring  [1 ts file]
    irt_hierarchical.rs  IRT with population priors  [1 ts file]
    ranking.rs  TrueSkill-style rating by EP  [2 ts files]
  latent/  latent-variable models
    mixture.rs  two-component Gaussian mixture  [1 ts file]
    nonparametric.rs  truncated stick-breaking mixture  [1 ts file]
    topics.rs  tiny LDA  [1 ts file]
    gplvm.rs  GPLVM with random Fourier features  [1 ts file]
  dynamic/  state-space models
    series.rs  two time-series benchmarks as scan nodes  [1 ts file]
    state_space.rs  linear-Gaussian state space as a spec  [1 ts file]
    ar1_parameters.rs  AR(1) with unknown coefficient, a family for particle MCMC  [1 ts file]
```

### Crate `workbench/suites/vi_suite/`

- scope: The variational suite: every target against every setting (an estimator, a guide, an optimiser, an initialisation, a budget), one run per cell, each with a verdict and the numbers behind it. Targets are grouped by what makes them hard (geometry, model class, size) and reuse the example models and oracles. This is the solver matrix of the variational engine: a regression in a cell fails a test.
- depends on: core, method, variational, approx, models, oracle, diagnostics
- replaces: probprog/variational/suite/{vi-matrix,vi-settings,vi-target-list,vi-target-types,vi-tolerance}.ts, suite/targets/*
- laws: `solver_matrix` analogue (cells against recorded verdicts and tolerances), NEW `target_laws!` (every target has a truth where it claims one)
- golden paths: 4 (the cells at dimension 1000 and 50)
- status: provisional

```
workbench/suites/vi_suite/
  matrix.rs  every target against every setting, one run per cell with a verdict  [1 ts file]
  settings.rs  estimator, guide, optimiser, init and budget per setting  [1 ts file]
  target_list.rs  the targets as one list by name and difficulty  [1 ts file]
  target_types.rs  what a target is and how one is declared  [1 ts file]
  tolerance.rs  the named tolerance rungs  [1 ts file]
  shared.rs  a Gaussian density as a model; what the target files share  [1 ts file]
  geometry/  hard shapes
    correlated.rs  strongly correlated Gaussians and an AR(1) target  [1 ts file]
    funnel.rs  funnel posteriors  [1 ts file]
    heavy_tails.rs  Student-t and Cauchy locations  [1 ts file]
    identifiability.rs  unidentified parameters: a Bayesian network with permutation modes  [1 ts file]
    multimodal.rs  two Gaussian modes, exchangeable mixture  [1 ts file]
  model_class/  hard model classes
    conjugate.rs  closed-form posteriors  [1 ts file]
    constrained.rs  coin, positive scale, correlation  [1 ts file]
    non_conjugate.rs  logistic and Poisson regression  [1 ts file]
    discrete_latent.rs  mixtures whose labels must be summed out  [1 ts file]
    nonparametric.rs  Gaussian process targets  [1 ts file]
    hierarchical.rs  radon regression  [1 ts file]
  size/  hard sizes
    high_dimensional.rs  a fifty-dimensional AR(1) Gaussian and similar  [1 ts file]
    subsampled.rs  a plate too large to read at every step  [1 ts file]
    logistic_features.rs  logistic regression with thirty features  [1 ts file]
```

### Crate `workbench/suites/validation/`

- scope: The checks that compare engines with oracles and with each other, and measure coverage: agreement harness, Geweke and simulation-based calibration (also for variational fits), campaigns per benchmark model, and coverage and gap lists held to account by tests. It also holds the shared law harnesses for engines. Property tests use these as helpers; nothing here is a stored expected output. It sees engines only through the `MethodRegistry`.
- depends on: core, method, model, oracle, models, atoms, posterior (+ diagnostics)
- replaces: probprog/validation/{agree,campaigns,geweke,runner,sbc,sbc-method}.ts, variational/diagnostics/vsbc.ts, probprog/models/{campaigns,additional-campaigns,agreement,evidence-campaigns,kernel-campaigns,structure-campaigns,svi-plans}.ts, probprog/ep/{ep-coverage,ep-extended,ep-gaps,ep-recovery}.ts, probprog/variational/suite/vi-gaps*.ts
- laws: holds the shared harnesses (`algorithm_laws!` for engines, NEW `method_laws!`, `posterior_laws!`, `kernel_laws!`) and the cross-engine identity checks
- golden paths: runs 2, 3, 4 and 8 for agreement against the oracle; owns the coverage tables
- status: provisional

```
workbench/suites/validation/
  harness/  shared test harnesses
    agree.rs  compare approximations with an oracle or with each other, per quantity  [1 ts file]
    runner.rs  Campaign: a named check with a budget that scales  [1 ts file]
    campaigns.rs  calibration of NUTS and guides, agreement with the grid, kernel campaigns  [1 ts file]
    laws.rs  NEW the law suites as reusable harnesses: method_laws!, posterior_laws!, kernel_laws!
    identities.rs  NEW cross-engine identities: junction tree = elimination = enumeration; BP on a tree = forward-backward
  calibration/  calibration of samplers and fits
    sbc.rs  simulation-based calibration as a method: one replication per step  [2 ts files]
    geweke.rs  Geweke joint-distribution test  [1 ts file]
    vsbc.rs  variational SBC  [1 ts file]
  campaigns/  periodic campaigns of the example models
    benchmark.rs  one agreement campaign per benchmark model  [2 ts files]
    agreement.rs  runPlan and comparison with a model's truth  [1 ts file]
    evidence.rs  evidence estimators and the particle machine against closed forms  [1 ts file]
    kernel.rs  Geweke tests of the kernels on small targets  [1 ts file]
    structure.rs  structure reports of the suite  [1 ts file]
    svi.rs  variational methods against the models' truths  [1 ts file]
  coverage/  what each engine covers and what it cannot do yet, as data
    ep_coverage.rs  every atom and benchmark run through EP  [1 ts file]
    ep_extended.rs  recovery of the extended atoms  [1 ts file]
    ep_gaps.rs  the gap list, held to account by a test  [1 ts file]
    ep_recovery.rs  what it takes to say a posterior recovered the truth  [1 ts file]
    vi_gaps.rs  the variational gap list and the gaps found by the work  [2 ts files]
```

## Notes

### Numbers

```
TypeScript source files mapped: 517 (probprog 302, message-passing 99, sampling 38, pgm 78); 157,157 lines
crates in infer/: 24 in 4 groups; Rust modules in infer/: 451 (32 NEW, no TypeScript)
actions: drop 16, host-side 1, merge-into-owner 90, new-shape 12, port 362, split 36
files mapped to other tiers (OTHER-TIER): 50 files into 45 modules
files in suite/ (oracle, atoms, models, vi_suite, validation): 102 files, 31,479 lines
```

### (a) TypeScript files that did not fit in infer/, and what is proposed

- `pgm/structured/*` (23 files): CRFs and structured SVMs are estimators, not inference. Mapped to `recipes/learn/structured/{chain,graph}/` (the methods agent writes that crate, so the paths are proposals). They call `infer/exact/chain.rs` for forward-backward and expected feature counts. `decoding.ts` goes with them.
- `pgm/{irt,choice-models,ratings}.ts`: item response theory, Plackett-Luce, Bradley-Terry, Elo, Glicko are estimators on a SmoothProblem or online filters. No home in `skeleton.md`; proposed `recipes/learn/rating/{irt,choice,elo_glicko}.rs`. TrueSkill is EP on a model and is covered by `suite/models/hierarchical/ranking.rs`.
- `pgm/{graphs,_graph}.ts`: graph types, moral graphs and connectivity go to `structures/graph/structure/core/graph.rs`. `pgm/triangulation{,-options}.ts`: elimination orders (min-degree, min-weight, min-fill), chordal completion and tree decomposition go to `structures/graph/structure/combinatorial/order.rs`, the maximal-cliques step to `clique.rs`.
- `pgm/factor.ts` and `probprog/_contract.ts`: named discrete log tables and the partial sum-product are shared helper code of the exact algorithms. They stay in this tier as `exact/table.rs` and `exact/sum_out.rs` (question 2), so `model` does not depend on `exact` and `mcmc` and `variational` reach discrete sites through `exact`.
- `pgm/gaussian-factor.ts`: the canonical-form Gaussian factor is `probability/dist/dist/natural/gaussian/canonical.rs` (one of the five Gaussian algebras, X18).
- `message-passing/core/{families,families-vector,families-matrix,types,truncated}.ts`: message families and their algebra are `probability/dist/dist/natural` and the truncation combinator. Only the factor-operator contract of `types.ts` stays (`operator/core/contract.rs`).
- `message-passing/numerics/*`: the quadrature core (`_grid`, `_node-grid`, `_windows`, `_tilted`, `_quadrature`, `_product`, `_moments`, `_vector-site`, `numeric-rules`) goes to `numeric/calculus/quad/{normal.rs,tilted/*}` as base-math proposed in its hints; small dense algebra (`_bartlett`, `_dense`) to `numeric/array/small/chol.rs`; `_arrays` and `_scalar` are dropped. `_vector-site.ts` is an EP site, so the operators here call it; the engine-side choice of rule stays in `message/projection/numeric_rules.rs`.
- `sampling/diagnostics/autocorrelation.ts`: `probability/stats/describe/association/acf.rs` owns the one ACF. `sampling/variance-reduction.ts` (control variates, antithetic pairs, stratification) goes to `numeric/random/rand/integrate.rs` beside Monte Carlo integration, and the four resampling schemes of `sampling/smc.ts` to `numeric/random/rand/resample.rs`, as base-math proposed.
- Outside my domains: `dynamics/filtering/{particle,pmcmc,guided}.ts` duplicate `engines/infer/population` (particle filter, PMCMC; resampling is base/random's). Request to the methods agent: merge them into the population crate and keep only Kalman and change-point code in `methods/time`.
- `probprog/model/factor-graph/_doc.ts`: a page generator over the mapping tables, host-side (docs tooling).

Cross-tier modules the map refers to (all marked OTHER-TIER in the map). The agents of those tiers should confirm or move them:

```
numeric/array/small/chol.rs  <- message-passing/numerics/_bartlett.ts, message-passing/numerics/_dense.ts
numeric/calculus/quad/normal.rs  <- message-passing/numerics/_quadrature.ts
numeric/calculus/quad/tilted/moments.rs  <- message-passing/numerics/_moments.ts, message-passing/numerics/_tilted.ts
numeric/calculus/quad/tilted/panel.rs  <- message-passing/numerics/_grid.ts, message-passing/numerics/_node-grid.ts
numeric/calculus/quad/tilted/product.rs  <- message-passing/numerics/_product.ts, message-passing/numerics/_vector-site.ts
numeric/calculus/quad/tilted/rule.rs  <- message-passing/numerics/numeric-rules.ts
numeric/calculus/quad/tilted/window.rs  <- message-passing/numerics/_windows.ts
numeric/random/rand/integrate.rs  <- sampling/variance-reduction.ts
numeric/random/rand/resample.rs  <- sampling/smc.ts
structures/graph/structure/combinatorial/clique.rs  <- pgm/triangulation.ts
structures/graph/structure/combinatorial/order.rs  <- pgm/triangulation-options.ts, pgm/triangulation.ts
structures/graph/structure/core/graph.rs  <- pgm/_graph.ts, pgm/graphs.ts
probability/dist/dist/natural/families/matrix.rs  <- message-passing/core/families-matrix.ts
probability/dist/dist/natural/families/scalar.rs  <- message-passing/core/families.ts
probability/dist/dist/natural/families/vector.rs  <- message-passing/core/families-vector.ts
probability/dist/dist/natural/family.rs  <- message-passing/core/types.ts
probability/dist/dist/natural/gaussian/canonical.rs  <- pgm/gaussian-factor.ts
probability/dist/dist/natural/gaussian/truncated.rs  <- message-passing/core/truncated.ts
probability/stats/describe/association/acf.rs  <- sampling/diagnostics/autocorrelation.ts
recipes/learn/rating/choice.rs  <- pgm/choice-models.ts
recipes/learn/rating/elo_glicko.rs  <- pgm/ratings.ts
recipes/learn/rating/irt.rs  <- pgm/irt.ts
recipes/learn/structured/{chain,graph}/*  <- pgm/structured/* (23 files)
```

### (b) Capabilities the plan needs that the TypeScript lacks (marked NEW in the tree)

- `core/{work,evidence,diagnostics}.rs`: Work counters (density, gradient, factor, simulation) as the comparable axis of budgets; `Evidence { kind, se: Option }` so exact, bound and estimate cannot be confused (se is None for unknown, never 0 or NaN); typed Diagnostics with a Detail per engine family instead of JSON keys.
- `core/draw_store.rs`: append-only segmented draw store, so fork and checkpoint share the prefix instead of cloning every draw.
- `core/observe/*`: shared concept types, state-view traits and engine-independent events for the observer design.
- `method/{start,run}.rs`: `Start::FromPosterior` (Laplace or Pathfinder seeds NUTS, EP seeds SMC); `Run` as the step-by-step, batch and anytime runner with observers and controllers.
- `posterior/{beliefs,weighted,compare,summary/moments}.rs`: one BeliefSet, one weighted-draws type, posterior comparison and summaries.
- `density/{caps,prior_lik,factorised,callback}.rs`: one LogDensity with capability flags, the PriorLikelihood and Factorised views, batch-friendly host callbacks.
- `approx/{approximation,exp_family,particles}.rs`: the Approximation, Reparameterised and NaturalParams traits; message sets and particle sets as approximations.
- `model/eval/gradient.rs`: the compiled evaluation plan with taped gradients (the TypeScript interprets a closure at 2.4 to 3.8 ms per NUTS iteration).
- `model/view/{views,conditionals,simulator}.rs`: `Model::{log_density, prior_lik, conditionals, simulator, state_space, enumerable}` compiled once; refusals are data.
- `planner/capabilities.rs`: ModelInfo to a Capabilities bitset.
- `point/map.rs`: MAP as a method (today only a stage of Laplace and a point-mass guide).
- `*/obs.rs` (mcmc, message, variational): typed state views and events per engine, replacing the contract path strings (`mcmc/logDensity`, `svi/elbo`, `mp/evidence`).
- `validation/harness/{laws,identities}.rs`: the law suites as reusable harnesses and the cross-engine identity checks.

### (c) Duplicates merged (the redundancy audit's X05, X15, X18, X19, X21 and the inference review's A.2)

- EP four times (X19): `message/algorithm/ep.rs` is the owner. Merged: the engine, `pgm/inference/ep.ts` (discrete and Gaussian EP), the TrueSkill update of `pgm/ratings.ts`. The EP atoms stay as data in `suite/atoms`. `gp/approximations.ts` (not mine) should call it.
- BP, VMP, Gaussian BP, tree-reweighted: `message/algorithm/{bp,vmp}.rs` merge `pgm/inference/{belief-propagation,gaussian-bp,variational}.ts`, `algorithms/named.ts` and the discrete operator into presets of the message engine.
- Quadrature core four times (X05): `numeric/calculus/quad/tilted` (other tier, 7 files); per-operator constants become window profiles.
- Gaussian algebra in five forms (X18): `probability/dist/dist/natural`; `exact/gaussian.rs` keeps no Kalman driver of its own.
- Forward-backward and Viterbi twice: `exact/chain.rs` (`probprog/engines/chain.ts`, `pgm/inference/chain.ts`).
- Enumeration twice, junction tree, elimination, the sum-out of `probprog/_contract.ts`: `exact/{enumeration,junction_tree,elimination,sum_out}.rs` share one log table (`exact/table.rs`, from `pgm/factor.ts`).
- Resampling twice (X15): `numeric/random/rand/resample.rs` (also `dynamics/filtering/particle.ts`, other tier); `population` calls it.
- PMCMC three times: `population/filter/pmcmc.rs` (`sampling`, `probprog/inference`, and `dynamics/filtering/pmcmc.ts` in another tier).
- SVGD three times: `variational/family/svgd.rs` (the `sampling/langevin.ts` piece, `engines/svgd.ts`, `methods/svgd-method.ts`).
- 14 MCMC kernels as methods: `mcmc/driver/driver.rs` is one `Mcmc<K, A>` instead of `mcmc-methods.ts`, `nuts-method.ts`, `chees-method.ts`, `ensemble-methods.ts`, `gibbs-method.ts`, `tempering-method.ts` and the 793-line driver.
- Eight SVI wrappers: `variational/method.rs` is one `Svi` over guide, estimator, init and optimiser.
- Two `runAnytime` and two status word sets: `method/anytime.rs`, `core/status.rs`.
- Two analyses and five compile paths: `model/analysis/info.rs` (one ModelInfo) and `model/view/*` (compiled once).
- Diagram producers: `model/analysis/diagram.rs` merges `probprog/graph.ts` and `model/structure.ts`; `pgm/diagram.rs` stays for pgm models.
- Temperature ladders three times: `mcmc/tempering/ladder.rs`. One PSIS k-hat: `diagnostics/importance/psis.rs`; `guide/psis.rs` wraps it.

### (d) Questions for the owner

1. **Message passing as one engine with EP, VMP and BP as presets.** The TypeScript already runs the three as one engine with a projection slot (moment, KL, sum-product). I kept that as one crate (`message`) with presets. If you want three separate engines (EP with cavities, VMP, BP), the crate splits along `algorithm/` and `projection/` without changing the mapping much.
2. **Where the log table and the sum-out live.** `LogTable` and `sum_out` are in `engines/infer/exact`. The model's enumerable view only names the discrete sites, and `exact` wraps the model's continuous density in an enumerated one (the same pattern as `factor_graph` providing the factor-graph view). Consequence: `mcmc` and `variational` depend on `exact` to run models with discrete sites, so `exact` is the first crate of the `family` group. The alternative is `LogTable` and the elimination primitive in `structures/graph/structure`, so `model` can sum discrete sites out itself; base-math's tree has no such module today. Your choice.
3. **Structure learning and causal discovery** are in `infer/graphical` (pgm, causal) as the skeleton says. They are estimators on graphs rather than inference; `methods/learn` is the alternative home. I kept them here because they stand on `exact` and `message`.
4. **The hidden Markov family** (HMM, factorial, Gaussian-mixture, input-output, semi-Markov, Baum-Welch: 7 files) is in `pgm/hmm`. `methods/time` is the alternative. Nothing in `dynamics` or `timeseries` has an HMM today.
5. **Particle filters and PMCMC** exist in `dynamics/filtering` as well. I propose they merge into `engines/infer/population`. Needs the methods agent's agreement.
6. **The closure layer** (`model/program`: primitives, handlers, trace operations, 4 modules, about 1,700 lines of TypeScript). Rust cannot ship closures to Python or WebAssembly. I kept the trace interpreter for user kernels and Gen-style operations and made host closures arrive through `density/callback.rs`. Drop it for the first Rust version if you want, the IR and the views do not depend on it.
7. **Atoms, benchmark models, oracles and the VI suite** (`suite/*`, 102 TypeScript files, 31,479 lines): shipped crates or development-only? Pages compose them, so I made them ordinary crates. If you want them as dev-dependencies only, `atoms`, `oracle` and `vi_suite` are the candidates, and the benchmark models stay.
8. **Rating, IRT and choice models** (`pgm/{ratings,irt,choice-models}.ts`) have no home in the skeleton. I proposed `recipes/learn/rating`. Tell me if you want them elsewhere.
9. **The exact methods as `InferenceMethod`s** (conjugate, Gaussian, junction tree, forward-backward through the one-step adapter). Keep? They give a page one lifecycle; the cost is a trivial adapter.

### (e) Knob spelling: one name where the meaning is the same

Each engine keeps its own config struct. Only the spelling is shared, and only where the meaning is. Counts and
tolerances follow the redundancy audit's section 3 (`max_iter`, `max_sweeps`, `tol`, `learning_rate`, `step_size`,
`damping`) and the inference review's B.2. Rule: `max_steps` and the seed are never knobs: they belong to the run
(`Budget`, `Key`).

```
knob              type      used by                               TypeScript variants replaced
n_chains          usize     NUTS, HMC and the other kernels       numChains
n_warmup          usize     NUTS, HMC, kernels                    numWarmup, warm-up iterations
n_draws           usize     MCMC, Gibbs, Pathfinder, importance,  numDraws, numSamples (importance, ABC),
                            posterior draws of a fitted guide     draws
thin              usize     MCMC                                  thin
n_particles       usize     SMC, ABC-SMC, SVGD, filters           numParticles (SMC), particles (SVGD)
n_mc              usize     SVI estimators, DADVI                 numParticles (Monte Carlo samples of the
                                                                  ELBO: same word, different meaning)
n_live            usize     nested                                numLive
n_paths           usize     Pathfinder                            paths
n_starts          usize     SVI, EP multistart                    restarts (VI), starts
damped_restarts   usize     EP, VMP, BP                           restarts (EP: same word, other meaning)
max_iter          usize     Laplace, MAP, EM, Pathfinder          maxIterations, maxIter, iterations
max_sweeps        usize     EP, VMP, BP                           maxSweeps, sweeps
tol               Tol       EP, VMP, SVI, EM, nested, Laplace     tol, tolerance, gradTol, relative ELBO tol
step_size         f64       HMC, MALA, RWM, SGLD                  stepSize, epsilon
n_leapfrog        usize     HMC, tempering moves                  numSteps (also SVI steps: run, not knob)
max_tree_depth    usize     NUTS                                  maxTreeDepth
target_accept     f64       NUTS, HMC, RWM adaptation             targetAcceptance, target_accept
metric            enum      Hamiltonian kernels                   denseMass, massMatrix, mass-matrix form
learning_rate     f64       SVI, natural SVI, SVGD                learningRate, lr
lr_schedule       Schedule  SVI, natural SVI                      schedule (the word also meant EP sweep order)
schedule          Schedule  EP, VMP, BP: the order of a sweep     schedule, order
damping           [0,1)     EP, VMP, BP                           damping
improper          enum      EP, VMP, BP                           improper
power             f64       fractional EP, tree-reweighted BP     power
projection        enum      message passing                       the EP / VMP / BP choice as a slot
solver            slot      Laplace, MAP, EM M-step               solver
optimiser         slot      SVI, SVGD, boosted VI                 optimiser, optimizer
clip_grad_norm    f64       SVI, natural SVI                      clipNorm, maxGradNorm
patience          usize     SVI, nested                           patience (with min_steps, window)
guide, estimator, init      SVI                                   guide, estimator, init
n_moves           usize     SMC                                   mcmcSteps
ess_target        f64       tempered SMC                          targetEss
resample_threshold f64      particle filters                      resampleThreshold
```

Config of each engine, one line each (typed Rust structs with these fields):

```
Nuts        n_chains n_warmup n_draws thin max_tree_depth target_accept metric init
Hmc         n_chains n_warmup n_draws thin n_leapfrog step_size target_accept metric init
Rwm, Mala   n_chains n_warmup n_draws thin step_size target_accept
Ep          projection=Moment schedule damping improper tol max_sweeps damped_restarts power
Vmp         projection=KlQp schedule damping tol max_sweeps
Bp          projection=SumProduct schedule damping tol max_sweeps power (tree-reweighted)
Svi         guide estimator init optimiser learning_rate lr_schedule n_mc tol patience clip_grad_norm n_starts
NaturalSvi  guide (mean-field, full-rank) learning_rate lr_schedule n_mc tol
Laplace     solver max_iter tol (gradient)
Pathfinder  n_paths max_iter memory n_draws
Em          max_iter tol solver (M-step)
TemperedSmc n_particles ess_target n_moves kernel resampler
Importance  n_draws batch_size
Nested      n_live tol
Abc         n_particles tolerance schedule distance
```

### (f) Typed state views and events (no string channels)

```
engine      state view (on_step)                       events (typed, only when an observer asks)
Nuts        positions per chain, log density,          Transition { chain, accepted, divergent, tree_depth,
            step size, metric, phase                     energy }; Leapfrog (an intermediate)
Ep          messages (natural), beliefs, change,       Visit { factor, cavity, tilted, new_message,
            improper counts, evidence                    residual }; Restart
Svi         guide parameters, optimiser state,         Estimate { elbo, grad_norm, variance }; Restart
            ELBO (Objective), gradient norm
Smc         particles, log weights, temperature, ESS   Resample; Move { acceptance }; Temperature
Laplace     stage, iterate, Hessian                    LineSearch trial (an intermediate)
Exact       nothing to iterate                         Done { evidence, kind }
```

Every state view implements the small `Reports*` traits it can, so a page asks for "the objective" by trait.
Consumers that need an observable (a stopping rule reading the objective, a page plotting it) declare it, and the
observer the host passes is unioned with those needs; a controller is a separate value.

### (g) Files proposed for drop, with the reason

```
drop: probprog/_provenance.ts - provenance tags exist only to find dependencies inside a closure; the IR carries them
drop: probprog/ep/_util.ts - a value computed once: a OnceLock
drop: probprog/inference/model-input.ts - two analyses vanish: the IR is the model (review G15)
host-side: probprog/model/factor-graph/_doc.ts - page generated from the mapping tables; stays in the site tooling
drop: probprog/variational/params/optimiser-state.ts - a type alias of the optimiser state; owner is math/optimise
drop: message-passing/numerics/_arrays.ts - creates plain arrays from the tensor library: a TypeScript artefact
drop: message-passing/numerics/_scalar.ts - thin number wrappers over the tensor special functions; vanish in Rust
drop: message-passing/operators/covariance/list.ts - array glue for the registry; generated in Rust
drop: message-passing/operators/discrete/list.ts - array glue for the registry
drop: message-passing/operators/gaussian/list.ts - array glue for the registry
drop: message-passing/operators/lifts/list.ts - array glue for the registry
drop: message-passing/operators/likelihoods/list.ts - array glue for the registry
drop: message-passing/operators/links/list.ts - array glue for the registry
drop: message-passing/operators/scales/list.ts - array glue for the registry
drop: sampling/_linear.ts - row-major Float64Array matrices with Cholesky: vanishes with the shared matrix types of base/array
drop: pgm/_dense.ts - number[][] conveniences over linalg; vanish with the shared matrix types
drop: pgm/_descent.ts - a private copy of the minimizer loop (redundancy X17); use math/optimise
```

### (h) Merges by owner module (files merged into one Rust module)

```
  8  family/variational/method.rs
  5  family/mcmc/driver/driver.rs
  5  family/message/algorithm/bp.rs
  5  contract/approx/registry/guides.rs
  3  family/mcmc/gibbs/blocked.rs
  3  family/population/importance/importance.rs
  3  family/population/smc/tempered.rs
  3  family/population/filter/particle_filter.rs
  3  family/message/composite/grid.rs
  3  family/message/algorithm/ep.rs
  3  family/message/algorithm/vmp.rs
  3  family/variational/family/svgd.rs
  3  family/variational/estimator/relaxed.rs
  3  family/variational/registry/estimators.rs
  3  family/mcmc/adapt/adaptation.rs
```

### (i) Risks and things I could not verify

- Nothing was run. Placement comes from the inventory's first sentences and from reading the top and the exports of a few dozen source files (chains, importance, smc, evidence, gibbs, metropolis, handlers, primitives, the pgm files, the engine contracts). The 16 EP atom files and most of `probprog/model/factor-graph/_mappings` were placed from their summaries only.
- Several large single files are mapped as one module and will split when ported: `ep/_atoms/gates.ts` (1,829 lines), `likelihoods.ts` (1,811), `covariance.ts` (1,176), `models/bayesian-gam.ts` (1,142), `variational/engines/svi.ts` (987).
- The split of `sampling/chains.ts` over four modules and of `probprog/density.ts` over four is by reading their exports; the pieces interleave in the source.
- The dependency counts are within about six crates except `variational` (seven, plus diagnostics for the loop monitor), `mcmc` (seven) and `validation` (it sees every engine through the registry).
- `model/eval/generating.rs` (`probprog/truth.ts`) depends on the truth records of `workbench/data`, which the workbench agent marked layer LOW (built before infer). If that layering is not accepted, the file moves to `workbench/data`.
- Cross-tier paths were aligned on 2026-11-14 with `toc/base-math.md` and `map/_hints-for-other-agents.tsv` (natural families, `quad/tilted`, `small/chol.rs`, `rand/resample.rs`, `rand/integrate.rs`, `structure/combinatorial/order.rs`, `stats/describe/association/acf.rs`). Conjugate updates in `exact/conjugate.rs`, the `collapse` transform and the model analysis read the one table of `natural/conjugate.rs`.
