# Skeleton for the complete TOC (instructions to the agents who fill it in)

Written 2026-11-14. The owner's complaints about the first `TOC.md`: it was incomplete (crates like `special`, `roots`,
`interp`, `geometry`, `graph` were one line with no contents); too many directories sat side by side in one folder; things
were missing (the natural parameterisation of distributions, model selection, metrics, cross-validation, grid search); and
the shape had been inherited from the old TypeScript folders. This file fixes the **shape rules** and the **top levels**. You
fill in everything below them, down to individual modules, from the real contents of the TypeScript library.

## Hard rules for the tree

1. **Completeness is checked by a script.** Every TypeScript source file in your domains (listed in
   `inventory/<domain>.tsv`: path, line count, first sentence of its opening comment) must appear exactly once in your
   mapping file (`map/<domain>.tsv`, format below). Nothing may be silently dropped.
2. **No empty or thin directories.** A crate lists its real modules (Rust files, with a purpose in one line), grouped into
   module folders when it has more than about eight. A crate with fewer than three modules must be merged into a neighbour
   unless you justify it in one line.
3. **No wide directories.** No directory has more than about ten entries; split by capability. Depth: tier / group / crate /
   module folder / file.
4. **Name by what a thing is** (not by the old domain). The old folder names are inputs, not constraints. Where the old
   structure was by application (a folder per method family) and the capability is shared, the tree is by capability, and the
   application becomes a configuration or a small module.
5. **One owner per capability**, with the redundancy audit's ownership table (`review-redundancy.md` section 4 and section 5)
   as the rule. Where several TypeScript files do the same thing, they map to the **same** Rust module with action
   `merge-into-owner`; say in the module's line how many files merged.
6. **No cycles; lower tiers never depend on higher ones.** Each crate states `depends on:` (crates only, no more than about
   six). Order of tiers: `base`, `math`, `infer`, `methods`, `workbench`, `surface`. Inside a tier, order is the order the
   groups are listed here. In particular: numerics do not depend on `run` (the tape); iterative numerics are `Stepper`s
   (`PLAN-core-design.md` section 3.3).
7. **Mark new things `NEW`** (not in the TypeScript, but required by the plan) and **host-side** things (stay in TypeScript:
   drawing, React, site). Mark things proposed for **drop** with the reason (unused, abandoned duplicate, dead abstraction).
8. **Tests, goldens and docs are part of the structure.** For each crate give the law suites that apply (see the plan:
   `primitive_laws!`, `distribution_laws!`, `algorithm_laws!`, `estimator_laws!`, `solver_matrix`, `family_laws!`), and the
   golden paths that exercise it (the 12 in `PLAN-core-design.md` section 8.2).
9. **Do not invent a structure to hide a problem.** If a domain does not fit, say so in the notes section and propose what
   would.

## Output you must write (and nothing else; no repository file is edited, nothing is committed)

All under `/Users/nialltwomey/workspace/whitebox-js/.scratch/side-quests/rust-core/`:
- `toc/<tier>.md`: the complete tree of your tier, as indented code blocks (one block per group), each line
  `name/  one-line purpose` for a folder and `name.rs  one-line purpose  [N ts files]` for a module. Before each crate's
  block: two or three sentences of scope, `depends on:`, `replaces:` (TypeScript domains and folders), `laws:`, `golden
  paths:`. After the tier: a **Notes** section with (a) TypeScript files that did not fit and what you propose, (b)
  capabilities missing from the TypeScript that the plan needs (marked NEW in the tree), (c) duplicates merged, (d) questions
  for the owner.
- `map/<domain>.tsv`: one line per TypeScript source file of the domain, tab separated:
  `ts_path<TAB>rust_module<TAB>action<TAB>note`. `ts_path` exactly as in the inventory. `rust_module` is
  `tier/group/crate/path/file.rs`. `action` is one of `port`, `merge-into-owner`, `split` (list the pieces separated by `;`
  in `rust_module`), `new-shape` (the idea is kept but redesigned), `drop` (with the reason in `note`), `host-side`.

## The top levels (fixed; fill in below)

### Tier `base/`: what everything stands on

| group         | crates (a starting list; split, merge or add as the contents demand)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | TypeScript sources                                                         |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `foundation/` | `base` (errors, status and outcome, tolerances, estimate and interval, constants, checks, ids, json); `contracts` (the records that cross hosts: exposition, scene and structure descriptions, results, dataset and truth records); `params` (parameter containers, constraint transforms, hyperparameter spaces and option tables); `step` (the `Stepper` trait, workspace, executor, budget, cancellation); `run` (tape, observation schema and policy, sessions, checkpoints, resume and fork, serialisation, instrumentation, replay, law tests) | `base`, `context`, `space`, `trace`, records from `exposition` and `scene` |
| `array/`      | `tensor` (dtypes, shapes, storage, views, elementwise, reductions, gather and scatter, sort and search, casting, complex, formatting); `small` (NEW: const-generic stack vectors and matrices); `vmath` (NEW: deterministic vector math and the SIMD abstraction)                                                                                                                                                                                                                                                                                    | `tensor`                                                                   |
| `numerics/`   | `special`, `linalg` (dense, structured, factorisations, solves, matrix functions), `sparse`, `quad` (rules, adaptive, tilted-moment integrator, grids, cubature), `roots`, `transform` (FFT, convolution, windows), `interp` (interpolation, splines, bases, polynomials, approximation), `geometry` (distances, hulls, spatial indexes, curves and surfaces), `ode` (ODE and PDE steppers), `discrete` (number theory, combinatorics, finite fields)                                                                                                | `numerics`, `distances`, `foundations`, `dynamics/ode`, `dynamics/pde`     |
| `diff/`       | `ad` (values and tapes, primitives and rules, forward, reverse, higher order, jets, vmap, checkpoint, custom and implicit rules, finite-difference checks)                                                                                                                                                                                                                                                                                                                                                                                           | `autodiff`                                                                 |
| `random/`     | `rand` (keys, Philox, uniform, samplers, permutations, sequences, hashing)                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | `random`                                                                   |

### Tier `math/`: the mathematics of inference and optimisation

| group          | crates                                                                                                                                                                                                                                                                                                                                                                                                                                          | TypeScript sources                                                                       |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `prob/`        | `dist` (families, composition, bijectors, **`natural/`: the natural parameterisation of every exponential-family distribution, conversions to and from mean parameters, log partition and its derivatives, product, quotient and power of members, projections, structured Gaussian forms, conjugacy; EP, VMP, natural-gradient VI and conjugate updates must define nothing bespoke of their own**), plus whatever splitting the contents need | `dists`, the family algebra in `message-passing/core`, conjugacy in `probprog` and `pgm` |
| `stats/`       | `stats` (descriptive, quantiles, density estimation, resampling, tests, effect sizes, smoothing)                                                                                                                                                                                                                                                                                                                                                | `stats`                                                                                  |
| `information/` | information measures, coding and compression, sketches and hashing structures                                                                                                                                                                                                                                                                                                                                                                   | `information`, `sketches`                                                                |
| `optimise/`    | problem capabilities and solver negotiation; line search; smooth solvers (gradient, CG, BFGS, L-BFGS, Newton-type); composite and L1 (OWL-QN, proximal, ADMM); constrained (QP, LP, conic, SMO and dual coordinate descent); stochastic first-order methods and schedules; global and derivative-free; multi-objective; discrete (assignment, integer, flow); the solver matrix                                                                 | `optim`                                                                                  |
| `graph/`       | `structure` (graph types and algorithms, heaps, union-find, flow, matching, cliques, orderings, decompositions); (**withdrawn**: no master propagation engine; see `CORE-v2.md`. Helpers shared by exact graph algorithms go in `structure`)                                                                                                                                                                                                    | `graph`, parts of `autodiff`, `message-passing/engine`, `pgm/inference`                  |

### Tier `infer/`: probabilistic inference (one structure for every method)

Follow `review-inference-interface.md` section E as the starting tree, and `PLAN-core-design.md` sections 18 and 19.
Crates to expect: `core` (method trait, run, status, work, requirements), `model` (spec, bind, analysis, views),
`density`, `posterior`, `evidence`, `diagnostics`, `mcmc`, `message` (EP, VMP, BP, schedules, operators), `variational`,
`point` (Laplace, MAP, Pathfinder, EM), `population` (SMC, ABC, importance, nested), `exact`, `planner`, `models` (the standard
programs, atoms and example models), `validation` (reference grids, campaigns), `pgm` (graphical-model structure, learning,
causal discovery). Operators of message passing use `math/prob/dist/natural`.
TypeScript sources: `probprog`, `message-passing`, `sampling`, `pgm`.

### Tier `methods/`: named methods and application areas

| group         | contents                                                                                                                                                                                                                                                                                                                                                                | TypeScript sources                                                                                                                                                                                                 |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `learn/`      | `estimator` (the sklearn-style traits, pipelines, `estimator_laws!`); linear and generalised linear models; GAMs; kernel methods, SVMs and Gaussian processes; trees, forests, boosting, rules and pattern mining; clustering, mixtures, decompositions, manifold methods, covariance estimation, anomaly detection; survival; structured prediction (CRFs); embeddings | `learn`, `linear`, `gam`, `kernels`, `kernel-methods`, `svm`, `gp`, `trees`, `ensembles`, `rules`, `patterns`, `cluster`, `mixture`, `decomposition`, `manifold`, `covariance`, `anomaly`, `survival`, `embedding` |
| `nn/`         | layers, modules, training, decoding, additive and functional networks, KANs, variational networks, neural fields                                                                                                                                                                                                                                                        | `nn`, `fields`                                                                                                                                                                                                     |
| `time/`       | signal processing, time series, filtering and state space, control and systems, dynamical systems, stochastic processes                                                                                                                                                                                                                                                 | `signal`, `timeseries`, `dynamics` (except `ode`, `pde`), `stochastic`, `systems`                                                                                                                                  |
| `decide/`     | environments and worlds, reinforcement learning, agents, games, search and planning, problem instances                                                                                                                                                                                                                                                                  | `rl`, `agents`, `environments`, `worlds`, `games`, `search`, `problems`                                                                                                                                            |
| `reason/`     | logic, constraint solving, symbolic algebra                                                                                                                                                                                                                                                                                                                             | `logic`, `symbolic`                                                                                                                                                                                                |
| `perception/` | text, vision, graphics                                                                                                                                                                                                                                                                                                                                                  | `text`, `vision`, `graphics`                                                                                                                                                                                       |

### Tier `workbench/`: the way methods are evaluated, selected and fed

| group       | contents (the owner asked for these specifically: "metrics, grid search, cross validation, and all of that stuff nicely set up so that we're able to do lots of complicated things in a native way")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | TypeScript sources                                                                                         |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `evaluate/` | `split` (K-fold, stratified, group, time-series, shuffle, leave-one-out, blocked and spatial, nested); `metrics` (by the sixteen evaluation categories); `loss` (losses used in training); `score` (scorer registry, multi-metric scoring); `validate` (cross-validate, cross-val-predict, learning and validation curves, permutation tests, nested cross-validation, bootstrap estimates; parallel by default, deterministic by key, fits recorded on the tape); `tune` (grid, random, Sobol and Bayesian search, TPE, Hyperband and successive halving, population-based training; studies, trials, samplers, pruners; works for estimators, networks, agents, programs and plain functions); `calibrate` (calibration, threshold selection); `fairness`; `explain`; `causal` | `metrics`, `losses`, `tune`, `fairness`, `explain`, `causal`, `learn/model-selection`, splitters in `data` |
| `data/`     | `schema` (typed data, modifiers), `dataset` (generators with truth, the registry with tags), `generate` (the generator families), `prepare` (preprocessing pipelines)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | `data`, `datasets`                                                                                         |

### Tier `surface/`

`registry` (the table of everything exported, with knob metadata), `bindings` (Python and WebAssembly shims, generated). New;
give it a short tree only.

## The domains each agent owns (every one of the 68 appears once)

- **Agent base-math** (tier `base/` and tier `math/`): `base`, `context`, `space`, `trace`, `exposition`, `scene`, `tensor`,
  `numerics`, `distances`, `foundations`, `autodiff`, `random`, `dists`, `stats`, `information`, `sketches`, `optim`, `graph`.
- **Agent infer** (tier `infer/`): `probprog`, `message-passing`, `sampling`, `pgm`.
- **Agent methods** (tier `methods/`, all groups except `decide/`, `reason/`, `perception/`): `learn`, `linear`, `gam`,
  `kernels`, `kernel-methods`, `svm`, `gp`, `trees`, `ensembles`, `rules`, `patterns`, `cluster`, `mixture`, `decomposition`,
  `manifold`, `covariance`, `anomaly`, `survival`, `embedding`, `nn`, `fields`, `signal`, `timeseries`, `dynamics`,
  `stochastic`, `systems`.
- **Agent workbench-decide** (tiers `workbench/` and `surface/`, plus the groups `decide/`, `reason/`, `perception/` of
  `methods/`): `metrics`, `losses`, `tune`, `fairness`, `explain`, `causal`, `data`, `datasets`, `rl`, `agents`,
  `environments`, `worlds`, `games`, `search`, `problems`, `logic`, `symbolic`, `text`, `vision`, `graphics`.
