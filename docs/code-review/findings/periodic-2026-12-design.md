# Periodic engine review, December 2026: pass 1b, design

Branch `main` at `d298feb0c`, local only. Read, measured and probed; nothing in the repository was changed. Probes and
their outputs are in `/private/tmp/claude-501/s/270216840478/scratchpad/review/probes/`, notes in
`design-notes.md` beside this file. Paths are relative to `packages/engine/src/lib` unless they start with `packages/`
or `docs/`. Counts come from `rg` over non-test sources unless a probe is named. Pass 1 is
`docs/code-review/findings/periodic-2026-12-pass1.md` (F1 to F17). The November review (`docs/code-review/synthesis.md`)
is not repeated: its failure convention, NaN rule, single stepper and option-table builder are taken as settled.

## 1. Summary

**Randomness has no owner.** A session hands an algorithm three keys: the key `make` builds with, the key `init`
draws from, and `ctx.key` for each step. Nothing in the types says which is for what. Algorithm factories also take
`options.key` and close over it. A missing key is resolved by four different rules: `?? makeKey(0)` (181 places),
`resolveKey` and its alias `keyFor` (105), the agent base's own `options.seed ?? 0`, and the `nn` module counter on
the default context. Pass 1's fork, seed and run-id defects (F1, F2, F7, F8, F9) all come from this. The fix is one
rule, stated and checked: a step draws only from `ctx.key`; a construction key is only for what `make` builds; a
missing key is resolved once, at the public edge.

**Resumability is optional and fails late.** `serialise` is an optional member of `Algorithm`. Without it a session
keeps no checkpoints and `stateAt`, `fork` and `probe` throw at use (F3). Yet 448 of the 594 `serialise`
implementations are `(s) => stateToJson(s)` written out by hand, and the checkpoint code already copies states
generically. A probe shows that the generic codec as a default makes seek and fork exact for the two estimators that
fail today. Resumability should be the default, and a state the codec refuses should fail when the session opens.

**Two recording systems live side by side.** The older one is `Tracer`, `TracePolicy` and a `parent` run. The newer
one is the log contract: methods, sessions, `logs` subscriptions and channel tables. `FitOptions` carries both. The
session bases honour only the newer one: a `tracer` or `parent` given to `kMeans`, `svc`, `mlpClassifier` or `pca`
gets nothing. `linearModel` honours only the older one: its tracer gets 35 events and its `fitted.run` is empty. Runs are
opened by hand in about 20 places outside `trace`, two of them in `learn/bases/_observed.ts`; one of those two writes
channels without the channel writer (F4).

**What a model reports is declared three times.** A solver quantity such as the SVM's duality gap is declared in the
algorithm's `schema`, again as a contract path (`solver/gap`, derived by the iterative base), and again as a typed
channel in an interface and a table (`svm/channels.ts:61` and `:77`). The 23 `channels.ts` files hold 7,465 lines.
The direction (`'lower'`) is in the table and not in the schema. Three declarations can disagree, and adding a
quantity touches three places.

**The estimator contract lives inside the largest model domain.** `learn` is the protocol (`estimator.ts`, the bases)
and also 145 of the 466 indexed estimators, with neural networks among them. It imports 25 domains and 26 import it.
193 files import its barrel, so importing `kMeans` loads 1,526 files and 525,000 lines, `nn` and `environments`
included. For a library meant to run in a browser tab, every estimator carries half the engine.

**Estimators do not all honour the same contract.** About 159 estimator definitions are made on bases with no
`method` or `session`: 75 on the observable direct bases (models such as `linearModel`, `isomap`, `lle`,
`adaptiveLasso`, `rocket`, the recommenders) and 84 on `defineEstimator` (mostly preprocessing, model selection and
wrappers). They cannot be stepped, sought or forked. `linearModel`, the model that
carries the principle "a model is an objective, the solver is a slot", is one of them. On the direct base, convergence
is in `params`: the fit tape always ends `completed` (`linearModel` with two iterations says `converged: false` in
`params` and `completed` on the tape). Closed-form fits end `converged` in some bases and `completed` in others.
Cluster labels are `int32` from `dbscan` and `float64` from `kMeans`.

**The conformance suite checks declarations, not promises.** 1,782 cases run rules R0 to R10, which check that a run
declares what it emits, names its quantities and ends with a reason. No rule checks what a session promises: the same
seed gives the same tape, `stateAt(k)` equals a run advanced to `k`, a fork with a new seed draws anew. Exemptions are
listed per case even when the cause is a base: ten trainer estimators share the same three exemptions.

**The library has grown far beyond what uses it.** About 1,013,000 lines in 69 domains. Of the 465 indexed estimators,
29 are used by the site, the proofs of concept, the examples or render; of the 770 indexed algorithms, 8. Each design
fix above has to be applied to every estimator: 594 `serialise` functions, 7,465 lines of channel tables, 181 key
fallbacks. The cost of the fixes grows with every estimator added before them.

## 2. The architecture as it is

### 2.1 The map

```mermaid
flowchart TB
  subgraph core["core (no model code)"]
    base["base: OmaiError, Json, registry"]
    random["random: Key, foldIn (Philox)"]
    context["context: Context, resolveKey, default context"]
    space["space: Space, union, optionTable"]
    tensor["tensor + autodiff: primitives, grad"]
  end
  subgraph trace["trace"]
    alg["Algorithm: init, step, done, observe, serialise..."]
    stepper["stepper: runAlgorithm, iterate, runFor"]
    policy["TracePolicy + Tracer (older)"]
    contract["Contract + Subscription (log contract)"]
    method["Method: config, make(config, key), contract"]
    session["Session: advance, stateAt, fork, probe, zoom"]
    channels["ChannelTable: typed channels, channelWriter"]
    obs["observables.ts: rules R0-R10"]
  end
  subgraph learn["learn (contract + 145 estimators)"]
    est["Estimator, Fitted, FitOptions"]
    iterB["iterative + observable"]
    trainB["defineTrainer + observableTrainer"]
    directB["observableEstimator / Explained / Composite"]
    definedB["defineEstimator (nothing to observe)"]
    agentB["defineAgentMethod"]
    sweepB["sweep, race"]
    stepped["stepped: sessions for one-call fits"]
  end
  optim["optim: SmoothProblem, smoothSolvers, familySolvers"]
  modes["trace/modes.ts: ModeSpec.make(problem, knobs, key)"]
  domains["linear, trees, svm, cluster, ... (estimators)"]
  datasets["datasets: generators with truth, datasetRegistry"]
  expo["exposition: 67 record kinds"]
  testing["src/testing: 51 case tables + 51 exemption files"]

  alg --> stepper
  stepper --> policy
  method --> alg
  session --> method
  session --> contract
  contract --> policy
  channels --> contract
  iterB --> session
  trainB --> session
  agentB --> session
  sweepB --> session
  stepped --> iterB
  directB -->|"fitTape, queries: runs opened by hand"| policy
  optim --> modes
  modes --> alg
  domains --> iterB
  domains --> directB
  domains --> definedB
  domains --> optim
  est --> expo
  testing --> obs
  obs --> session
  context --> random
  context --> trace
```

Read it from the bottom of the stack up. An `Algorithm` is a state machine. The stepper runs it and records what a
`TracePolicy` asks for. A `Method` says how to build an algorithm from a configuration and a key, and what paths its
tape can hold. A `Session` runs a method and gives the verbs over its tape. The estimator bases in `learn` wrap a
particular (the model's own part) into an `Estimator` whose `fit` is a session run to the end. The direct bases do not
make a session: they open a run of their own for what the fit reports.

### 2.2 Each abstraction, what it is for and what it owns

| abstraction                                       | where                                            | for                                                                  | owns                                                                   | does not own                                                                       |
| ------------------------------------------------- | ------------------------------------------------ | -------------------------------------------------------------------- | ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `Key`, `foldIn`                                   | `random/key.ts`                                  | immutable, derivable randomness                                      | the stream of numbers                                                  | which key a piece of code should use                                               |
| `Context`, `resolveKey`                           | `context/`                                       | name-derived keys; the global seed                                   | the default context (on `globalThis`)                                  | the 181 places that fall back to `key(0)` instead                                  |
| `Algorithm<S, K>`                                 | `trace/algorithm.ts:192`                         | one protocol for every iterative method                              | its state and its step                                                 | whether it can be checkpointed (optional `serialise`)                              |
| stepper (`runAlgorithm`, `iterate`, `runFor`)     | `trace/algorithm.ts`                             | one loop                                                             | step keys (`foldIn(foldIn(root, 1), t)`), end status, checkpoint order | keys an algorithm captured itself                                                  |
| `TracePolicy`, `Tracer`, `RunHandle`              | `trace/policy.ts`, `tracer.ts`                   | the older recording vocabulary: channels, frequency, detail, budgets | the events of a run                                                    | typed paths, subscriptions                                                         |
| `Contract`, `Subscription`, `resolve`             | `trace/contract.ts`                              | the log contract: paths, sources, schedules                          | the compile from a subscription to a policy                            | the declaration of the quantities themselves (that is in the schema and the table) |
| `Method<S, C, K>`                                 | `trace/session.ts:53`                            | how to build a run and what can be known about it                    | `make(config, key)`, the contract, defaults                            | the step keys                                                                      |
| `Session<S, C, K>`                                | `trace/session.ts:302`                           | advance, seek, fork, probe, zoom                                     | the root key, the `built` key, checkpoints, the tape                   | the algorithm's own keys; resumability of algorithms without `serialise`           |
| `ChannelTable<V>`, `channelWriter`, `readChannel` | `trace/shapes.ts`, `channels.ts`                 | typed channels                                                       | the value type of each channel                                         | the schema (declared separately)                                                   |
| `checkObservables`, `observableRules`             | `trace/observables.ts`                           | conformance of declarations                                          | rules R0 to R10                                                        | repeatability, seek and fork                                                       |
| `Estimator`, `Fitted`, `FitOptions`               | `learn/estimator.ts:148`                         | the scikit-learn surface                                             | name, kind, hyper, `fit`, `revive`, `with`, channels                   | which verbs exist (all optional)                                                   |
| iterative + observable bases                      | `learn/bases/_iterative.ts`, `observable.ts`     | an estimator whose fit is a library `Algorithm` run as a session     | the loop, `solver/...` paths, `model/params`, kind probes, restarts    | the algorithm's keys                                                               |
| trainer base                                      | `learn/bases/_define-trainer.ts`                 | minibatch training of one `nn` module                                | plan, layers, curves, validation                                       | the minibatch keys (they come from `built`, F1)                                    |
| direct bases                                      | `learn/bases/observable-direct.ts`, `defined.ts` | estimators fitted in one call                                        | a fit tape opened by hand (`_observed.ts:158`)                         | a session, a convergence status on the tape                                        |
| agent base                                        | `learn/bases/agent.ts`                           | an RL agent learning in an environment, as a session                 | env, agent, schedule, maps                                             | the default context (it ignores it)                                                |
| sweep, race                                       | `learn/bases/sweep.ts`                           | studies over knobs, slots in lockstep                                | trial keys (paired or fresh)                                           |                                                                                    |
| stepped                                           | `learn/stepped.ts`                               | a session for a one-call fit that iterates                           |                                                                        | used by 2 files                                                                    |
| `Space`, `union`, `optionTable`                   | `space/`                                         | hyperparameters, knobs, controls                                     | configuration validity                                                 |                                                                                    |
| `ModeSpec`, `modes`                               | `trace/modes.ts`                                 | a slot whose options build algorithms                                | `make(problem, knobs, key)`                                            | the step keys of what it makes                                                     |
| `SmoothProblem`, `smoothSolvers`, `familySolvers` | `optim/solvers.ts`, `optim/slot.ts`              | "a model is an objective, the solver is a slot"                      | 26 solver tables                                                       |                                                                                    |
| datasets with truth                               | `datasets/catalogue.ts`                          | generators that carry the answer                                     | 238 registered entries                                                 |                                                                                    |
| exposition records                                | `exposition/record.ts`                           | typed records a fit returns                                          | 67 kinds, a closed union                                               | the per-step history (that is on the tape)                                         |

### 2.3 Where two abstractions do the same job

| job                              | first                                                     | second (and more)                                                                                                                                                                                  | evidence                                                                                                          |
| -------------------------------- | --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| choose what a run records        | `TracePolicy` + `tracer` + `parent`                       | `Subscription` (`logs`) + `inner`; and `withObservables` choices; and `explain`                                                                                                                    | `FitOptions` has `tracer`, `policy`, `parent`, `explain`, `logs` (`learn/estimator.ts:44-61`); probe `fit-tracer` |
| open and record a run            | `session` (`trace/session.ts:457`)                        | `runAlgorithm`; `fitTape` and `queries` (`_observed.ts:133`, `:181`); `observedRun`; `traceFit`; about 20 hand calls to `startRun` (`timeseries/smoothing.ts:132` even defines its own `startRun`) | `rg startRun\(`                                                                                                   |
| write a channel                  | `channelWriter` (fit)                                     | `ctx.log(channel, logged(type, value))` (`queries`)                                                                                                                                                | `_observed.ts:143` against `:192`; F4                                                                             |
| declare a quantity               | `Algorithm.schema`                                        | contract source; `ChannelTable` interface and table                                                                                                                                                | `svm/_dual.ts:328`, `svm/channels.ts:61,77`                                                                       |
| resolve a missing key            | `resolveKey` / `keyFor` (105 calls)                       | `?? makeKey(0)` (181); `options.key ?? makeKey(options.seed ?? 0)` (agent base); `initKey` counter (`nn/module/module.ts:78`)                                                                      | section 4.1                                                                                                       |
| keep a state for later           | `serialise`/`deserialise`                                 | `snapshot`; `persistent` (0 users in `lib`); `copyState`                                                                                                                                           | `trace/algorithm.ts:233-248`, `_capture.ts`                                                                       |
| a fitted model's convergence     | the tape's `end` event (session bases)                    | `params.converged`, `params.reason` (direct bases)                                                                                                                                                 | probe `consistency3`                                                                                              |
| a solver table of a model family | `familySolvers(own, toSmooth)` spreads every generic mode | `modes({...})` listing them by hand (`glmSolvers`, `optim/glm.ts:533`)                                                                                                                             | a new generic solver reaches the first, not the second                                                            |
| a session with extra verbs       | `Session`                                                 | `extendSession` (`learn/bases/_session.ts`): a decorator, not a second session; fine                                                                                                               |                                                                                                                   |
| say what does not apply          | `skip` in a case, with a reason (615)                     | generated exemptions per rule (116 entries) and metadata floors (1,869)                                                                                                                            | `src/testing`                                                                                                     |
| a registry                       | `registry()` in `base/registry.ts`                        | `modelRegistry`, hand tables in `datasets/catalogue.ts` and `environments`                                                                                                                         | each new dataset or environment edits one central file                                                            |

## 3. What works well and should be kept

- **The Algorithm protocol and the one stepper.** 1,324 typed `Algorithm<` declarations in 699 files. One stepper owns
  step keys, end status and checkpoint order (`trace/algorithm.ts:1-11`). The November fix of three drivers holds.
- **Sessions, where an algorithm serialises.** Pass 1 found same-seed tapes identical for every case in 59 case
  tables (except the keyless-module ones), `seek(k)` equal to a run advanced to `k`, and same-seed forks equal to the
  straight run. The design is right; the gaps are at its edges.
- **Keys.** Immutable Philox keys, `foldIn` with domain tags, and the key tags written once in `trace/_keys.ts`. Where
  code draws per step from `ctx.key` (the stochastic optimiser, `optim/stochastic.ts:192`; the samplers; the
  diffusion trainer), forks branch correctly.
- **The solver slot.** `smoothSolvers` is used in 68 files; `familySolvers` (`optim/slot.ts:87`) spreads every generic
  mode into the family tables built with it (19 calls in 16 files), so a new generic solver is one entry in one table. This is open/closed done right.
- **Typed paths and typed channels.** `defineContract`, `PathsOf`, `valueTypes` with named dimensions. A wrong path or
  channel name fails to compile.
- **One error type.** `OmaiError` is thrown about 7,200 times with a code; plain `Error` 19 times. In the sample of 22
  estimators, every one refuses a predict on the wrong number of columns with code `shape`.
- **Scikit-learn names.** `maxIter`, `tol`, `nComponents`, `nClusters`, `nEstimators` across the sample.
- **Repeatability of a fit.** All 22 sampled estimators give the same predictions for the same key, and those that use
  randomness change with the key (probe `consistency`).
- **No domain cycles**, checked by `make layers`; four written exceptions and five allowed file cycles, each with a reason.
- **Generators carry their truth** and register (238 entries).

## 4. Design issues, ranked

### 4.1 Randomness has no owner

**The issue.** A run has one root key, but the code that draws can reach three keys and an optional fourth.

```ts
// trace/session.ts:399-400: the session derives the key make() is given
const root: Key = options.key ?? makeKey(options.seed ?? 0)
return openSession(method, options, root, foldIn(root, keyTags.make))
```

```ts
// trace/session.ts:645-646: a fork on a new seed changes root and keeps built
branch === undefined ? root : makeKey(branch),
built,
```

Every `make` gets `built`, and the bases pass it on to the particular, which may keep it for its steps:

```ts
// learn/bases/iterative.ts:84
algorithm(data: LearnData, hyper: H, key: Key): Algorithm<S, K>
```

```ts
// learn/bases/_define-trainer.ts:206: the trainer bakes the minibatch key from built
key: foldIn(key, 1),
```

```ts
// nn/training/fit.ts:602-603: every shuffle comes from that key, not from ctx.key
const base = options.key ?? makeKey(0)
const shuffleKey = foldIn(base, 0)
```

The slot table does the same: `ModeSpec.make(problem, knobs, key)` (`trace/modes.ts`). And algorithm factories take
their own:

```ts
// dynamics/filtering/particle.ts:310
const root = options.key ?? makeKey(0)
```

A missing key is resolved by four rules:

```ts
// context/resolve.ts:35-37: rule 1, the documented one
export function resolveKey(options: ContextOptions, name: string): Key {
  return options.key ?? (options.ctx ?? defaultContext()).key(name)
}
```

```ts
// rule 2, in 134 files
const root = options.key ?? makeKey(0)
```

```ts
// learn/bases/agent.ts:407: rule 3, the agent base ignores the default context
const root = options.key ?? makeKey(options.seed ?? 0)
```

```ts
// nn/module/module.ts:78-84 (initKey): rule 4, a counter on the default context
const ctx = defaultContext()
const n = counters.get(ctx) ?? 0
counters.set(ctx, n + 1)
return ctx.key('nn', kind, n)
```

`docs/structure.md` 3.2 says the default context is read only by convenience layers and "core functions never read
it" (also `context/default.ts:8-9`). Rule 4 reads it inside `lib`, and `resolveKey` is called from every base's
`fit`. The document does not state the rule that matters most: that a step draws from `ctx.key`.

**Evidence, counted.** 452 `key?: Key` options in 295 files. 181 `?? makeKey(0)` in 134 files. `resolveKey` 23 calls
plus `keyFor` (an alias, `learn/_shared.ts:63`) 82. 64 files export an `...Algorithm` and default a key to `key(0)`;
37 of them never read `ctx.key` (for example `dynamics/filtering/particle.ts`, `nonlinear.ts`, `survival/cox.ts`,
`gam/outer.ts`, `anomaly/half-space-trees.ts`, `nn/training/truncated-bptt.ts`). Some of the 37 draw only at
`init`, which is correct; the rest are F2's class. `Session.seed` is a `number` (`trace/session.ts:310`), so a run
whose root is not `key(n)` still says seed 0. The name `ctx.key` means a function on a `Context` and a `Key` value
on a `StepContext`.

**Consequences.** It explains F1 (trainer forks ignore the seed), F2 (filters ignore the run key), F7 (an inner
`fastIca.fit` with no key reads the global seed), F8 (module initialisation reads a process counter) and F9 (run ids
say seed 0). It makes the next one likely: any new algorithm that takes `options.key` and folds a step counter into
it is silently not forkable, and nothing fails.

**Options.**
1. Fix each case and add a lint rule. Cheap; the rule is hard to write (a key captured in a closure and used in
   `step`).
2. Give keys roles in the types: `make` gets a `BuildKey`, a step gets a `StepKey`, and samplers accept either. An
   algorithm factory then cannot take a step key at construction. Strong, but every sampler signature changes.
3. One written rule, enforced by a conformance check rather than by types. (a) A step draws only from `ctx.key`.
   (b) A construction key is for what `make` builds (data, initial parameters, a network's weights) and is never kept
   for steps. (c) Inside `lib`, a key option of an algorithm factory is required; a missing key is resolved once, by
   `resolveKey`, at the public edge (`fit`, `session`, a top-level convenience function). (d) A run id names its key
   (`name:k<hex>`) when the root is not `key(n)`, and `seed` is `number | undefined`. (e) A conformance rule forks
   each case at `t` with a new seed and requires a different tape for cases that declare per-step randomness.

**Recommendation: option 3.** For: it states the rule the good code already follows (the stochastic optimiser, the
samplers), it makes F1, F2, F7 and F8 fail a test instead of a review, and it removes three of four fallback rules.
Against: requiring keys inside `lib` touches about 130 files, and the trainer change moves every pinned trainer
trajectory (the minibatch order changes). Size: medium to large; `fitAlgorithm` (F1) and the particle filters (F2)
first, then the 37 files, then the 181 fallbacks. It breaks pinned trainer and filter numbers and the run ids of keyed
sessions.

### 4.2 Resumability is optional and fails late

**The issue.** `serialise` is optional (`trace/algorithm.ts:233`). Without it no checkpoint is taken, and the session
finds out only when asked to go back.

```ts
// trace/algorithm.ts:408-409: the stepper checkpoints only algorithms that serialise
if (run.enabled && algorithm.serialise !== undefined && shouldRecord(run.policy, { kind: 'checkpoint' }, t)) {
  run.checkpoint(t, captureState(algorithm, state))
```

```ts
// trace/session.ts:595: and stateAt seeks whenever the session keeps a past
if (past && rec !== undefined) return seek(raw, rec.run(), t, { key: root })
```

Meanwhile `captureState` already copies the state generically and calls `serialise` only to encode the copy:

```ts
// trace/_capture.ts
return encode(copyState(state))
```

**Evidence.** 594 `serialise` implementations; 448 are `(s) => stateToJson(s)`. Of 591 `deserialise`, 422 are
`(j) => stateFromJson(j)`. About 244 of 680 files that define an algorithm have no `serialise`. `persistent` has no
user in `lib`. Probe `default-codec.mjs`: for `miniBatchKMeans` and `dirichletProcessMixture`, `stateAt(5)` throws
"seek: no checkpoint at or before step 5" today; with `serialise = stateToJson` added by the probe, `stateAt(5)` equals
a fresh run advanced to 5, and `fork(5)` advanced 7 steps equals the straight run at 12.

**Consequences.** F3, and 14 sessions in pass 1's sweep. `Algorithm` has 14 members, 10 of them optional, and four of
those (`serialise`, `deserialise`, `snapshot`, `persistent`) are about one job. Each new algorithm decides alone
whether it can be sought, and its tests pass either way.

**Options.** (1) Make a missing `serialise` a conformance failure (pass 1's fix). (2) Default `serialise` and
`deserialise` to the generic codec in the stepper and the session; check at session open that the codec accepts the
first state, and throw there with the algorithm's name when it does not and the algorithm gives no codec of its own;
drop `persistent`. (3) Both.

**Recommendation: option 2.** For: F3 becomes impossible for every state the codec accepts, about 870 lines of
boilerplate can go, and the failure moves from "seek, later" to "session, at once". Against: a state with hidden
mutable parts (a scratch buffer) would now be checkpointed by copy where it was not before; the copy already happens
for every algorithm that serialises, so the risk is known and `expectCheckpointsEqual` tests it. Size: small in
`trace` (the two checks above and a default); the deletion of boilerplate is mechanical and optional. It breaks
nothing that works today.

### 4.3 Two recording systems, and the bases pick differently

**The issue.** `FitOptions` offers both systems:

```ts
// learn/estimator.ts:44-61
readonly tracer?: Tracer
readonly policy?: TracePolicy
readonly parent?: RunHandle
readonly explain?: boolean
readonly logs?: Subscription
```

The iterative base passes `key`, `logs`, `mode`, `steps`, `past` and `inner` to the session and drops `tracer`,
`policy` and `parent` (`learn/bases/_iterative.ts:208-218`). `linearModel` goes the other way: it fits through
`traceFit` (`trace/instrument.ts:203`) and replays the solver's history onto the fit tape after the solve:

```ts
// linear/model.ts:678-683
traceFit('linear-model', options, (options) => {
  const onStep = glmStepWriter(report)
  const f = fitLinear(data, h, onStep === undefined ? options : { ...options, onStep }, 'linearModel')
  f.solution.history.forEach((value, t) => {
    report.at(t)('solver/objective', () => value)
  })
```

The direct base's fit tape always ends `completed`:

```ts
// learn/bases/_observed.ts:197
handle.end('completed', 1)
```

**Evidence.** Probe `fit-tracer.mjs`, `fit(data, { tracer, policy: policies.debug })` and `fit(data, { parent })`:

| estimator (base)               | events the tracer got | events under the parent | events in `fitted.run` |
| ------------------------------ | --------------------- | ----------------------- | ---------------------- |
| kMeans (iterative)             | 0                     | 1 (the parent's own)    | 2                      |
| svc (iterative)                | 0                     | 1                       | 2                      |
| mlpClassifier (trainer)        | 0                     | 1                       | 4                      |
| linearModel (direct)           | 35                    | 36                      | 0                      |
| pca (iterative)                | 0                     | 1                       | 2                      |
| gaussianNaiveBayes (iterative) | 0                     | 1                       | 2                      |

Probe `consistency3.mjs`: `linearModel({ family: 'binomial', maxIter: 2 })` with every fit channel on has
`params.converged = false` and a tape whose `end` is `completed`. Runs are opened by hand with `startRun` in about 20
places outside `trace` (`covariance/scatter.ts:164`, `tune/wrappers.ts:154`, `probprog/infer.ts:211`,
`sampling/chains.ts:488`, `learn/zero-shot.ts:174`, `learn/stepped.ts:198`, `_observed.ts:133` and `:181`, ...);
`timeseries/smoothing.ts:132` defines a local function named `startRun`. `policy:` appears 279 times in `lib`,
`logs:` 95 times; `parent:` is passed to a fit in 43 files (cross-validation, wrappers, tuning).

**Consequences.** F4 (the query tape is a second hand-made run and uses a second writer). A cross-validation that nests
folds by `parent` records nothing for the iterative, trainer and defined bases. A reader of a direct-base tape cannot
see whether the solver converged. "The tape is the source of truth" holds for session bases and not for the others.

**Options.** (1) Make the bases honour `tracer`/`policy`/`parent` (tee the session's recorder into them). (2) Retire
them from `FitOptions`: everything a fit records goes through `logs` and `inner`, nesting is a session's `inner`, and
the direct bases become one-step sessions whose `end` carries the solver's status. (3) Staged: first (1) for
`parent` only, so folds and trials nest again; then (2).

**Recommendation: option 3.** For: one recording system, the tape becomes the source of truth for every fit, and F4's
class (hand-made runs that skip the writer) has one place to live. Against: it is the largest change here; render reads
tapes, and pages built on `tracer` would change. Size: large; staged over `learn/bases`, `trace/instrument.ts` and
the 26 files that call `traceFit`. It breaks the tapes of direct-base fits (their `end` gains the solver's status) and
any caller that passes `tracer` to a direct fit.

### 4.4 What a model reports is declared three times

**The issue.** For the SVM, the gap is declared in the algorithm:

```ts
// svm/_dual.ts:328-330 (dualMetrics adds gap, dual, objective, violation)
schema: channels({
  metrics: {
    ...dualMetrics(smooth),
```

The iterative base turns each schema metric into a contract path `solver/<name>` (`learn/bases/_iterative.ts:104-112`).
Then the channel file declares it again, with a type and a direction the schema does not have:

```ts
// svm/channels.ts:61
readonly 'solver/gap': RealSteps
```

```ts
// svm/channels.ts:77
'solver/gap': real('the primal-dual gap, zero at the optimum', 'lower'),
```

The base reconciles the two by merging `declared` into the solver's source (`_iterative.ts:139-156`), with casts
(`as unknown as` 47 times in `trace` and `learn/bases`).

**Evidence.** 23 `channels.ts` files, 7,465 lines; about 940 lines of them restate `solver/...` channels (an interface
line and a table line each). Rule R2's `direction` part is exempted for 16 cases and `shape` for 25, mostly where the
table knows and the schema does not.

**Consequences.** Three places to keep in step for each quantity; a description or direction that differs between
schema and table; part of F4 (a channel's declared type and how it is written live apart). Adding an estimator touches
its source, its domain's `channels.ts`, the domain's case table and exemption file, the barrel, the agent index and
`docs/structure.md` (commits `b7f8e83c2`, `4dffec5a7`, `ae55c57ed`: 5 to 22 files each).

**Options.** (1) Leave it; the R1 rule catches missing emissions. (2) The channel table is the one declaration: an
algorithm declares a `ChannelTable` and its `schema` is derived from it (`channelSources` already turns a table into
contract sources). (3) The reverse: derive the typed table from the schema plus a type per entry.

**Recommendation: option 2.** For: one declaration with a type, a direction and a shape; the base no longer merges
sources; the `solver/...` lines in 16 channel files can go. Against: `TraceSchema` is what `runAlgorithm` writes into
the `run` event and render reads; changing where it comes from must keep that JSON the same. Size: large but
mechanical, domain by domain. It breaks nothing a user sees if the derived schema equals today's.

### 4.5 The estimator contract lives inside `learn`

**The issue.** `learn` is two things: the protocol (`estimator.ts`, `validation.ts`, the bases) and a model domain
(145 of 466 indexed estimators: MLP, VAE, KAN, neural ODE, graph networks, recommenders, semi-supervised and weak
supervision). Every estimator domain imports the protocol through the barrel:

```ts
// cluster/kmeans.ts:10-18
import {
  ...
} from '../learn/index.ts'
```

**Evidence.** Probe `domain-graph.mjs`: `learn` has fan-in 26 and fan-out 25 (it imports `nn` 40 times, `optim` 41,
`environments` once). 193 files import `learn/index.ts`. Probe `closure.mjs`, value imports only:

| start                       | files loaded | lines   | domains | includes `nn` |
| --------------------------- | ------------ | ------- | ------- | ------------- |
| `cluster/kmeans.ts`         | 1,526        | 525,033 | 35      | yes           |
| `svm/index.ts`              | 1,594        | 554,866 | 37      | yes           |
| `linear/index.ts`           | 1,566        | 543,668 | 35      | yes           |
| `learn/bases/observable.ts` | 841          | 268,303 | 21      | no            |
| `trace/index.ts`            | 109          | 31,358  | 5       | no            |

`learn/estimator.ts:15` imports `metrics` for the default `score`; the bases pull `exposition`, `data` and `dists`.

**Consequences.** A page that shows k-means in a browser tab loads half the engine. Each test file that imports an
estimator pays the same module graph (decision D-012 exists because of it). Private reach-ins follow the hub: 10 of the
39 cross-domain private imports go into `learn/_shared.ts` from `explain` (F13).

**Options.** (1) Import narrow paths (`learn/estimator.ts`, `learn/bases/observable.ts`) instead of the barrel. (2) Move
the protocol, the bases and `validation.ts` into a small domain of their own (an `estimator` domain below `nn`), and
keep the models in `learn`. (3) Also split `learn`'s models into domains by kind (`neural`, `semi-supervised`).

**Recommendation: option 2, then option 1 where the closure is still large.** For: the base of every estimator stops
depending on neural networks and environments; the trainer base moves to sit beside `nn`, the agent base beside
`agents`. Against: 193 import lines change and `docs/structure.md` section 4.33 is rewritten; the barrels are
generated, so the move is mostly mechanical. Size: medium. It breaks the import path `omai-engine/learn` for the moved
names unless `learn` re-exports them for a release.

### 4.6 Estimators do not all honour one contract

**The issue.** `Estimator` has 10 members and `Fitted` 14, all verbs optional (`learn/estimator.ts:67-104`). Beyond
that, what an estimator offers depends on its base, not on its kind.

**Evidence.** Base calls in `lib`: `observable` 228, `observableTrainer` 19, `observableEstimator` 59,
`observableExplained` 7, `observableComposite` 9, `defineEstimator` 84, agent 4. The direct bases and `defineEstimator` (about 159 definitions: 75
models and transformers on the observable direct bases, 84 preprocessing, model-selection and wrapper estimators on
`defineEstimator`) have no `method` or `session` unless they use `learn/stepped.ts` (2 files do). Section 5 shows the rest: end status for a
closed-form fit is `converged` (`kNeighboursClassifier`, `gaussianNaiveBayes`, `linearDiscriminant`, `kernelRidge`,
`ellipticEnvelope`) or `completed` (`pca`, `dbscan`, `localOutlierFactor`); labels are `int32` (`dbscan`) or
`float64` (`kMeans`, `agglomerativeClustering`, `gaussianMixture`); 10 of 22 are constants used through `.with`, 12
are factories called with hyperparameters; `quantileRegression` is a function `(data, options)`, not an estimator.
The interfaces are wide: `ObservableEstimator` has 11 type parameters, `TrainerParticular` 19 members,
`IterativeParticular` 15, `Session` 16, `SessionOptions` 13.

**Consequences.** A test or a page that works for one estimator may not work for the next one of the same kind. A
generic tool (cross-validation, a session player) must check capabilities at run time (`can`, `requireVerb`: 62
calls). The principle "every model is observable step by step" holds for the session bases (about 250 definitions) and not
for the rest. A grid search or a calibration wrapper on `defineEstimator` cannot be watched as the `sweep` base can.

**Options.** (1) Document the differences. (2) Every estimator has a session: a one-call fit is a one-step session
(or `stepped` where it iterates), with its solver's status on the `end` event. One status rule: a closed-form fit
ends `completed`; `converged` only when a stop test fired (this is already the rule in `trace/algorithm.ts:9-10`).
One label dtype per kind. One construction form.

**Recommendation: option 2.** For: one contract, so the conformance suite and the pages can treat every estimator the
same; it follows from 4.3. Against: about 159 definitions change, and the construction form is a user-visible choice
(I would pick the factory with `.with`, which 12 of the 22 sampled use already). Size: medium to large, after 4.3.

### 4.7 Validation is owned by each function

**The issue.** Input checks are written per function. The losses have a shared check that refuses broadcasting:

```ts
// losses/_reduce.ts:23-29
// Broadcasting is refused: `[n, 1]` against `[n]` would silently compare every prediction with every target.
export function checkMatched(
  loss: string,
  first: Value,
  second: Value,
```

but each loss decides whether to call it.

**Evidence.** Probe `loss-broadcast.mjs`: of 140 loss exports that take two tensors, 74 refuse a `[4, 1]` against
`[4]` with `shape`, 17 throw something else, and 49 return a value. Some of the 49 are right to (cross-entropy over
logits `[n, k]` with labels `[n]`; `mmd` and `sinkhorn` compare sets of different sizes); `bernoulliLogLikelihood`,
`bradleyTerry`, `dpo`'s family, `dice` and `tversky` are not. Estimators are more uniform (section 5): all refuse a
wrong width and short targets with `shape`; NaN in `x` is refused with `value` except by the tree family (which takes
NaN as missing, by design) and `mlpClassifier`, which trains to `diverged` and returns a model that predicts NaN.

**Consequences.** F6, and any new loss can repeat it. The library already has a way to declare a value's type with
named dimensions (`valueTypes` and `valueProblem`, `trace/shapes.ts`), used for outputs but not inputs.

**Options.** (1) Call `checkMatched` in each loss (pass 1's fix). (2) Declare the input signature of each pairwise loss
(`input: ['n', '...']`, `target: ['n', '...']`) with the existing `valueTypes`, and check it in one wrapper.

**Recommendation: option 1 now, option 2 for new losses.** For: option 1 is small and fixes F6; option 2 makes the rule
part of the declaration, as channels are. Against: option 2 adds a declaration to 140 functions. Size: small (1),
medium (2).

### 4.8 The conformance suite checks declarations, not promises

**The issue.** Rules R0 to R10 (`trace/observables.ts:73-240`) check that a run declares what it emits, describes it,
names its objective and stop test, ends with a reason, does no work for unwatched paths, and keeps to budgets. A session
promises more (`trace/session.ts:334-347`): `stateAt` is exact, a fork continues exactly, a fork on a new seed draws
anew. Nothing checks those across the library.

**Evidence.** 1,782 cases in 51 tables; 615 `skip` entries (mostly R3 where a method has no objective); 116 generated
exemptions, 91 of them in `learn`; 1,869 metadata floors. Ten trainer estimators (`mlpClassifier`, `kanClassifier`,
`imageClassifier`, ...) are each exempted from R2.description, R2.direction and R2.shape: one cause, in the trainer
base, listed thirty times. Rule R6 relies on `cost: 'dear'`, which a path declares or not (F16).

**Consequences.** F14 and F16; F1, F2, F3 and F8 all passed the suite.

**Options.** (1) Add rules R11 to R13 (same seed, same tape; `stateAt(k)` against a run advanced to `k`; a fork on a
new seed differs for cases that declare per-step randomness), run on every session case. Pass 1's
`probes/sweep-repeat.mjs` and `fork-seed.mjs` are working drafts. (2) Key exemptions by base as well as by case, so a
base defect is one entry that names the base.

**Recommendation: both.** For: the session promises become tested properties; base defects become visible as base
defects. Against: test time (pass 1's sweep ran all cases in minutes on one worker, so a few seconds per case), and the
per-step randomness flag is a new declaration. Size: medium.

### 4.9 Size and shape

**The issue.** The engine is about 1,013,000 lines in 69 domains and 2,799 non-test files (median 307 lines, 71 over
1,000, the largest `learn/semi-supervised.ts` at 2,770). The index lists 4,365 entries.

**Evidence.** Probe `usage2.mjs` counts, for each indexed entry, the files that use it outside its own file and tests:

| kind      | indexed | used by render, the site, the pocs or the examples | used by no other library file and no app |
| --------- | ------- | -------------------------------------------------- | ---------------------------------------- |
| estimator | 465     | 29                                                 | 126                                      |
| algorithm | 770     | 8                                                  | 609                                      |
| function  | 2,261   | 357                                                | 1,145                                    |
| dataset   | 255     | 38                                                 | 23                                       |

An estimator that only its tests use is not dead in a library; but it is maintained. Duplicated designs (section 2.3)
and duplicated code (F12) grow with it. `learn` alone has 150 files and 71,469 lines.

**Consequences.** Every fix in 4.1 to 4.4 is applied to every estimator. The longer they wait, the more there are.

**Options.** (1) Keep adding. (2) Pause new estimators and algorithms until 4.1 to 4.4 land, then resume. (3) Mark a
supported core (what the site and the examples use, plus their dependencies) and hold the rest to a lighter standard.

**Recommendation: option 2.** For: it caps the cost of the migrations, and the owner's own rule "engine first" points
the same way. Against: it stops visible progress for the length of the migrations. Size: a decision, not a change.

## 5. Consistency across sampled estimators

Probe `consistency.mjs` (output `consistency.out.txt`): 23 estimators from 12 domains, `moons` with 60 rows, key 1.
"Session" is whether the estimator has `method` and `session`. "End status" is the `end` event of a default fit.

| estimator                      | domain          | how it is made                                 | session | predict returns | end status, default fit | same key twice, same result | another key, other result | NaN in x | y 3 rows short | 3 columns, fitted on 2 | empty data |
| ------------------------------ | --------------- | ---------------------------------------------- | ------- | --------------- | ----------------------- | --------------------------- | ------------------------- | -------- | -------------- | ---------------------- | ---------- |
| linearModel                    | linear          | factory(h)                                     | no      | [60] f64        | no end event            | yes                         | no                        | value    | shape          | shape                  | shape      |
| quantileRegression             | linear          | a function `(data, options)`, not an estimator | -       | -               | -                       | -                           | -                         | -        | -              | -                      | -          |
| decisionTreeClassifier         | trees           | factory(h)                                     | yes     | [60] f64        | completed               | yes                         | no                        | accepted | shape          | shape                  | shape      |
| randomForestClassifier         | ensembles       | factory(h)                                     | yes     | [60] f64        | completed               | yes                         | yes                       | accepted | shape          | shape                  | shape      |
| histGradientBoostingClassifier | ensembles       | factory(h)                                     | yes     | [60] f64        | completed               | yes                         | no                        | accepted | shape          | shape                  | shape      |
| adaBoostClassifier             | ensembles       | factory(h)                                     | yes     | [60] f64        | completed               | yes                         | no                        | accepted | shape          | shape                  | value      |
| svc                            | svm             | const + .with                                  | yes     | [60] f64        | converged               | yes                         | no                        | value    | shape          | shape                  | shape      |
| kernelRidge                    | kernel-methods  | const + .with                                  | yes     | [60] f64        | converged               | yes                         | no                        | value    | shape          | shape                  | shape      |
| gpRegression                   | gp              | const + .with                                  | yes     | [60] f64        | converged               | yes                         | no                        | value    | shape          | shape                  | shape      |
| kNeighboursClassifier          | learn           | factory(h)                                     | yes     | [60] f64        | converged               | yes                         | no                        | value    | shape          | shape                  | shape      |
| gaussianNaiveBayes             | learn           | factory(h)                                     | yes     | [60] f64        | converged               | yes                         | no                        | value    | shape          | shape                  | shape      |
| linearDiscriminant             | learn           | factory(h)                                     | yes     | [60] f64        | converged               | yes                         | no                        | value    | shape          | shape                  | shape      |
| mlpClassifier                  | learn (trainer) | factory(h)                                     | yes     | [60] f64        | completed               | yes                         | yes                       | accepted | shape          | shape                  | value      |
| kMeans                         | cluster         | const + .with                                  | yes     | [60] f64        | converged               | yes                         | yes                       | value    | -              | shape                  | shape      |
| dbscan                         | cluster         | const + .with                                  | yes     | [60] i32        | completed               | yes                         | no                        | value    | -              | shape                  | shape      |
| agglomerativeClustering        | cluster         | const + .with                                  | yes     | [60] f64        | completed               | yes                         | no                        | value    | -              | shape                  | shape      |
| gaussianMixture                | mixture         | const + .with                                  | yes     | [60] f64        | converged               | yes                         | no                        | value    | -              | shape                  | shape      |
| pca                            | decomposition   | const + .with                                  | yes     | [60,2] f64      | completed               | yes                         | no                        | value    | -              | shape                  | shape      |
| fastIca                        | decomposition   | const + .with                                  | yes     | [60,2] f64      | converged               | yes                         | yes                       | value    | -              | shape                  | shape      |
| tsne                           | manifold        | const + .with                                  | yes     | [60,2] f64      | converged               | yes                         | no                        | value    | -              | shape                  | shape      |
| ellipticEnvelope               | covariance      | factory(h)                                     | yes     | [60] i32        | converged               | yes                         | no                        | value    | -              | shape                  | shape      |
| isolationForest                | anomaly         | factory(h)                                     | yes     | [60] i32        | completed               | yes                         | yes                       | value    | -              | shape                  | shape      |
| localOutlierFactor             | anomaly         | factory(h)                                     | yes     | [60] i32        | completed               | yes                         | no                        | value    | -              | shape                  | shape      |

Where the conventions diverge, and what it costs:

| convention           | what the sample shows                                                                                                                                                                                                                                                       | cost to a user or a tester                                     |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| construction         | 10 constants used through `.with`, 12 factories called with hyperparameters, 1 plain function                                                                                                                                                                               | a generic harness needs two code paths; a user guesses         |
| session              | 22 of 23 have one; `linearModel` does not                                                                                                                                                                                                                                   | the GLM cannot be stepped, sought or forked                    |
| convergence          | on the tape for session bases; in `params.converged` for `linearModel` (its tape says `completed`)                                                                                                                                                                          | a tape reader cannot trust `end.status`                        |
| closed-form status   | `converged` for 5, `completed` for 3                                                                                                                                                                                                                                        | a test "did it converge" means different things                |
| label dtype          | `int32` (`dbscan`, outlier detectors), `float64` (`kMeans`, `agglomerativeClustering`, `gaussianMixture`, classifiers)                                                                                                                                                      | comparisons across clusterers need casts                       |
| NaN in `x`           | refused with `value` by 15; accepted as missing by the tree family; accepted by `mlpClassifier`, which ends `diverged` and predicts NaN                                                                                                                                     | a NaN can reach a page as a trained model                      |
| empty data           | `shape` for 20, `value` for 2 (`adaBoostClassifier`, `mlpClassifier`)                                                                                                                                                                                                       | small; a test on the code must know which                      |
| hyperparameter names | scikit-learn names throughout; `alpha` means a penalty (`linearModel`, `mlpClassifier`), noise (`kernelRidge`, `gpRegression`), smoothing (`gaussianNaiveBayes`) or a quantile (`histGradientBoostingClassifier`); `gpRegression` says `gradTol` where the others say `tol` | follows scikit-learn, so acceptable                            |
| global seed          | every sampled fit without a key follows the default context (`resolveKey`)                                                                                                                                                                                                  | consistent here; the agent base and 181 inner fallbacks do not |
| repeatability        | same key, same predictions, for all 22                                                                                                                                                                                                                                      | good                                                           |

## 6. Details: the pass-1 defects and the design issue behind each

| defect | what                                                                 | design issue                                                                                                                               |
| ------ | -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| F1     | a trainer fork on a new seed keeps its trajectory                    | 4.1 (step draws from the construction key)                                                                                                 |
| F2     | filters and stability selection ignore the run key                   | 4.1 (a factory closes over `options.key`)                                                                                                  |
| F3     | sessions without `serialise` cannot seek, fork or probe back         | 4.2                                                                                                                                        |
| F4     | `queries()` writes a family channel as one summary                   | 4.3 (a run opened by hand) and 4.4 (a second writer)                                                                                       |
| F5     | `betainc` wrong for large `a` and `b`                                | standalone (numerics)                                                                                                                      |
| F6     | losses broadcast mismatched shapes                                   | 4.7                                                                                                                                        |
| F7     | `timeContrastiveLearning` reads the global seed through an inner fit | 4.1 (a missing key falls back silently, deep inside)                                                                                       |
| F8     | `nn` modules number themselves on the default context                | 4.1 (the fourth fallback rule)                                                                                                             |
| F9     | run ids say seed 0 for keys that are not `key(n)`                    | 4.1 (`Session.seed` is a `number`)                                                                                                         |
| F10    | fixed-length HMC resonates                                           | standalone (algorithm default)                                                                                                             |
| F11    | estimators fused to one solver                                       | partly 4.6 (one-call fits sit outside the session bases, where the slot is enforced by convention only); the rule itself is held by review |
| F12    | duplicated implementations and helpers                               | 4.9 (breadth without ownership)                                                                                                            |
| F13    | domains reach into private files                                     | 4.5 (the protocol inside `learn`; `explain` reaches `learn/_shared.ts` 10 times)                                                           |
| F14    | no repeatability rule                                                | 4.8                                                                                                                                        |
| F15    | hand-built arrays far from the rule                                  | standalone (an owner decision; November D-009)                                                                                             |
| F16    | per-step scoring not marked dear                                     | 4.8 (a declared cost, not a checked one)                                                                                                   |
| F17    | layering points, key hashing                                         | 4.5 for the layering points; the 32-bit name hash is a nit under 4.1                                                                       |

## 7. Decisions for the owner

**D1. The randomness rule (4.1).** Recommendation: adopt it. A step draws only from `ctx.key`; a construction key is
for what `make` builds and is never kept for steps; inside `lib` a factory's key is required and a missing key is
resolved once at the public edge by `resolveKey`; run ids name non-seed keys; a conformance rule checks fork seeds.
For: it removes the cause of five pass-1 defects and makes the next one fail a test. Against: about 130 files change,
and trainer and filter trajectories move, so pinned numbers are retaken.

**D2. Checkpoints by default (4.2).** Recommendation: default `serialise` and `deserialise` to the generic codec,
check the codec when a session opens, drop `persistent`. For: F3 becomes impossible, and the change is small and in
one place. Against: states with hidden mutable parts are copied where they were not; the existing checkpoint
equality test covers it.

**D3. One recording system (4.3).** Recommendation: first make `parent` nest every base's fit (so folds and trials are
on the tape again), then retire `tracer` and `policy` from `FitOptions` and make the direct bases one-step sessions
whose `end` carries the solver's status. For: the tape becomes the source of truth for every fit. Against: the largest
change here; render and pages that pass a `tracer` to a fit change with it.

**D4. One declaration per channel (4.4).** Recommendation: the `ChannelTable` is the declaration, and an algorithm's
`schema` is derived from it. For: one place for type, description, direction and shape; about 940 lines go. Against:
the `run` event's schema JSON must stay the same, which needs a golden check before the migration.

**D5. Move the estimator protocol out of `learn` (4.5).** Recommendation: an `estimator` domain (or another name)
holding `estimator.ts`, `validation.ts` and the bases, below `nn`; the trainer base next to `nn`, the agent base next
to `agents`. For: kMeans stops loading half the engine; tests start faster. Against: 193 import lines and a section of
`docs/structure.md` change; `omai-engine/learn` re-exports for a release to avoid breaking callers.

**D6. One estimator contract (4.6).** Recommendation: every estimator has a session; a closed-form fit ends
`completed`; one label dtype per kind; one construction form (the factory with `.with`). For: generic tools and pages
work for every estimator. Against: about 159 definitions change, and half the sampled ones change how they are made.

**D7. Declared input signatures (4.7).** Recommendation: fix the 49 losses with `checkMatched` now; for new losses,
declare input shapes with `valueTypes` and check them in one wrapper. For: F6 cannot come back unnoticed. Against: one
more declaration per loss.

**D8. Conformance for session promises (4.8).** Recommendation: add rules for same-seed tapes, seek against advance and
fork seeds, and allow an exemption to name a base. For: the promises of `Session` become tested. Against: a few seconds
per case of test time and a new per-case flag for per-step randomness.

**D9. A pause on breadth (4.9).** Recommendation: no new estimators or algorithms until D1 to D4 land. For: the cost of
each migration stops growing. Against: no new methods for the length of the migrations.
