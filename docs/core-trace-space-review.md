# Review of the two contract layers: `trace` and `space`

Date 2026-11-14. Scope: `packages/engine/src/lib/trace/` and `packages/engine/src/lib/space/`, and how the algorithms of
the library behave against them. Read only: nothing in the source, the tests or the fixtures was changed. The scripts
that produced the numbers below live in the scratchpad (`scratchpad/coretrace/`), not in the repository.

The machine was under heavy load while this ran (load average 17 to 44 on 10 cores). Every run was niced, one process
at a time, with small step counts. The timings quoted are therefore noisy; the pass/fail results are not affected.

## Summary

The core is in good shape where it matters most. For 232 sessions of real algorithms and 25 raw algorithms, the
determinism, resume, fork, seek, mode and log-policy properties held bit for bit (`Object.is`, NaN and -0 included),
and 119 sessions gave identical digests in two separate processes run in opposite orders. The problems found are not in
the algorithms but at the edges of the contract: what the session accepts silently, what it does when
something throws, what a fork carries over, and what happens to the tape in extreme runs.

### Top ten, ranked

1. **F1** (silent inaccuracy) `session` accepts a misspelled knob and runs on the defaults, and echoes the stray key in `session.config`. The same bug the repo had for EP, still open in the core.
2. **F2** (crash) `logs: 'all'` (or any subscription that reaches a derived path) throws when a derived path throws on the initial state: bagging x4, dawidSkene, puClassifier, treeAugmentedNaiveBayes, kernelRidge, probabilisticPca, covarianceEstimator.
3. **F3** (wrong result) A step that throws leaves the session inconsistent: `t` stays old, an in-place state has moved on, the tape keeps the failed attempt, and a retry duplicates events with decreasing steps.
4. **F4** (crash) A diverged run cannot be saved and loaded: `exportRun` writes NaN and Infinity as `null` and `parseRun` rejects the whole run.
5. **F5** (wrong result) A fork does not carry the scheduler's event counters or the hooks' own state, so `Log({ every: [event, n] })` and stateful hooks (early stopping) behave differently in a fork than in the straight run.
6. **F6** (silent inaccuracy) Every option table (74 of 74) silently falls back to its default option on an unknown `kind`; `completeOption` then rewrites the tag, hiding the typo.
7. **F7** (silent inaccuracy / performance) The tape stops recording at 1,000,000 events without a marker, checkpoints included; `stateAt` and `fork` then re-run up to the whole tail.
8. **F8** (wrong result for in-place algorithms) `fork(t)` and `stateAt(t)` at the step reached return the live state object, so a fork of an in-place algorithm corrupts its parent.
9. **F9** (crash, timing) `runAnytime` can throw `the step and time budgets must be positive` when the time budget runs out between two clock reads; a cancelled run is not ended `stopped` as the TSDoc says.
10. **F10** (API) Invalid numbers are not rejected: `steps: NaN` makes an eager run never end, `checkpointEvery: 0 | -1 | NaN` silently stores no checkpoints, `fork(0.5)` is accepted, `Log({ every: 0 | NaN })` misbehaves, a space `default` outside its own bounds is accepted.

## What is solid

Properties checked for each subject (13 for a session, 10 for a raw algorithm) and held, except where a finding says so:

- tape structure: first event `run`, last `end`, `end.steps == t`, steps monotone, no event beyond `t`;
- determinism: the same run twice gives the same final state and the same tape (identical digests in two processes, forward and reversed subject order, 119 subjects);
- modes: `eager`, `live` + `advance()`, `{ eager: 3 }` + `advance()`, slices of 1 and of 5: same state, same status, same tape;
- log policy: `off`, `defaults`, a sparse subscription: same numbers;
- resume: serialise, then `structuredClone` or a text JSON round trip, then deserialise and continue from a fresh session: same final state and same tape after `k`;
- fork: independence from the parent, equality with a fresh run, fork of a fork (at the current step and inside its past), the parent continuing unharmed;
- seek: `stateAt(t)` equals a fresh run to `t` for `t` in `0, 1, k, N-1, N`, with a checkpoint at every step and with checkpoints every 5;
- copy semantics: recorded checkpoints equal the state at their step, and stepping a state returned by `stateAt` does not corrupt the checkpoint or a second `stateAt`;
- raw drivers: `runAlgorithm` under four policies and no tracer, `iterate`, `runFor` in slices of 1, 3 and 1000 (state and tape), `resume`, `seek`, and the checkpoint not being corrupted by `resume`;
- probes: 238 derived probes over 83 estimators are pure (same value twice, live state unchanged) except where a state has no `serialise`.
- `defaults` of every exported space (545), every option table (74 tables, 446 options): the default validates in its own space, a few samples stay in it, `decode(encode(default))` and `unflatten(flatten(default))` stay in it, and `make({ kind })` does not throw (260 options built). Zero failures.
- Status machine: `advance` after the end returns the same slice, a single `end` event; `stop()` is idempotent; `done` at `init` ends the run at `t = 0`; `advance` of 0, negative or NaN steps throws a clear error, fractions take one step, huge counts stop at the budget.
- `defineMethod` rejects empty and malformed paths; `resolve` rejects an unknown path, an unknown hook and a bad `keep`; `Log({ keep: 'last' })` bounds memory (13 events for a 1.2 million step run).

## Findings

### F1. A misspelled knob runs on the defaults (silent inaccuracy)

`trace/session.ts:197` (`configOf`) merges the given knobs over the defaults and checks `contains(space, config)`;
`space/operations.ts:190` (`contains`, `case 'dict'`) checks that every active key of the space is present and valid and
ignores every other key (it also accepts inherited keys through `in`, and keys of an inactive conditional child).

```ts
const m = defineMethod({ name: 'm', config: dict({ rate: real(0, 1, { default: 0.5 }) }),
  make: (c) => ({ name: 'm', config: {}, init: () => 0, step: (s: number) => s + (c['rate'] as number) }), contract: { x: scalar() } })
const s = session(m, { steps: 2, mode: 'eager', config: { rte: 0.9 } })
// observed: state 1 (rate 0.5), s.config = { rate: 0.5, rte: 0.9 }, no error
// expected: OmaiError "unknown knob 'rte' (known: rate)"
```

Fix: in `configOf` (and in `contains` with an opt-in `strict`) reject keys that are not in `space.spaces`, listing the
known ones. EP (`ep-knobs.ts`) and datasets (`generator.ts:74`) already do this locally; the core does not.

### F2. A derived path that throws on the initial state makes `logs: 'all'` crash (crash)

`trace/session.ts:268-281`: `derive(s, 0)` runs every subscribed derived path on the initial state inside `init`; any
throw aborts `session()`. A sparse subscription that reaches such a path crashes too.

```ts
baggingClassifier().session(moons, { mode: 'eager', logs: 'all' })
// observed: TypeError: Cannot read properties of undefined (reading 'params')   (ensembles/bagging.ts:276, memberSurface with no members)
// expected: the session opens; the probe has no value yet
```

Observed with `logs: 'all'` or a sparse subscription, on moons/sine data: `baggingClassifier`, `baggingRegressor`,
`balancedBaggingClassifier`, `easyEnsembleClassifier` (empty member list), `dawidSkene` (ragged nested array),
`puClassifier` (no neighbours within radius), `treeAugmentedNaiveBayes` on one feature ("two weights are needed"),
`kernelRidge` (data of length 0), `probabilisticPca` (singular matrix), `covarianceEstimator` (pinv of a non-matrix).
Several of these depend on the data I used, but all throw in the initial state, where a probe has nothing to read.

Fix: in `derive`, treat a throw from a derived path at a step as "no value at this step" (skip the log, optionally keep
a `warn` log event), or document and enforce that derived paths return `undefined` on an unready state; fix
`memberSurface` (`state.members.length === 0` returns `undefined`).

### F3. A throwing step leaves the session inconsistent (wrong result)

`trace/session.ts:298-304` (`advance`) and `trace/algorithm.ts:455-460` (`runFor`): `runFor` throws out of its loop and
`slice` still points at the old step and state; the events logged by the steps that did run stay on the tape, and an
algorithm that updates its state in place has already moved it.

```ts
// step: (s, ctx) => { ctx.log('n', s.n); s.n += 1; if (s.n === 3 && boom) { boom = false; throw new Error('boom') } return s }
const s = session(m, { steps: 6, logs: 'all' })
try { s.advance() } catch {}
// observed: s.t === 0, s.state.n === 3; after s.advance() the tape metrics are steps 0:0 1:1 2:2 0:3 1:4 2:5 3:6 4:7 5:8 and final n = 9 (should be 6)
// a hook that throws in `ctx.emit` leaves t = 0 in the same way
```

Two defects: the tape has decreasing steps and duplicate steps (breaks the "monotonic step counters" contract), and the
state/`t` pair is no longer a pair. Fix: make `runFor` return the progress made when a step throws (catch, record the
slice reached, rethrow after `slice` is updated), and mark the run `failed` on the tape (the status exists) instead of
leaving it open. At minimum, document that a session is unusable after an exception.

### F4. A diverged run cannot be saved and loaded (crash)

`trace/replay.ts:21` (`exportRun` is `JSON.stringify`) and `trace/events.ts:257` (`value: z.number()`): NaN and
Infinity become `null`, and `parseRun` throws for the whole run. A real case: the stochastic-gradient solver with
`learningRate: 5` diverges at step 4 and records two non-finite metrics.

```ts
const rec = recorder()
runAlgorithm(smoothSolvers.make({ objective: rosen, x0: [-1.2, 1] },
  { kind: 'gradient', optimiser: { kind: 'sgd' }, learningRate: 5 }, key(0)), { maxSteps: 25, tracer: rec, policy: policies.debug })
parseRun(JSON.parse(exportRun(rec.run())))
// observed: OmaiError invalid run: expected "number" at events[1].value   (status 'diverged' is the case the tape is most needed for)
// expected: the run round-trips (as `stateToJson` does with encodeNumber), or `isRun` is true after `exportRun`
```

Fix: write metric values, tensor `values` and summary statistics through `encodeNumber` in `exportRun` and read them
back in `parseRun` (the `numberToJson` convention of `serialise.ts`). A test over a run holding NaN, Infinity and -0.

### F5. A fork forgets the scheduler counters and the hooks' state (wrong result)

`trace/session.ts:338-347` (`fork`) builds a new session, which makes a new `scheduler` (`logging.ts:103`, the event
counts `counts` and the `pending` set) and calls the named hook factories again (`contract.ts` `resolve`), so the
counters and hook closures start from zero. Only the algorithm state is carried.

```ts
// contract { tick: event(), n: scalar() }; step emits 'tick' and logs 'n'; logs { tick: Log(), n: Log({ every: ['tick', 3] }) }
straight run (12 steps): n logged at steps [2, 5, 8, 11]
session advanced to 4, then fork(4) run to the end: n logged at steps [6, 9]   (straight tape after step 4: [5, 8, 11])
// a hook that stops on its 3rd tick: straight run stops at t = 3; fork(2) stops at t = 5
```

So a fork (and a session resumed from a state) differs from the continuation of the straight run in its tape, and in
when an early-stopping hook fires. The `stepsOf` list of a fork also starts empty. Fix: either carry the counters
(`Scheduler` snapshot in the checkpoint) and require hooks to be stateless or serialisable, or state in the TSDoc of
`fork` that event schedules and hooks restart.

### F6. Option tables fall back to the default option on an unknown `kind` (silent inaccuracy)

`space/tables.ts:115-117` (`optionOf`): an unknown or misspelled tag selects `options.default ?? first`;
`completeOption` (`tables.ts:147-149`) then writes the chosen option's name into the tag, so the typo disappears. Also
`space/_union.ts:19` (`optionOf` for unions) and unknown knobs of an option are dropped by `make`. A sweep found the
fallback in all 74 option tables of the library.

```ts
optimisers.make({ kind: 'adamm' })(0.1).name          // 'chain(addDecayedWeights, scaleByLearningRate)'  (that is sgd)
completeOption(optimisers, { kind: 'adamm' })          // { momentum: 0, nesterov: false, weightDecay: 0, kind: 'sgd' }
optimisers.make({ kind: 'adam', b11: 0.1 })            // runs adam on b1 = 0.9, no error
// expected: OmaiError "unknown optimiser 'adamm' (known: sgd, rmsprop, ...)"
```

`contains(smoothSolvers.space, { kind: 'lbfgss' })` is `false`, so a session catches it, but a direct `table.make` (an
estimator's `hyper`, which `learn/bases` do not validate with `contains`) does not. Fix: `optionOf` throws for a tag
that is a string and not a key of the table (keep the fallback only for a missing tag); `completeOption` rejects
unknown knobs.

### F7. The tape silently stops at 1,000,000 events, checkpoints included (silent inaccuracy, performance)

`trace/policy.ts:69` (`maxEvents: 1_000_000` in every preset) and `trace/tracer.ts:199` (only `run` and `end` are
`always`); `session.ts` builds its policy from `resolved.policy`, so a session cannot raise it.

```ts
session(count, { steps: 1_200_000, mode: 'eager', logs: 'all', checkpointEvery: 100_000 })
// observed: 1,000,001 events, 999,989 metrics (the last ~200,000 steps are missing), checkpoints at 0..900000 only,
//           no event says the tape was cut; stateAt(1_150_000) re-runs 150,000 steps (48 ms here; a NUTS or training step makes it minutes)
// expected: checkpoints always recorded (they are the resume points), a `log` event at the cut, or a `Log({ keep })` hint
```

Memory is moderate (+127 MB for 1,000,000 events) and `Log({ keep: 'last' })` bounds it, so this is a visibility
problem. Fix: let checkpoints bypass the budget (they are what `stateAt` and `fork` need), emit one `log` event
`tape budget reached at step t`, and allow `maxEvents` in the session options. Suspected, not measured: the default
`checkpointEvery` of `steps / 100` stores up to 101 full serialised states (a network of millions of weights is 100
copies in memory).

### F8. `fork` and `stateAt` at the step reached hand out the live state (wrong result for in-place algorithms)

`trace/session.ts:314` (`if (t === now.t) return now.state`) and `:346` (`start: { state: stateAt(t), t }`). The
`Algorithm` TSDoc says states may be changed in place (the library's searches do). A fork at the current step then
shares the object with its parent.

```ts
// step: (s, ctx) => { s.open.push(ctx.t); return s }   (serialise copies the array)
p.advance({ steps: 3 }); const f = p.fork(3); f.advance({ steps: 4 })
// observed: p.t === 3 but p.state.open is [0,1,2,3,4,5,6]; p.state === f.state; stateAt(3) is the live object too
// forking at an earlier step (a checkpoint copy) is independent, as documented
```

No library algorithm showed this (all 232 sessions passed the fork-independence check), so it is latent. Fix: use
`snapshotOf(raw, state)` (it exists for this) in `fork` and in `stateAt` for `t === now.t`, or document that a method
with in-place states must define `snapshot`.

### F9. `runAnytime`: a time-budget race and a cancel that does not stop (crash, API)

`probprog/inference/method.ts:262-270` (and the async twin at `:358-366`): `ms = Math.min(ms, limitMs - elapsed())`
is read after `spent()` was false; if the budget ran out in between, `ms <= 0` goes to `advance`, and `runFor` throws.

```ts
let now = 0; const clock = () => (now += 3)
runAnytime(session(m, { steps: 30 }), { budget: { ms: 40 }, snapshot: { everyMs: 5 }, clock })
// observed: OmaiError runFor: the step and time budgets must be positive   (a real performance.now() hits it rarely)
// expected: the call returns with reason 'budget'
```

And `AnytimeOptions.shouldStop` says a cancel "ends `stopped` through the session's own stop"; the code only leaves the
loop: `session.status` stays `undefined` and the tape has no `end` event (`reason: 'cancelled'`, 0 end events,
reproduced). Fix: `if (ms <= 0) break` (or recheck `spent()`), and call `s.stop?.()` on cancel or correct the TSDoc.

### F10. Invalid numbers and settings are not rejected (API)

All reproduced:

- `session(m, { steps: NaN })` or `Infinity` with `mode: 'eager'` never ends (`t >= NaN` is never true; the default `advance` budget is infinite). `steps: 2.5` takes 3 steps, `steps: -3` takes 0.
- `checkpointEvery: 0 | -1 | NaN` stores no checkpoint at all (not even step 0), so `stateAt` throws later with "no checkpoint at or before step 3"; `0.5` stores every step, `2.5` stores `[0, 5]`. (`session.ts:238`; `checkpointEvery()` in `checkpoint.ts` does validate.)
- `stateAt(0.5)` returns the state of step 1; `fork(0.5)` gives a session at `t = 0.5` whose step keys are `foldIn(key, 0.5)`.
- `Log({ every: 0 })` or negative logs every step, `2.5` logs steps 0, 5, 10, `NaN` logs nothing (`logging.ts` `due`).
- A scalar path accepts any value: `ctx.log('n', 'hello' | { a: 1 } | [1, 2])` puts the string, object or array on the tape as a metric `value`; `undefined`, `NaN` and `Infinity` are stored as given. A number logged to a `tensor` path produces `shape: [null]` and an all-NaN summary (`logging.ts:148-166`, `emitValue` casts).
- `fork(t, { seed })` ignores the new seed when the session was opened with an explicit `key` (`session.ts:341-344`: `...options` still holds `key`): `same.state === other.state` for a fork with another seed.
- `probe(now, path)` passes the live state to `compute`; a derived path that mutates it corrupts the run (reproduced; the contract says derived paths are pure but nothing enforces it; all 238 probes of the library tested were pure).

Fix: validate `steps` (`Number.isFinite` and `>= 0`), `checkpointEvery` and `every` (positive integers), `t` in
`stateAt` and `fork` (non-negative integer), pass `key` through only when the seed is not given in `fork`, check the type
of a value against the path's kind in `emitValue`.

### F11. Space constructors accept spaces that contradict themselves (API)

`space/types.ts:164-196` and `operations.ts` `defaults`/`sample`/`clip`/`encode`. Reproduced:

- `real(0, 1, { default: 5 })`, `int(0, 10, { default: 2.5 })`, `int(0, 10, { default: 50 })`, `choice(['a','b'], { default: 'c' })`, `discrete(3, { default: 9 })`, `box(0, 1, [2], { default: [5, 5] })`: `defaults(space)` is outside `contains`. None of the 545 library spaces does this (the sweep found zero), so the constructors are the only guard missing.
- `real(0, Infinity)`: default `Infinity`, sample `Infinity`, `encode` NaN. `real(-Infinity, Infinity)`: default NaN.
- `real(0, 1, { step: 0 })`: sample and default are NaN; a negative step gives a sample of 0.9.
- `choice(['a', 'a', 'b'])` is accepted and samples `a` twice as often; `flatten` and `unflatten` map both to the first index.
- `dict` with a `when` that names a missing sibling (the child is silently never active) or a cycle (both children inactive, `defaults` is `{}`).
- `clip(real(0, 1), NaN)` and `clip(int(0, 5), NaN)` return NaN; `encode` of NaN is NaN.
- `contains(real(0, 1, { step: 0.25 }), 0.3)` is `true` (the step is ignored); `snap` returns `0.30000000000000004`.

Fix: the constructors throw for a default outside the space, a non-finite bound with a finite-default rule, `step <= 0`,
duplicate options and a dangling `when`.

### F12. Smaller observations

- `iterative` (`learn/bases/iterative.ts`) caches the algorithm by `JSON.stringify(h)` and the key words; two hypers that differ only in a function-valued, `undefined` or NaN/Infinity field would share one algorithm (suspected, not reproduced). The three probprog plan caches (`_mcmc-driver.ts:302`, `one-step.ts:60`, `em-method.ts:116`) key on `JSON.stringify(config)`, which depends on key order (only a cache miss) and maps NaN and Infinity to `null`.
- `defineMethod` validates the contract for the default configuration only; a contract that is a function of the config is not checked for the configurations that sessions use.
- `resolve(contract, 'off')` drops hooks (documented), so `On('earlyStopping')` does nothing under `logs: 'off'`.
- `contains(dict, Object.create({ a: 0.5, b: 2 }))` is `true` (`k in record`).
- Performance, noisy under load: with 8 steps `abc-smc` took 29 s, with 3 steps `svi-boosted` 22 s, `svi-collapsed` 5 s, `parallel-tempering` 1.6 s, `importance` 1 s per full property check (about 13 sessions).
- No `serialise`/`deserialise`: `cluster/miniBatchKMeans` and `learn/puClassifier` (no `stateAt`, `fork`, resume, or probe at an earlier step).

## The harness (what I wrote, in the scratchpad)

`scratchpad/coretrace/harness.ts` (`check(subject)`), 13 properties per session subject:

1. baseline: eager run with `logs: 'all'` (falls back to `defaults` and reports F2 when `all` throws);
2. tape structure; 3. determinism (second identical run, `canon` string with `Object.is` semantics for numbers, typed arrays, Maps, Sets, sorted keys);
4. modes (4 variants); 5. log policy (`off`, `defaults`, every-other-path subscription);
6-7. resume from memory and from a JSON text round trip, into a fresh `session` with `start`, comparing the final state and the tape after `k` (`runId` removed: a fork's run id carries `@k` by design);
8. fork independence; 9. fork equals a fresh run; 10. fork of a fork (current step and inside its past); 11. parent continues;
12. seek (every-step checkpoints and every-5); 13. copy semantics (checkpoint vs state at the step, `stateAt` result stepped in place).

`alg.ts` does the same for raw `Algorithm`s with `runAlgorithm`, `iterate`, `runFor`, `resume` and `seek`.
`probes.ts` (purity of derived paths), `defaults.ts` and `tables.ts` (sweeps of every exported space and option table),
`digest.ts` (two processes, forward and reversed order), `core1.ts` to `core4.ts` and `space1.ts` (the toy probes behind F1 to F12).

### Coverage

- Inference methods (`methodKinds`, run on the benchmark models, plan configs, 12 steps): nuts, hmc, rwm, mala, barker, slice, elliptical-slice, sgld, sghmc, mclmc, aies, chees, ensemble-slice, svi, ep, ep-grid, ep-multistart, vmp, bp, gibbs, laplace, importance, tempered-smc, particle-filter, conjugate, gaussian, enumeration, chain, abc-rejection, and the `svi-*` kinds (trace-graph, trace-enum, stl, renyi, structured, mixture, semi-implicit, forward-kl, cubo, f-divergence, tail-adaptive, deterministic, discrete, vimco, straight-through, natural, conjugate-natural), svgd, pathfinder: 48 kinds, all 13 properties. `abc-smc`, `svi-boosted`, `svi-collapsed`, `parallel-tempering` ran only under the first version of the harness (state properties held; their resume tape check was masked by the run id, so those four are partly checked). Not coverable on the models tried: `em` (needs declared params), `svi-relaxed` (needs a discrete latent), `svi-graph` (needs a local edge).
- Estimators with `.method(data)` (moons, sine or blobs data, 10 steps): cluster 17 (affinityPropagation, agglomerative, birch, bisecting/cop/elkan/kernel/mini-batch k-means, dbscan, fuzzyCMeans, hdbscan x2, kMeans, kMedoids, meanShift, optics, spectral), ensembles and trees 30 (AdaBoost x2, bagging x4, balanced/easy/RUS/extra/random forests, boosting, EBM, hist boosting, decision and extra trees, Hoeffding), svm 8, learn/linear/gp 58, kernel-methods/anomaly/decomposition/manifold/mixture/survival/covariance/gam 54, timeseries 3: 232 sessions in all, 63 of them end in under 6 steps (direct methods converge in 1 to 4 steps), so their resume and fork checks are short.
- Raw algorithms (25): the 6 deterministic smooth solvers and the stochastic `gradient` solver with each of the 12 optimisers of `optimisers`, and 6 bandit strategies (`banditStrategies`).
- Trainers (24): an `nn` MLP classifier on the trainer base with each of the 12 optimisers, unit `step` and `epoch`.

Violations: `logs-all` 6 and `log-policy` 5 (all F2), `no serialise` 2, nothing else. Determinism, modes, resume (memory and text), fork, seek and copy semantics: no violation in any subject.

## Test gaps

- No test runs the determinism, resume, fork, seek, mode and log-policy properties across the registries. The existing ones (`session.test.ts`, `algorithm.property.test.ts`) use toy algorithms. The harness is that test, and it found F2 in one run.
- Recommended: `trace/algorithm-properties.test.ts`, which imports `check` (turned into library code under `testing/`), enumerates `methodKinds` x the benchmark models and the `.method`-carrying estimators of each domain (the discovery in `est.ts`), uses 8 to 12 steps, one worker, and a skip list with a reason for each subject that cannot run (`em`, `svi-relaxed`, `svi-graph`). About 230 subjects took 5 to 6 minutes niced under load; at normal priority that is far below a minute for the quick subset (drop `abc-smc`, `svi-boosted`, `svi-collapsed`, `parallel-tempering`, which need 5 to 30 s even for 3 to 8 steps).
- No test for: a throwing step or hook, `fork` at the step reached with an in-place state, event-scheduled logs in a fork, `exportRun`/`parseRun` with NaN, runs past `maxEvents`, `runAnytime` with a clock, a misspelled knob in `session`, an unknown option tag, a space default outside its space, `steps: NaN`.
- `defaults(space)` is not tested against `contains` for every library space; `defaults.ts` does it in a second (545 spaces): turn it into `space/registry.test.ts`.

## Improvements

1. Reject unknown knobs in `session` and unknown tags in option tables (F1, F6); one change in `configOf` and `optionOf`.
2. Make derived paths and hooks safe: catch in `derive` (F2), commit `t` before rethrowing and mark `failed` (F3).
3. Encode non-finite numbers in `exportRun` and `parseRun` (F4).
4. Put the scheduler counters and the hooks' state in the checkpoint, or say that forks restart them (F5).
5. Let checkpoints bypass `maxEvents`, add a visible marker for a cut tape and a `maxEvents` option (F7).
6. Use `snapshotOf` in `fork` and in `stateAt(now)` (F8).
7. Validate numbers at the edge (`steps`, `checkpointEvery`, `every`, `t`) and in the space constructors (F10, F11).
8. A `Log` type check per source kind in `emitValue`.
9. Let `Session` expose `status: 'failed'` for a run that threw, and an `onError` hook for pages.
10. Make a `SessionOptions.maxEvents` and a `tape.truncated` flag part of `Run`.

## What I could not examine

- Cross-platform floating-point differences (arm64 against x64): all runs were on one machine.
- Object-key and Map order differences between engines: the digest test ran the same engine; a Map inserted in a different order inside an algorithm was not provoked.
- Sessions of `rl` agents on the agent base, `dynamics` filters and `sampling` kernels as sessions: the library offers them as raw algorithms with their own constructors, and I covered 6 bandits as raw algorithms and the timeseries filters through the estimator route, not the tabular, actor-critic or Dreamer agents, or `dynamics` Kalman/particle filters directly.
- `message-passing`: covered through `ep`, `ep-grid`, `ep-multistart`, `vmp` and `bp` of `methodKinds`, not `epAlgorithm` and `vmpAlgorithm` on every `epAtoms` entry (the atoms' own knob spaces were swept by `defaults.ts` for those that are exported spaces).
- `nesting.ts`, `instrument.ts`, `taps.ts`, `schema.ts`, `query.ts` were read for the contract only; no experiment.
- Million-step memory growth for a session with tensor logs, and the cost of 100 checkpoints of a large network (suspected, F7).
