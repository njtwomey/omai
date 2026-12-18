# Capability view: the recording machinery

Read in `.claude/worktrees/agent-jn1-join` (head 7b37b1383, version 0.1.17).
Nothing changed in either repository. No test suites. Small probes are beside this file (`cap-machine-probe*.mts`).
Paths below are under `packages/engine/src/lib/` unless they start with `docs/` or `packages/`.

## In short

Recording one flat run of an iterative algorithm is good and cheap. It gets weak as soon as there is more than one
thing: a run inside a run, a second run to compare with, a run saved and read back, or a change made half way.

Measured (100,000 steps, one session): nothing recorded 179 ms; one number per step 199 ms; one number plus a
100-number tensor kept in full per step 300 ms and about 126 MB (about 12 bytes per number).

Verdicts: **present** works; **weak** works partly, or gives a wrong or lossy answer; **not exposed** the parts exist
inside and no caller-facing way does it; **missing** searched for and not found.

## 1. Tables

### A. Runs inside runs, steps inside steps

Affects: cross-validation, tuning, sweep and race, multi-agent, RL evaluation, integer programming, local search,
differential evolution, penalty methods, anything with an inner solve (EM, IRLS, trainers).

| item                                                | verdict          | what and evidence                                                                                                                                                                                                                                   |
| --------------------------------------------------- | ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Child runs under a plain recorder                   | present          | `subRun`, ids `parent/name#n` (`trace/tracer.ts:351`), `runTree`, about a dozen callers                                                                                                                                                             |
| Child runs inside a session                         | **weak (wrong)** | `gated` (`trace/logging.ts:338`) filters by path name against the outer contract, whichever run sent the event. Probe: an inner `inner/only` and `gap` vanished; inner `loss` survived because the outer also has a `loss`                          |
| Reading a path when children are on the tape        | **weak (wrong)** | `metricSeries(run, name)` without a `runId` mixes parent and child: steps `[0,1,2,0,0,1,2,1]` (`trace/query.ts:59`)                                                                                                                                 |
| Typed reading of a child run                        | missing          | `readChannel` keeps the root run only (`trace/channels.ts`)                                                                                                                                                                                         |
| `race` variants                                     | **weak (lossy)** | `mountContext` (`trace/nesting.ts`) forwards `log`/`emit`/`taps`/`span`, never calls the variant's `observe`. Probe on kMeans: only `race/*/model/assignments` recorded; inertia, centres, labels, moved all lost, although the contract lists them |
| `sweep` trials                                      | present, apart   | each trial is its own session; tapes sit in the state (`keep`), not as child runs (`runTree` shows none)                                                                                                                                            |
| Events inside one step                              | present, untyped | `ctx.emit` messages, read with `subSteps<E>` (`trace/query.ts`); the payload type is asserted by the reader                                                                                                                                         |
| A numeric series inside one step (inner iterations) | missing          | one value per path per step (conformance rule R10, `trace/observables.ts`); line-search trials are one JSON message                                                                                                                                 |

### B. What gets recorded, and what it costs

Affects: everything with long runs: RL, bandits, stream learners, samplers, trainers.

| item                                                                                               | verdict           | what and evidence                                                                                                                                                                                                  |
| -------------------------------------------------------------------------------------------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Choose paths; every n, log-spaced, on an event; summary or full; keep last n; byte budget per path | present           | `Log({every, detail, budget, keep})`, `trace/contract.ts`                                                                                                                                                          |
| Skip work nobody asked for                                                                         | present           | `ctx.wants`, dear derived paths, `channelWriter`                                                                                                                                                                   |
| Cost of recording                                                                                  | present           | numbers above                                                                                                                                                                                                      |
| Very long runs                                                                                     | **weak (silent)** | after `maxEvents` 1,000,000 (`trace/policy.ts:69`) every later event is dropped with no mark (`trace/tracer.ts:249`). Probe: 1.1M steps with `keep: 'last'` holds step 999,998 as "last"; the run ends `completed` |
| Typed channels in summary form                                                                     | missing           | a typed choice is always `detail: 'full'` (`trace/channels.ts:309`)                                                                                                                                                |
| Record only when something happens (for example the 50 steps before the loss jumps)                | missing           | schedules see the step number or an event, not a value                                                                                                                                                             |
| Part of a tensor (chosen rows, units, items)                                                       | missing           | the whole tensor or its summary                                                                                                                                                                                    |
| Per-layer gradients, parameters, tapped activations in trainers                                    | present           | `nn/training/fit.ts:447-480, 832`                                                                                                                                                                                  |

### C. Sessions, stepping back, replay, earlier models

Affects: all estimators, agents, plain algorithms.

| item                                         | verdict          | what and evidence                                                                                                                                                                                                                                                                                            |
| -------------------------------------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Advance, seek, fork, probe, lazy checkpoints | present          | `trace/session.ts`; 110 of 112 estimator sessions tried can step back                                                                                                                                                                                                                                        |
| Which cannot step back                       | weak             | `linear.ransacRegressor`, `learn.puClassifier` ("no checkpoint"); any algorithm without `serialise` unless `past: false`                                                                                                                                                                                     |
| Model or policy at an earlier step           | present          | `fittedAt(t)` (`learn/bases/iterative.ts:188`), `agentAt`, `policyAt` (`learn/bases/agent.ts`)                                                                                                                                                                                                               |
| Fork with a new seed                         | **weak (wrong)** | `fork` spreads `options`, which still holds `key`; the new seed is ignored (`trace/session.ts:485-493`). Estimator and agent sessions always pass a key (`learn/bases/_iterative.ts:206`, `agent.ts:382`). Probe: Q-learning forked at episode 20 with seeds 2 and 999 repeats the parent's episodes exactly |
| Typed queries on a session                   | not exposed      | `fittedAt(t).query(x).observed` works; the session has no `observed`. `readChannel(session.run(), estimator.channels.fit, name)` already works                                                                                                                                                               |
| Re-run a window with more recorded           | **not exposed**  | `session(s.method, {key, config, start: {state: s.stateAt(3), t: 3}, logs: 'all'})` gives 45 events where the parent had 3, same end state. `estimator.session` drops `start`, `fork` takes no `logs`, and the caller must have chosen the key                                                               |
| `stop` on estimator and agent sessions       | weak             | `extendSession` copies the other members, not `stop` (`learn/bases/_session.ts:16-45`)                                                                                                                                                                                                                       |
| One-call `fit`                               | weak             | no checkpoints (`past: false`), so nothing to seek; with nothing switched on the tape is empty (linearModel: 0 events)                                                                                                                                                                                       |

### D. Saved runs, types, names

Affects: everything saved to a file or sent from a worker; divergence in any optimiser or network.

| item                            | verdict                        | what and evidence                                                                                                                                                                                                                                            |
| ------------------------------- | ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Export and parse a run          | present                        | `exportRun`, `parseRun`; page tape files with stored probes (`packages/render/src/producer/tape.ts`)                                                                                                                                                         |
| Run holding NaN or Infinity     | **weak (cannot be read back)** | JSON writes `null`; the schema wants a number (`trace/events.ts:272`). Probe: `parseRun(exportRun(run))` throws. So a diverged run is the one you cannot reload                                                                                              |
| Seed and key                    | **weak (wrong)**               | a keyed session writes `seed: 0`; the key is nowhere. kMeans fits with seeds 7 and 99 both read `cluster/kmeans:0`, seed 0. In a second probe (a small random walk) `seek` on the saved run with that seed gave 3.53 where the live state was 4.16, silently |
| Configuration                   | weak                           | only the knobs of the hyperparameter space                                                                                                                                                                                                                   |
| Which data                      | missing                        | no shape, row count or fingerprint                                                                                                                                                                                                                           |
| Feature, class, row names       | missing                        | tables name dimensions; the data's `featureNames` reach only the decision-surface probe (`learn/bases/kinds.ts:61`); none are in the run                                                                                                                     |
| Channel types                   | weak                           | the tape has description, unit, direction, role, shape; the value type and dimension names need the estimator's table in code                                                                                                                                |
| A live session from a saved run | missing                        | `ReplaySession` replays events and stored probes; `stateAt` and `fork` are unavailable                                                                                                                                                                       |

### E. Comparing two runs

| item                                               | verdict | what and evidence                                                                                                  |
| -------------------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------ |
| Config, seed, version, status, end-summary metrics | present | `diffRuns`, `trace/query.ts:327`                                                                                   |
| Series against series; first step they differ      | missing | searched the engine and render for `firstDifference`, `firstDiff`, `compareRuns`, `alignRuns`, and read `diffRuns` |
| Several runs in one tape                           | weak    | `mergeRuns` concatenates; identical run ids cannot be told apart (row D)                                           |

### F. Intervening, and the values going in

| item                                       | verdict               | what and evidence                                                                                                                                                                                    |
| ------------------------------------------ | --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Change configuration from step t           | present               | `fork(t, {config})`                                                                                                                                                                                  |
| Stop on a condition                        | present               | `On(hook)` on event paths, stop conditions                                                                                                                                                           |
| A hook that reads or edits state           | missing               | `HookContext` is `t, path, context, run, log, stop` (`trace/contract.ts:339`)                                                                                                                        |
| Edit the state at t and carry on           | not exposed           | `start` on `session(method, ...)`, not on estimator sessions                                                                                                                                         |
| Replace a value inside a network           | present for one model | `SiteHook` (`explain/residual.ts:55`), steering and patching on the opened transformer                                                                                                               |
| The same for any `Module`                  | not exposed           | `tap` calls `ctx.taps.tap` and returns its own `value`, so a returned replacement is ignored (`nn/module/module.ts:117-123`)                                                                         |
| Compiler checks values of direct `ctx.log` | missing               | 1117 `ctx.log` calls in 205 files take any value; 62 typed writes (`channelWriter`, `report.at`) are checked. Path names are checked in both. Typed values are validated when read, not when written |

## 2. Old plans

| plan item                                                             | state                           | evidence                                                                                                                                                  |
| --------------------------------------------------------------------- | ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| strategy.md 9.1: `Session`, `sessionFrom`, named probes               | partly                          | session and probes exist; no `sessionFrom` anywhere; replay of files only                                                                                 |
| strategy.md 4: fork "continues exactly unless the seed changes"       | **not done** for keyed sessions | row C                                                                                                                                                     |
| strategy.md 9.2: every algorithm serialises                           | nearly                          | 110 of 112 estimator sessions                                                                                                                             |
| strategy.md 9.3: RL on the tape                                       | partly                          | `agentAt`/`policyAt` exist; `TrainState` still keeps its own checkpoints (`rl/training.ts:64,84`); no `greedyEpisodes` or `tabularSnapshot` probe by name |
| strategy.md 9.4: the Trainer                                          | done                            | `defineTrainer`, `observableTrainer`                                                                                                                      |
| strategy.md 9.5: records from the tape, retire `collecting`           | partly                          | projections exist; `collecting` still used (`linear/solvers.ts`, `learn/explained.ts`)                                                                    |
| strategy.md 9.6: setups and hub                                       | dropped                         | hub retired                                                                                                                                               |
| strategy.md 9.7: `make artefacts`                                     | not done                        | no Makefile target                                                                                                                                        |
| design/live-run-without-copies.md                                     | done                            | indexed tape, lazy checkpoints, worker deltas (`packages/render/src/producer/remote.ts:135`). No algorithm declares `persistent` yet                      |
| design/sub-step-events.md                                             | done                            | `subSteps`                                                                                                                                                |
| methods-catalog 7.7, 7.8: selective logging, `fittedAt`               | done                            | rows B, C                                                                                                                                                 |
| methods-catalog 6.4: compare two sessions                             | engine side not done            | row E                                                                                                                                                     |
| methods-catalog 6.11: studies that run studies                        | weak                            | row A                                                                                                                                                     |
| algorithm-gaps LE1: cross-validation and search on `sweep`/`race`     | not done                        | `sweep`, `race` have no library callers                                                                                                                   |
| algorithm-gaps OP1: line search as a nested child run                 | done another way                | a `lineSearch` message; no nesting                                                                                                                        |
| structure.md:481: inner algorithms are child runs                     | true only outside sessions      | row A                                                                                                                                                     |
| channels.md 7.1: non-finite numbers on tensor events                  | not done                        | row D, and metric events too                                                                                                                              |
| channels.md 7.3: live sessions with observed queries                  | partly                          | `fittedAt(t).query` yes, session `observed` no                                                                                                            |
| ml-concepts OMAI_ENGINE_GAPS.md: step-level state for stepped methods | machinery enough                | what is asked is mostly per-method events (family reports)                                                                                                |

## 3. New ideas no plan has

(Searched the plan files for each; none found, unless a part is noted.)
1. **Zoom**: run cheaply, then ask `session.record(from, to, logs)`. The strategy states the principle ("never chosen
   in advance"); no plan has the call. Also removes most of the pain of the million-event cap.
2. **Trigger recording**: keep a short window in memory and write it out when a condition fires.
3. **First difference**: `firstDifference(runA, runB, tolerance)` returning step, path, both values.
4. **Replay check**: re-run a saved run from its checkpoints and report the first recorded value that no longer
   reproduces. Catches version drift and platform faults such as the Node Maglev one.
5. **Run card**: key, full hyperparameters, data shape and hash, column and class names, in the `run` event. Filled
   where the base already has them; no new duty on any method.
6. **Edited fork**: `fork(t, {state: edit(state)})`: set a centre, clear a momentum buffer, give a bandit a false
   history, and watch.
7. **Taps that answer back**: honour the value `tap` returns, so ablation and patching work on any network.
8. **Inner series**: `ctx.child(name)` that records an inner solve's ordinary paths under `step/name`, at summary
   level unless asked.

## 4. Top five

| #   | what                                                                                             | lets someone find out                                                                                             | size                         |
| --- | ------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| 1   | Honest runs: fork with a new seed branches; the key and true seed go on the tape; run ids differ | whether an outcome was luck: same state at step t, many futures. Which run is which. Resume a saved run correctly | small                        |
| 2   | Inner and variant runs keep their record inside sessions and `race`; readers default to the root | what the inner solver, the fold, the trial or the raced method did inside an outer step                           | medium                       |
| 3   | Zoom: re-run any window with full recording (parts exist)                                        | exactly what happened inside the step where things went wrong, without recording everything                       | small                        |
| 4   | Saved runs read back whole: NaN/Infinity, data shape and names, configuration                    | why a diverged run diverged; what a tape from last month was, without the code that made it                       | small (non-finite) to medium |
| 5   | Change and compare: edited-state forks and taps, plus first difference                           | what a single centre, weight, activation or decision causes, and where two runs part                              | medium                       |

Not proposed: new mandatory fields, rules or checks for methods.

## Limits of this account

- Probes are single small cases. The 112-session sweep used one tiny dataset; estimators needing other data shapes were
  not tried. The `ctx.log` and typed-write counts are text searches.
- `docs/completeness` and `docs/probprog` were only searched by keyword.
