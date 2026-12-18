# Capability map: what can be observed, 2026-12-17

What the library can show about what happens inside its methods: what is there, what is weak, what is computed and
thrown away, and what is missing. It combines five read-only surveys (one per area, in [capability/](capability/)), a
survey of missing methods and a scored pass over every indexed method. It is read from the joined release branch. The
faults marked "reproduced" were run; everything else was read from code, and "missing" means a search found nothing.

Ground rules from the owner: visualisation and outside users are not the concern, and nothing new is made mandatory.
Every item below is opt-in.

## The short answer

Recording exists almost everywhere. What is thin is what gets recorded.
- Much of what explains a result is computed and then dropped.
- The decision a method takes is often not recorded, only its score.
- Looking back into an earlier step, into an inner run, or across two runs is weak.

## Faults found

| Fault                                    | What goes wrong                                                                              | Checked             |
| ---------------------------------------- | -------------------------------------------------------------------------------------------- | ------------------- |
| Forking an agent session with a new seed | the parent's key wins, so both forks repeat the parent (`trace/session.ts`, `fork`)          | reproduced          |
| Seed of a saved run                      | a keyed session writes `seed: 0`; seeking with that seed gives another state (3.53 for 4.16) | reproduced          |
| A run holding NaN or Infinity            | `parseRun(exportRun(run))` throws, so a diverged run cannot be reloaded                      | reproduced          |
| More than 1,000,000 events               | recording stops with no mark and the run still ends `completed`                              | code read           |
| CSV with numeric columns                 | numbers are read as categories, with no error                                                | tried by the survey |

The first, as code:

```ts
const session = method.session({ seed: 1, mode: 'eager' })
const first = session.fork(20, { seed: 2 })
const second = session.fork(20, { seed: 999 })
first.advance()
second.advance()
// Today all three play the same episodes.
```

## Five patterns across areas

1. **Computed, then dropped.** The solver inside `linearModel` records step halvings or gradient norms that the model
   does not pass on. The linear Kalman filter computes covariance, innovation and gain at every step and records none.
2. **The choice is not recorded.** Agents record values and probabilities but not the action taken; Bayesian
   optimisation and TPE record the score but not the point tried.
3. **A past step cannot be asked.** `session.fittedAt(t)` answers without `observed`; the agent probes exist only
   through `defineAgentMethod`.
4. **Inner runs lose their record.** Inside a session, child paths are dropped or mixed with the parent's; `race`
   keeps little of each variant.
5. **One name means several things, or one thing has several names.** `query/std` is four different quantities; the
   temporal difference error has three names across the two training loops.

## By area

| Area                           | Present                                                                                   | Weak                                                                                       | Computed, not exposed                                                                                                 | Missing                                                                                                        |
| ------------------------------ | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Classical models               | per-feature contributions for 98 of 251; solver counters                                  | 28 record nothing in fit, 29 only a counter or objective; `linearModel` only its objective | DBSCAN and OPTICS core points, t-SNE and UMAP bandwidths, SMO bias, robust row weights, forest proximity              | contributions on trees and forests (TreeSHAP exists but no model can be asked), standard errors of GLM answers |
| Deep learning and optimisation | activations on main layers, loss and gradient norm, direct solvers' line searches         | an estimator fit cannot ask for what the training loop computes                            | gradient norm and update size per parameter, dead units, optimiser moments, solver diagnostics behind the solver slot | a divergence locator, an autoencoder or graph trainer, lens and probes on the library's own sequence models    |
| Probabilistic and time series  | samplers, particle filter, changepoints, nested sampling, resampling tests                | the linear Kalman filter shows less than the nonlinear ones                                | leapfrog counts, which factor message passing damped or skipped                                                       | k-hat on the tape, ELBO per variable, state posteriors during Baum-Welch                                       |
| Decisions and search           | learn and act channels on 78 of 81 agents; step metrics in searches and games             | mostly scores and counters; probes computed on demand are barely used                      | tree-search visits, MAP-Elites archive, genetic population, CFR strategy, POMDP alpha vectors                         | the action and state taken, the point Bayesian optimisation tried, why SAT said no                             |
| The recording machinery        | cheap flat recording (about 12 bytes per tensor number), sessions that step back and fork | runs inside runs; saved runs                                                               | re-running a window with more recorded                                                                                | a live session from a saved run, the first difference between two runs, forking from an edited state           |

## Against the old plans

- **Done:** most of `algorithm-gaps.md`; the vision and signal audits; most of what the site asked for as functions.
- **Not done:** residuals and leverage on linear models; `observed` on a session (decision 64); channel tables for plain
  algorithms (decision 61); Kalman covariance, gain and innovation tracks; optimiser tracks; fixed-state Q values;
  model-based step errors.
- **Stale:** the methods catalogue's track names belong to the retired methods layer, so check by content, not by name.

## Ideas that no plan has

- The first step and path at which two runs differ.
- Zoom: run cheaply, then re-run one window recording everything.
- What if: force another action or setting at step `t` and replay with the same keys.
- How settled a decision was: ask the same state with many keys.
- A divergence locator that names the first non-finite value.
- One answer for "which training rows decided this", and one for "how surprising was this observation".
- Costly measures as on-demand probes, so they cost nothing until asked for.

## Methods that are missing altogether

The first three of twenty: typed CSV reading (small), one forecasting object with a backtest (medium), one recommender
object (medium). The full ranked list is in [capability/method-gaps.md](capability/method-gaps.md).

## How complete the 1,150 indexed methods are

| Point                                | Yes  | No  | Unknown |
| ------------------------------------ | ---- | --- | ------- |
| Records typed values (one is enough) | 1120 | 21  | 9       |
| Runs step by step                    | 971  | 88  | 91      |
| Ends with an honest status           | 397  | 41  | 712     |
| Checked against a reference          | 306  | 2   | 842     |

"Unknown" means the code alone could not decide it. `learn` is the weakest area: 53 of its 139 methods cannot be
stepped, and it holds all 41 methods that record no end status.

## Order of work, recommended

1. **The faults.** Fork seed, saved seed, non-finite runs, the silent cap, CSV types.
2. **Record what is already computed.** Solver records through the solver slot, Kalman internals, linear and GLM
   internals, the action taken and the point tried, search and solver state, the small classical states. Each is small
   and independent.
3. **Look back and compare.** `observed` at step `t`, sessions for any observable agent, inner runs that keep their
   record, the first difference between two runs.
4. **Go deeper.** Tree contributions, training internals and probes, the divergence locator, naming the failing factor,
   approximation quality.

Not now: drawing and generic views, new required fields or checks, the twenty method gaps beyond the CSV fault.

To go big safely: one lane per area, each first doing one item end to end as a trial, then the rest once that shape has
proved sensible. Local tests in the lanes, one join, one full check.

## Open decisions

### 1. Fix the faults before this release?

**Recommendation:** yes, the four recording faults. **For:** each gives a wrong or lost answer without saying so.
**Against:** the affected tests run again and the release waits.

### 2. Start with "record what is already computed"?

**Recommendation:** yes. **For:** the numbers exist, so the work is small, and nothing becomes mandatory. **Against:**
every new channel is a name to keep, which is how things become fickle; add only what answers a question someone has.

### 3. Settle looking back and inner runs before the lanes start?

**Recommendation:** yes, one agent tries both on one method first. **For:** they change shared bases that every lane
uses. **Against:** the lanes start later.

### 4. Forecasting and recommending in this phase?

**Recommendation:** after it. **For:** they are new surfaces, not observability. **Against:** they are the gaps a user
of the library would notice first.
