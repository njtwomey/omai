# Observability audit: dynamics

Written 2026-12-16 on branch `agent-o8a-dynamics` (from main at `8d5420845`). Audit and conformance in one pass over `packages/engine/src/lib/dynamics`: the case table, its generated exemptions,
the test, a `simulation` kind in the helper and a few quantity tags are in the branch, and this document says what they found. The definitions (what an observable is, the checklist items, the quantities) are
in [README.md](README.md); the pilot is [optim-linear.md](optim-linear.md) and the previous rounds [learn.md](learn.md) and [nn.md](nn.md). Gaps here are `D-F01` to `D-F12`, bugs are `D-B1` and `D-B2`, and each gap
names the pilot finding it repeats. This round searched the library before writing anything: the observables helper and its case builders, `testing/learn.ts` and `testing/supervised.ts` (fixtures of their own tests, not needed),
the pilot, learn and nn case tables, `divergedIfNotFinite` (`trace/algorithm.ts`) and the way optim tags its root solvers. It reused `contractCase` (for the online and simulation rows too), `solverCase`, `bayesianCase`, `failureFixture`,
`observableSuite`, the exemption machinery and `metricsOfQuantity`. The only addition to the helper is the kind `simulation` (section 8).

## 1. Numbers

| what                                                    | count                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| source files in the slice (no tests, no barrels)        | 94 (33,404 lines)                                                                                                                                                                                                                                                                                                                                                                                                                    |
| entries tagged `@index algorithm` or `@index estimator` | 55 algorithms, no estimators: top level 4, `automata` 11, `celestial` 4, `control` 8, `filtering` 10, `fractals` 6, `ode` 5, `pde` 7. The folder also indexes 109 functions that run no tracer (orbits, Lyapunov exponents, bifurcation diagrams, classifiers of fixed points)                                                                                                                                                       |
| cases                                                   | 65: the 55 indexed algorithms, five exported algorithms the index leaves out (`poissonAlgorithm`, `heatAlgorithm`, `symplecticAlgorithm`, `orbitAlgorithm`, `continuationAlgorithm`) and five configurations (`solveIvpAlgorithm:events`, `:rejects`, `nBodyAlgorithm:close`, `lightRayAlgorithm:captured`, `waTor:extinct`: each reaches an event the base row never does). By kind: 45 simulation, 12 solver, 7 Bayesian, 1 online |
| how they run                                            | 46 natively (a schema filled by `observe`), 18 through an exported contract logged by `ctx.log` (run as a session of a method), 1 with neither (`flowAlgorithm`: it records nothing, D-F04)                                                                                                                                                                                                                                          |
| indexed, not covered                                    | 0: every indexed method runs under a tracer                                                                                                                                                                                                                                                                                                                                                                                          |
| rows with a skip (a judgement, with its reason)         | 23: 5 skip R3, 5 skip R3.objective, 7 skip R3.stop, 6 skip R1.never-emitted (section 3)                                                                                                                                                                                                                                                                                                                                              |
| rows with a failure fixture                             | 21: 19 end `diverged` and 2 end `failed` (`solveIvp`, the L-system), each with a reason. Before the fixes 13 of the first 19 did not (D-F01, D-F03); the light ray and the L-system rows are new                                                                                                                                                                                                                                     |
| rows exempt today                                       | 5 of 65, over 2 rule parts (section 10; at the audit 45 of 65, 76 entries over 9)                                                                                                                                                                                                                                                                                                                                                    |
| metrics declared in the 65 runs                         | 197, all described; 35 with a direction, 1 with a unit; 19 declarations tagged with a quantity (14 in source, in 13 methods)                                                                                                                                                                                                                                                                                                         |
| tensors declared                                        | 71, 53 with a shape                                                                                                                                                                                                                                                                                                                                                                                                                  |
| messages declared                                       | 17 (events); four of them have no description (D-F06)                                                                                                                                                                                                                                                                                                                                                                                |
| end statuses of the healthy runs                        | completed 36, converged 27, stopped 2; no failed or diverged one                                                                                                                                                                                                                                                                                                                                                                     |
| ends that carry a reason                                | 38 of 65: 27 are the runner's text for a run that reached its budget and 11 are the algorithm's own (`flowAlgorithm` and the four methods on it, n-body twice, RLS, the conservation law, `solveIvp` twice, the captured light ray); before the fixes no algorithm of the domain set `reason`. `divergedIfNotFinite` is in the `done` of 12 methods (D-F01)                                                                          |
| runtime                                                 | the test runs in 1.1 s with its imports at one worker; the 65 runs together take 0.34 s, the slowest `pontryaginAlgorithm` at 42 ms                                                                                                                                                                                                                                                                                                  |

## 2. How the methods run, and what the bases give

The folder has no one base: its methods were written as separate loops. Five shared pieces were read once; the rest is one loop per method.

| base                                                                                           | methods                                                                                                                                                                                      | what it gives                                                                                                                | what is missing                                                                                                              |
| ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `flowAlgorithm` (`ode/flow.ts:68`)                                                             | itself, `kuramoto`, the restricted three-body, MRAC, the light ray                                                                                                                           | a fixed-step Runge-Kutta loop with a `stop` test and an `observe` hook (`:42`, `:87`) the wrappers use to log their contract | no schema and no tape of its own (D-F04); `done` is a step count (`:90`), so NaN ends `completed` (D-F01); no reason (D-F03) |
| the time-stepping PDE base (`pde/finite-difference.ts:129,152`: `STEP_SCHEMA`, `observeState`) | `heat1d`, `wave1d`, `advection1d`, `heatAlgorithm`                                                                                                                                           | native `t`, `norm`, `max`, `u`; a `failed` flag that ends `diverged`                                                         | a second name set `pde/*` (D-F05), `converged` at the end time (D-F02), no shape on `u` (D-F07)                              |
| `filterSchema` and `observeFilter` (`filtering/nonlinear.ts:266,288`)                          | the extended, unscented and ensemble Kalman filters                                                                                                                                          | `logLikelihood` (tagged `evidence`) and the state `x`                                                                        | a second name set `filter/*` (D-F05), `converged` after the last observation (D-F02), no shape on `x`                        |
| `automata/_core.ts`                                                                            | the 11 automata and agent models                                                                                                                                                             | helpers only (a state codec, torus indices, a board hash)                                                                    | each automaton declares its own schema; none has a stop test, so all end at the budget (D-F06)                               |
| the contract algorithms (18 rows)                                                              | the boundary value problems, shooting, Kepler, the light ray (twice), n-body (twice), three-body, `kuramoto`, `rls`, MRAC, `place`, Pontryagin, H-infinity, PELT, binary segmentation, BOCPD | an exported `defineContract` with described paths, run as a session                                                          | nothing second: they have no native schema (the R1.undeclared rows are native ones, D-F05)                                   |

Of the 65 rows, 45 are simulations of a system forward in time (the integrators, the PDE steppers, the celestial runs, the loops of the controllers, the agent models, the automata and the fractal generators), 12 are solvers (root-finders, a relaxation, optimisers of
a trajectory and a likelihood, the changepoint searches), 7 are Bayesian filters and 1 is an online learner (RLS).

## 3. Judgements: where a rule does not apply, and what the end of each sub-folder means

A skip is a permanent judgement with its reason in the row. **R3 does not apply to the 45 simulations** (the kind, section 8): a simulation has no objective and no stop test. R3 reaches 19 of the other 20 rows (12 solvers and 7 filters; the online row, RLS, is n/a by its kind, README 5.2):
- **R3, whole (5):** `solveBvp` (a collocation mesh refined until the residual is below the tolerance), H-infinity bisection (a bracket on the optimal level), PELT and binary segmentation (an exact dynamic programme and a greedy splitting: no iterate), and `poisson`
  (a relaxation of a linear system A u = f). None minimises anything, and a residual norm is untagged by README 2.8.
- **R3.objective (5):** the two shootings, Kepler's equation, pole placement and Pontryagin: each solves F(x) = 0.
- **R3.stop (7):** the Kalman filters, the two particle filters and BOCPD make one pass over their observations: there is no iterate to be stationary at, and they end when the series does.
- **R1.never-emitted (6):** `rejected` and `event` of `solveIvp`, `ray/captured`, `bodies/close` and `world/extinct` are emitted only when the event happens; each skip names the row that makes it happen.
- Held to R3 in full: iLQR and EM (the objective passes by the tag; the stop value fails: D-F08). Held to the stop only: the two shootings, Kepler, placement and Pontryagin (it fails for all but placement, whose `place/change` is tagged). Held to the objective only: the seven filters (it passes by the tag).

What "converged", the reason and a failure mean, by sub-folder (the end each method had at the audit; the gaps are in section 5, and D-F01 to D-F03 are fixed since):

| sub-folder  | how a run ends                                                                                                                                                                                                                                               | what`converged` means                                                                                                                                                                                                      | what a failure looks like                                                                                                                              |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ode`       | `solveIvp` ends `completed` at the end of the interval, `stopped` on a terminal event, `failed` when the integrator gives up (`solve-ivp.ts:591`); `flow` by its step count                                                                                  | the boundary residual is below the tolerance (`solveBvp`, two shootings)                                                                                                                                                   | `solveIvp` ends `failed` with no reason; `flow` with NaN ends `completed`                                                                              |
| `pde`       | the time steppers at their end time or step count; `poisson` when the relative residual reaches the tolerance                                                                                                                                                | the same words for two things: the residual (`poisson`) and "the steps are done" (the steppers: D-F02)                                                                                                                     | heat, wave, advection, spectral and finite volume end `diverged` on a non-finite field; finite element and Fokker-Planck have no clause for it (D-F01) |
| `celestial` | n-body and three-body by step count; the light ray `stopped` when captured, `completed` at its budget                                                                                                                                                        | Kepler's equation: the error is below the tolerance                                                                                                                                                                        | coincident bodies: NaN and `completed` (D-F01)                                                                                                         |
| `control`   | the loops (PID, MPC, relay, MRAC) by their duration; iLQR when the relative cost reduction is below the tolerance, `stopped` when the damping reaches its cap (`trajectory.ts:378`); pole placement when the determinant stops changing (`placement.ts:522`) | the stop test of iLQR, placement, Pontryagin (miss below tolerance, `indirect.ts:342`) and H-infinity (bracket, `robust.ts:369`); for PID, MPC and the relay it is the duration (D-F02); MRAC, on `flow`, ends `completed` | a blown-up loop ends `converged` with NaN (PID) or `completed` (MRAC)                                                                                  |
| `filtering` | the filters after their last observation; EM when the relative change of the log-likelihood is small (`em.ts:181`); PELT when every end is processed; binary segmentation when it has the changepoints asked for                                             | EM only; for the other eight it is the end of the series (D-F02)                                                                                                                                                           | an observation that rules out every particle: `ess` and `logEvidence` NaN, `converged`                                                                 |
| `automata`  | none has a stop test: every run ends at its budget                                                                                                                                                                                                           | not used                                                                                                                                                                                                                   | not applicable; the events `life/stabilised`, `city/settled` and `world/extinct` say the run is over and it goes on (D-F06)                            |
| `fractals`  | the deterministic IFS when a step changes nothing (`ifs.ts:361`); the others by iteration count or budget; `mapCloud` `diverged` when an orbit leaves (`attractors.ts:116`)                                                                                  | the IFS: a fixed point of the pixel map                                                                                                                                                                                    | `lSystem` throws at 4 million characters (D-F10)                                                                                                       |
| top level   | the epidemic `converged` when no one is exposed or infectious (`epidemics.ts:243`); boids by budget; RLS `completed` at its last observation (`identification.ts:821`)                                                                                       | the epidemic has burnt out (no one is exposed or infectious)                                                                                                                                                               | RLS with a NaN observation ends `completed`                                                                                                            |

## 4. Quantities: tagged, left alone, and the names

Tags this round (additive; no name, description or value changes): 14 declarations in 13 methods.
- **objective (3):** `cost` of iLQR, `logLikelihood` of EM (which it maximises) and `pelt/F` (the optimal penalised cost of the series so far; at the last step it is the objective of the segmentation).
- **evidence (6):** `logLikelihood` of the Kalman filter, in the native schema of the extended, unscented and ensemble filters and as `filter/log-likelihood` in their contract; `logEvidence` of the two particle filters and `pf/log-evidence` in the contract; `bocpd/log-evidence`.
  The Kalman filter's is exact; the nonlinear and particle ones are approximations of the same quantity (a linearisation, a Monte Carlo estimate), and the tag does not say so: the description does not either (a note for the owner).
- **step (2):** `h` of `solveIvp` and `alpha` of iLQR. **evaluations (1):** `nfev` of `solveIvp` (cumulative). **change (2):** `place/change` and `set/changed` of the deterministic IFS (a count of pixels, the stop test reads it).
- **Left untagged, because not exactly the quantity:** every residual norm (`bvp/residual`, `shoot/miss`, `shot/miss`, `kepler/residual` and `kepler/error`, `system/residual`, `poisson/residual`: README 2.8 left them at the audit, and this domain has six methods whose stop value is one: D-F08; all but `kepler/error` are tagged `residual` since);
  `hinf/bracket` and `hinf/achieved`; the gain of binary segmentation; `place/conditioning`; iLQR's `mu` and `expected`; the `cost` of MPC (the optimum of a different problem each step); the PDE `norm`, `max` and `mass`; the invariants of the celestial runs
  (`energyDrift`, `jacobiDrift`, `angularMomentum`: D-F09); `rls`'s `fit/error`; the tracking error and the control of the loops; the polarisation of the boids; every metric of the automata and the fractals; `t` and `rejected`, `order`, `error` of `solveIvp`
  (`error` is the local error estimate: a step quantity, not the objective).

Name variants new against the pilot's table, mapped onto the quantities. Counts are declarations in the 65 runs.

| quantity                              | names in dynamics                                                                                                                                     | new against the pilot                                                                                                                                                                 |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| objective                             | `cost` 1, `logLikelihood` 1 (EM), `pelt/F` 1                                                                                                          | `logLikelihood` and `pelt/F`; `cost` is the pilot's name. EM maximises, iLQR and PELT minimise: each carries a direction                                                              |
| stationarity                          | none                                                                                                                                                  | no method of the domain has a first-order stop test                                                                                                                                   |
| step                                  | `h` 3 (the three `solveIvp` rows), `alpha` 1                                                                                                          | `h`                                                                                                                                                                                   |
| change                                | `place/change` 1, `set/changed` 1                                                                                                                     | both: the first is a relative change of a determinant, the second a count of pixels                                                                                                   |
| evaluations                           | `nfev` 3                                                                                                                                              | none (the pilot's)                                                                                                                                                                    |
| evidence                              | `logLikelihood` 4 (Kalman, EKF, UKF, EnKF), `filter/log-likelihood` (contract of the three), `logEvidence` 2, `pf/log-evidence`, `bocpd/log-evidence` | `logLikelihood`, `filter/log-likelihood`, `pf/log-evidence`, `bocpd/log-evidence`; `logEvidence` is the pilot's                                                                       |
| time of the system (not a quantity)   | `t` (`solveIvp`, finite element, spectral, Fokker-Planck, `conservationLaw`), `pde/t`, `bodies/t`, `mass/t`, `oscillators/t`                          | five names for one thing; unlike a step count, time is the independent variable and a viewer's x-axis, so it could have one name (not a quantity of README 2.8: a note for the owner) |
| position in the work (not a quantity) | `generation/n`, `image/iteration`, `basin/iteration`, `pelt/end`, `place/sweep`, `binseg/split`                                                       | all of them (O-F07 again)                                                                                                                                                             |

## 5. Ranked gaps

Ranked by value, then cost. Cost: S under an hour a method, M a day for a family, L days or a core change. A gap with no rule behind it has no exemption: the harness cannot see it.

### D-F01. A non-finite state ends `completed` or `converged`, not `diverged` (O-F08, L-F03, N-F03; R7.failure 12 rows; bug D-B1)

Status: fixed in "dynamics: a non-finite state ends the run diverged, and the changepoint searches refuse a non-finite series". Binary segmentation and PELT take the invalid-input half of the gap: a series with a NaN or an infinity throws `OmaiError('value')` at construction (the failure convention), and a number that turns non-finite during a run (a cost that overflowed) ends it `diverged`. The audit's PID fixture (a gain of 1e30) only grew the output to 1e298 and never turned non-finite; the fixture now uses 1e300. BOCPD, which that round left unguarded (a log evidence of -Infinity or NaN ended `completed`), was fixed in "dynamics: Bayesian online changepoint detection with a non-finite evidence ends diverged"; it does not yet refuse a NaN at construction.
- **Value** high (a run that says it finished with NaN on the tape). **Cost** S each; one change in `flowAlgorithm` serves the base and its four wrappers. **Size** 12 rows with a fixture, and the light ray by reading.
- **Evidence.** Ends `completed` with NaN: `flowAlgorithm` (`ode/flow.ts:90`: `done` is a step count) and the four methods on it: `kuramoto` (`synchronisation.ts:296`), the restricted three-body (`celestial/three-body.ts:313`), MRAC (`control/adaptive.ts:161`) and
  the light ray (`celestial/geodesics.ts:268`, no fixture); n-body with two bodies at one point, where the force is infinite (`celestial/nbody.ts:391`); RLS with a NaN observation (`identification.ts:821`). Ends `converged` with NaN: finite element (`pde/finite-element.ts:454`),
  the PID loop (`control/pid.ts:245`, `y` NaN), both particle filters (`filtering/particle.ts:365`: `ess` and `logEvidence` NaN when every particle is ruled out), PELT (`filtering/changepoint.ts:485`, `F` NaN) and binary segmentation (`:655`: a series with a NaN ends it at step 0). Right today: the five PDE steppers with a `failed` flag (`finite-difference.ts:152`, `spectral.ts:455`, `finite-volume.ts:287`), `mapCloud` (`attractors.ts:116`) and `orbit` (`maps.ts:416`) end `diverged` with the runner's reason.
  Only non-finite is tested: an unstable explicit wave or advection scheme grows to about 1e9 and still ends `converged`.
- **Fix.** `divergedIfNotFinite` as the first clause of `done` in `flowAlgorithm` (on its state), and one line each in n-body, RLS, finite element, the PID loop, the particle filters, PELT and binary segmentation.
- **Same as the pilot.** O-F08, L-F03 and N-F03: the helper exists and no method of this folder uses it.

### D-F02. `converged` is the end of 18 runs that tested nothing (no rule; checklist S10, C5)

Status: fixed in "dynamics: a run that ends on its own count is completed, not converged, and says so" (the owner's decision: they say `completed`). The 18 rows of the evidence were confirmed by running the table: they are the only rows of the folder that ended `converged` without a test. Each now ends `completed` with a reason, and its tape and step count are unchanged. Binary segmentation has two ends: with a penalty, "no split saves more than the penalty" is a test and stays `converged`; with a number of changepoints, reaching it (or having no segment left to split) is a count and is `completed`. The nine ends that test something, and the epidemic that burns out, stay `converged`. `stateSpaceFilterMethod` (probprog), which runs the particle filters, now ends its run `completed` too; the status of its posterior is probprog's own and is unchanged.
- **Value** high (the status is what a viewer shows first; "converged" says a tolerance was met). **Cost** S each, plus a look at what reads the status. **Size** 18 rows.
- **Evidence.** `done` returns `'converged'` when a step or observation count is reached: the four PDE steppers on the base (`finite-difference.ts:152`), spectral (`spectral.ts:455`), finite element (`finite-element.ts:454`), Fokker-Planck (`fokker-planck.ts:269`), the PID loop and the relay on it (`pid.ts:245`), MPC (`predictive.ts:309`), the extended, unscented and ensemble Kalman filters (`nonlinear.ts:287,517,660`), the two particle filters (`particle.ts:365`), BOCPD (`changepoint.ts:276`), PELT (`:485`) and binary segmentation (`:655`). The same event, "the run reached its own end", is `completed` in `conservationLaw` (`finite-volume.ts:287`),
  n-body (`nbody.ts:391`), RLS (`identification.ts:821`) and `flow` (`:90`). Nine ends do test something (`solveBvp`, the two shootings, Kepler, the deterministic IFS, H-infinity, iLQR, placement, Pontryagin).
  A `converged` end needs no reason (R4), so these 18 carry none.
- **Fix.** `completed` for an end reached by the run's own count, with a reason ("the end time was reached", "every observation filtered"), and `converged` only where a test fired. An owner decision on the vocabulary: the nn loops, which end by a step count, end `completed`.
- **Same as the pilot.** Nothing: the pilot's methods stop on a tolerance or a count and say which only by the reason (O-F01); here the status word itself is in question.

### D-F03. A run ends with no reason, and `solveIvp` drops the one it has (O-F01; R4.reason 11 rows, R7.budget 3, R7.failure 1)

Status: fixed in "dynamics: the runs that end by their own rule say why, and solveIvp passes on its message", for the ends that were `completed`, `stopped` or `failed` with no reason (the part that was one line each). A `converged` end still carries none, and the 18 runs of D-F02 are untouched.
- **Value** high. **Cost** S per algorithm. **Size** 11 rows.
- **Evidence.** No algorithm of the folder sets `reason` (the hook of `Algorithm`). `flowAlgorithm` (`:90`), `conservationLaw` (`:287`), n-body (`:391`), RLS (`:821`) and the methods on `flow` end `completed` with none; the light ray ends `stopped` when captured with none (`geodesics.ts:307`).
  `solveIvp` keeps the words in its state (`solve-ivp.ts:580-586`: "The solver successfully reached the end of the integration interval", "A termination event occurred") and its `done` (`:591`) does not pass them on; a failed run, whose state holds the integrator's message (`:164,191,490`), ends `failed` with no reason (R7.failure). The only reasons on the tapes are the runner's text for the budget (27 rows).
- **Fix.** A one-line `reason` for each end ("the end time was reached", "the ray was captured", "the last observation was filtered"); for `solveIvp` the message of the state.
- **Same as the pilot.** O-F01, L-F02 and N-F02.

### D-F04. The generic integrator records nothing (no rule; checklist M1)

Status: fixed. With no `observe` the bare integrator declares and records `t` and `y`.
- **Value** medium (every wrapper logs its own contract, so a viewer of those is served; a caller of `flowAlgorithm` itself gets an end event and nothing else). **Cost** S. **Size** one base.
- **Evidence.** `flowAlgorithm` has no `schema` and no `observe` (`ode/flow.ts:68-92`); the time and state reach the tape only through `options.observe` (`:87`), which the four wrappers set. The conformance test passes it (declared equals emitted: nothing equals nothing): it is a gap no rule sees, and the row is the only one of 65 with no metric, tensor or message.
- **Fix.** A default schema (the time `t` and the state `y` with its shape) filled when no `observe` is given.
- **Same as the pilot.** Nothing; the nearest is nn's N-F04 (an algorithm that declares nothing).

### D-F05. Declared twice under two name sets (O-F12; R1.undeclared 17 rows)

Status: partly. Both name sets are now declared (`withContract`), so the tape matches its schema. Whether to drop one set of each pair is a question for the owner: a consumer may read either.
- **Value** medium. **Cost** S per method, M for the PDE base. **Size** 17 rows.
- **Evidence.** Seventeen algorithms fill a native schema through `observe` and also log the paths of an exported contract through `ctx.log`, so a native run carries both. The time-stepping PDE base: `t`, `norm`, `max`, `u` native (`finite-difference.ts:74-101,129`) and `pde/t`, `pde/norm`, `pde/max`, `pde/u`, `pde/failed` by contract;
  the same in `conservationLaw`, Fokker-Planck, finite element, spectral, the PID loop, MPC and the relay, the three Kalman filters (`filter/*` against `logLikelihood`, `x`), the two particle filters (`pf/*` against `ess`, `logEvidence`) and `poisson` (`poisson/residual` against `residual`).
  `pde/failed` exists only in the contract. The harness runs the native side; the contract side of these rows is not checked for never-emitted paths (a session row per method would, 17 more rows).
- **Fix.** One name set per method: derive the native metrics from the contract (the richer one), or drop the `observe` of a method that has a contract.
- **Same as the pilot.** O-F12, L-F04 and N-F04.
- **Status (2026-12-17).** Fixed (decision 10): the native `observe` names are gone and each value is under its contract path.

### D-F06. Events that say a run is over do not end it, and four events are undescribed (O-F09, O-F06; R2.description 5 rows, R1.never-emitted 1 row)

Status: fixed for the descriptions. Whether a board that has stopped changing (or a species that has died out) should end the run is left to the owner; `ant/highway` is still not reached by the case.
- **Value** medium. **Cost** S. **Size** 5 methods.
- **Evidence.** `life/stabilised` fires at step 35 of a run of 60 (`automata/life.ts:369`), `city/settled` at round 5 of 60 (`schelling.ts:222`) and `world/extinct` at step 2 of 30 (`wa-tor.ts:188-189`), and each run goes on to its budget: the code already knows the board has
  stopped changing and has no `done`. Langton's ant fires `ant/highway` once (`ant.ts:186`); a run of 12,000 steps on a 40 by 40 board (335 ms) does not reach it, so the one R1.never-emitted exemption stays until a row can. The four events have no description (R2.description).
- **Fix.** A `done` on each that returns `'converged'` (or `'stopped'`) with the event's reason, and a description for each event.
- **Same as the pilot.** O-F09 (undescribed paths) for the second part; the first has no counterpart.

### D-F07. Shapes missing, and two declared shapes that the tape does not follow (O-F09; R2.shape 17 rows, R1.schema 3 rows)

Status: fixed. Every tensor has a shape; n-body and placement log the shapes their contracts declare.
- **Value** medium. **Cost** S. **Size** 17 rows.
- **Evidence.** 17 rows declare a tensor with no shape (`u` of the PDE steppers, `y` of `solveIvp`, `x` of the filters, `q` and `p` of the symplectic integrator). The contract of n-body declares `bodies/positions` and `bodies/momenta` as `[n, dim]` (`nbody.ts:283-284`) and logs them flat (`:381-382`, shape `[4]`);
  `place/poles` declares `[poles, 2]` (`placement.ts:309`) and logs a flat list (`:516`).
- **Fix.** A shape on each; log the declared shape for n-body and placement.
- **Same as the pilot.** O-F09 and L-F08, L-F09.

### D-F08. No stop value on the tape for six methods, and a decision on residuals (O-F02; R3.stop 6 rows)

Status: fixed. iLQR and EM log the relative change they test. Decision 8 added the quantity `residual`, which tags `bvp/residual`, `shoot/miss`, `shot/miss`, `kepler/residual` and `poisson/residual`, so the shootings, Kepler and Pontryagin pass R3.stop, and the skips of `solveBvp` and `poisson` are down to the objective.
- **Value** medium. **Cost** S per method. **Size** 6 rows; the residual decision touches four of them and two skips.
- **Evidence.** iLQR stops on the relative reduction of `cost` below a tolerance (`trajectory.ts:353,372`), logs `cost` and the predicted `expected` (untagged) and no change; EM stops on `s.converged` (`em.ts:181-186`) and logs only `logLikelihood`; the two shootings log the boundary residual (`shoot/miss`, `boundary.ts:458`),
  Kepler on `kepler/error` (`kepler.ts:427-432`), Pontryagin on `shot/miss` (`indirect.ts:334,342`). The last four log the value the test reads, and it is a residual norm, which README 2.8 leaves untagged.
- **Fix.** For iLQR and EM, log the relative change they test, tagged `change` (S). For the root-finders, an owner decision: a quantity `residual` ("the norm of F at the iterate, the stop value of a method that solves F = 0"). It would let the two shootings, Kepler and Pontryagin pass R3.stop, and shrink the skips of `solveBvp` and `poisson` to the objective part.
- **Same as the pilot.** O-F02 and L-F05; the residual decision is the optim root-solvers' (their cases skip R3.objective for the same reason).

### D-F09. What a simulation conserves has no quantity (no rule; checklist M4; owner decision)

Status: fixed (decision 8). `invariant` tags the energies, momenta and masses of the celestial runs, the conservation law, Fokker-Planck, the lattices and the symplectic integrator.
- **Value** medium (energy drift is the first thing a viewer of an integrator reads). **Cost** S once the name exists. **Size** 6 methods.
- **Evidence.** `bodies/energyDrift` (`nbody.ts:286`), `mass/jacobiDrift` (`three-body.ts:268`), the mass of `conservationLaw` (`finite-volume.ts:263`) and of Fokker-Planck (`fokker-planck.ts:243`), `flow/mass` of the lattice Boltzmann run and `lattice/mass` of the lattice gas are each the drift or the total of an invariant.
  The closed set of README 2.8 has no word for it, so a viewer must know the names.
- **Fix.** A quantity `invariant` ("a quantity the system should conserve, or its drift from the start value"), tagged where a metric is exactly it. Not done: the set is closed.
- **Same as the pilot.** Nothing: no earlier domain conserves anything.
- **Status (2026-12-17).** Applied (decision 8).

### D-F10. A step that throws leaves a tape with no end (D-B2; no rule; R0 cannot give it a fixture)

Status: fixed in "trace: a run whose step throws ends its tape failed with the message, and the error goes on unchanged". A session does the same in `advance`.
- **Value** medium. **Cost** M (a change in the runner, shared). **Size** any algorithm that throws in a step.
- **Evidence.** `lSystemAlgorithm()` with its defaults throws at generation 11 (`fractals/l-systems.ts:292-296`: more than 4 million characters). The recorder holds 45 events and no end event: `runAlgorithm` (`trace/algorithm.ts`) has no `try` or `catch`.
  The throw is the guard working; the tape just stops. R4.end would flag it, but a row that throws is reported as R0 (the case did not run) and cannot carry an exemption, so the row uses `steps: 4`.
- **Fix.** In the runner: catch, emit an end event with status `failed` and the message, rethrow. Shared, so not done here.
- **Same as the pilot.** Nothing.

### D-F11. Methods that return `{ algorithm, steps }` have no `done` (no rule)

Status: fixed. The four end `completed` after their own number of steps.
- **Value** low. **Cost** S. **Size** 4 methods.
- **Evidence.** `kalmanFilterAlgorithm` (`kalman.ts:226-284`), `orbitAlgorithm` (`maps.ts:396`), `symplecticAlgorithm` (`symplectic.ts:209`) and `continuationAlgorithm` (`nonlinear.ts:730`) return the number of steps for the caller to use as its budget. A run with a larger budget does not end: the case with 30 steps
  ended at 30, not at the 5, 15, 10 and 5 of the methods. The Kalman filter then predicts without an observation and logs a NaN `nis` from step 6 (`logLikelihood` stays at -7.342); the other three also ran to the budget. The nonlinear Kalman filters stop at their last observation.
- **Fix.** `done: s.t >= T` as in the nonlinear filters; the same for the other three.
- **Same as the pilot.** Nothing.

### D-F12. Five exported algorithms are not indexed (O-F04, N-F12; no exemption)

Status: fixed. The five are indexed.
- **Value** low. **Cost** S (one tag each). **Size** 5.
- **Evidence.** `poissonAlgorithm` (`pde/finite-difference.ts:661`), `heatAlgorithm` (`:226`), `symplecticAlgorithm`, `orbitAlgorithm` and `continuationAlgorithm` return an `Algorithm` and have no `@index` tag. The test covers them, but R9 does not require it.
- **Fix.** An `@index algorithm` line each, then `make agent-index`. Not done: outside this round's remit.
- **Same as the pilot.** O-F04 and N-F12.

## 6. By sub-folder: what a viewer gets and lacks

- **ode.** `solveIvp` is the richest tape of the folder: `t`, `h`, `error`, `rejected`, `order`, `nfev` per step, the state `y` and the messages `rejected` and `event`. It lacks the cumulative rejected count (the state has `nRejected`, it is not logged) and the dense output; the event time is only in the `event` message (`solve-ivp.ts:615`).
  `flow` has nothing (D-F04). The boundary value solvers log a mesh and a residual and no stop value (D-F08).
- **pde.** The finite-difference steppers log the field, its norm and its largest value; spectral logs the time and the norm and finite element the time and the field; finite volume logs `mass` and `totalVariation` and Fokker-Planck its moments. Missing: a stability number (CFL, diffusion number: the stepper that blows up has no earlier warning), the conserved total as a quantity (D-F09), a reason and an honest end (D-F01, D-F02).
- **control.** The loops log `y`, `u` and the error; none logs saturation or the margin of the constraint, and MPC's `cost` is the optimum of a different problem each step. iLQR logs its damping `mu`, `alpha` and `expected`; pole placement logs the determinant's change and the poles (flat: D-F07).
- **filtering.** The filters log the evidence, the state, and `nis` (linear) or `filter/innovation` (contract only): the innovation is not in the native schema of the Kalman filter. BOCPD logs the run-length distribution; PELT the admissible set and the pruned count.
- **automata.** Counts and densities per step, the board as a tensor, one event each; nothing ends a run (D-F06). Period (`life/period`) and the heading of the ant are logged.
- **celestial.** The invariants are logged (D-F09) and the minimum separation, so a close approach is visible before the run blows up; the NaN of a collision is not an end (D-F01).
- **fractals.** The image or cloud and a count.
- **top level.** The epidemic and boids log their compartments and polarisation; RLS its error and covariance trace (not tagged: a prediction error). The Lyapunov exponents and the bifurcation diagram of a map are results-only functions with no tape (`maps.ts:576,538`).

## 7. Bugs the harness found, or found on the way

Two, both fixed after the audit (branch `agent-o9a-dynfix`, 2026-12-16).
- **D-B1.** A run with NaN on its tape ends `completed` or `converged` in 12 methods (D-F01). The harness found it with 12 of the 19 failure fixtures (the 13th, `solveIvp`, ends `failed` with no reason: D-F03).
  Status: fixed in "dynamics: a non-finite state ends the run diverged, and the changepoint searches refuse a non-finite series".
- **D-B2.** `runAlgorithm` leaves no end event when a step throws, and `lSystemAlgorithm()` with its defaults throws (D-F10). The guard works; the tape does not say so.
  Status: fixed in "trace: a run whose step throws ends its tape failed with the message, and the error goes on unchanged".

Not bugs, but things the fixtures ran into: a NaN in a Kalman `R` matrix, in an EKF `Q`, a NaN initial density in Fokker-Planck, a NaN mean anomaly in Kepler and a relaxation time of 0.5 in the lattice Boltzmann run throw `OmaiError` at construction or in the first step
(the failure convention), so those methods have no failure fixture; the Kalman and extended Kalman filters throw inside the first step and not at construction.

## 8. The helper: the simulation kind

The helper (`lib/trace/observables.ts`) gained one kind and one builder; the rules, the other builders and the suite runner are those of the pilot.
- **Kind `simulation`** (`ObservableKind`): a case that runs a system forward to a time or a step count (an integrator, a time-stepping PDE, an automaton, a control loop). Required for R0, R1, R2, R4, R5, R7, R9 and R10; optional for R6 and R8; **R3 does not apply** (with the reason in the table):
  there is no objective and no stop test, and what the system conserves is a state quantity. R7.failure still applies: a run that blows up to a non-finite state must end `diverged` or `failed`, and a simulation that ends `completed` with NaN is a failure it must report (D-F01).
- **Builder `simulationCase(id, make, options)`** (exported from `omai-engine/trace`, one name more in the API surface), with an example. A simulation that logs by a contract and has no schema goes through `contractCase('simulation', ...)`.
- Tested in `observables.test.ts`: the table has a cell for every kind, and a simulation that never states an objective passes where a solver fails R3, while a simulation that ends `completed` with NaN fails R7.failure unless its `done` guards the state.
- What no existing kind fitted: `path` forces a function call as the subject (it loses R5 and R7.budget) and `online` has the cells but means a learner with a per-round loss. 45 of 65 rows are simulations.

## 9. What is the same as the pilot, and where the same fix applies

| dynamics                                             | pilot                      | where one fix serves both                                                                                                                                |
| ---------------------------------------------------- | -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| D-F01 a non-finite state ends completed or converged | O-F08, L-F03, N-F03        | `divergedIfNotFinite` in `done`; the flow base serves four rows                                                                                          |
| D-F03 no reason on an end                            | O-F01, L-F02, N-F02        | the `reason` hook; `solveIvp`'s message is already in its state                                                                                          |
| D-F05 declared twice                                 | O-F12, L-F04, N-F04        | one name set per method                                                                                                                                  |
| D-F06 undescribed events, never-emitted event        | O-F09, O-F06               | a description; a row that reaches the event                                                                                                              |
| D-F07 shapes                                         | O-F09, L-F08, L-F09, N-F11 | a shape each                                                                                                                                             |
| D-F08 no stop value                                  | O-F02, L-F05, N-F10        | the tag; the residual decision is shared with optim's root solvers                                                                                       |
| D-F12 not indexed                                    | O-F04, N-F12               | one tag each                                                                                                                                             |
| D-F02, D-F04, D-F09, D-F10, D-F11                    | none                       | new: the status word for a run that tested nothing, a base that records nothing, a quantity for invariants, a throw with no end, a method with no `done` |

What dynamics adds to the pilot: forward simulations (a kind with no objective), a status vocabulary used loosely by the folder itself (D-F02), conserved quantities (D-F09), time as the independent variable (section 4), and events that mean the run is over (D-F06).

## 10. Status

**What was run.** The case table is `testing/observables-dynamics-cases.ts`, the generated exemptions `testing/observables-dynamics-exemptions.ts`, the test `lib/dynamics/observables.test.ts` (a spread of the barrel and its seven namespaces into `exports`: `automata`, `celestial`, `control`, `filtering`, `fractals`, `ode` and `pde` are namespaces of the barrel).
The data are built with the tensor library: a decay and an oscillator for the integrators and shooting, a grid and a sine for the PDE solvers, a window of four pixels for the fractals, five observations for the filters, a jump of five for the changepoint methods;
a literal start point is used where the API wants one. A row that needs more than the defaults says why in its options: the light ray starts at 50 with a step of 0.1 for the capture row, `waTor` with no fish for the extinction row, the stiff decay of `:rejects` rejects steps,
`pontryagin` takes 20 steps (164 ms at its default), the failure fixtures of the loops use a gain of 1e300 (PID: a gain of 1e30 only grew the output to 1e298, which is finite), a large adaptation gain (MRAC) and a field that multiplies by 1e6 (`flow`), a step of 1e300 (the light ray), a series whose squares overflow (the changepoint methods) and a limit of 100 characters (the L-system, which ends `failed`).

**Exemptions by rule** (65 cases, 1 rule part, since the gaps were filled; at the audit 76 entries over 9 rule parts and 45 cases exempt):

| rule             | cases | what it is                                                                                                  | id    |
| ---------------- | ----- | ----------------------------------------------------------------------------------------------------------- | ----- |
| R1.never-emitted | 1     | `ant/highway`, which the case's board is too small to reach                                                 | D-F06 |

**Shared edits.** (1) The helper's `simulation` kind and `simulationCase` (section 8), with one more name in `docs/api-surface.txt`. (2) Quantity tags in nine source files (section 4), which touch no value and no name. The agent index is regenerated and checked and the `@example`s of the touched files pass.

**The fixes after the audit** (2026-12-16, branch `agent-o9a-dynfix`, one commit each; the ratchet and this document in a fourth). (1) `divergedIfNotFinite` is first in the `done` of `flowAlgorithm` (and so of `kuramoto`, the restricted three-body and MRAC; the light ray has a `done` of its own and guards its state too), n-body, RLS, finite element, the PID loop, both particle filters, PELT and binary segmentation; the failure fixtures of the light ray (a step of 1e300) and the L-system (a limit of 100 characters) are new, the PID fixture overflows and the two changepoint fixtures use a series whose squares overflow. A series with a NaN or an infinity now throws `OmaiError('value')` at construction in PELT and binary segmentation. (2) `runAlgorithm` and a session end a tape `failed` with the message when a step, `init`, an observation or `done` throws, and rethrow the same error; the conformance helper reads a failure fixture that throws as that tape (a main row that throws is still R0). (3) `reason` on `flowAlgorithm`, n-body, RLS, the conservation law and the light ray, and `solveIvp` passes on its message (a failed run included). Entries went from 76 to 49 and rule parts from 9 to 6 (R4.reason, R7.budget and R7.failure are gone); no other domain's exemptions changed. Open: D-F02 (the 18 `converged` ends that tested nothing: `heat1d`, `wave1d`, `advection1d`, `heatAlgorithm`, spectral, finite element, Fokker-Planck, the PID loop and the relay, MPC, the extended, unscented and ensemble Kalman filters, the two particle filters, BOCPD, PELT and binary segmentation, and the `completed` side of the same event in `flowAlgorithm`, n-body, RLS and `conservationLaw`, which now say so in words), and D-F04 to D-F09, D-F11, D-F12.

**For the next domain's round.**
- A domain of forward simulations needs the `simulation` kind: R3 does not apply, and the rules that matter are R4 (the end), R7.failure (NaN) and R1/R2 (two name sets, shapes). Run the failure fixture first: a NaN field, a start state that coincides with a singularity, a gain that blows up. Thirteen of the 19 fixtures in this domain showed a wrong end.
- A path emitted only on an event needs a row that reaches it (a configuration with the event forced), and the other rows skip `R1.never-emitted` with the name of that row. If no affordable row reaches it, keep the exemption (`ant/highway`).
- Many methods fill a native schema and log a contract: a native row sees the contract's names as undeclared. Decide per domain whether to add a session row for the contract side; this round did not (17 rows).
- A method that returns `{ algorithm, steps }` needs its `steps` in the row's options, or the row runs to the helper's default budget and the end tells nothing (D-F11).
- Check what `converged` means in each folder before reading the end statuses: here 18 of 27 were a count (D-F02).
- A validated input that throws (`NaN` in a covariance) has no fixture; look for a field that returns NaN instead.

## 11. Reproduce

```
cd packages/engine
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run src/lib/dynamics/observables.test.ts
# after a fix: drop what now passes, raise the floors
nice -n 15 env OMAI_TEST_WORKERS=1 OMAI_OBSERVABLES=shrink mise exec -- pnpm exec vitest run src/lib/dynamics/observables.test.ts
```

## Appendix: matrix (65 cases, generated from the harness runs)

Columns: **kind** the helper kind; **how** the case runs; **end** the status and step count; **reason** `budget` when the end carries the runner's text for a run that reached its budget, `own` when the algorithm words its end, `-` when it has none (a converged end is not asked for one);
**quantities tagged** the tagged metrics; **m**, **t**, **msg** the declared metrics, tensors and messages; **gaps** the D-F numbers the case is exempt under, or that a reading of the source adds (D-F02, D-F04, D-F09, D-F10, D-F11 have no exemption); **skip** the rule or part the row skips (section 3).

| case                                  | kind       | how               | end          | reason | quantities tagged             | m   | t   | msg | gaps            | skip             |
| ------------------------------------- | ---------- | ----------------- | ------------ | ------ | ----------------------------- | --- | --- | --- | --------------- | ---------------- |
| `flowAlgorithm`                       | simulation | native, no schema | completed 8  | own    | -                             | 0   | 0   | 0   | F04             | -                |
| `solveIvpAlgorithm`                   | simulation | native, schema    | completed 2  | own    | step`h`; evaluations `nfev`   | 6   | 1   | 2   | F07             | R1.never-emitted |
| `solveIvpAlgorithm:rejects`           | simulation | native, schema    | completed 30 | budget | step`h`; evaluations `nfev`   | 6   | 1   | 2   | F07             | R1.never-emitted |
| `solveIvpAlgorithm:events`            | simulation | native, schema    | stopped 2    | own    | step`h`; evaluations `nfev`   | 6   | 1   | 2   | F07             | R1.never-emitted |
| `solveBvpAlgorithm`                   | solver     | contract, session | converged 4  | -      | -                             | 3   | 2   | 0   | -               | R3               |
| `singleShootingAlgorithm`             | solver     | contract, session | converged 1  | -      | -                             | 5   | 2   | 0   | F08             | R3.objective     |
| `multipleShootingAlgorithm`           | solver     | contract, session | converged 1  | -      | -                             | 5   | 2   | 0   | F08             | R3.objective     |
| `heat1dAlgorithm`                     | simulation | native, schema    | converged 5  | -      | -                             | 3   | 1   | 0   | F02 F05 F07     | -                |
| `wave1dAlgorithm`                     | simulation | native, schema    | converged 5  | -      | -                             | 3   | 1   | 0   | F02 F05 F07     | -                |
| `advection1dAlgorithm`                | simulation | native, schema    | converged 5  | -      | -                             | 3   | 1   | 0   | F02 F05 F07     | -                |
| `conservationLawAlgorithm`            | simulation | native, schema    | completed 1  | own    | -                             | 3   | 1   | 0   | F05 F07 F09     | -                |
| `fokkerPlanckAlgorithm`               | simulation | native, schema    | converged 5  | -      | -                             | 4   | 1   | 0   | F02 F05 F07 F09 | -                |
| `heatFemAlgorithm`                    | simulation | native, schema    | converged 5  | -      | -                             | 1   | 1   | 0   | F02 F05 F07     | -                |
| `spectralEtdrk4Algorithm`             | simulation | native, schema    | converged 5  | -      | -                             | 2   | 0   | 0   | F02 F05         | -                |
| `keplerAlgorithm`                     | solver     | contract, session | converged 5  | -      | -                             | 4   | 0   | 0   | F08             | R3.objective     |
| `lightRayAlgorithm`                   | simulation | contract, session | completed 20 | budget | -                             | 5   | 1   | 1   | -               | R1.never-emitted |
| `lightRayAlgorithm:captured`          | simulation | contract, session | stopped 25   | own    | -                             | 5   | 1   | 1   | -               | -                |
| `nBodyAlgorithm`                      | simulation | contract, session | completed 8  | own    | -                             | 6   | 2   | 1   | F07 F09         | R1.never-emitted |
| `nBodyAlgorithm:close`                | simulation | contract, session | completed 8  | own    | -                             | 6   | 2   | 1   | F07 F09         | -                |
| `restrictedThreeBodyAlgorithm`        | simulation | contract, session | completed 8  | own    | -                             | 3   | 2   | 0   | F09             | -                |
| `boidsAlgorithm`                      | simulation | native, schema    | completed 30 | budget | -                             | 1   | 0   | 0   | -               | -                |
| `epidemicAlgorithm`                   | simulation | native, schema    | completed 30 | budget | -                             | 4   | 0   | 0   | -               | -                |
| `kuramotoAlgorithm`                   | simulation | contract, session | completed 8  | own    | -                             | 4   | 1   | 0   | -               | -                |
| `rlsAlgorithm`                        | online     | contract, session | completed 4  | own    | -                             | 2   | 2   | 0   | -               | -                |
| `elementaryAutomaton`                 | simulation | native, schema    | completed 30 | budget | -                             | 2   | 1   | 0   | -               | -                |
| `forestFire`                          | simulation | native, schema    | completed 30 | budget | -                             | 3   | 1   | 0   | -               | -                |
| `langtonsAnt`                         | simulation | native, schema    | completed 30 | budget | -                             | 2   | 2   | 1   | F06             | -                |
| `latticeBoltzmann`                    | simulation | native, schema    | completed 30 | budget | -                             | 4   | 2   | 0   | F09             | -                |
| `latticeGas`                          | simulation | native, schema    | completed 30 | budget | -                             | 1   | 4   | 0   | F09             | -                |
| `lifeAutomaton`                       | simulation | native, schema    | completed 30 | budget | -                             | 4   | 1   | 1   | F06             | -                |
| `nagelSchreckenberg`                  | simulation | native, schema    | completed 30 | budget | -                             | 3   | 1   | 0   | -               | -                |
| `sandpileAlgorithm`                   | simulation | native, schema    | completed 30 | budget | -                             | 3   | 2   | 0   | -               | -                |
| `schelling`                           | simulation | native, schema    | completed 30 | budget | -                             | 3   | 1   | 1   | F06             | -                |
| `sugarscape`                          | simulation | native, schema    | completed 30 | budget | -                             | 2   | 3   | 0   | -               | -                |
| `waTor`                               | simulation | native, schema    | completed 30 | budget | -                             | 2   | 1   | 1   | F06             | R1.never-emitted |
| `waTor:extinct`                       | simulation | native, schema    | completed 30 | budget | -                             | 2   | 1   | 1   | F06             | -                |
| `chaosGame`                           | simulation | native, schema    | completed 30 | budget | -                             | 2   | 2   | 0   | -               | -                |
| `escapeTimeAlgorithm`                 | simulation | native, schema    | completed 30 | budget | -                             | 2   | 2   | 0   | -               | -                |
| `ifsDeterministic`                    | simulation | native, schema    | converged 3  | -      | change`set/changed`           | 3   | 1   | 0   | -               | -                |
| `lSystemAlgorithm`                    | simulation | native, schema    | completed 4  | budget | -                             | 3   | 1   | 0   | -               | -                |
| `mapCloud`                            | simulation | native, schema    | completed 30 | budget | -                             | 1   | 1   | 0   | -               | -                |
| `newtonFractal`                       | simulation | native, schema    | completed 30 | budget | -                             | 2   | 2   | 0   | -               | -                |
| `hinfBisectionAlgorithm`              | solver     | contract, session | converged 24 | -      | -                             | 5   | 0   | 0   | -               | R3               |
| `ilqrAlgorithm`                       | solver     | native, schema    | converged 4  | -      | objective`cost`; step `alpha` | 4   | 0   | 0   | F08             | -                |
| `mracAlgorithm`                       | simulation | contract, session | completed 8  | own    | -                             | 6   | 0   | 0   | -               | -                |
| `pidLoopAlgorithm`                    | simulation | native, schema    | converged 10 | -      | -                             | 3   | 0   | 0   | F02 F05         | -                |
| `placeAlgorithm`                      | solver     | contract, session | converged 3  | -      | change`place/change`          | 3   | 1   | 0   | F07             | R3.objective     |
| `pontryaginAlgorithm`                 | solver     | contract, session | converged 1  | -      | -                             | 3   | 4   | 1   | F08             | R3.objective     |
| `recedingHorizonAlgorithm`            | simulation | native, schema    | converged 3  | -      | -                             | 2   | 1   | 0   | F02 F05 F07     | -                |
| `relayAutotuneAlgorithm`              | simulation | native, schema    | converged 10 | -      | -                             | 3   | 0   | 0   | F02 F05         | -                |
| `kalmanFilterAlgorithm`               | bayesian   | native, schema    | completed 30 | budget | evidence`logLikelihood`       | 2   | 1   | 0   | F07 F11         | R3.stop          |
| `extendedKalmanAlgorithm`             | bayesian   | native, schema    | converged 5  | -      | evidence`logLikelihood`       | 1   | 1   | 0   | F02 F05 F07     | R3.stop          |
| `unscentedKalmanAlgorithm`            | bayesian   | native, schema    | converged 5  | -      | evidence`logLikelihood`       | 1   | 1   | 0   | F02 F05 F07     | R3.stop          |
| `ensembleKalmanAlgorithm`             | bayesian   | native, schema    | converged 5  | -      | evidence`logLikelihood`       | 1   | 1   | 0   | F02 F05 F07     | R3.stop          |
| `bootstrapParticleAlgorithm`          | bayesian   | native, schema    | converged 5  | -      | evidence`logEvidence`         | 2   | 0   | 0   | F02 F05         | R3.stop          |
| `auxiliaryParticleAlgorithm`          | bayesian   | native, schema    | converged 5  | -      | evidence`logEvidence`         | 2   | 0   | 0   | F02 F05         | R3.stop          |
| `bocpdAlgorithm`                      | bayesian   | contract, session | converged 8  | -      | evidence`bocpd/log-evidence`  | 8   | 1   | 0   | F02             | R3.stop          |
| `peltAlgorithm`                       | solver     | contract, session | converged 7  | -      | objective`pelt/F`             | 4   | 1   | 0   | F02             | R3               |
| `binarySegmentationAlgorithm`         | solver     | contract, session | converged 2  | -      | -                             | 4   | 0   | 0   | F02             | R3               |
| `emAlgorithm`                         | solver     | native, schema    | completed 30 | budget | objective`logLikelihood`      | 1   | 0   | 0   | F08             | -                |
| `poissonAlgorithm` (not indexed)      | solver     | native, schema    | completed 30 | budget | -                             | 1   | 0   | 0   | F05             | R3               |
| `heatAlgorithm` (not indexed)         | simulation | native, schema    | converged 5  | -      | -                             | 3   | 1   | 0   | F02 F05 F07     | -                |
| `symplecticAlgorithm` (not indexed)   | simulation | native, schema    | completed 30 | budget | -                             | 2   | 2   | 0   | F07 F11         | -                |
| `orbitAlgorithm` (not indexed)        | simulation | native, schema    | completed 30 | budget | -                             | 0   | 1   | 0   | F07 F11         | -                |
| `continuationAlgorithm` (not indexed) | simulation | native, schema    | completed 30 | budget | -                             | 2   | 0   | 1   | F11             | -                |

## The systems folder

Looked at later (2026-12-17). `lib/systems` had one algorithm, the simulation behind `lsim`, `step`, `impulse` and
`initial`. Fixed: a response that overflows ended `completed` (it now ends `diverged`, with every sample still in the
result); the outputs after the first were recorded and not declared; `stepInfo` took no tracer; the H-infinity peak
search recorded nothing and is now `hinfNormAlgorithm`. The case table is `testing/observables-systems-cases.ts`.

Left: the golden-section refinement of the closest approach to -1 in the discrete stability margins
(`systems/margins.ts`) records nothing and `allMargins` takes no tracer.
