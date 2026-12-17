# Observability audit: probprog

Written 2026-12-16 and 17 on branch `agent-o23-probprog` (from main at `d84b4bb92`): audit and fix in one pass over `packages/engine/src/lib/probprog`, in two halves. The first covers the engines (`probprog/engines`, `density`), the inference methods (`probprog/inference`), the Bayesian GAM method and the calibration method; the second the variational methods and algorithms, EP's `runEp`, the validation oracles, the one-call functions and the other models. The definitions are in [README.md](README.md). Gaps are `PP-F01` to `PP-F14`, open questions are `PP-D1` to `PP-D5`. The typed channels keep their meaning.
Searched first and reused: `methodCase`, `failureFixture`, `simulationCase`, `solverCase`, `bayesianCase`, `contractCase`, `pathCase`, `channelSources`, `toleranceStop`, `runTracing`, `dnrm2`, `contractSchema` and `channels`.

## 1. Numbers

| what                 | count                                                                                                    |
| -------------------- | -------------------------------------------------------------------------------------------------------- |
| cases                | 86: 14 algorithms, 67 methods and 5 one-call functions                                                   |
| failure fixtures     | 69                                                                                                       |
| indexed, not covered | 12: the ELBO estimators, which have no run of their own (each is on the tape of the method that uses it) |
| exemptions left      | none                                                                                                     |

No failure fixture: nested sampling, EP and VMP on a spec, belief propagation, the two EP searches, the GAM method, the trace-graph, trace-enumeration, amortised, graph and collapsed SVI methods, and the one-call functions.
`probprog/model` has no algorithm, estimator or run of its own.

## 2. Judgements (skips)

- `R3.stop`: methods that end on a count (draws, ladder steps, observations, grid nodes, starts, components) or in one computation; nested sampling stops on a bound on what is left.
- `R3.objective`: SVGD never evaluates the divergence it descends.
- `R1.never-emitted`, `clutterEp` only: the verdict message is numeric EP's (message-passing), written by some runs.
- The GAM method records what the method it wraps records, plus `gam/fit`; its case runs it over HMC.

## 3. Gaps, all fixed

- **PP-F01.** Runs that went bad ended `completed`, `converged` or threw. Now:
  - a Markov chain whose position is not finite (or, for the hybrid sampler, whose log joint density is not a number)
    ends `diverged`;
  - importance sampling ends `diverged` on a NaN or infinite weight and `failed` when every draw has zero likelihood;
  - bridge sampling ends `diverged` on a NaN density or a non-finite estimate;
  - particle MMH and particle Gibbs end `diverged` on a NaN density and `failed` when no point of positive density was found;
  - stepping stone and thermodynamic integration threw "the temperatures must increase" on NaN data, which reads as zero likelihood; they now end as their sequential Monte Carlo run does (`failed`);
  - the EP grid and multistart searches end `failed` when no node or start has an evidence (their posterior already said so);
  - the calibration run ends `diverged` on a true value or a draw that is not finite;
  - in the engines, Gibbs ends `diverged` (was `failed`) and ABC SMC `diverged` (was `stopped`) on NaN data, and EM ends `diverged` on a non-finite objective.
- **PP-F02.** Most methods did not say why they ended. All audited ones do.
- **PP-F03.** Some tensors were declared with two axes and recorded with one (`mcmc/position`, `pt/swapRate`, `pt/swapAccepted`, `pt/replicaLogDensity`, `hybrid/accept`, `hybrid/stepSize`, `smc/particles`, `pmcmc/path`). The declaration now says what is recorded; the data is unchanged. The maps of tensors (`gibbs/value/*`) had no shape.
- **PP-F04.** Quantity tags: `evidence` on the log evidence of the sequential Monte Carlo, particle filter, importance, evidence, one-step and EP search methods; `objective` and `change` on EM. `channelSources` takes a `quantity` override for it.
- **PP-F05.** EM had no stop measure on the tape: it records `em/change`, the value its test reads.
- **PP-F06.** `mp/verdict` and `mp/snapshot` of the message-passing methods were declared as always written; they are marked as written by some runs only.
- **PP-F07.** `inferDiscrete` and the engine-level MCMC had no schema; the initial-parameter search gave no reason.
- **PP-F08.** The variational methods tagged no quantities. The ELBO and log density are `objective`, gradient norms `stationarity`, natural-gradient rates `step`, the change of the globals or labels `change`. Pathfinder had no stationarity measure: new channel `pathfinder/gradNorm`. The SVGD particles had no declared shape.
- **PP-F09.** The SVI, natural-gradient, collapsed, boosted, SVGD, Pathfinder, Laplace and deterministic-SVI runs did not say why they ended. They do.
- **PP-F10.** The mean-field and collapsed mixture algorithms ran to the step cap on NaN data and ended `completed`; they end `diverged`. Laplace and deterministic SVI end `diverged`, not `failed`, on an iterate whose log density is not finite.
- **PP-F11.** Pathfinder failed with "all tail values are the same" when its normal equals the posterior to the last bit (a normal mean under four observations is enough). It now finishes with uniform weights and k-hat 0.
- **PP-F12.** Two silent wrong answers: `stackingWeights` gave equal weights for a NaN log density, and `clutterEp` reported a converged fit on a NaN observation. Both throw.
- **PP-F13.** `stackingWeights`, `clutterEp`, `dadvi` and `inferDiscrete` ran an algorithm and left no tape. They take `tracer`, `policy` and `parent`.
- **PP-F14.** `gridPosterior` did not say whether it met its tolerance (new `converged`), and `runEp` could not tell a diverged run from one out of sweeps (new `end`).

## 4. Behaviour changes

Values, states and step counts of runs on finite data are unchanged (compared case by case before and after), except: EM records `em/change`, Pathfinder records `pathfinder/gradNorm`, and Pathfinder finishes where it threw (PP-F11). Runs on bad data change status as in PP-F01 and PP-F10; some end earlier, and bridge sampling on a NaN density ends before its first step, with no series. `stackingWeights` (NaN or +Infinity) and `clutterEp` (a non-finite observation) now throw.

Not verified (no fixture reaches them): the `diverged` ends of NUTS, the hybrid sampler, the one-step methods, importance-sampled evidence, Laplace and deterministic SVI; the `failed` ends of the two EP searches; `end` of a diverged or capped `runEp`.

## 5. Open, for the owner

- **PP-D1.** `mcmc/position` is logged with one axis, chains times dimension. Read from the code, `chainsFromTape` (exposition) then takes the walkers of an ensemble sampler for coordinates. Recording two axes would fix it and changes what the typed channels give.
- **PP-D2.** SGLD and SGHMC whose positions are finite but astronomically large, at zero density, still end `converged` (the question of decision 2 on huge finite losses).
- **PP-D3.** The documentation of `abcSmcAlgorithm` says a generation that hits its simulation cap ends `stopped`. The code does that only when nothing was accepted; otherwise it retries, or ends `converged` if the acceptance rate is below its minimum. Which is meant?
- **PP-D4.** A NaN observation makes the gradient samplers throw "the log density is not differentiable" at construction. Throwing on bad input is right (decision 13); the message does not name the cause.
- **PP-D5.** `gridPosterior` refines in a loop outside the `Algorithm` contract, so it leaves no tape. Should it become an algorithm?

Not changed, already in [decisions.md](decisions.md): ends on a count still say `converged` (11), and nested sampling with zero likelihood everywhere (14).

Noticed and left:
- `abcRejection` takes a tracer in its options and records nothing (one pass of simulations).
- `bnnReferenceRun` leaves no tape (a ten-minute reference script).
- The benchmark and validation campaigns are harnesses that return summaries; not audited.
- The reference truths computed on a grid ask for no refinement, so their source text reads "evidence error NaN" (as before).
- In message-passing, outside this area: numeric EP reports `converged` when a factor's density is NaN (found through `clutterEp`).

## 6. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run --maxWorkers=1 packages/engine/src/lib/probprog/observables.test.ts
```
