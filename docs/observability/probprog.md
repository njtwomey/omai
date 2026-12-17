# Observability audit: probprog, first half

Written 2026-12-16 on branch `agent-o23-probprog` (from main at `d84b4bb92`): audit and fix in one pass over `packages/engine/src/lib/probprog`. This half covers the engines (`probprog/engines`, `density`), the inference methods (`probprog/inference`), the Bayesian GAM method and the calibration method. The definitions are in [README.md](README.md). Gaps are `PP-F01` to `PP-F07`, open questions are `PP-D1` to `PP-D4`. The typed channels keep their meaning.
Searched first and reused: `methodCase`, `failureFixture`, `simulationCase`, `solverCase`, `bayesianCase`, `contractCase`, `channelSources`, `toleranceStop`, `contractSchema` and `channels`.

## 1. Numbers

| what                 | count                                                                                                        |
| -------------------- | ------------------------------------------------------------------------------------------------------------ |
| cases                | 48: 7 engines and 41 methods                                                                                 |
| failure fixtures     | 41 (none for nested sampling, EP and VMP on a spec, belief propagation, the two EP searches, the GAM method) |
| indexed, not covered | 45: the variational methods, the ELBO estimators and their algorithms                                        |
| exemptions left      | none                                                                                                         |

Not audited yet: the variational methods and estimators, `probprog/ep`, `probprog/model`, the validation oracles and the models other than the GAM method.

## 2. Judgements (skips)

- `R3.stop`: methods that end on a count (draws, ladder steps, observations, grid nodes, starts) or in one computation; nested sampling stops on a bound on what is left.
- The GAM method records what the method it wraps records, plus `gam/fit`; its case runs it over HMC.

## 3. Gaps, all fixed

- **PP-F01.** Runs that went bad ended `completed`, `converged` or threw. Now:
  - a Markov chain whose position (or, for the hybrid sampler, log joint density) is not finite ends `diverged`;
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

## 4. Behaviour changes

Values, states and step counts of runs on finite data are unchanged (compared case by case before and after), except that EM records `em/change`. Runs on bad data change status as in PP-F01; some end earlier, and bridge sampling on a NaN density ends before its first step, with no series.

Not verified (no fixture reaches them): the `diverged` ends of NUTS, the hybrid sampler, the one-step methods and importance-sampled evidence, and the `failed` ends of the two EP searches.

## 5. Open, for the owner

- **PP-D1.** `mcmc/position` is logged with one axis, chains times dimension. Read from the code, `chainsFromTape` (exposition) then takes the walkers of an ensemble sampler for coordinates. Recording two axes would fix it and changes what the typed channels give.
- **PP-D2.** SGLD and SGHMC whose positions are finite but astronomically large, at zero density, still end `converged` (the question of decision 2 on huge finite losses).
- **PP-D3.** The documentation of `abcSmcAlgorithm` says a generation that hits its simulation cap ends `stopped`. The code does that only when nothing was accepted; otherwise it retries, or ends `converged` if the acceptance rate is below its minimum. Which is meant?
- **PP-D4.** A NaN observation makes the gradient samplers throw "the log density is not differentiable" at construction. Throwing on bad input is right (decision 13); the message does not name the cause.

Not changed, already in [decisions.md](decisions.md): ends on a count still say `converged` (11), and nested sampling with zero likelihood everywhere (14).

## 6. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run --maxWorkers=1 packages/engine/src/lib/probprog/observables.test.ts
```
