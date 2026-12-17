# Observability audit: message passing

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/message-passing`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). Gaps are `MP-F01` to `MP-F05`, open questions are `MP-D1` to `MP-D4`.
Searched first and reused: the case builders, `failureFixture`, `toleranceStop`, `traceTarget`, `mpVerdict` and the contracts of the engine, stochastic EP, region BP and AMP.

## 1. Numbers

| what                              | count                                                                      |
| --------------------------------- | -------------------------------------------------------------------------- |
| entries tagged `@index algorithm` | 14                                                                         |
| cases                             | 26: 14 algorithms, 10 methods run as sessions and 2 functions that run one |
| indexed, not covered              | 0                                                                          |
| exemptions left                   | R1 on the 10 method cases (MP-D4)                                          |
| failure fixtures                  | 14                                                                         |

## 2. Judgements

- Expectation propagation, its relatives and region belief propagation descend no objective: their goal measure is the estimate of the log evidence. The variational bound is an objective.
- Stochastic EP, AMP, structured VMP and the skill history estimate neither.
- A clean convergence writes no `verdict` message, so the cases stop at one sweep.
- A table of zeros stalls and ends `stopped`, as the verdict rule says.

## 3. Gaps, ranked, all fixed

- **MP-F01.** An observation that is not a number was skipped or misread, and the run ended `converged` (the EP family), `stopped` (VMP) or `completed` (stochastic VMP). It ends `diverged` and says so.
- **MP-F02.** Runs ended without saying why: converged engine runs, stochastic EP, stochastic VMP, region BP, AMP, the skill history and `runAnytime`.
- **MP-F03.** The change measure had no quantity, the evidence was not tagged `evidence` and the bound not `objective`.
- **MP-F04.** Structured VMP declared the bound and AMP declared the state evolution and the error on runs that never write them.
- **MP-F05.** `trueskillThroughTime` left no tape. It takes `tracer`, `policy` and `parent`.
- **MP-F06.** Numeric EP with a factor whose density is not a number (`clutterEp` on an observation that is not a number) skipped its updates and ended `converged`. It ends `diverged`. A density that is not a number only in part of the line is read as before.

## 4. Behaviour changes

Results on finite inputs are unchanged: compared case by case before and after, and the EP digest is identical to the bit on the gaussian, probit, bernoulli, poisson, logistic, student, beta and categorical items (the rest of the digest was not run).
- A graph with an observation or a constant that is not a number gets the verdict `diverged`. `mpVerdict` is also read by `probprog`, whose compiler drops or refuses missing values before they reach a graph.
- Runs gain end reasons and, at a tolerance, `stopValue` and `stopTolerance`.

## 5. Limits

- The check on the data is made when the run ends on its own. A run cut by the caller's step budget ends `completed`.
- Stochastic VMP is judged at its first step.

## 6. Open, for the owner

- **MP-D1.** Should `compileGraph` refuse an observation that is not a number, as it refuses such a parameter?
- **MP-D2.** A factor with no mass under every message it is shown (a log density of minus infinity) has its update skipped, and the run ends `converged` with the count in the reason. Should an update that never computes end the run `failed`?
- **MP-D3.** A table with negative values is accepted, and the run stalls. Should the operator refuse it, as `discretePrior` does?
- **MP-D4.** The four contracts declare a snapshot channel that only `runAnytime` writes. Mark it as written sometimes, or take it off the contracts?

## 7. Reproduce

```
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/message-passing/observables.test.ts
```
