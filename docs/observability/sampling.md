# Observability audit: sampling

Written 2026-12-16 on branch `agent-o19-gaps` (from main at `b664648e8`): audit and fix in one pass over `packages/engine/src/lib/sampling`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). Gaps are `SA-F01` to `SA-F08`, the bug is `SA-B1`, open questions are `SA-D1` to `SA-D4`.
Searched first and reused: `solverCase`, `bayesianCase`, `simulationCase`, `contractCase`, `pathCase`, `failureFixture`, `divergedIfNotFinite`, `toleranceStop`, `withContract`, `TraceTarget` and `adaptContract`. The helper is unchanged.

## 1. Numbers

| what                                                            | count                                                                                                                                                               |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| entries tagged `@index algorithm` (the folder has no estimator) | 14                                                                                                                                                                  |
| cases                                                           | 27: the 14 algorithms, two second configurations (NUTS under `samplerAlgorithm` and under window adaptation) and 11 functions that run one of them in a single call |
| indexed, not covered                                            | 0                                                                                                                                                                   |
| exemptions left                                                 | none                                                                                                                                                                |
| failure fixtures                                                | 7                                                                                                                                                                   |

## 2. Judgements (skips)

- A chain, a warm-up, an exact sampler and a Monte Carlo average are of the kind `simulation`: nothing is minimised and no test stops them.
- `R3.stop`: `aisAlgorithm` and `smcAlgorithm` end at the last temperature of a ladder; `nestedAlgorithm` stops on a bound on what the live points could still add to log Z.
- `R3`: the step-size search has no objective and tests no value (the direction flips). `R3.objective`: SVGD never evaluates the divergence it descends.
- `R1.never-emitted`: one schema serves every kernel, and only NUTS has all its statistics. The rows of the shared rejection contract each take the paths their sampler writes, so the session refuses any other.

## 3. Gaps, ranked, all fixed

- **SA-F01.** Runs that left the finite numbers, or could not proceed, ended `completed` or `converged`. Now: a chain whose position is not finite ends `diverged` (stochastic-gradient and unadjusted kernels), and so does a `sampleChains` run holding one; SMC and annealed importance sampling end `failed` when every particle has zero likelihood (SMC sat at temperature 0 until its budget), and `diverged` on an infinite likelihood or weight; nested sampling ends `diverged` on an infinite likelihood; variance reduction ends `diverged` on a non-finite integrand; SVGD also on an infinite particle.
- **SA-F02.** `rejectionSample`, `adaptiveRejectionSample`, `ratioOfUniforms`, `annealedImportanceSampling` and `findReasonableStepSize` left no tape. They take `tracer`, `policy` and `parent`.
- **SA-F03.** The four warm-ups wrote `adapt/*` paths their schema did not declare, and random-walk adaptation declared `acceptanceRate` and never emitted it (its state now carries the last `acceptance`).
- **SA-F04.** `ais/particles` and `ns/live` were recorded flat against a declared `[rows, dim]`.
- **SA-F05.** No algorithm of the folder said why it ended. All 14 do; nested sampling and SVGD give the stop value and tolerance.
- **SA-F06.** No quantity tags: `evidence` (`ais/log-z`, `logEvidence`, `ns/logZ`), `change` (SVGD), `step` (`stepSize`, `adapt/stepSize`), `evaluations` (`reject/evaluations`).
- **SA-F07.** Values that were not values: the standard errors of variance reduction were 0 before two observations, and a kernel with no target recorded a NaN `logDensity`. Both are now left off.
- **SA-F08.** A kernel that threw inside `sampleChains` left the parent run with no end. It ends `failed` with the message.

## 4. Bug

- **SA-B1.** MCLMC tuning on a very stiff target computed a NaN step size (0 times infinity) and then threw "the step size must be positive" from the next kernel. The run now ends `diverged` at that step. The arithmetic is unchanged.

## 5. Behaviour changes

Sampled values, states and step counts of healthy runs are unchanged (compared case by case before and after), except that the random-walk warm-up state has one more field. A diverged chain stops early; the draws it never reached are NaN, and `ChainDraws.count` is the number made. Ends carry reasons; the tensors of SA-F04 have two axes.

## 6. Open, for the owner

- **SA-D1.** Ends on a count still say `converged`: the rejection samplers (draws asked for), annealed importance sampling (end of the ladder), SMC (temperature 1).
- **SA-D2.** Nested sampling where every point has zero likelihood (or a NaN one, which reads as zero) never meets its stop test and runs to the cap, 1,000,000 removals in `nestedSampler`. Should it end `failed` once the live set has been replaced without finding one?
- **SA-D3.** The step-size search says `converged` when it reaches the floating-point limit with no flip (documented). Should that be `failed`?
- **SA-D4.** The warm-ups record the same numbers under two names (`stepSize` and `adapt/stepSize`): the question of the dynamics and nn rounds. Applied 2026-12-17 (decision 16): the `adapt/` paths are the only names.

Not verified: a failing run of the window, random-walk and ChEES warm-ups (their accept step never lets a chain leave the finite numbers, so no fixture reaches it).

## 7. Reproduce

```
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/sampling/observables.test.ts
```
