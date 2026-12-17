# Observability audit: stats

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/stats`, as in the rounds before. The definitions are in [README.md](README.md).
Gaps are `STA-F01` to `STA-F07`, the open question is `STA-D1`.
Searched first and reused: the case builders, `failureFixture`, `divergedIfNotFinite`, `traceTarget`, `channels`, `withContract` and `nullContract`.

## Numbers

| what                 | count                                                                                     |
| -------------------- | ----------------------------------------------------------------------------------------- |
| cases                | 9: every indexed algorithm and estimator                                                  |
| indexed, not covered | 0                                                                                         |
| exemptions left      | none                                                                                      |
| skips                | R3 on the procedures that draw or read a set number of things; R3.stop on RANSAC          |
| failure fixtures     | 6: statistics that are not numbers, a score that is not finite, no row within a threshold |

## Gaps, ranked, all fixed

- **STA-F01.** The permutation and Monte Carlo tests, the bootstrap, the permutation null and the SPRT ended `converged` or `completed` on a statistic that is not a number. With an observed statistic that is not a number, the permutation null recorded the smallest p-value it can (1 in 201 for 200 draws). They end `diverged`.
- **STA-F02.** `newtonMleAlgorithm` ran out its iterations on a score that is not finite and ended `completed`. It ends `diverged`.
- **STA-F03.** RANSAC ended `converged` when no trial had a row within the threshold. It ends `failed`.
- **STA-F04.** `minimizationAlgorithm` declared nothing, and the permutation null logged paths its schema did not declare.
- **STA-F05.** Only RANSAC said why it ended.
- **STA-F06.** The log-likelihood and the score norm of Newton's method had no quantity.
- **STA-F07.** `noiseContrastiveEstimation` and `rankingNce` took no tracer for the fit inside them.

## Behaviour changes

Results on finite inputs are unchanged (compared case by case before and after, 9 of 9). The statuses of STA-F01 to STA-F03 change for the runs named there. No p-value, score norm or assigned arm is recorded before there is one. `noiseContrastiveEstimation` and `rankingNce` take `tracer`, `policy` and `parent`.

## Decision needed

- **STA-D1.** The resampling procedures end `converged` after a set number of draws. It is question 11 of [decisions.md](decisions.md).

## Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/stats/observables.test.ts
```
