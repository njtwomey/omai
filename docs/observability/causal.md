# Observability audit: causal

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/causal`, as in the rounds before. The definitions are in [README.md](README.md).
Gaps are `CAU-F01` to `CAU-F05`, the open question is `CAU-D1`.
Searched first and reused: `solverCase`, `failureFixture`, `divergedIfNotFinite` and `declaredSolver`.

## Numbers

| what                 | count                                                                                 |
| -------------------- | ------------------------------------------------------------------------------------- |
| cases                | 4: the causal forest, double machine learning, placebo-in-space and entropy balancing |
| indexed, not covered | 0                                                                                     |
| exemptions left      | none                                                                                  |
| skips                | R3 on the three that do a set number of things                                        |
| failure fixtures     | 1: finite outcomes whose squares overflow, ends `diverged`                            |

## Gaps, ranked

Fixed.
- **CAU-F01.** Double machine learning ended `converged` with an effect or a standard error that is not finite. It ends `diverged`.
- **CAU-F02.** The forest, double machine learning and placebo-in-space gave no reason for their end.
- **CAU-F03.** Before the first step they recorded an estimate of 0, and a NaN standard error or ratio. They record neither.
- **CAU-F04.** A run of `entropyBalancingAlgorithm` declared nothing. It declares the solver paths.

Fixed later.
- **CAU-F05.** The one-call estimators took no tracer, so their runs left no tape. `causalForest`, `doubleMachineLearning`, `placeboInSpace`, `entropyBalancing` and `tmle` take `tracer`, `policy` and `parent`. The others are closed-form calculations with nothing to record.

## Behaviour changes

Results on finite inputs are unchanged (compared case by case before and after, 4 of 4).

## Decision needed

- **CAU-D1.** The forest, double machine learning and placebo-in-space end `converged` after a set number of steps. It is question 11 of [decisions.md](decisions.md).

## Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/causal/observables.test.ts
```
