# Observability audit: survival

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/survival`, as in the rounds before. The definitions are in [README.md](README.md).
Gaps are `SRV-F01` to `SRV-F06`.
Searched first and reused: `solverCase`, `pathCase`, `estimatorCase`, `channels`, `withContract`, `solverContract` and `gradientContract`.
New: `declaredSolver` in `lib/optim/solvers.ts`, which is `loggedSolver` with its paths in the schema.

## Numbers

| what                 | count                                                                                         |
| -------------------- | --------------------------------------------------------------------------------------------- |
| cases                | 10: Kaplan-Meier, the survival forest, the Cox and AFT solver runs and the four one-call fits |
| indexed, not covered | 0                                                                                             |
| exemptions left      | none                                                                                          |
| skips                | R3 on Kaplan-Meier and the forest                                                             |
| failure fixtures     | 2: covariates that are not numbers, both end `diverged` at step 0                             |

## Judgement

Kaplan-Meier takes one subject per step and the forest grows one tree: there is no objective and nothing to stop on. The regressions minimise a likelihood with a solver from the slot, so their objective, gradient norm and end come from optim.

## Gaps, ranked

Fixed.
- **SRV-F01.** `kaplanMeierAlgorithm` and `survivalForestAlgorithm` recorded metrics with no schema and ended with no reason.
- **SRV-F02.** A run of `coxAlgorithm`, `aftAlgorithm` or a regression fit declared nothing, so the tape did not say which metric was the objective. It declares the solver paths.
- **SRV-F03.** Kaplan-Meier wrote NaN for the standard error once it was not defined. It writes none.

Fixed later.
- **SRV-F04.** `loggedSolver` itself declares no schema, because its callers add paths of their own. Survival uses `declaredSolver`, and so do the KLIEP and uLSIF runs of `learn`, which added none. The callers with paths of their own declare them.
- **SRV-F05.** `coxPath` and `cvCoxPath` took no tracer, and a penalty that ran out of `maxRounds` was not reported. They record a step per penalty, and the path says at which penalties the rounds settled (`converged`).
- **SRV-F06.** `coxData`, `aftData` and the forest take covariates that are not finite. The regressions end `diverged` on the tape, and the returned fit did not say so. The four one-call regressions return the `status` of their run.

## Behaviour changes

Results on finite inputs are unchanged (compared case by case before and after, 10 of 10). The tapes gain a schema and reasons. Kaplan-Meier writes no `standardError` where it wrote NaN.

## Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/survival/observables.test.ts
```
