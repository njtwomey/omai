# Observability audit: gam

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/gam`, as in the rounds before. The definitions are in [README.md](README.md). Gaps are `GAM-F01` to `GAM-F07`, the open question is `GAM-D1`.
Searched first and reused: `solverCase`, `simulationCase`, `estimatorCase`, `pathCase`, `failureFixture`, `divergedIfNotFinite`, `withContract`, `traceTarget` and the deviance of the penalised fit. Nothing new was added to `lib/trace`.

## 1. Numbers

| what                    | count                                                                                |
| ----------------------- | ------------------------------------------------------------------------------------ |
| entries tagged `@index` | 10 estimators and algorithms (and functions with no run of their own)                |
| cases                   | 18: these, a GCV and an outer variant, and the 4 fits in one call                    |
| indexed, not covered    | 0                                                                                    |
| exemptions left         | 3 rule parts, on the 3 additive networks                                             |
| failure fixtures        | 5: 4 end `diverged`, the outer iteration ends `failed` in its one-dimensional search |

## 2. Judgement

What a penalised fit lowers is tagged `objective`: the penalised deviance under the performance iteration and backfitting, the smoothing criterion under the outer iteration and the extended and GAMLSS families. The relative change of the penalised deviance is the performance iteration's stop measure (`change`), the gradient of the criterion the outer one's (`stationarity`). A GCV or UBRE run takes one step, a whole simplex search, and has no stop measure.

## 3. Gaps, ranked, all fixed

- **GAM-F01.** A response that overflows ended `converged` (backfitting) or ran on to its cap (the penalised and GAMLSS iterations). The runs end `diverged`.
- **GAM-F02.** The outer and extended iterations ended `converged` when no step could lower the criterion although its gradient was not small. They end `stopped` and say the gradient.
- **GAM-F03.** No run gave a reason for its end.
- **GAM-F04.** No metric had a quantity, and the performance iteration recorded no stop measure.
- **GAM-F05.** `extendedAlgorithm` and `gamlssAlgorithm` declared no schema, so their events were undeclared and their tensors had no shape. The GCV outer iteration declared a gradient it never wrote.
- **GAM-F06.** `fitGam`, `fitGamOuter`, `fitExtended`, `fitGamlss`, `fitCoxGam` and `profileFamilyParameter` took no tracer.
- **GAM-F07.** In `lib/sampling`, a chain that reached its step cap gave the reason "the position is not finite". The reason is given only when the chain diverged.

## 4. Behaviour changes

Fitted results on finite inputs are unchanged (compared case by case before and after; the only differences are the new state fields `change` and `penalisedDeviance`). `stopped` and `diverged` appear where `converged` did. The one-call fits take `tracer`, `policy` and `parent`. New channel `solver/change` on `gam` and `gamClassifier`, new metric `penalisedDeviance` on backfitting, new export `penalisedDevianceAt`.

## 5. Not covered

- The additive networks run on the trainer base: a direction for `train/gradNorm`, shapes for the layer tensors and descriptions for two messages belong to `learn` and `nn`. They are the three exemptions.
- The inner penalised fits of the outer and extended iterations are not on the tape.

## 6. Open, for the owner

- **GAM-D1.** Is `stopped` right for an outer iteration that stalls with a gradient of more than 1e-3, or should it be `failed`? It is the same question as GP-D1.

## 7. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/gam/observables.test.ts
```
