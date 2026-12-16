# Observability audit: ensembles

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/ensembles`, as in the rounds before. The definitions are in [README.md](README.md). Gaps are `ENS-F01` to `ENS-F07`, the open questions are `ENS-D1` and `ENS-D2`.
Searched first and reused: `estimatorCase`, `pathCase`, `failureFixture`, `divergedIfNotFinite`, `traceFit`, `traceTarget`, `channelSources` and `withContract`. Nothing new was added to `lib/trace`.

## 1. Numbers

| what                    | count                                                                                     |
| ----------------------- | ----------------------------------------------------------------------------------------- |
| entries tagged `@index` | 28: 27 estimators and one algorithm                                                       |
| cases                   | 30: these, `randomTreesEmbeddingAlgorithm` and `explainableBoosting` in one call          |
| indexed, not covered    | 0                                                                                         |
| exemptions left         | none                                                                                      |
| failure fixtures        | 8: 3 end `diverged`, 5 end `failed` because a tree or a distribution refuses the overflow |

## 2. Judgement

A rule that does not apply is skipped in the case table with its reason. Bagging, forests, voting and stacking fit members on their own and optimise nothing. AdaBoost and TrAdaBoost record the weighted error of each member, which is not a loss. Gradient, histogram, cyclic and natural gradient boosting lower a loss, so `boost/trainLoss` is tagged `objective`; they run a count of rounds and have no first-order stop test.

## 3. Gaps, ranked, all fixed

- **ENS-F01.** Logging every path of a bagging classifier or regressor threw at step 0: the member surface read a member that does not exist yet.
- **ENS-F02.** A run that lost its numbers ended `completed`: bagging and forest averaging (summed outputs), gradient and histogram boosting and the explainable boosting machine (training loss), NGBoost (the parameters) and AdaBoost (a member's weighted error). They end `diverged`.
- **ENS-F03.** AdaBoost that stopped early (a perfect member, or a member no better than chance) and gradient boosting stopped by its held-out loss ended `completed`. They end `stopped`.
- **ENS-F04.** No run gave a reason for its end.
- **ENS-F05.** `averagingAlgorithm` and `randomTreesEmbeddingAlgorithm` run on their own wrote events that no schema declared.
- **ENS-F06.** `quantileForest` left a tape with no run and no end.
- **ENS-F07.** `explainableBoosting`, the one-call form, took no tracer.

## 4. Behaviour changes

Fitted results on finite inputs are unchanged (compared case by case before and after, 29 of 29). The statuses `stopped` and `diverged` appear where `completed` did. `explainableBoosting` takes `tracer`, `policy` and `parent`. `quantileForest` writes a run `quantileForest/fit` with its end.

## 5. Not covered

- The members of an ensemble are fitted without the caller's tracer: the tape has the ensemble's steps, not each member's fit.
- A squared loss that overflows in a forest, in exact gradient boosting, in voting or in stacking throws from the tree grower (`nodes[0].impurity is NaN`), and NGBoost from the normal's scale. The run is on the tape as `failed` with that message. The tree grower is outside this area.
- NGBoost keeps running with a scale of zero when its line search finds no descent. Ending there would change the fitted stages.

## 6. Open, for the owner

- **ENS-D1.** Should a count of rounds end `completed` (as now) for boosting and forests? It is the same question as KM-D1.
- **ENS-D2.** Should NGBoost end `stopped` when its line search fails, and keep no empty rounds?

## 7. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/ensembles/observables.test.ts
```
