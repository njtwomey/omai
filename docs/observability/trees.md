# Observability audit: trees

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/trees`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). The typed channels of the estimators are in [channels.md](channels.md). Gaps are `TR-F01` to `TR-F06`, open questions are `TR-D1` to `TR-D4`.
Searched first and reused: the case builders, `failureFixture`, `channels`, `channelSources`, `contractSchema`, the tree channel tables, `traceTarget` and the pruning code.

## 1. Numbers

| what                 | count                                                                   |
| -------------------- | ----------------------------------------------------------------------- |
| indexed              | 9 algorithms and 10 estimators                                          |
| cases                | 28: 12 algorithm configurations, 10 estimators and 6 one-call functions |
| indexed, not covered | 0                                                                       |
| exemptions left      | none                                                                    |

## 2. Judgements

- A tree is grown a node at a time and nothing is minimised along the way: the growers are excused the objective and stop-measure rules.
- The soft tree is fitted by a smooth solver: its loss is the objective.
- `tree/search` is written when a session concludes. A bare run does not call `conclude`, so the grower's own cases are excused the rule that every declared path is written.
- The typed channel tables give the growers their schemas. The estimators keep the paths they had.

## 3. Gaps, ranked, all fixed

- **TR-F01.** `reducedErrorAlgorithm` recorded a held-out error of 0 at every step until the root was decided. It records the error once, at the root.
- **TR-F02.** `treeSampler` on a posterior that is not finite ended `completed`. It ends `diverged`.
- **TR-F03.** Eight algorithms did not declare what they log.
- **TR-F04.** `costComplexityPath`, `pruneTree`, `reducedErrorPrune`, `growBayesTree` and `sampleTrees` left no tape. They take `tracer`, `policy` and `parent`.
- **TR-F05.** Runs ended without saying why.
- **TR-F06.** The soft tree's loss had no quantity.

## 4. Behaviour changes

Results are unchanged: compared case by case before and after, the sampler's draws included.
- The series `prune/trainError` of reduced-error pruning has one record.
- `sampleTrees` runs each chain as `treeSampler` with the chain's own keys.
- Runs gain end reasons.

## 5. Limits

- The unit tests of the source files, `channels.test.ts` among them, were not run in this round, only the conformance tests of the area.
- `growTree` with a tracer does not write `tree/search`.

## 6. Open, for the owner

- **TR-D1.** Should `runAlgorithm` call `conclude`, so that a bare run writes what a session writes at its end?
- **TR-D2.** `prune/trainError` is the held-out error in reduced-error pruning. Should it have a path of its own?
- **TR-D3.** Growth and pruning end `converged` when there is no node left. `completed` may be the truer word.
- **TR-D4.** `pruneTree` runs the pruning in place unless a tracer is given, and as the algorithm when one is. Is one path for both wanted?
