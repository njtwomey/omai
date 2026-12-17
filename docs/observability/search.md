# Observability audit: search

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/search`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). Gaps are `SR-F01` to `SR-F07`, the bug `SR-B1`, open questions are `SR-D1` to `SR-D5`.
Searched first and reused: the case builders, `failureFixture`, `withContract`, `SearchRunOptions` and the contracts of the step beam and NEAT.

## 1. Numbers

| what                              | count                                                                                |
| --------------------------------- | ------------------------------------------------------------------------------------ |
| entries tagged `@index algorithm` | 33                                                                                   |
| cases                             | 82: 39 exported algorithms (tagged or not) and 43 functions that run one in one call |
| indexed, not covered              | 0                                                                                    |
| exemptions left                   | none                                                                                 |
| failure fixtures                  | 20                                                                                   |

## 2. Judgements (skips)

- Path searches, game searches, constraint searches, refinement, the planners and the step beam are finite procedures: no objective and no stop value (`R3.objective`, `R3.stop`).
- Population methods and Monte Carlo tree search report the best and the mean found, which have no quantity, and run a set number of rounds.
- The local searches end where no move improves, or at a budget (`R3.stop`). Random restart and local beam report only the best so far (`R3.objective`).

## 3. Gaps, ranked, all fixed

- **SR-F01.** A run whose scores were not numbers did not end `diverged`. The local searches stopped or ran their budget out; the game searches passed over such a leaf and ended `converged`; tree search kept selecting the branch whose mean was not a number; refinement ended `converged` with nothing; the population methods, the step beam and NEAT carried such a score to the end.
- **SR-F02.** The path searches, the local searches, AC-3, backtracking and the planners stopped without saying why, and the step beam and NEAT completed without saying why.
- **SR-F03.** Placeholder points: an infinity as the value of a game before any child was backed up, and as the best or threshold of a refinement, a step beam and an ant colony; not-a-number as the temperature before the first step (and at every step of the searches that have none) and as the best of random restart. They are left out.
- **SR-F04.** Messages were declared that a run never writes: `bound` for searches that deepen no bound, `prune` for searches that prune nothing, `wipeout` for backtracking without inference.
- **SR-F05.** The step beam and NEAT declared no schema, and NEAT's event had no description.
- **SR-F06.** `stepBeamSearch` left no tape. It takes the run options the other searches take.
- **SR-F07.** The value of a local search and the conflicts of min-conflicts had no quantity.

## 4. Bug

- **SR-B1.** In the discrete particle swarm a score that was not a number replaced a particle's best score but not its best position, and from then on the swarm's best could not improve. It now replaces neither.

## 5. Behaviour changes

Results on finite inputs are unchanged (compared case by case before and after; the states of the game, tree and refinement searches carry one new flag). On scores that are not numbers, runs end `diverged` and most stop early, and the particle swarm keeps improving (SR-B1). The tapes lose the placeholder points of SR-F03 and the messages of SR-F04 are no longer declared where they cannot occur, and gain reasons. One test that read the temperature series past its placeholder now reads it by step.

## 6. Open, for the owner

- **SR-D1.** A score that is not a number is never replaced once it is the best or the starting value, so the population methods and local searches return it. The run now ends `diverged`. Should such a score rank worst instead, so that the search goes on?
- **SR-D2.** A heuristic that returns not-a-number goes unnoticed: the path search still finds a goal at its right cost, in a meaningless order. Reject it, as such a step cost is rejected?
- **SR-D3.** The result types have no word for it: a local search that ends `diverged` returns `local-optimum` or `budget`, and a game search `solved`. Should they gain `diverged`?
- **SR-D4.** The step beam records its score and candidate count twice, as observed metrics and under the paths of its contract. Keep one (as SA-D4)? Applied 2026-12-17 (decision 32): `stepBeam/score` and `stepBeam/candidates` are the only names.
- **SR-D5.** Reaching a target ends the genetic algorithm `converged` and NEAT `completed`. One word?

## 7. Reproduce

```
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/search/observables.test.ts
```
