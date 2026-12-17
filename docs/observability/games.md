# Observability audit: games

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/games`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). Gaps are `GA-F01` to `GA-F04`, open questions are `GA-D1` to `GA-D3`.
Searched first and reused: `solverCase`, `onlineCase`, `simulationCase`, `pathCase`, `failureFixture`, `divergedIfNotFinite`, `withContract`, `TraceTarget` and the contracts the folder already had. The helper is unchanged.

## 1. Numbers

| what                                                            | count                                                                                                                                           |
| --------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| entries tagged `@index algorithm` (the folder has no estimator) | 12                                                                                                                                              |
| cases                                                           | 28: the 12, two exported algorithms with no tag (`cfrAlgorithm`, `lemkeHowsonAlgorithm`) and 14 functions that run one of them in a single call |
| indexed, not covered                                            | 0                                                                                                                                               |
| exemptions left                                                 | none                                                                                                                                            |
| failure fixtures                                                | 14                                                                                                                                              |

## 2. Judgements (skips)

- The replicator dynamics and the sampled Shapley values are of the kind `simulation`; repeated play and regret minimisation are `online`.
- PSRO has no objective and no stop value: it stops when the oracle finds no new strategy (`R3.objective`, `R3.stop`).
- Iterated elimination and Lemke-Howson are finite procedures (`R3.objective`, `R3.stop`).

## 3. Gaps, ranked, all fixed

- **GA-F01.** A payoff that is not finite did not show: repeated play ran to its cap, and best-response dynamics, PSRO, iterated elimination and Lemke-Howson ended `converged`. All 14 algorithms now end `diverged`.
- **GA-F02.** Ends gave no reason.
- **GA-F03.** The replicator dynamics, the sampled Shapley values and iterated elimination logged by a contract and declared no schema.
- **GA-F04.** `sampledShapley` and `iteratedElimination` left no tape. They take `tracer`, `policy` and `parent`.

## 4. Behaviour changes

Results on finite games are unchanged (compared case by case before and after). With a payoff that is not finite, repeated play and PSRO stop before the first round; Lemke-Howson pivots as before and only the end status changes.

## 5. Open, for the owner

- **GA-D1.** NashConv and exploitability are gaps to equilibrium, and README 2.8 gave a gap no quantity. So no game run said which number measures its progress. Applied (decision 12): both carry the quantity `gap`.
- **GA-D2.** `sampledShapley` ends `converged` after a count of orders, not a test.
- **GA-D3.** `normalFormGame` accepts payoffs that are not finite. Should it throw, by the failure convention (F5)?

Not verified: PSRO with its default meta-solver on a payoff that is not finite (the fixture uses `uniform`).

## 6. Reproduce

```
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/games/observables.test.ts
```
