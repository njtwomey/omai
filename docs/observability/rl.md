# Observability audit: rl

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/rl`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). Gaps are `RL-F01` to `RL-F06`, the bug is `RL-B1`, open questions are `RL-D1` to `RL-D3`.
Searched first and reused: `solverCase`, `onlineCase`, `simulationCase`, `pathCase`, `failureFixture`, `divergedIfNotFinite`, `toleranceStop`, `withContract`, `TraceTarget` and the journals of `rl/_history.ts`. The helper is unchanged.

## 1. Numbers

| what                                                            | count                                                                                                                                                 |
| --------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| entries tagged `@index algorithm` (the folder has no estimator) | 13                                                                                                                                                    |
| cases                                                           | 28: the 13, two exported algorithms with no tag (`mctsAlgorithm`, `fittedQIterationAlgorithm`) and 13 functions that run one of them in a single call |
| indexed, not covered                                            | 0                                                                                                                                                     |
| exemptions left                                                 | none                                                                                                                                                  |
| failure fixtures                                                | 15                                                                                                                                                    |

## 2. Judgements (skips)

- A fixed-point iteration of a Bellman operator has no objective (`R3.objective`). Policy iteration improves the value from the start, so there it is the objective.
- Primal-dual policy gradient and the cross-entropy planner run the rounds they are given and test nothing (`R3.stop`).
- Finite-horizon value iteration, rollouts and the two planners are of the kind `simulation`; the training loop is `online`.
- `R1.never-emitted` for `policyIteration` and `rolloutPlanner`: see RL-D1.

## 3. Gaps, ranked, all fixed

- **RL-F01.** Runs whose values or returns left the finite numbers ran to their cap and ended `completed` (the planner of rollout batches ended `converged`). All 15 algorithms now end `diverged`; an exact policy evaluation that overflows still throws, so policy iteration and primal-dual end `failed`.
- **RL-F02.** `policyEvaluation` (iterative) and `rolloutPlanner` left no tape. They take `tracer` and `parent` (the former also `policy`).
- **RL-F03.** Declared and emitted did not agree: the `eval/*` and `plan/*` paths and the `rl/episode/end` message were recorded undeclared, and training declared `evalReturn` with no evaluation asked for.
- **RL-F04.** A first point that was not a value: `delta` was the largest double before any sweep, `eliteReturn` and `bestReturn` minus infinity before any simulation. Now left off.
- **RL-F05.** No quantity tags and no shapes: `change` on `delta` and policy iteration's `changed`, `objective` on policy iteration's `startValue`, primal-dual `reward` and the planner's `bestReturn`; shapes on `V`, `Q`, `visits`, `values`.
- **RL-F06.** Ends gave no reason. Fixed-point iterations give the stop value and tolerance.

## 4. Bug

- **RL-B1.** `policyEvaluation` reported "I - gamma P_pi is singular (the policy never terminates)" for every failure of the solve, including values that overflow. The message now carries the solve's own.

## 5. Behaviour changes

Final states and results of healthy runs are unchanged (compared case by case before and after). `delta` starts at the first sweep (modified policy iteration at step 2), the planner's returns at step 1. Non-finite runs stop early. `trainingAlgorithm` declares `evalReturn` only with `evalEvery`.

## 6. Open, for the owner

- **RL-D1.** `policyIteration` and `rolloutPlanner` use the option `policy` for a policy of their own (the start, the rollouts), so a caller cannot set the trace policy, and with a tracer alone the tensors are not recorded. Rename one of the two names?
- **RL-D2.** `rolloutPlanner` ends `converged` after its last batch, a count and not a test.
- **RL-D3.** Primal-dual policy gradient and the cross-entropy planner have no quantity that says how far they are from done; one would be new. Decision 12 added the quantity `gap`, but neither method reports a number that is one (they log returns, costs, the multiplier and the constraint violation), so neither carries it: that needs a new metric.

Not verified: a training run is judged by its returns, so an agent whose own statistics stop being finite while the returns stay finite is not ended.

## 7. Reproduce

```
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/rl/observables.test.ts
```
