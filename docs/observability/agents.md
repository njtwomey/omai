# Observability audit: agents

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/agents`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). Gaps are `AG-F01` to `AG-F07`, open questions are `AG-D1` to `AG-D3`.
Searched first and reused: `solverCase`, `trainerCase`, `onlineCase`, `pathCase`, `failureFixture`, `divergedIfNotFinite`, `toleranceStop`, `withContract`, `TraceTarget`, `globalNorm` of `lib/optim` and the parent runs of `lib/trace`. The helper is unchanged.

## 1. Numbers

| what                              | count                                                                                                                      |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| entries tagged `@index algorithm` | 14                                                                                                                         |
| entries tagged `@index estimator` | 2                                                                                                                          |
| cases                             | 30: the 16, five more learners under `offlineAlgorithm` and nine functions that run one of the algorithms in a single call |
| indexed, not covered              | 0                                                                                                                          |
| exemptions left                   | none                                                                                                                       |
| failure fixtures                  | 15                                                                                                                         |

## 2. Judgements (skips)

- The fixed-point iteration of tabular IQL has no objective, and maximum-entropy IRL never computes the likelihood it ascends (`R3.objective`).
- Tabular adversarial imitation runs the rounds it is given and tests nothing (`R3.stop`).
- The bandit run, the four best-arm strategies and self-play are of the kind `online`; the functions that run an algorithm once are `path` cases.

## 3. Gaps, ranked, all fixed

- **AG-F01.** Runs that left the finite numbers ran to their cap and ended `completed`. All 14 algorithms now end `diverged`; an exact policy evaluation that overflows still throws, so adversarial imitation ends `failed`.
- **AG-F02.** The gradient trainers had a loss and no stop measure: the six offline learners, AlphaZero, DAgger, fictitious self-play and GRPO now report the gradient norm of their last minibatch. AlphaZero and IQL also report the loss they descend, and every such loss is tagged `objective`.
- **AG-F03.** Ends gave no reason.
- **AG-F04.** Declared and emitted did not agree: GRPO recorded its reward and share of equal groups twice, the second time under undeclared names at the next step; the bandit run and the best-arm strategies had no schema; two events had no description.
- **AG-F05.** A first point that was not a value: zeros before anything was trained or played (the trainers), and the largest double as the residual of tabular IQL and of the sweeping planner's statistics. Left off.
- **AG-F06.** `runBandit`, `runBestArm`, `tabularIql`, `fitDynamicsEnsemble` and the `fit` of `preferenceRewardModel` could not be traced. They take `tracer`, `policy` and `parent`; the ensemble records one run with its members' trainings as children.
- **AG-F07.** Quantities and shapes: `stationarity` on the gradient norms, `change` on the delta of tabular IQL; shapes on `V`, `reward`, `svf` and `logits`.

## 4. Behaviour changes

Results of healthy runs are unchanged (compared case by case before and after). The only differences in final states are new fields: `gradientNorm` on the trainers' states (`averageGradientNorm` on a fictitious self-play player), and `loss` on the IQL state.
- The GRPO tape has no `reward` and `equalGroups` series: read `grpo/reward` and `grpo/equalGroups`, labelled with the step that drew the batch.
- The trainers' series start at step 1.
- A self-play generation whose training diverged has a mean return of `NaN` and ends the run.

## 5. Open, for the owner

- **AG-D1.** The best-arm strategies stop on a statistical test and end `completed`. Should that be `converged`?
- **AG-D2.** TD3+BC reports the gradient norm of its critics only; the actor's update, every few steps, has none.
- **AG-D3.** Self-play is judged by its mean return, so a learner whose own statistics stop being finite while the returns stay finite is not ended (as in rl).

Not verified: the failure of BCQ, IQL, TD3+BC and the decision transformer (they share the offline runner's check, which is exercised through behaviour cloning and CQL).

## 6. Reproduce

```
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/agents/observables.test.ts
```
