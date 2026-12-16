# Observability audit: logic

Written 2026-12-16 on branch `agent-o22-gaps`: audit and fix in one pass over `packages/engine/src/lib/logic` (and `logic/ilp`). The definitions are in [README.md](README.md). Gaps are `LG-F01` to `LG-F07`, open questions `LG-D1` and `LG-D2`.
Searched first and reused: the case builders, `failureFixture`, `contractSchema`, `withContract`, `sampleSatContract`, `qmContract` and `unifyContract`.

## 1. Numbers

| what                              | count                                                                                    |
| --------------------------------- | ---------------------------------------------------------------------------------------- |
| entries tagged `@index algorithm` | 32                                                                                       |
| cases                             | 45: the 32, and a second input for the runs that can end without an answer or be capped |
| indexed, not covered              | 0                                                                                        |
| exemptions left                   | none                                                                                     |
| failure fixtures                  | 1 (hinge-loss ADMM)                                                                      |

## 2. Judgements

- The weight learners and the MAP solvers are solvers. The provers, satisfiability searches, rewriting systems, samplers and rule learners are finite procedures, so each is a simulation and rule R3 does not apply.
- Hinge-loss ADMM stops on its primal and dual residuals, which have no quantity (README 2.8). MaxSAT reports only the best assignment so far, a voted perceptron only its errors, and soft-logic weight learning an energy gap without its penalty: none is tagged as an objective.
- A message that a run meets only on some inputs (a conflict, a restart, a bound, an exception) is skipped in the cases that do not meet it.
- Every other weight and probability a constructor takes is validated, so there is one failure fixture.

## 3. Gaps, ranked, all fixed

- **LG-F01.** Hinge-loss ADMM on a potential that was not a number ran to its budget and said `completed`. It ends `diverged`. `massFunction` took a mass that was not a number; it refuses it.
- **LG-F02.** Unification, SampleSAT, Quine-McCluskey and WalkSAT (`flips`, `unsatisfied`) recorded what they did not declare, and DPLL and CDCL declared messages of each other's and of WalkSAT's. Each declares its own.
- **LG-F03.** A run that ended `stopped` or `failed` often gave no reason: DPLL, CDCL and WalkSAT at their budget, Datalog at its fact cap, resolution at its clause cap, SLD on an uncaught error, both unifications, SampleSAT, FOIL, Metagol and learning from failures.
- **LG-F04.** The four learners over the solver slot declared their tensors with the contract's role and the run recorded another, and declared a learning rate that only the `gradient` solver has.
- **LG-F05.** The neural theorem prover declared its embeddings as a matrix and recorded them flattened. The declaration says so now.
- **LG-F06.** No objective or change was tagged in ProbLog EM, hinge-loss ADMM, soft-logic weights, the voted perceptron or WalkSAT.
- **LG-F07.** Hinge-loss ADMM recorded residuals of 0 before its first iteration, which reads as converged. It records none until it has measured them.

## 4. Behaviour changes

Results on finite inputs are unchanged (compared case by case before and after). Hinge-loss ADMM records no `primal` or `dual` at step 0, and ends `diverged` at once on a potential that is not a number; `massFunction` throws on such a mass.

## 5. Open, for the owner

- **LG-D1.** What status should an answer of no carry? DPLL and CDCL say `converged` when a formula is unsatisfiable, `unifyAlgorithm` says `failed` when two terms do not unify, Martelli-Montanari says `stopped`, SampleSAT says `failed`, and SLD says `stopped` on an uncaught error.
- **LG-D2.** Evidence combination, Find-S and candidate elimination say `converged` when they have seen every example. The same question as decision 1 of [decisions.md](decisions.md).

## 6. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/logic/observables.test.ts --maxWorkers=1
```
