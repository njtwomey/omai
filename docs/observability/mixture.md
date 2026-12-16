# Observability audit: mixture

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/mixture`, as in the rounds before. The definitions are in [README.md](README.md). Gaps are `MIX-F01` to `MIX-F03`.
Searched first and reused: `solverCase`, `bayesianCase`, `estimatorCase`, `failureFixture` and `divergedIfNotFinite`. Nothing new was added to `lib/trace`.

## 1. Numbers

| what                    | count                                                                              |
| ----------------------- | ---------------------------------------------------------------------------------- |
| entries tagged `@index` | 5: 2 estimators and 3 algorithms                                                   |
| cases                   | 6: these, and a diagonal mixture from a random start with two restarts             |
| indexed, not covered    | 0                                                                                  |
| exemptions left         | none                                                                               |
| failure fixtures        | 3: one ends `diverged`, two end `failed` because a factorisation refuses the input |

## 2. Judgement

The mean log likelihood of EM is tagged `objective`. The variational lower bound is tagged `evidence`, as the README gives a bound on the log evidence. The change of either is the stop measure (`change`).

## 3. Gaps, ranked, all fixed

- **MIX-F01.** A fit whose log likelihood or bound stopped being finite could only end at its step cap, as `completed`. It ends `diverged`.
- **MIX-F02.** No run gave a reason for its end.
- **MIX-F03.** No metric had a quantity, and the change had no direction.

## 4. Behaviour changes

Fitted results on finite inputs are unchanged (compared case by case before and after, 6 of 6).

## 5. Not covered

- The k-means that starts a mixture runs without a tracer.

## 6. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/mixture/observables.test.ts
```
