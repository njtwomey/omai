# Observability audit: fields

Written 2026-12-16 on branch `agent-o22-gaps`: audit and fix in one pass over `packages/engine/src/lib/fields`. The definitions are in [README.md](README.md). Gaps are `FD-F01` to `FD-F03`.
Searched first and reused: the case builders, `failureFixture`, `contractSchema`, `divergedIfNotFinite` and the three fit contracts.

## 1. Numbers

| what                              | count                                                                              |
| --------------------------------- | ---------------------------------------------------------------------------------- |
| entries tagged `@index estimator` | 3                                                                                  |
| cases                             | 10: 3 algorithms (and density control as a fourth), 3 methods and 3 one-call fits |
| indexed, not covered              | 0                                                                                  |
| exemptions left                   | none                                                                               |
| failure fixtures                  | 3                                                                                  |

## 2. Judgements

- The three fits are trainers: the loss is the objective and the global gradient norm the stationarity measure.

## 3. Gaps, ranked, all fixed

- **FD-F01.** The fits logged the paths of their contracts and declared no schema, so a run outside a session described none of them.
- **FD-F02.** No metric was tagged: a viewer could not ask for the objective or the gradient norm of a fit, and the loss, error, ratio and norm had no direction.
- **FD-F03.** A fit whose gradient was not finite on a finite loss went on to its budget. It ends `diverged` on either.

## 4. Behaviour changes

Results on finite inputs are unchanged (compared case by case before and after).

## 5. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/fields/observables.test.ts --maxWorkers=1
```
