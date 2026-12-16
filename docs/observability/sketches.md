# Observability audit: sketches

Written 2026-12-16 on branch `agent-o22-gaps`: audit and fix in one pass over `packages/engine/src/lib/sketches`. The definitions are in [README.md](README.md). Gaps are `SK-F01` and `SK-F02`.
Searched first and reused: the case builders, `failureFixture`, `contractSchema` and `quantileSketchContract`.

## 1. Numbers

| what                              | count                                                              |
| --------------------------------- | ------------------------------------------------------------------ |
| entries tagged `@index algorithm` | 7                                                                  |
| cases                             | 11: ten stepped algorithms, and the cuckoo filter once when full   |
| indexed, not covered              | 0                                                                  |
| exemptions left                   | none                                                               |
| failure fixtures                  | 3 (the quantile sketches, which refuse a value that is not finite) |

## 2. Judgements

- A sketch descends no objective and has no stop test, so each algorithm is a simulation and rule R3 does not apply.
- The structures themselves (`bloomFilter`, `tDigest`, `reservoirSample` and the rest) are data structures a caller fills, not runs, and have no tape.

## 3. Gaps, ranked, all fixed

- **SK-F01.** The three quantile sketches logged the paths of `quantileSketchContract` and declared no schema.
- **SK-F02.** No sketch said why it ended. Each reports the length of its stream, and the cuckoo filter how many items found no slot.

## 4. Behaviour changes

None to any result (compared case by case before and after).

## 5. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/sketches/observables.test.ts --maxWorkers=1
```
