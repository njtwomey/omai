# Observability audit: data

Written 2026-12-16 on branch `agent-o22-gaps`: audit and fix in one pass over `packages/engine/src/lib/data`. The definitions are in [README.md](README.md). Gaps are `DA-F01`.
Searched first and reused: the case builders and the stream's own contract (`streamContract`), which already declared all it logs.

## 1. Numbers

| what                              | count                                                                               |
| --------------------------------- | ----------------------------------------------------------------------------------- |
| entries tagged `@index algorithm` | 1 (`streamAlgorithm`)                                                               |
| cases                             | 3: concept, regression and label streams                                            |
| indexed, not covered              | 0                                                                                   |
| exemptions left                   | none                                                                                |
| failure fixtures                  | 0: the options of a stream are checked on the way in, so a run cannot go non-finite |

## 2. Judgements

- A stream is a simulation: it has no objective and nothing to converge to.
- The rest of `data` is generators, splits, modifiers and loaders that return their result at once; none of them is a run.

## 3. Gaps, ranked, all fixed

- **DA-F01.** A stream that ran to its end said `completed` and no reason. It says how many steps it delivered.

## 4. Behaviour changes

Results are unchanged (compared case by case before and after).

## 5. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/data/observables.test.ts --maxWorkers=1
```
