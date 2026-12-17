# Observability audit: worlds

Written 2026-12-16 on branch `agent-o22-gaps`: audit and fix in one pass over `packages/engine/src/lib/worlds`. The definitions are in [README.md](README.md). Gaps are `WO-F01`.
Searched first and reused: the case builders and `pathCase`. Both one-call forms already took a tracer.

## 1. Numbers

| what                              | count                                                        |
| --------------------------------- | ------------------------------------------------------------ |
| what                              | count                                                        |
| entries tagged `@index algorithm` | 2 (maze generation, cellular-automaton caves)                |
| cases                             | 12: the cave, the 9 maze generators and the 2 one-call forms |
| indexed, not covered              | 0                                                            |
| exemptions left                   | none                                                         |
| failure fixtures                  | 0: both are constructions on a discrete map                  |

## 2. Judgements

- A maze or a cave is a simulation: there is no objective and no stop measure.
- Everything passed the rules on the first run.
- Braiding, the noise functions, the room generator, the analyses of the cell graph and the greedy paths are single passes, not runs.

## 3. Gaps, ranked, all fixed

- **WO-F01.** A cave run ends after a fixed number of generations and said `converged` with nothing more. It says it ran them all.

## 4. Behaviour changes

- Worlds are unchanged (compared case by case before and after).

## 5. Open, for the owner

- **WO-D1.** The cave automaton ends `converged` after a fixed count. Under the rule of question 11 in [decisions.md](decisions.md) it would end `completed`. Not applied.

## 6. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/worlds/observables.test.ts --maxWorkers=1
```
