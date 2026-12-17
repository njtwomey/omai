# Observability audit: patterns

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/patterns`, as in the rounds before. The definitions are in [README.md](README.md).
Gaps are `PAT-F01` to `PAT-F03`. There is no open question.
Searched first and reused: `solverCase` and the reasons of the trace contract.

## Numbers

| what                 | count                                                                                     |
| -------------------- | ----------------------------------------------------------------------------------------- |
| cases                | 7: the 6 indexed algorithms and GSP's level-wise counterpart, Apriori                     |
| indexed, not covered | 0                                                                                         |
| exemptions left      | none                                                                                      |
| skips                | R3 on all: the miners enumerate and the subgroup searches pick rules one at a time        |
| failure fixtures     | none: item ids and the support threshold are checked, and nothing is computed to infinity |

## Gaps, ranked, all fixed

- **PAT-F01.** The last step of Apriori-SD, and of CN2-SD when it found no rule of positive quality, recorded the previous rule as a rule chosen again.
- **PAT-F02.** No miner or subgroup search said why it ended.
- **PAT-F03.** The subgroup searches recorded a quality of 0 before the first rule.

## Behaviour changes

The patterns and rules found are unchanged (compared case by case before and after). The state of a subgroup search carries `exhausted` after a last step that found no rule. A tape has one `rule` message per rule chosen, and no `quality` before the first.

## Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/patterns/observables.test.ts
```
