# Observability audit: anomaly

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/anomaly`, as in the rounds before. The definitions are in [README.md](README.md).
Gaps are `ANO-F01` to `ANO-F04`.
Searched first and reused: `solverCase`, `estimatorCase`, `failureFixture`, `divergedIfNotFinite` and `traceFit`. Nothing new was added to `lib/trace`.

## Numbers

| what                 | count                                                                      |
| -------------------- | -------------------------------------------------------------------------- |
| cases                | 14: the stepped detectors, their estimators, and the closed-form detectors |
| indexed, not covered | 0                                                                          |
| exemptions left      | none                                                                       |
| skips                | R3 on every case; the shadowed `solver/` paths of the two forests          |
| failure fixtures     | 3 (rows whose squared distances overflow), all end `diverged`              |

## Judgement

A detector scores rows against one another, or grows a set number of trees: there is no objective and nothing to stop on. The forests have no failure fixture: a split compares values, so large rows do not lose their scores.

## Gaps, ranked

Fixed.
- **ANO-F01.** The local outlier factor, the connectivity factor and the neighbour-distance detector ended `completed` with factors or scores that are not finite. They end `diverged`.
- **ANO-F02.** The PCA detector, HBOS and ECOD left a tape with no run and no end.
- **ANO-F03.** No detector gave a reason for its end.

Left.
- **ANO-F04.** On the two isolation forest estimators the tape declares `solver/trees` and `solver/scoreChange` and never writes them: `forest/trees` and `forest/scoreChange` read the same observations. The fix is in the iterative base (`lib/learn/bases/iterative.ts`), where a particular that renames a solver channel would take its place, and it touches every estimator that renames one.

## Behaviour changes

Scores on finite inputs are unchanged (compared case by case before and after, 14 of 14). The closed-form detectors write a run `<name>/fit` with its end.

## Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/anomaly/observables.test.ts
```
