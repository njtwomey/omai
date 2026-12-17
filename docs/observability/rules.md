# Observability audit: rules

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/rules`, as in the rounds before. The definitions are in [README.md](README.md).
Gaps are `RUL-F01` to `RUL-F03`, the open question is `RUL-D1`.
Searched first and reused: `solverCase`, `estimatorCase` and the reasons and quantities of the trace contract.

## Numbers

| what                 | count                                                                                               |
| -------------------- | --------------------------------------------------------------------------------------------------- |
| cases                | 14: the 9 indexed methods, the OneR, decision table, CORELS and rule list searches, and PRISM mode  |
| indexed, not covered | 0                                                                                                   |
| exemptions left      | none                                                                                                |
| skips                | R3 on covering; R3.stop on the other searches; R1.never-emitted on the seven estimators (RUL-F03)   |
| failure fixtures     | none: labels are class codes, and a missing feature value is a value the rules are written to carry |

## Gaps, ranked

Fixed:
- **RUL-F01.** No rule search said why it ended. They do: the class left, the rules or features allowed, the list certified or the prefix budget spent.
- **RUL-F02.** OneR's best errors, the decision table's accuracy, RIPPER's description length, CORELS' objective and the best log posterior had no quantity.

Left:
- **RUL-F03.** On the estimators the `solver/` paths and the typed `rule/`, `ruleset/`, `search/` and `chain/` paths read the same observations. A tape that subscribes both, as `'all'` does, records only the typed path; a `solver/` path records when it is asked for alone. The iterative base builds these paths, as ANO-F04 in [anomaly.md](anomaly.md).

## Behaviour changes

Results are unchanged (compared case by case before and after, 14 of 14).

## Decision needed

- **RUL-D1.** A covering learner that reaches its most rules, and a decision table that reaches its most features, end `converged`. It is question 11 of [decisions.md](decisions.md).

## Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/rules/observables.test.ts
```
