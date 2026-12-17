# Observability audit: signal

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/signal`, as in the rounds before. The definitions are in [README.md](README.md).
Gaps are `SIG-F01` to `SIG-F06`, the open question is `SIG-D1`.
Searched first and reused: the case builders, `failureFixture`, `divergedIfNotFinite`, `channels`, `withContract` and the four contracts of the domain.

## Numbers

| what                 | count                                                                                                  |
| -------------------- | ------------------------------------------------------------------------------------------------------ |
| cases                | 13: the nine indexed algorithms (the adaptive filter twice) and three one-call functions with a tracer |
| indexed, not covered | 0                                                                                                      |
| exemptions left      | none                                                                                                   |
| skips                | R3 on the table, the decompositions and the segmentations; R3.objective on VMD and Horn-Schunck        |
| failure fixtures     | 4: the LMS filter, DTW, VMD and Horn-Schunck                                                           |

## Gaps, ranked

Fixed.
- **SIG-F01.** VMD and Horn-Schunck on lost numbers ran out their iterations and ended `completed`. They end `diverged`.
- **SIG-F02.** An adaptive filter that blew up ended `converged`. It ends `diverged`, judged at the end of the record so that its outputs are unchanged.
- **SIG-F03.** No algorithm of the domain declared what it recorded on a run outside a session.
- **SIG-F04.** No algorithm said why it ended.
- **SIG-F05.** The EMD envelopes, the EEMD modes and the Felzenszwalb labels were recorded flat against a declared two-dimensional shape.

Left.
- **SIG-F06.** VMD and Horn-Schunck record no objective: neither evaluates one, and evaluating it would be extra work in every iteration.

## Behaviour changes

Results on finite inputs are unchanged (compared case by case before and after, 13 of 13). The three tensors of SIG-F05 are recorded with their shape and the same numbers. No value is recorded for a change, an error or a level before there is one.

## Decision needed

- **SIG-D1.** The filters, the table, the decompositions that run a set number and the segmentations end `converged`. It is question 11 of [decisions.md](decisions.md).

## Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/signal/observables.test.ts
```
