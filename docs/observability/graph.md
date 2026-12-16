# Observability audit: graph

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/graph`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). Gaps are `GR-F01` to `GR-F06`, bugs `GR-B1`, open questions are `GR-D1` to `GR-D3`.
Searched first and reused: the case builders, `withContract`, `toleranceStop`, `GraphRunOptions`, `TraceTarget`, `traceTarget` and the contracts the folder already had. `lib/graph/_run.ts` gains three small helpers (the part of a contract one algorithm writes, its schema, and the run fields of an options object).

## 1. Numbers

| what                                                            | count                                                             |
| --------------------------------------------------------------- | ----------------------------------------------------------------- |
| entries tagged `@index algorithm` (the folder has no estimator) | 46                                                                |
| cases                                                           | 81: the 46 and 35 functions that run one of them in a single call |
| indexed, not covered                                            | 0                                                                 |
| exemptions left                                                 | none                                                              |
| failure fixtures                                                | 9                                                                 |

## 2. Judgements (skips)

- Searches, traversals, spanning trees, flows, colourings, orderings and matchings are finite procedures: no objective and no stop value (`R3.objective`, `R3.stop`).
- The power iterations and the subspace iteration descend no objective (`R3.objective`).
- Louvain, Leiden and influence maximisation stop when nothing moves, or at a count of seeds (`R3.stop`).
- Growth, percolation, spreading and opinion dynamics are of the kind `simulation`.

## 3. Gaps, ranked, all fixed

- **GR-F01.** A run whose numbers were not finite did not end `diverged`: the two opinion dynamics and the power iterations ran their budget out.
- **GR-F02.** Twenty algorithms logged by a contract and declared no schema. Growth, percolation and the shortest paths share contracts and declared paths they never write; each now declares its own.
- **GR-F03.** A negative cycle and a cycle in a topological sort ended `diverged` with the words for a number that is not finite. Count-based ends and ends at a tolerance gave no reason.
- **GR-F04.** The power iterations held infinity, and influence maximisation a gain of 0, before the first step. Those points are now left out.
- **GR-F05.** Modularity, the expected spread, the Ritz residual and the changes had no quantity; several tensors had no shape and several events no description. Louvain and Leiden now record the `change` in quality.
- **GR-F06.** Twenty-three one-call functions left no tape. They take the run options the others already took.

## 4. Bug

- **GR-B1.** `minCostFlow` accepted a demand that was not a number, because the test that the demands sum to zero is false for it, and returned a flow that met nothing. It now throws, as a bad capacity does.

## 5. Behaviour changes

Results on finite inputs are unchanged (compared case by case before and after). `MultilevelState` has a new field, `gain`. `minCostFlow` throws on a demand that is not finite. The tapes lose the placeholder points of GR-F04 and gain reasons and the `change` series.

## 6. Open, for the owner

- **GR-D1.** A network epidemic that reaches its horizon ends `converged`. Should it be `completed` (as SA-D1)?
- **GR-D2.** Percolation, the growth processes and influence maximisation end `completed`; searches that finish their work list end `converged`. Is that the split wanted?
- **GR-D3.** `vf2`, the lazy generator of matchings, still takes no tracer: a generator has no run to record. `subgraphIsomorphisms` does.

## 7. Reproduce

```
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/graph/observables.test.ts
```
