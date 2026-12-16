# Observability audit: explain

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/explain`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). Gaps are `EX-F01` to `EX-F07`, open questions are `EX-D1` to `EX-D5`.
Searched first and reused: the case builders, `failureFixture`, `channels`, `withContract`, `traceTarget`, `traceGrid`, `toleranceStop`, `globalNorm`, the counterfactual and Shapley contracts and the Dijkstra schema.

## 1. Numbers

| what                              | count                                                                                                 |
| --------------------------------- | ----------------------------------------------------------------------------------------------------- |
| entries tagged `@index algorithm` | 18                                                                                                    |
| cases                             | 35: 18 algorithms and 17 one-call functions                                                           |
| indexed, not covered              | 0                                                                                                     |
| failing before                    | undeclared channels on 17, no end reason on 20, no run at all on 9, failure fixture not noticed on 17 |
| exemptions left                   | none                                                                                                  |

## 2. Judgements

- A counterfactual search minimises a loss: Wachter, DiCE and the elastic-net search record it as the objective and record the change of the point. FACE, growing spheres, the Shapley samplers, permutation importance, anchors and TREPAN have no objective.
- The trainers (superposition, sparse autoencoder, transcoders, tuned lens, feature visualisation) measure stationarity by the gradient norm, computed only when it is asked for.
- Ends at a count stay `completed`; ends that already said `converged` on a test still do.

## 3. Gaps, ranked, all fixed

- **EX-F01.** A model, a kernel or data that returned a number that is not finite ended `completed` or `converged`. It ends `diverged` with a reason.
- **EX-F02.** `wachterCounterfactual`, `diverseCounterfactuals`, `faceCounterfactual`, `growingSpheres`, the three elastic-net searches, `superpositionToy`, `modelRandomisationTest`, `trainProbe` and `onlineCodelength` left no usable tape. They take `tracer`, `policy` and `parent`.
- **EX-F03.** `modelRandomisationTest` ran its own loop beside `randomisationTestAlgorithm`. It runs the algorithm.
- **EX-F04.** No run of the area declared its channels.
- **EX-F05.** Runs ended without saying why.
- **EX-F06.** The searches and the trainers had no stop measure: `cf/change`, `dice/change`, `search/change` and a `gradNorm` for each trainer were added.
- **EX-F07.** The restarts of `superpositionToy` wrote one run id. Each restart is its own run.

## 4. Behaviour changes

Results on finite inputs are unchanged: compared case by case before and after.
- A run on a model that returns a number that is not finite ends `diverged`, not `completed` or `converged`. The Wachter search now stops at the first loss that is not finite, and may return the starting point.
- A FACE search that runs out of points without finding one ends `completed`, not `converged`.
- The elastic-net search ends at once on a perturbation that is not finite.
- `modelRandomisationTest` runs under `runAlgorithm`.
- Runs gain end reasons; one that stops at a tolerance gains `stopValue` and `stopTolerance`.

## 5. Limits

- The probes that `onlineCodelength` trains on the past are not traced; its tape has the bits of each block.
- `removeAndRetrain` and `dropColumnImportance` call an estimator fit for each column without a tracer.
- The unit tests of the source files were not run in this round, only the conformance test.

## 6. Open, for the owner

- **EX-D1.** `gs/distance`, `face/best` and `search/best` record `-1` before anything is found. Should they record nothing?
- **EX-D2.** `anchors` ends `completed` when a rule reaches the precision threshold. Should it say `converged`?
- **EX-D3.** The Shapley samplers and permutation importance end `completed` after a count and check finiteness only at the end. Should they stop at the first value that is not finite?
- **EX-D4.** `removeAndRetrain` and `dropColumnImportance`: should they pass the tracer to their fits?
- **EX-D5.** Should `trainProbe` record a summary of its own beside the record of the solver?

## 7. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/explain/observables.test.ts
```
