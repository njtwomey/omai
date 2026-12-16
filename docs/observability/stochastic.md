# Observability audit: stochastic

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/stochastic`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). Gaps are `ST-F01` to `ST-F08`, open questions are `ST-D1` to `ST-D2`.
Searched first and reused: the case builders, `failureFixture`, `withContract`, `divergedIfNotFinite`, `toleranceStop`, `TraceOptions`, `traceOf`, `observable` and the contracts of the point processes, the DPP samplers, the reverse samplers and the trainers.

## 1. Numbers

| what                              | count                                                                                |
| --------------------------------- | ------------------------------------------------------------------------------------ |
| entries tagged `@index algorithm` | 25                                                                                   |
| cases                             | 63: 26 exported algorithms (tagged or not) and 37 functions that run one in one call |
| indexed, not covered              | 0                                                                                    |
| exemptions left                   | none                                                                                 |
| failure fixtures                  | 11                                                                                   |

## 2. Judgements

- Simulations (paths, chains, walks, point processes, queues, samplers) have no objective and no stop value: they end where their time grid, horizon or count ends.
- Hawkes EM is the one solver: its log-likelihood is the objective and its relative parameter change the stop measure. The four trainers have the loss and the gradient norm.
- Hawkes EM has no failure fixture: a start that is not a number is rejected when the run is made.

## 3. Gaps, ranked, all fixed

- **ST-F01.** A run on numbers that left the finite range ended `completed`: the path simulations (and everything built on them), the reverse samplers, unmasking, the four trainers and Hawkes EM. They end `diverged`.
- **ST-F02.** Five functions left no tape: `sampleDpp`, `sampleKDpp`, `sampleDiffusion`, `trainFlowMatching` and `distilProgressive`. They take the run options.
- **ST-F03.** The DPP samplers, the reverse samplers, unmasking and the four trainers declared no schema, so none of their channels was described, and the losses and gradient norms had no quantity.
- **ST-F04.** The point processes logged the `pp/` paths of their contract without declaring them.
- **ST-F05.** Paths, chains, gambler's ruin, point processes, samplers, unmasking and trainers ended without saying why.
- **ST-F06.** Hawkes EM recorded no change measure, and its log-likelihood had no quantity.
- **ST-F07.** The Polya urn recorded nothing. It records the value drawn.
- **ST-F08.** Tensors without a shape (path states, sampler clouds, unmasked sequences), and the DPP basis was recorded flat where its contract says one row per vector.

## 4. Behaviour changes

Results on finite inputs are unchanged (compared case by case before and after). On numbers that are not finite:
- Paths and unmasking run to their end as before, so their results keep their shape, and end `diverged`.
- The reverse samplers and the trainers stop at once. `trainFlowMatching` then returns fewer losses and calls `onProgress` fewer times, and `distilProgressive` returns fewer rounds.

On the tape: `dpp/basis` has the shape `[vectors, n]`, the Polya urn gains `value`, Hawkes EM gains `change`, and runs gain reasons.

## 5. Limits

- A simulation that is being differentiated or mapped (`grad`, `jvp`, `vmap`) is not checked for divergence: its state is traced.

## 6. Open, for the owner

- **ST-D1.** A DPP sampler ends `converged` when every kept eigenvector has given an item, which is a count. Should it end `completed` (as GR-D2)?
- **ST-D2.** A thinning run whose intensity is not a number throws and ends `failed`; a path that leaves the finite numbers ends `diverged`. Keep both (as GA-D3 and TS-D1)?

## 7. Reproduce

```
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/stochastic/observables.test.ts
```
