# Observability audit: manifold

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/manifold`, as in the rounds before. The definitions are in [README.md](README.md).
Gaps are `MAN-F01` to `MAN-F06`.
Searched first and reused: `solverCase`, `estimatorCase`, `failureFixture`, `divergedIfNotFinite`, `traceFit` and `onlyWhen`. Nothing new was added to `lib/trace`.

## Numbers

| what                 | count                                                                                  |
| -------------------- | -------------------------------------------------------------------------------------- |
| cases                | 20: the layout algorithms and estimators, and a non-metric, classical and tree variant |
| indexed, not covered | 0                                                                                      |
| exemptions left      | none                                                                                   |
| failure fixtures     | 5, all end `diverged`                                                                  |

## Judgement

The stress, KL divergence, cross-entropy, pair loss, triplet loss and quantisation error are tagged `objective`; the gradient norms `stationarity`. UMAP and the self-organising map run a fixed number of epochs of sampled updates and have no stop test. The closed-form embeddings have no steps.

## Gaps, ranked, all fixed

- **MAN-F01.** SMACOF, t-SNE, PaCMAP, TriMap and the self-organising map ended `completed` on numbers that were lost. They end `diverged`.
- **MAN-F02.** Isomap, locally linear embedding, the spectral embedding and the diffusion map left a tape with no run and no end.
- **MAN-F03.** The layouts that run a set number of iterations gave no reason for their end, and SMACOF none for converging.
- **MAN-F04.** No metric had a quantity.
- **MAN-F05.** SMACOF tested a relative fall of the stress that was not recorded. It is `solver/change`.
- **MAN-F06.** t-SNE wrote -1 for the gradient norm before its first step. It writes none.

## Behaviour changes

Fitted results on finite inputs are unchanged (compared case by case before and after, 20 of 20). New channel `solver/change` on `mds`. `solver/gradNorm` of t-SNE has no value before the first step. The closed-form embeddings write a run `manifold/<name>/fit` with its end.

## Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/manifold/observables.test.ts
```
