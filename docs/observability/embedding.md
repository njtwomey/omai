# Observability audit: embedding

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/embedding`, as in the rounds before. The definitions are in [README.md](README.md).
Gaps are `EMB-F01` to `EMB-F05`, the open question is `EMB-D1`.
Searched first and reused: `solverCase`, `pathCase`, `failureFixture`, `divergedIfNotFinite`, `traceTarget`, `channels` and `startRun`.

## Numbers

| what                 | count                                                                             |
| -------------------- | --------------------------------------------------------------------------------- |
| cases                | 7: the two training algorithms and the five one-call trainings that take a tracer |
| indexed, not covered | 0                                                                                 |
| exemptions left      | none                                                                              |
| failure fixtures     | 2: learning rates that lose the parameters, both end `diverged`                   |

## Judgement

The loss of each step is the objective. GloVe and word2vec run a set number of epochs; the largest change of a parameter in the step is recorded as `change`.

## Gaps, ranked, all fixed

- **EMB-F01.** GloVe's AdaGrad and word2vec's SGD ran to the end of their epochs on a lost loss and ended `converged`. They end `diverged`.
- **EMB-F02.** Neither declared what it recorded, said why it ended or recorded how far it moved.
- **EMB-F03.** `poincareEmbedding` left no tape. It records the loss of each epoch and its end.
- **EMB-F04.** `node2vecEmbedding` took no tracer for the training inside it. It passes one on.
- **EMB-F05.** Both recorded a loss of NaN before the first step. They record none.

## Behaviour changes

Results on finite inputs are unchanged (compared case by case before and after, 7 of 7). A run whose loss is not finite now stops at that step, where it used to run out its epochs. `poincareEmbedding` and `node2vecEmbedding` take `tracer`, `policy` and `parent` in their options.

## Decision needed

- **EMB-D1.** GloVe and word2vec end `converged` after a set number of epochs. It is question 11 of [decisions.md](decisions.md).

## Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/embedding/observables.test.ts
```
