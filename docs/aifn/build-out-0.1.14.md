# The ml-concepts build-out requests, planned into 0.1.14 / 0.1.15

The ml-concepts site (a separate repository, `/Users/nialltwomey/workspace/ml-concepts`) built its Parts V and VI on omai and listed what it had to compose
itself. The requests, with their specifications, are in its `OMAI_ENGINE_GAPS.md` (the "Found during the Parts V/VI build-out" sections, lines 1533 to
2075, and the triage at the end). Decision D1 of `gaps-review.md` stands: figure code stays in the site, the engine gets the reusable pieces. The site keeps
composed: latentFactors, twoViews, oscillatorRegimes, formantSpeech, shortCorridor, tabularAdversarialImitation, kernelConditionalMixture and the
representationProbe route adapter.

The bugs of the same list (B-9 to B-14) are fixed (see `gaps-response.md`). What follows is the feature work. One agent at a time, one block per agent, a
worktree per block, local tests only; the gate runs once when the owner asks. Before building, each item is searched for in the library: the "exists" column
is what a first grep found, to be reused or extended, not rebuilt.

## Block A: the three the site wants most (RL loop and nStepTd, the Box-Cox Cole-Green family, expectile with the tabular offline learners)

| Item                                                                                                           | Spec (gap file)                                                            | Exists / reuse                                                                                       |
| -------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| The linear-time training loop (`trainingAlgorithm`): every figure with many short episodes slows quadratically | monte-carlo-and-temporal-difference-1, line 1932; speed list in the triage | `learn/bases/agent.ts` (the agent base); find where the quadratic cost comes from first              |
| `nStepTd`, tdLambda traces on the last step, a warm start for policy evaluation                                | lines 1908 to 1956                                                         | `agents/tabular.ts` has tdLambda                                                                     |
| `expectile`, `empiricalMdp` and the tabular offline learners                                                   | model-based-and-offline-1, line 1972                                       | expectile loss exists in `agents/offline-actor-critic.ts` and `kernel-methods`: extract, do not copy |
| The BCCG (Box-Cox Cole-Green) family with the B-13 and B-14 fixes (done)                                       | LT-1, in the generalised-additive-models notes                             | `dists/families/distributional.ts` (`gamlssExtended` families)                                       |

## Block B: the rest of reinforcement learning, dynamics and the speed items

Pomdp; trpoLineSearch; the aecGame adapter; the daggerPolicy accessor; the potentialShaping wrapper; preferenceRewardModel (lines 1956 to 2075); the
Euler-Maruyama transition likelihood (structured-dynamics-1, line 1863); kMeans `hyperSpace` capped at 20 (a bug-like limit: lift or explain it);
LagrangianNet batching (`nn/blocks/mechanics.ts`); decisionTransformer training speed (`agents/decision-transformer.ts`); the multinomial probe speed.

## Block C: losses and samplers

patchMask, selfDistillationLoss, maskTokens, spanMask, reciprocalRankFusion, matryoshkaLoss, the `infoNce` extraNegatives option, SigLIP, dgiLoss (lines
1560 to 1584, 1761, 1828, 1848). Nothing of these exists; `infoNce` is in `losses/`.

## Block D: geometry and metrics

circularHarmonicBasis, sphericalHarmonics, PCA frames and frame averaging, Poincare operations, Riemannian optimisers (NF-12) (lines 1538, 1813). disentanglementMetrics,
intrinsicDimension, purity, CCA, Procrustes, anisotropy and the prequential probe codelength (lines 1775 and 1584). Reuse: `sampling/hamiltonian/riemannian.ts`
(Riemannian geometry for samplers), `datasets/manifolds.ts` (intrinsic dimension of datasets), `embedding/evaluation.ts` (purity),
`metrics/distances.ts` and `numerics/geometry/transforms.ts` (Procrustes), `information/mdl.ts` (codelength).

## Block E: graph, knowledge-graph and logic methods

NetMF walkMatrix, node2vec (the walks exist in `graph/sampling.ts`: the embedding does not), TransH and the other knowledge-graph models, sarkarEmbedding,
poincareEmbedding (lines 1608 to 1689). weightedModelCount and the semantic loss, differentiable ProbLog (`logic/problog.ts` exists), hingeMrfMap, aggregate
parents in plate models (lines 1887, 2034).

## Order and rules

A, then B, C, D, E (A is what the site is waiting on). Each block: library module, tests next to it (real tests: known answers, invariants, oracle
comparisons where a reference exists, never hash pins), TSDoc with checked examples, `@index` tags, `make agent-index` last. Nothing on the gallery
(CLAUDE.md: no estimator on the gallery). After each block the owner's ml-concepts session is told, and the tarballs are rebuilt (`make pack`) so the site
can repoint to them.
