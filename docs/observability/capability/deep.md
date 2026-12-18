# Capability view: deep learning and optimisation

Area: nn (layers, training, callbacks, attention, sequence and graph networks, generative models), optim, autodiff,
vision, signal, graphics, and the interpretability tools in explain where they read networks.

Code read: the joined worktree at
`.claude/worktrees/agent-jn1-join` (commit 7b37b1383). File references are
relative to `packages/engine/src/lib` in that tree unless they start with `docs/`. No suites were run. Three small
probe scripts listed channels and tape paths (`cap-deep-probe*.mts` beside this file). Nothing in either repository
was changed. "Missing" means I searched for it under several names and did not find it.

## The short picture

The observability audits (docs/observability) checked that what is recorded is declared, named alike and free when
unwatched. In this area they mostly ended with nothing exempt. They asked little about what more should be visible
(layer activations and update size in nn, fit-quality channels in linear). The gaps on that question fall into four
patterns.
1. The training loop computes it, but an estimator fit cannot ask for it.
2. A wrapper drops it (the solver slot).
3. A function measures it, but no run reports it.
4. A one-call function computes it on the way and returns only the answer.

The machinery to close most of these already exists: taps (`trace/taps.ts`, `nn/module/module.ts`), dear-on-demand
derived probes read from checkpoints (`session.probe(t, path)`, declared for example at `learn/sequence-model.ts:196-230`), `fork`
(`trace/session.ts:243`), and `ctx.wants`.

## 1. Per family

### nn layers

|                        | what                                                                                                                                                                                                                                                                                                                                                                                 |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Present                | Taps on Linear (`nn/module/layers.ts:63`), convolutions (`conv.ts:108,274`), activations (`activations.ts:50,261,305`), norms, attention weights (`attention.ts:197,455`), latent and graph attention, Mamba step size (`blocks/mamba.ts:239,411`). Layer table, FLOPs, memory, theoretical and effective receptive field (`describe.ts`, `receptive-field.ts:190`), sparsity report |
| Weak                   | A transformer block taps the two norms, the attention weights and the three MLP projections, not the residual stream or the attention output (probe of `tapNames()`)                                                                                                                                                                                                                 |
| Available, not exposed | Mixture-of-experts load and balance terms (`blocks/experts.ts`, output of MixtureOfExperts), adaptive-depth halting steps and weights (`blocks/adaptive-depth.ts`), coupling-layer log determinants (`blocks/generative.ts`), KV cache stats (`paged-kv-cache.ts`)                                                                                                                   |
| Missing                | Any tap in LSTM, GRU, RNN, GCNConv, SAGEConv, Embedding, pooling (probe: `tapNames()` is empty). Recurrent gates are never returned at all (`functional/recurrent.ts`, lstmCell and gruCell)                                                                                                                                                                                         |

### Training and callbacks

|                        | what                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Present                | fit records loss, gradient norm, learning rate, epoch and validation loss, per-parameter gradient and weight norms, weights, gradients, activations (`nn/training/fit.ts:285`). Callbacks for update norm and update ratio (`callbacks.ts:286`), activation norms and share of zeros (`:578`), early stop, checkpoints. A non-finite loss ends the run `diverged`                                                                                                                                                                                                                                                                                            |
| Weak                   | An estimator fit records train/loss, gradNorm, lr, eval loss and accuracy or rmse, and per top-level layer only activations and weights (`learn/bases/observable-trainer.ts:47`; probe of mlpClassifier with all logs on). `layersOf` unpacks only `Sequential` (`learn/bases/_trainer.ts:71`), so a sequence model is one "layer". A diverged run says "objective or state not finite" and not where (`trace/_end.ts:43`)                                                                                                                                                                                                                                   |
| Available, not exposed | The trainer base accepts `callbacks` and `readouts` (`learn/bases/trainer.ts:69,78`) and no estimator in learn sets either (grep). So fit's per-parameter gradient norms and the update ratios never reach an mlp, kan or sequence-model tape. Optimiser state (moments, effective step) is in TrainState and in no channel. Per-example gradients (`learn/dp-sgd.ts:86`), sharpness (`optim/landscape.ts:444`), Hutchinson diagonal (`optim/adaptive.ts:611`), effective rank and CKA (`learn/representation.ts:126,236`), SVCCA (`learn/similarity.ts:158`), influence and TracIn (`explain/valuation.ts:94,150`) are functions that no training run calls |
| Missing                | Per-example loss over training (forgetting, hard or mislabelled rows). A named learning-rate range test. Neural-collapse measures. Locating the first non-finite value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |

### Attention and interpretability

|                        | what                                                                                                                                                                                                                                                                                                                                                                                    |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present                | Head readouts, logit and tuned lens, activation patching, steering, SAE, transcoders, attribution graphs, probing by layer, saliency, integrated gradients, Grad-CAM, rollout and flow, feature visualisation, a planted induction circuit                                                                                                                                              |
| Weak                   | All of these read a finished model. None is a channel or probe of a training run, so a circuit or a lens cannot be watched forming                                                                                                                                                                                                                                                      |
| Available, not exposed | Attention weights of a fitted estimator: the sequence predict channels offer `query/hidden` only (`learn/channels.ts`), and it reads the last norm only                                                                                                                                                                                                                                 |
| Missing                | A way from the library's own sequence trainer into these tools. `residualModel` accepts only `blocks.TransformerLM` (`explain/residual.ts:175`); `sequenceModelTrainer` builds `SequenceModel` (`learn/sequence-model.ts:78`), a separate class. So lens, patching, steering, transcoders and attribution graphs cannot open a model that trainer fitted (from the signatures; not run) |

### Sequence networks

|                        | what                                                                                                                                                                                                                                                      |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present                | Dear probes on the sequence trainer: state-transition spectrum, mean Mamba step size, state norm (`learn/sequence-model.ts:196-230`). Truncated BPTT channels. Decoding, beam and speculative channels. A CTC trellis function (`losses/sequence.ts:208`) |
| Weak                   | Hidden representation at the last layer only                                                                                                                                                                                                              |
| Available, not exposed | Hidden state at each position (returned by the recurrent layers), Mamba step size per position (only its mean is read)                                                                                                                                    |
| Missing                | Gates; gradient size by distance back in time (the vanishing-gradient picture); accuracy by position                                                                                                                                                      |

### Graph networks

|                        | what                                                                                                                                                        |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present                | GAT attention tap, GIN output tap, `dirichletEnergy` (`graph/spectral.ts:432`), `equivarianceError` (`nn/equivariant.ts:190`)                               |
| Weak                   | Only the attention and GIN layers can be looked into                                                                                                        |
| Available, not exposed | Dirichlet energy per layer (over-smoothing) is a function; nothing records it                                                                               |
| Missing                | Taps in GCN and GraphSAGE; any estimator or trainer built on the graph layers (grep of learn and graph), so no typed observables for a graph network at all |

### Generative models

|                        | what                                                                                                                                                                                                                                                                                               |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present                | GAN player losses and gradient norms, discriminator accuracy, penalties, samples; cycle-GAN terms; RBM reconstruction, free-energy gap, partition, filters; diffusion, flow and distillation training; samplers record the cloud, clean estimate and noise level; diffusion ELBO; KL per dimension |
| Weak                   | Diffusion training logs one loss and the mean noise level of the batch (`stochastic/diffusion-training.ts:135-241`), so loss by noise level cannot be recovered. Flow training logs loss and gradient norm only                                                                                    |
| Available, not exposed | Mode coverage is computed by no run, and there are two functions of that name (`nn/training/alternating.ts:673`, `metrics/generative.ts:369`). Codebook perplexity is returned by `vectorQuantise` (`losses/generative.ts:758`), which nothing calls                                               |
| Missing                | A VAE or autoencoder model or trainer (only their losses); active latent units and posterior collapse; score error against the truth by noise level                                                                                                                                                |

### optim

|                        | what                                                                                                                                                                                                                                                                                                                                         |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present                | Direct minimisers record a lot: line-search trials, curvature pairs, trust radius and ratio, Newton shift, CG iterations (`minimize/newton.ts:325,564`, `quasi-newton.ts:163`, `trust-region.ts:157-164`), CMA-ES, swarm, simplex, ADMM residuals, online regret. Line searches as algorithms. Loss-surface slices, barrier, sharpness       |
| Weak                   | Stochastic mode: loss, gradNorm, step, nfev, lr, x, grad (`stochastic.ts:73-81`). Variance-reduced: loss, change, evaluations, x. No velocity, second moment, batch-to-batch noise or anchor                                                                                                                                                 |
| Available, not exposed | The solver slot. `loggedSolverOf` (`optim/solvers.ts:458`) and `slotAlgorithm` (`optim/slot.ts:198`) never forward the minimiser's `observe`. A GLM, Cox or SVM fit shows objective, gradient norm, step (and lr). Some sixty files use the slot. Also the BFGS inverse Hessian (`minimize/quasi-newton.ts:75`), Adam moments, ngev and nhev |
| Missing                | Gradient noise and the full objective beside the batch objective; effective step per coordinate                                                                                                                                                                                                                                              |

### autodiff

|                        | what                                                                                                                                                                                                  |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present                | checkPrimitive, gradCheck (`check.ts:416`), computation graph with gradient badges and counts (`graph.ts:69,181`), hvp, jacobian, hessian, compile with a report (`compile.ts:50`), checkpoint policy |
| Weak                   | The compile report is reachable only through a sampling target's `compileReport()`; it is on no tape                                                                                                  |
| Available, not exposed | Gradient at each node of the graph is computed for the graph drawing, not for a training step                                                                                                         |
| Missing                | Time and memory by operation (searched profiler, peakBytes, liveBytes, opProfile); which operation first produced a non-finite value                                                                  |

### vision

|                        | what                                                                                                                                                                                 |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Present                | Channels for Canny, Hough, GrabCut, RANSAC, calibration and bundle adjustment, mean shift, KLT, background, SLIC, region growing, active contour, AdaBoost, seam carving, soft-NMS   |
| Weak                   | SORT records counts only; KLT does not say why a point was lost                                                                                                                      |
| Available, not exposed | SORT's per-track state, IoU matrix and assignment (`tracking.ts:79,181-185`); stereo cost volume and left-right check (`stereo.ts:334,418`); the SIFT pyramid (`scale-space.ts:194`) |
| Missing                | Tapes for pose, homography and stereo matching (stated as a limit in docs/observability/vision.md)                                                                                   |

### signal

|                        | what                                                                                                                                                 |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present                | Adaptive filters, DTW, EMD, EEMD, CEEMDAN, VMD, Horn-Schunck, watershed, Felzenszwalb as algorithms                                                  |
| Weak                   | VMD and Horn-Schunck record no objective                                                                                                             |
| Available, not exposed | The pitch difference function and candidates in yin and pyin (`audio/pitch.ts:155,282`); the beat tracker's cumulative score (`audio/rhythm.ts:308`) |
| Missing                | Nothing of note found                                                                                                                                |

### graphics

|                        | what                                                                                                                                                     |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present                | Path tracer samples, mean radiance, standard error, image; Whitted ray counts; ray caster hits                                                           |
| Weak                   | One error number for the whole image                                                                                                                     |
| Available, not exposed | Per-pixel variance (`pathtracing.ts:200`, sumSquares); BVH nodes visited and shape tests (`bvh.ts:217`), dropped by the ray tracer (`raytracing.ts:150`) |
| Missing                | Nothing of note found                                                                                                                                    |

## 2. Old plan items

| item                                                                                                                               | from                                                    | status                    | evidence or what is left                                                                |
| ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------- | --------------------------------------------------------------------------------------- |
| Activations observable on every layer (N-F06)                                                                                      | observability/nn.md                                     | partly                    | done for Linear, conv, activations, norms; not recurrent, GCN, SAGE, expert load        |
| Update size and clipping visible (N-F07)                                                                                           | nn.md                                                   | partly                    | `updateLogger` does it in fit; no estimator fit can turn it on                          |
| Fit's series labels and schema (N-F01, N-F05)                                                                                      | nn.md                                                   | done                      | audit status                                                                            |
| Non-finite loss ends diverged (N-F03)                                                                                              | nn.md                                                   | done                      | fit.ts:698                                                                              |
| Objective or stop value for four methods (N-F10)                                                                                   | nn.md                                                   | partly                    | meta-learning's objective still open                                                    |
| Fit-quality channels on estimators (O-F03)                                                                                         | optim-linear.md                                         | not done                  | open, the owner's call                                                                  |
| Gradient and Hessian evaluation counts on the tape (O-F07)                                                                         | optim-linear.md                                         | not done                  |                                                                                         |
| End summary of contract-based methods (O-F10)                                                                                      | optim-linear.md                                         | not done                  |                                                                                         |
| Vision gaps VS-F01 to 07; signal SIG-F01 to 05                                                                                     | vision.md, signal.md                                    | done                      | direct solves still untraced; SIG-F06 (no VMD objective) left                           |
| Attacks, pruning, GPTQ, AWQ as algorithms (NN1-3)                                                                                  | algorithm-gaps.md                                       | done                      | e.g. `nn/pruning-iterative.ts:141`                                                      |
| EMD, DTW, Felzenszwalb, seam carving, soft-NMS, line searches                                                                      | algorithm-gaps.md (SG1-3, VI1-4, OP1)                   | done                      | e.g. `vision/seams.ts:234`, `optim/line-search-algorithms.ts:403`                       |
| Trainer base, gradient solver mode, loss-surface slices                                                                            | methods-catalog/LIB.md                                  | done                      | trainer's limits are above                                                              |
| Learning-rate range test                                                                                                           | LIB.md:24, completeness/torch-ecosystem.md              | not done as a named thing | left as a sweep over schedules                                                          |
| Logit and tuned lens, patching, feature visualisation                                                                              | LIB.md:110                                              | done                      | `explain/lens.ts:120,290`, `patching.ts:189`, `visualisation.ts:247`                    |
| Optimiser tracks: velocity, second moment, effective step, gradient noise, full objective, anchor                                  | catalogue, optimisation                                 | not done                  |                                                                                         |
| Optimiser tracks: radius, ratio, Newton shift, inner iterations, curvature                                                         | catalogue, optimisation                                 | partly                    | done in the direct algorithms, lost through the slot                                    |
| Per-layer probes, neural-collapse statistics, dying ReLUs, sharpness at 2/lr                                                       | catalogue, feedforward                                  | partly                    | activation zeros and sharpness exist; not wired to estimator fits; no collapse measures |
| Watching attention, lens, probes and patching over training steps                                                                  | catalogue, transformers                                 | not done                  | tools are after-the-fact                                                                |
| Gates, hidden states, gradient by position                                                                                         | catalogue, sequence models                              | not done                  | Mamba step size and state norm only                                                     |
| Dirichlet energy by layer, influence of far nodes                                                                                  | catalogue, graph                                        | not done                  | function only                                                                           |
| Loss by noise level, score error, active units, codebook usage, log determinant by layer                                           | catalogue, generative                                   | not done                  |                                                                                         |
| Site requests: head readouts, induction circuit, steering, costs, muP, Muon, qkNorm, transcoders, attribution graph                | ml-concepts OMAI_ENGINE_GAPS.md                         | done                      | e.g. `explain/head-readouts.ts:47`                                                      |
| Site requests: autoencoder run, PINN training, activation patterns, consistency training, GNN autoencoder, grokking run and others | ml-concepts docs/omai-open-items.md (written at 0.1.15) | not done by name          | grep only; some may exist under other names                                             |
| Site report: TransformerLM goes NaN near step 450 to 500                                                                           | ml-concepts                                             | not re-checked            | a good first case for idea B below                                                      |

## 3. New ideas no plan has

All are opt-in. None asks a method to record anything more by default.
- A. **One selector for network sites.** Ask a fit for `'blocks.*.attn.weights'` or `'*.weight'` with a statistic
  (norm, update ratio, share of zeros, histogram). One surface instead of one typed channel per thing, which also
  matches the decision to leave per-layer paths untyped.
- B. **Divergence locator.** On a `diverged` run, seek the last checkpoint, re-run the step with taps on and name the
  first site or parameter that is not finite. Checkpoints and taps exist.
- C. **First point where two runs part.** `diffRuns` (`trace/query.ts:327`) compares configuration and final metrics.
  Walking both tapes to the first step and path that differ would answer "when did seed 2 go wrong", "is compiled the
  same as plain", "where does this solver leave that one".
- D. **One-step counterfactual.** From the state at step t, take the step with another learning rate, optimiser or no
  clipping and report the change in loss per layer. Built on `fork`.
- E. **What was in that batch.** Batches follow from the run's keys, so the rows of step t can be recomputed rather
  than recorded. The function that does it is local to fit (`nn/training/fit.ts:626`).
- F. **Expensive measures as probes, not channels.** Sharpness, per-example gradients, CKA between two steps, lens,
  head scores: declare them `derived` with `cost: 'dear'`, so they cost nothing until someone asks at a chosen step.

## 4. Top five

Sizes by reach of the change: S is one or two files with no new concept, M a shared base and a few users, L a new
model or mechanism.
1. **Forward the minimiser's own records through the solver slot.** Find out why a fit is slow or stalled: rejected line
   searches, shrinking radius, poor curvature, many CG iterations. Reaches every slot user from two wrappers
   (`solvers.ts:458`, `slot.ts:198`). S.
2. **Let an estimator fit ask for what the training loop already knows.** Walk the module tree instead of top-level
   `Sequential`, and offer gradient norm, update ratio, share of zeros and optimiser moments per site, opt-in (idea A).
   Find out which layer or head is dead, exploding or not moving. M.
3. **On-demand probes on the trainer base.** Per-example loss and gradient norm, gradient noise, sharpness at step t,
   read from checkpoints (idea F). Find out which rows are hard or mislabelled, how noisy the batch gradient is, and
   whether training sits at the edge of stability. S to M.
4. **Open the library's own sequence models to the interpretability tools,** and register lens, probe and head scores
   as probes at step t. Find out when and where a circuit or representation forms in a model trained here. M.
5. **Divergence locator (idea B).** Find out which layer or operation first went non-finite, instead of "objective or
   state not finite". S to M.

## Not checked

The size of each channel's cost when switched on; the channel tables of plain algorithms left to do
(decisions.md); whether the site's open items exist under other names; anything in apps/site.
