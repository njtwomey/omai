# Observability audit: nn

Written 2026-12-15 on branch `agent-o5a-nn` (from main at `4252ab897`). Audit and conformance in one pass over `packages/engine/src/lib/nn`: the case
table, its generated exemptions, the test, a `trainer` kind in the helper and a few quantity tags are in the branch, and this document says what they found.
The definitions (what an observable is, the checklist items, the quantities) are in [README.md](README.md); the pilot is [optim-linear.md](optim-linear.md) and the
previous round [learn.md](learn.md). Gaps here are `N-F01` to `N-F13`, bugs are `N-B1` to `N-B4`, and each gap names the pilot finding it repeats. This round searched the
library before writing anything: `testing/learn.ts`, `testing/supervised.ts` and the nn test fixtures are fixtures of their own tests and were not needed; the case
builders, the exemption machinery and the suite runner of the pilot were reused. The only addition to the helper is the kind `trainer` (section 8).

## 1. Numbers

| what                                                    | count                                                                                                                                                                                                                                                                                                                           |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| source files in the slice (no tests)                    | 150 (48,893 lines)                                                                                                                                                                                                                                                                                                              |
| entries tagged `@index algorithm` or `@index estimator` | 25: 23 algorithms and 2 estimators (`esnFit`, `lastLayerLaplace`)                                                                                                                                                                                                                                                               |
| cases                                                   | 29: the 23 indexed algorithms, the two run loops the index leaves out (`fitAlgorithm`, the training loop of a module, and `beamSearchAlgorithm`) and four configurations (`fitAlgorithm:phases`, `ganAlgorithm:penalties`, `cycleGanAlgorithm:identity`, `decodingAlgorithm:sampled`). By kind: 11 trainer, 17 solver, 1 online |
| how they run                                            | 10 natively (a schema filled by `observe`), 17 through an exported contract logged by `ctx.log` (run as a session of a method), 2 with neither (`alternatingAlgorithm`, `modernHopfieldAlgorithm`)                                                                                                                              |
| indexed, not covered                                    | 2, with the reason in the table: `esnFit` and `lastLayerLaplace` are results-only functions with no tracer and no session                                                                                                                                                                                                       |
| rows with a skip (a judgement, with its reason)         | 19: 14 skip R3, 5 skip R3.stop (section 3)                                                                                                                                                                                                                                                                                      |
| rows with a failure fixture                             | 13: all end `diverged` with a reason (N-F03, fixed)                                                                                                                                                                                                                                                                             |
| rows exempt today                                       | 29 of 29, 62 entries over 8 rules (section 9; it was 73 over 9 before the fixes of the audit)                                                                                                                                                                                                                                   |
| metrics declared in the 29 runs                         | 125, all described; 7 with a direction, 9 with a unit (the three decoders), 16 tagged with a quantity in 11 cases (14 declarations in 10 methods; `fit` is two cases)                                                                                                                                                           |
| tensors declared                                        | 25, 6 with a shape                                                                                                                                                                                                                                                                                                              |
| messages declared                                       | 7                                                                                                                                                                                                                                                                                                                               |
| end statuses                                            | converged 2 (the two Hopfield recalls), completed 27, no failed or diverged one on a healthy run                                                                                                                                                                                                                                |
| ends that carry a reason                                | 1 of 29 (`swagAlgorithm`, and that one is the runner's own budget text)                                                                                                                                                                                                                                                         |
| runtime                                                 | the nn test runs in 1.1 s with its imports at one worker (0.13 s of tests); the 29 runs together take 105 ms, the slowest `fitAlgorithm` at 11 ms                                                                                                                                                                               |

## 2. How the methods run, and what the bases give

Two bases were read once; every method on them inherits what they give.

| base                                                   | methods                                                                                                                                       | what it gives                                                                                                                                                                                                                    | what is missing                                                                                                                                                                                                        |
| ------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fitAlgorithm` (`training/fit.ts:430`)                 | itself; learn's trainer base wraps it for 7 estimators (`mlpClassifier`, `kanClassifier` and their kin)                                       | `loss`, `gradNorm` (global, before clipping), `lr`, `epochLoss`, `valLoss`, `phase`, per-layer `gradNorm/<path>` and `paramNorm/<path>`, the tensors `params.<path>` and `grads.<path>`; divergence ends `diverged` (`:531-533`) | the series of the layers are one step off and `params.<path>` is on the tape twice (N-F01); the schema does not match (N-F05); activations and updates are not observable (N-F06, N-F07); no reason on the end (N-F02) |
| `alternatingAlgorithm` (`training/alternating.ts:147`) | itself, `ganAlgorithm` (`:393`), `criticAlgorithm` (a single-player run) and `cycleGanAlgorithm` (`cycle-gan.ts:3`)                           | `player/<name>/loss` and `gradNorm` and `schedule/round` by `ctx.log` (`:226-229`)                                                                                                                                               | declares nothing on its own (N-F04); a NaN loss ends `completed` (N-F03); no reason (N-F02)                                                                                                                            |
| the contract algorithms (15)                           | `gptq`, `awq`, `smoothing`, `prune`, `ringAttention`, the four attacks, `truncatedBptt`, `critic`, `neuralProcess`, `meta`, `gan`, `cycleGan` | an exported `defineContract` with described paths, run as a session                                                                                                                                                              | each also emits a second name set from its `observe` when run natively (N-F04)                                                                                                                                         |

The learn trainer base (`learn/bases/trainer.ts`) is not audited again: it was in the previous round, and its quantity tags were added then. What this round adds is the layer under it, so
N-F01, N-F05, N-F06 and N-F07 reach those 7 estimators as well. Of the 25 indexed methods, 9 train something (7 trainers and games, SWAG, the RBM), 4 are attacks, 4 are compression and certification (GPTQ, AWQ, pruning, smoothing), 1 is a schedule (ring attention), 2 are Hopfield recalls,
3 are decoders and 2 are results-only functions. The decoders take one token a step and minimise nothing; beam search is a fourth decoder that the index leaves out.

## 3. Judgements: where R3 does not apply

A skip is a permanent judgement with its reason in the row. R3 (an objective and a stop value) is skipped for 14 rows and R3.stop for 5:
- **Games (4):** `gan` and `cycleGan`, each with its penalty variant. Every player minimises its own loss and no one value is the objective of the run, so no loss is tagged.
- **Decoders (5):** generation, decoding (two rows), beam search, speculative decoding. A decoder takes one token a step and ends by its length or at the end token.
- **Sampling, schedule and procedure (4):** `smoothingAlgorithm` (a sampling estimate of a bound), `ringAttentionAlgorithm` (a schedule of hops that computes exact attention), `iterativeMagnitudePruningAlgorithm` (the training that minimises a loss is the caller's) and `deepFoolAlgorithm` (it linearises and steps to the nearest boundary, it evaluates no objective).
- **Contrastive divergence (1):** it is not the gradient of any function; its reconstruction error and free energy are proxies.
- **R3.stop only (5):** PGD, Carlini-Wagner and Square run a fixed budget of steps or queries by design, GPTQ has one step a column and AWQ a fixed grid of exponents. They have an objective (tagged) and no stop test.

15 of the 29 rows are held to R3 and 10 of them to its stop part; 4 fail the objective and 3 the stop today (N-F10). The trainer kind reads R3 differently from a solver: it
wants a metric of stationarity (the gradient norm) and does not accept a change (section 8).

## 4. Quantities: tagged, left alone, and the names

Tags this round (additive; the names, descriptions and logged values are unchanged): 14 metrics in 10 methods.
- **objective (9):** `loss` of `fitAlgorithm`, `player/critic/loss`, `np/loss`, `bptt/loss`, `attack/loss` of PGD (which ascends it) and of Carlini-Wagner (which minimises it), `attack/margin` of Square, `quant/error` of AWQ and `recall/energy` of the Hopfield recall.
- **stationarity (5):** `gradNorm` of `fitAlgorithm`, `player/critic/gradNorm`, `np/gradNorm`, `bptt/gradNorm` and `meta/gradNorm`.
- **Left untagged, because not exactly the quantity:** `epochLoss` (a mean of minibatch losses), `valLoss`, `lr` and `lrScale` (a learning rate has no quantity), the per-layer `gradNorm/<path>` and `paramNorm/<path>`;
  the per-player losses and gradient norms of the games (no one objective); `meta/queryLoss` (the objective of MAML, FOMAML and ANIL and only a measurement for Reptile, so it stays a real R3.objective gap);
  GPTQ's `quant/error` (one column's rounding error before compensation, a part of the objective); `prune/loss` (the caller's evaluation); the RBM's `reconstructionError` and `freeEnergy` (proxies);
  `recall/flips` (cumulative, not per step); the attacks' `distance`, `successRate`, `margin` (outside Square) and `norm`; the decoders' `logprob` and `entropy`.

Name variants new against the pilot's table (section 5 of optim-linear.md), mapped onto the quantities. Counts are declarations in the 29 runs.

| quantity                              | names in nn                                                                                                                                                                                               | new against the pilot                                                                                                                                                                                                          |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| objective                             | `loss` 2 (fit), `player/critic/loss`, `np/loss`, `bptt/loss`, `attack/loss` 2, `attack/margin` 1, `quant/error` 1, `recall/energy` 1                                                                      | the namespaced forms (`player/critic/loss`, `np/loss`, `bptt/loss`, `attack/loss`), `attack/margin`, `quant/error` and `recall/energy`. PGD ascends its loss and the others minimise theirs, so each needs a direction (N-F11) |
| stationarity                          | `gradNorm` 2, `player/critic/gradNorm`, `np/gradNorm`, `bptt/gradNorm`, `meta/gradNorm`                                                                                                                   | none by name (`gradNorm` is the pilot's). The measure differs: the norm of a minibatch gradient before clipping (stochastic, `fit.ts:692`), and for Reptile the norm of theta minus the mean adapted weights (`meta/gradNorm`) |
| change, step, evaluations, evidence   | none tagged in nn                                                                                                                                                                                         | no nn method declares one of them as such                                                                                                                                                                                      |
| position in the work (not a quantity) | `schedule/round` (6 rows), `attack/step` (4), `quant/column`, `quant/alpha`, `prune/round`, `sample/n`, `swag/collected`, `bptt/windowStart` and `windowEnd`, `phase`, `np/contextSize`, `attack/queries` | all of them (N-F13)                                                                                                                                                                                                            |

## 5. Ranked gaps

Ranked by value, then cost. Cost: S under an hour a method, M a day for a family, L days or a core change. A gap with no rule behind it has no exemption: the harness cannot see it.

### N-F01. The per-layer series of fit are one step off, and `params.<path>` is on the tape twice (no rule; checklist T8; bug N-B3)

- **Status.** Fixed in "nn: fit labels every series of a step with the step after it, and writes params.<path> once"; the rule that finds it is "trace: rule R10, no path has two events at one step and the series of one loop share their step labels". The 7 learn trainers wrap `fitAlgorithm`'s step and so shared the code, but a session records only the paths its contract declares, so none of `fit`'s native series reach their tape: nothing to fix there.

- **Value** high (every neural run, and the 7 learn trainers). **Cost** S. **Size** one loop.
- **Evidence.** `recordLayers` (`fit.ts:341-356`) is called with the step before the update (`s.step`: `:647`, `:695`) and writes `gradNorm/<path>`, `paramNorm/<path>`, `grads.<path>` and `params.<path>` there, and `lr` (`:697`) the same.
  The scalar metrics `loss`, `gradNorm` and `lrScale` come from `observe` (`:756-763`), which is called on the state after the step, so they are labelled one step later. A minibatch's loss is at step 1 and its per-layer gradient norms at step 0.
  `observe` also writes `params.<path>` (`:757-759`): at step 0 the tape holds the initial parameters from `observe` and the parameters after the first update from `recordLayers`, with different values (norms 1.193 and 1.213 on a small MLP), and the same for every later step.
- **Fix.** Label both with one step (the post-update one, as `observe` does) and write `params.<path>` in one place. A harness rule would have found it: no path has two events at one step in one run, and the per-layer and global series of one loop share their step labels. Added afterwards as R10.
- **Same as the pilot.** Nothing: the pilot found no step-label error. It is new, and the case that found it is the first with per-layer series.

### N-F02. A run that completes by its own rule ends with no reason (O-F01; R4.reason 26 rows)

- **Value** high. **Cost** S per algorithm. **Size** 26 of 29 rows.
- **Evidence.** `Algorithm.reason?` is the hook and no nn algorithm that returns `'completed'` supplies one (the generic text exists only for a divergence, `trace/_end.ts:27`): `alternating.ts:233`, `meta-learning.ts:350`, `neural-process.ts:233`, `truncated-bptt.ts:442`, `adversarial.ts:360,541,749,1016`, `quantise.ts:488,653`,
  `pruning-iterative.ts:153`, `certify.ts:350`, `ring-attention.ts:222`, `rbm.ts:514`, `beam.ts:241`, `generate.ts:169`, `speculative.ts:209`, and `fit.ts:529`. The only ends with a reason are SWAG's, which ran into the runner's budget. A stop by callback is worse:
  the early-stopping message and the L-BFGS message go to an `info` log line (`fit.ts:746,749`) and the end event says only `stopped` or `completed`.
- **Fix.** A one-line `reason` ("all rounds done", "last column quantised", "every input fooled", "end token produced"); for `fit` the message that is now an info line.
- **Same as the pilot.** O-F01 and L-F02; the hook is already in the runner.
- **Status.** Fixed. Every `nn` loop says why it ended: the trainers and games count their epochs, rounds or iterations, the attacks their steps or queries (DeepFool and Square when every input has changed class), the decoders what produced the last token, quantisation and pruning what they covered, ring attention its hops.

### N-F03. A non-finite loss ends `completed` (O-F08; R7.failure 11 rows; bug N-B2)

- **Status.** Fixed in "nn, learn, linear: a non-finite loss ends the run diverged, and GPTQ and AWQ refuse non-finite input". The helper `divergedIfNotFinite` (`trace/algorithm.ts`) is the first clause of each `done`; `neuralProcessAlgorithm`, which was not on the list, had the same defect and is fixed too. The R7.failure exemptions of the 11 rows are gone, and failure fixtures were added for `ganAlgorithm`, `cycleGanAlgorithm` and `neuralProcessAlgorithm`.

- **Value** high (silent wrong results). **Cost** S each. **Size** 11 rows found by 12 fixtures.
- **Evidence.** `fitAlgorithm` does it right: `doneOf` returns `diverged` when `s.step > 0` and the loss is not finite (`fit.ts:531-533`), and the fixture ends `diverged` with the reason "objective or state not finite". Eleven loops end `completed` with NaN on the tape, because their `done` is a step count:
  `alternatingAlgorithm` (so `ganAlgorithm`, `criticAlgorithm` and `cycleGanAlgorithm`, which are built on it; the games have no fixture of their own), `metaLearnAlgorithm`, `truncatedBpttAlgorithm`, `pgdAlgorithm`, `carliniWagnerAlgorithm` (logits that are NaN), `squareAlgorithm`, `deepFoolAlgorithm` (which then ends at the runner's budget),
  `gptqAlgorithm` and `awqAlgorithm` (a weight with NaN is accepted and quantised), and `swagAlgorithm` (it collects NaN iterates into its moments).
- **Fix.** The loss check of `fit` in the `done` of the alternating base reaches four methods (the base, the GAN, the critic and CycleGAN); the others take one line each. For GPTQ and AWQ, check the weight at construction (the failure convention throws `OmaiError('value')` before the run).
- **Same as the pilot.** O-F08 and L-F03.

### N-F04. Declared twice under two name sets, or not at all (O-F12; R1.schema 2 rows; 14 more by inspection)

- **Value** medium. **Cost** S per method. **Size** 16 methods.
- **Evidence.** Fourteen contract algorithms log the paths of an exported contract through `ctx.log` and also fill a native `observe` under other names, so a native run carries both and the same value twice:
  `critic.loss` and `player/critic/loss`; `<player>.loss` and `player/<player>/loss` (gan, cycleGan: 2 and 4 players); `queryLoss`, `supportLoss` and `meta/queryLoss`, `meta/supportLoss`; `loss` and `np/loss`; `loss`, `distance`, `successRate` and `attack/loss`, `attack/distance`, `attack/successRate` (PGD, and the same shape in Carlini-Wagner, DeepFool and Square);
  `columns` and `quant/column`; `error` and `quant/error`; `sparsity` and `prune/sparsity`; `pLower`, `radius` and `vote/bound`, `certify/radius`; `pairs`, `busiest` and `ring/pairs`, `ring/busiest` (`alternating.ts:226-236`, `adversarial.ts:363,544,752,1019`, `quantise.ts:489,654`, `certify.ts:353`).
  The harness checks the contract of such a row, so it does not see the native names (R1.undeclared); a viewer subscribed to one name set sees half of the run. `alternatingAlgorithm` and `modernHopfieldAlgorithm` declare neither a schema nor a contract (R1.schema): the second emits `recall/energy` and `recall/overlap` from `observe` (`hopfield.ts:415`), so the energy cannot be tagged.
- **Fix.** One name set per method: the contract is the richer one, so derive the `observe` metrics from it, or drop the `observe` of a method that has a contract. Declare the two.
- **Same as the pilot.** O-F12 and L-F04.
- **Status (2026-12-17).** Fixed (decision 10): the native names that repeated a contract path are gone, `observe` with them. `gptqAlgorithm` keeps `columns` (a count, where `quant/column` is the column just quantised) and `awqAlgorithm` keeps `error` (the least so far, where `quant/error` is the try’s): they are different values.

### N-F05. The schema of fit does not match its tape (O-F06, O-F12; R1.never-emitted 3 tensors, R1.undeclared 17 names)

- **Value** medium (this is the main trainer's tape). **Cost** S. **Size** 2 rows, and the 7 learn trainers by the base.
- **Evidence.** `schema` (`fit.ts:572-587`) declares the tensors `params`, `grads` and `activations` and the run emits `params.<path>` and `grads.<path>` (one per parameter); `activations` is never emitted for a network of Linear and ReLU (N-F06). Undeclared and emitted:
  `gradNorm/<path>` and `paramNorm/<path>` (one per parameter) and `lrScale`. `lr` and `valLoss` are declared always and emitted only with a `learningRate` or `validation` option (the `:phases` row shows both never emitted).
- **Fix.** Declare the path families (`params.*`, `gradNorm/*`...) or list them per parameter at the start, declare `lrScale`, and declare `lr` and `valLoss` only when the option is given.
- **Same as the pilot.** O-F06 (never emitted) and O-F12 (undeclared).
- **Status.** Fixed. `fit` declares each parameter's norm, gradient, weight and tensor by name with its shape, the activations of each tap, and `lr`, `valLoss` and `phase` only when the run writes them.

### N-F06. Activations are not observable (no rule; checklist item T6)

- **Value** high (a viewer of a neural run wants the activations, the dead units and the saturation). **Cost** M (a hook in the module base, then S per layer). **Size** the whole library of layers.
- **Evidence.** `tap(ctx, name, value)` (`module/module.ts:117`) is called in four files, eight sites: attention (`attention.ts:193,451`), latent attention (`latent-attention.ts:222,229`), graph attention (`graph.ts:159,257`) and Mamba (`mamba.ts:235,403`). Linear, the activations, convolutions and the norms never tap, so
  `activationLogger` (`callbacks.ts:387`) on an MLP logs nothing and `fit`'s `activations` tensor is never emitted. There are no forward hooks. `describe`, `summary` and `layerTable` (`describe.ts`) give the static architecture only (shapes, parameter counts, FLOPs).
  What a tapped tensor gives: at `detail: 'summary'` a tensor event carries its mean, spread, minimum, maximum, norm, the count of zeros and a histogram, so a dead fraction (zeros over n) and a saturation are derivable from the tape without a new scalar, once the tensor is there.
- **Fix.** Tap in Linear, in the pointwise activations and in the norms (the output of each, at the cost of one summary when recorded), and let a callback log the dead fraction of a ReLU as a scalar.
- **Same as the pilot.** Nothing: the pilot has no layers.
- **Status.** Fixed. Linear, convolution, activation and normalisation layers tap their output (`tapOutput`), only for a loop that asks (`tapContext(true, { outputs: true })`), `Module.tapNames()` lists the taps, and `activationLogger` can report the share of exact zeros.

### N-F07. The size of the update is invisible, and so is clipping (no rule; checklist items T3 and T5)

- **Value** high (the update-to-weight ratio is the most useful single health number of a training run). **Cost** S. **Size** one loop.
- **Evidence.** `fit` logs the weight norm per layer (`paramNorm/<path>`) and the gradient norm per layer, never the update. The callback hook has the update (`onBeforeOptimizerStep` gets `{ grads, updates }`, `callbacks.ts:78`, called at `fit.ts:685`) and no callback logs an update norm or the ratio.
  The global `gradNorm` is the norm before the optimiser chain (`fit.ts:692`) and the clipping is inside the chain (`chainClip`, `:775-782`), so a clipped step is not marked and no count of clipped steps exists.
- **Fix.** A callback that logs `updateNorm/<path>` and `updateRatio/<path>` (the update norm over the weight norm), and a `clipped` flag or fraction in `fit`.
- **Same as the pilot.** Nothing; the pilot has no weights.
- **Status.** Fixed, off unless switched on: the `updateLogger` callback logs `updateNorm/total`, `updateNorm/<path>`, `updateRatio/<path>` and, with `clipNorm`, `clipped`.

### N-F08. The callbacks log a second name set (O-F12 shape; no rule)

- **Value** low. **Cost** S. **Size** 4 callbacks.
- **Evidence.** `gradNormLogger` logs `grad_norm/total` and `grad_norm/<path>` (`callbacks.ts:113-125`) and `paramNormLogger` `param_norm/...` (`:141-153`) beside the loop's `gradNorm`, `gradNorm/<path>` and `paramNorm/<path>`: one quantity, two names. `learningRateMonitor` (`:193-196`) logs `lr` at every step that `fit` already logs `lr` at (8 events over 4 steps when both are on).
- **Fix.** Make the callbacks the only writers of these names and the loop's own the declared ones, or make the callbacks read the same names.
- **Same as the pilot.** O-F12.
- **Status (2026-12-17).** Fixed (decision 10): the callbacks write `gradNorm/<path>`, `paramNorm/<path>` and `paramNorm/total`; the global gradient norm is the loop’s `gradNorm`. A callback that logs a name `fit` writes itself at that step (`gradNorm/<path>`, `paramNorm/<path>`, `lr`) adds nothing.

### N-F09. Contract paths declared and emitted only with a knob (O-F06; R1.never-emitted 2 rows; NaN by design)

- **Value** low. **Cost** S. **Size** 4 paths, 2 rows.
- **Evidence.** `gan/r1` and `gan/r2` (the R1 and R2 penalties) are declared and emitted only when the penalty weights are set; `cycle/identityA` and `cycle/identityB` only with `identityWeight`. The rows with the knob on (`:penalties`, `:identity`) pass. `meta/epsilon` is declared for four methods and is NaN for the three that have no step epsilon (the description says so),
  and `train/reconstructionError` and `train/freeEnergy` of the RBM are NaN at step 0 (`rbm.ts:475-476`): a plot that does not know has a NaN for its first point.
- **Fix.** Declare the path only when the knob is on, and do not log a NaN: leave the path out.
- **Same as the pilot.** O-F06.
- **Status.** Fixed. A path only some settings write is declared `onlyWhen`, and the native schema leaves it out otherwise; `meta/epsilon` is logged for Reptile only (it was NaN for the others).

### N-F10. No objective or stop value on the tape for four methods (O-F02; R3.objective 4 rows, R3.stop 3)

- **Value** medium. **Cost** S each. **Size** 5 methods.
- **Evidence.** `alternatingAlgorithm` has no declaration (N-F04); `metaLearnAlgorithm`'s `meta/queryLoss` is the objective for MAML, FOMAML and ANIL and not for Reptile (the tag would depend on the method); `gptqAlgorithm` logs one column's error (a part of the objective); `modernHopfieldAlgorithm` logs the energy but declares nothing to tag it on, and its stop test is a change (`s.change <= tolerance`, `hopfield.ts:414`) that is not on the tape;
  `hopfieldRecallAlgorithm` stops when the state has been stable for n sweeps (`hopfield.ts:291`) and logs the energy (tagged) and a cumulative flip count, with no per-step change.
- **Fix.** Log the value each already computes and tag it; for the meta-learner choose the tag by method.
- **Same as the pilot.** O-F02 and L-F05.
- **Status.** Partly. GPTQ logs `quant/loss` (the damped squared output error of the columns so far, its exact value after the last), both Hopfield recalls log `recall/change` and modern Hopfield declares its energy as the objective; alternating games are exempt like the GANs. Left: `metaLearnAlgorithm`'s `meta/queryLoss` is the objective of MAML, FOMAML and ANIL and not of Reptile, and one contract serves all four (a question for the owner).

### N-F11. Directions and shapes (O-F09; R2.direction 9 rows, R2.shape 12)

- **Value** low. **Cost** S, a word each. **Size** 21 entries.
- **Evidence.** Tagging made the objective and stationarity scalars visible to R2.direction (`fit` twice, the critic, the meta-learner, the neural process, truncated BPTT, PGD, Carlini-Wagner, Square). The tensors without a shape: `params`, `grads`, `activations` of `fit`, `gan/samples`, `cycle/translatedAB` and `translatedBA`, the attack points and deltas, `vote/counts`, `swag/mean` and `swag/deviations`.
- **Fix.** The direction (lower for losses and norms, higher for PGD's loss and the margin of Square) and a shape.
- **Same as the pilot.** O-F09 and L-F08, L-F09.
- **Status.** Fixed. Every tagged scalar has a direction and every tensor a shape (a shape may end in `...`).

### N-F12. The main trainer is not indexed, and two methods have no tape (O-F04, O-F05; no exemption)

- **Value** medium. **Cost** S. **Size** 4 methods.
- **Evidence.** `fitAlgorithm` (`fit.ts:430`) and `beamSearchAlgorithm` (`beam.ts:131`) are not `@index algorithm`; only `fit` is indexed, as a function (`fit.ts:825`). The completeness rule (R9) therefore could not have found the training loop of the library: it was found by reading. `esnFit` (`reservoir.ts:224`) and `lastLayerLaplace` (`variational/laplace.ts:182`)
  return results and take no tracer: one ridge solve and one Gauss-Newton posterior.
- **Fix.** Tag the two loops (`make agent-index` last); give the two functions a one-step tape if a viewer wants one.
- **Same as the pilot.** O-F04 and L-F01 in kind.
- **Status.** Fixed. `fitAlgorithm` and `beamSearchAlgorithm` are indexed, and `esnFit` and `lastLayerLaplace` leave a one-step run.

### N-F13. The position in the work has many names (O-F07; no exemption)

- **Value** medium. **Cost** S per method, plus an owner decision. **Size** twelve names.
- **Evidence.** Section 4 lists them: a round (`schedule/round`, `prune/round`), a step of an attack, a column or a grid point of a quantiser, a sample count, a window of a truncated pass, a collected iterate.
- **Fix.** The owner decides whether a `progress` quantity joins the closed set; then tag, as for the others.
- **Same as the pilot.** O-F07 and L-F10.
- **Status.** Applied (decision 8): `progress` tags `schedule/round`, `prune/round`, `attack/step`, `quant/column`, `columns`, `sample/n`, `swag/collected`, `bptt/windowEnd` and `phase`; the names stay. `quant/alpha`, `bptt/windowStart`, `np/contextSize` and `attack/queries` are not the run's position and have none.

## 6. Layers and modules: what per-layer observables exist

Per-layer observability is where a neural library is judged, so this is the answer in one table. "Where" is the loop that writes it.

| observable                                                   | exists                                                          | where                                                 | what is missing                                                                           |
| ------------------------------------------------------------ | --------------------------------------------------------------- | ----------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| loss per step, epoch loss, validation loss                   | yes                                                             | `fit`: `loss`, `epochLoss`, `valLoss`                 | the label is one step later than the layer series (N-F01)                                 |
| global gradient norm                                         | yes                                                             | `fit`: `gradNorm` (before clipping)                   | no clipped flag (N-F07)                                                                   |
| gradient norm per layer or parameter                         | yes                                                             | `fit`: `gradNorm/<path>`; callback `grad_norm/<path>` | one step off (N-F01); two name sets (N-F08)                                               |
| weight norm per layer, the weights themselves                | yes                                                             | `fit`: `paramNorm/<path>`, `params.<path>`            | one step off and doubled (N-F01)                                                          |
| update norm, update-to-weight ratio                          | no                                                              | the hook has the update (`callbacks.ts:78`)           | N-F07                                                                                     |
| activations of a layer                                       | only in attention, graph attention, latent attention and Mamba  | `tap` in four files                                   | none for Linear, activations, convolutions, norms (N-F06)                                 |
| activation statistics, dead fraction                         | derivable from a tensor summary once tapped                     | the event summary carries mean, spread and zeros      | no scalar, and nothing to summarise for most layers (N-F06)                               |
| learning rate and its scale                                  | yes, with a schedule                                            | `fit`: `lr`, `lrScale`                                | `lr` declared and absent without a schedule; logged twice with the monitor (N-F05, N-F08) |
| the architecture                                             | yes, static                                                     | `describe`, `summary`, `layerTable`                   | no forward hooks, so no run-time shape or time per layer                                  |
| other modules (attention weights, routing, state-space step) | the tapped attention weights, graph attention and `dt` of Mamba | `tap`                                                 | the routing load of the experts and the gates of the recurrent cells are not tapped       |

The module layer has no observable of its own beyond the taps: a module is a pure function of its parameters, and what a viewer reads comes from the loop that applies it. The fix of N-F06 is therefore one hook in
the module base, and the loops (`fit` and the games) need no change to carry it.

## 7. Bugs the harness found, or found on the way

Four, all fixed after the audit (the status of each is on its line).
- **N-B1.** Fixed in "losses, nn: gradientPenalty has a finite gradient where the critic's input gradient is zero". `gradientPenalty` has a NaN gradient wherever the critic's input gradient is zero at every interpolate: it takes a square root of a squared norm of zero (`losses/generative.ts:173`). The penalty value is finite (10 on the check) and its gradient with respect to the critic is NaN. `criticAlgorithm` uses it by default for a Wasserstein objective (`critic.ts:115,132`);
  a critic of four ReLU units on the case's points has a NaN gradient norm at step 2 and a NaN loss from step 3 on, and ends `completed` (N-F03). The row's healthy case uses a wider critic that does not hit it; the narrow one is its failure fixture. Fix: `sqrt(x + eps)` or a guarded norm.
- **N-B2.** Fixed in "nn, learn, linear: a non-finite loss ends the run diverged, and GPTQ and AWQ refuse non-finite input". A NaN loss ends `completed` in eleven loops, and GPTQ and AWQ accept NaN weights silently (N-F03).
- **N-B3.** Fixed in "nn: fit labels every series of a step with the step after it, and writes params.<path> once". `fit` labels its per-layer series one step early and writes `params.<path>` twice per step with different values (N-F01).
- **N-B4.** Fixed in "nn: Identity has a public constructor, so new Identity() type-checks as its examples write it". `new Identity()` does not type-check: `Identity` (`module/layers.ts:382`) declares no constructor and inherits the protected one of `Module` (`module/module.ts:237`). Two TSDoc examples use it (`layers.ts:379`, `training/cycle-gan.ts:205`) and run, because the examples runner does not type-check. A case that wants an identity generator uses a one-layer `mlp`.

Not a bug: `fitAlgorithm` with a NaN loss ends `diverged` with its reason, as it should.

## 8. The helper: the trainer kind

The helper (`lib/trace/observables.ts`) gained one kind and one builder; the rules, the case builders and the suite runner are otherwise those of the pilot.
- **Kind `trainer`** (`ObservableKind`): a case that fits the weights of a neural network by minibatches. It is required for R0, R1, R2, R3, R4, R5, R7 and R9 and optional for R6 and R8 (a trainer is not an estimator, and its probes are dear).
- **R3 for a trainer** wants a metric of quantity `objective` and one of quantity `stationarity` (the global gradient norm), and does not accept a `change` in its place: a loop that minimises by minibatches has no iterate-to-iterate change that means convergence, and its stop value is its gradient norm. The key is the same (`R3.stop`); the message says "a trainer has no metric with the quantity stationarity (its gradient norm)". A solver is unchanged.
- **Builder `trainerCase(id, make, options)`** (exported from `omai-engine/trace`, one name more in the API surface), with an example; `estimatorCase`'s `kind` option also takes `'trainer'` for an estimator that is a trainer.
- Tested in `observables.test.ts`: the table has a cell for every kind, and a `change`-only algorithm passes as a solver and fails `R3.stop` as a trainer, and a skip clears it.

## 9. What is the same as the pilot, and where the same fix applies

| nn                                                  | pilot               | where one fix serves both                                                                  |
| --------------------------------------------------- | ------------------- | ------------------------------------------------------------------------------------------ |
| N-F02 no reason on a completed end                  | O-F01, L-F02        | the `reason` hook exists; nn's loops do not use it                                         |
| N-F03 a non-finite loss ends completed              | O-F08, L-F03        | `done` returning `diverged`, as `fit` and `sgdAlgorithm` do                                |
| N-F04 declared twice, or not at all                 | O-F12, L-F04        | one name set per method                                                                    |
| N-F05, N-F09 declared and never emitted, undeclared | O-F06, O-F12        | declare only what can be emitted, and all that is                                          |
| N-F10 no objective or stop on the tape              | O-F02, L-F05        | the tag; this round applied it to the 10 methods that already log the value                |
| N-F11 directions and shapes                         | O-F09, L-F08, L-F09 | a word and a shape each                                                                    |
| N-F12 results-only functions                        | O-F04, L-F01        | a one-step tape                                                                            |
| N-F13 names of position                             | O-F07, L-F10        | an owner decision on `progress`                                                            |
| N-F01, N-F06, N-F07, N-F08                          | none                | new: per-layer series, activations, updates and callbacks have no counterpart in the pilot |

What nn adds to the pilot: a trainer kind (R3 with a gradient norm), layers (what a viewer of a network wants beyond a loss: N-F06, N-F07), a tape whose labels can be wrong and that no rule checks (N-F01), and a library whose games have no objective.

## 10. Status

**What was run.** The case table is `testing/observables-nn-cases.ts`, the generated exemptions `testing/observables-nn-exemptions.ts`, the test `lib/nn/observables.test.ts` (three lines and a spread: the suite's `exports` is `{ ...nn, ...nn.blocks }`, because `blocks` is a namespace of the barrel and
four of the indexed algorithms are in it). The data are built with the tensor library: sixteen rows of three smooth columns and a target that is a fixed combination of them, a linear map for the attacks, a calibration matrix and a weight for the quantisers, two prototypes for the RBM, a stored pattern for the Hopfield networks, two bigram models for the decoders.
A row that needs more than the defaults of its method says why in its options: the DeepFool map is the cube of the input (seven linearisations; a linear map takes one and the run ends before a budget of two steps), the ring has four devices, the speculative run twelve tokens and the penalty rows set the penalties.

**Exemptions left** (31 cases): `R3.objective` for `metaLearnAlgorithm` (N-F10, the question above). The table below is the state at the audit; since then `esnFit` and `lastLayerLaplace` have cases of their own, and R1, R2, R3.stop and R4.reason have no entry.

**Exemptions by rule at the audit** (29 cases, 62 entries; R0, R5, R6, R8, R9 and R10 pass; R7.failure was 11 and is gone):

| rule             | cases | what it is                                                  | id           |
| ---------------- | ----- | ----------------------------------------------------------- | ------------ |
| R1.never-emitted | 4     | declared and never emitted (`fit` twice, `gan`, `cycleGan`) | N-F05, N-F09 |
| R1.schema        | 2     | emits and declares nothing                                  | N-F04        |
| R1.undeclared    | 2     | emitted under no declared name (`fit` twice)                | N-F05        |
| R2.direction     | 9     | tagged scalar with no direction                             | N-F11        |
| R2.shape         | 12    | tensor with no shape                                        | N-F11        |
| R3.objective     | 4     | no objective on the tape                                    | N-F10        |
| R3.stop          | 3     | no stop value on the tape                                   | N-F10        |
| R4.reason        | 26    | completed with no reason                                    | N-F02        |

**Shared edits.** (1) The helper's `trainer` kind and `trainerCase` (section 8), with one more name in `docs/api-surface.txt`. (2) Quantity tags in eight source files (section 4), which touch no value and no name. The agent index is regenerated and checked and the 78 `@example`s of the touched files pass.

**For the next domain's round.**
- A row with several knobs (a penalty, an identity term) needs two rows, one with the knob off and one on, or the knob's paths show as never emitted.
- Choose data on which the run lasts longer than the budget of two steps and ends by its own rule when given its full budget: R7.budget and R4.reason are about the run that ran out of budget, and an algorithm that converges in one or two steps never shows it.
- Run the failure fixture before trusting a "healthy" row: a NaN in the healthy row (here the critic with a narrow ReLU net, N-B1, fixed) is a finding, not data.
- A method with a native `observe` and an exported contract is two name sets (N-F04); the harness checks the contract, so list the native names from a native run beside it.
- The harness at the time of this round checked names and metadata and not labels or counts: a step label that is one off (N-F01) or a value logged twice at one step passed every rule. R10 now checks both, over every domain; no nn case is flagged since the fix.

## 11. Reproduce

```
cd packages/engine
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run src/lib/nn/observables.test.ts
# after a fix: drop what now passes, raise the floors
nice -n 15 env OMAI_TEST_WORKERS=1 OMAI_OBSERVABLES=shrink mise exec -- pnpm exec vitest run src/lib/nn/observables.test.ts
```

## Appendix: matrix (29 cases, generated from the harness runs)

Columns: **kind** the helper kind; **how** the case runs; **end** the status and step count; **objective** and **stop value** (stationarity) the tagged metrics (`-` none); **m**, **t**, **msg** the declared metrics, tensors and messages;
**gaps** the N-F numbers the case is exempt under; `skip R3` marks a judgement of section 3. N-F01 and N-F06 to N-F08, N-F12 and N-F13 have no exemption, so they do not appear.

| case                                 | kind    | how               | end         | objective            | stop value               | m   | t   | msg | gaps                     |
| ------------------------------------ | ------- | ----------------- | ----------- | -------------------- | ------------------------ | --- | --- | --- | ------------------------ |
| `fitAlgorithm`                       | trainer | native, schema    | completed 6 | `loss`               | `gradNorm`               | 5   | 3   | 0   | F02 F05 F11              |
| `fitAlgorithm:phases`                | trainer | native, schema    | completed 6 | `loss`               | `gradNorm`               | 6   | 3   | 0   | F02 F05 F11              |
| `alternatingAlgorithm`               | trainer | native, no schema | completed 3 | -                    | -                        | 0   | 0   | 0   | F02 F03 F04 F10          |
| `criticAlgorithm`                    | trainer | contract, session | completed 4 | `player/critic/loss` | `player/critic/gradNorm` | 5   | 0   | 0   | F02 F03 F11              |
| `ganAlgorithm`                       | trainer | contract, session | completed 3 | -                    | -                        | 10  | 1   | 0   | F02 F09 F11 skip R3      |
| `ganAlgorithm:penalties`             | trainer | contract, session | completed 3 | -                    | -                        | 10  | 1   | 0   | F02 F11 skip R3          |
| `cycleGanAlgorithm`                  | trainer | contract, session | completed 3 | -                    | -                        | 13  | 2   | 0   | F02 F09 F11 skip R3      |
| `cycleGanAlgorithm:identity`         | trainer | contract, session | completed 3 | -                    | -                        | 13  | 2   | 0   | F02 F11 skip R3          |
| `metaLearnAlgorithm`                 | trainer | contract, session | completed 3 | -                    | `meta/gradNorm`          | 4   | 0   | 0   | F02 F03 F10 F11          |
| `neuralProcessAlgorithm`             | trainer | contract, session | completed 3 | `np/loss`            | `np/gradNorm`            | 3   | 0   | 0   | F02 F11                  |
| `truncatedBpttAlgorithm`             | trainer | contract, session | completed 6 | `bptt/loss`          | `bptt/gradNorm`          | 4   | 0   | 0   | F02 F03 F11              |
| `pgdAlgorithm`                       | solver  | contract, session | completed 5 | `attack/loss`        | -                        | 4   | 1   | 1   | F02 F03 F11 skip R3.stop |
| `carliniWagnerAlgorithm`             | solver  | contract, session | completed 6 | `attack/loss`        | -                        | 5   | 1   | 0   | F02 F03 F11 skip R3.stop |
| `deepFoolAlgorithm`                  | solver  | contract, session | completed 7 | -                    | -                        | 4   | 1   | 0   | F02 F03 F11 skip R3      |
| `squareAlgorithm`                    | solver  | contract, session | completed 8 | `attack/margin`      | -                        | 5   | 1   | 0   | F02 F03 F11 skip R3.stop |
| `gptqAlgorithm`                      | solver  | contract, session | completed 4 | -                    | -                        | 2   | 1   | 0   | F02 F03 F10 skip R3.stop |
| `awqAlgorithm`                       | solver  | contract, session | completed 5 | `quant/error`        | -                        | 3   | 0   | 0   | F02 F03 skip R3.stop     |
| `iterativeMagnitudePruningAlgorithm` | solver  | contract, session | completed 3 | -                    | -                        | 3   | 1   | 0   | F02 skip R3              |
| `smoothingAlgorithm`                 | solver  | contract, session | completed 4 | -                    | -                        | 3   | 1   | 0   | F02 F11 skip R3          |
| `ringAttentionAlgorithm`             | solver  | contract, session | completed 4 | -                    | -                        | 2   | 1   | 0   | F02 skip R3              |
| `swagAlgorithm`                      | online  | native, schema    | completed 8 | -                    | -                        | 2   | 2   | 0   | F03 F11                  |
| `contrastiveDivergenceAlgorithm`     | solver  | native, schema    | completed 4 | -                    | -                        | 4   | 2   | 0   | F02 skip R3              |
| `hopfieldRecallAlgorithm`            | solver  | native, schema    | converged 8 | `recall/energy`      | -                        | 3   | 1   | 0   | F10                      |
| `modernHopfieldAlgorithm`            | solver  | native, no schema | converged 3 | -                    | -                        | 0   | 0   | 0   | F04 F10                  |
| `generationAlgorithm`                | solver  | native, schema    | completed 3 | -                    | -                        | 3   | 0   | 1   | F02 skip R3              |
| `decodingAlgorithm`                  | solver  | native, schema    | completed 4 | -                    | -                        | 3   | 0   | 1   | F02 skip R3              |
| `decodingAlgorithm:sampled`          | solver  | native, schema    | completed 4 | -                    | -                        | 3   | 0   | 1   | F02 skip R3              |
| `beamSearchAlgorithm`                | solver  | native, schema    | completed 3 | -                    | -                        | 1   | 0   | 1   | F02 skip R3              |
| `speculativeAlgorithm`               | solver  | native, schema    | completed 6 | -                    | -                        | 2   | 0   | 2   | F02 skip R3              |
