# omai: a plan for the gaps (17 December 2026)

## 1. What the library is for

omai is a JavaScript library for **learning machine learning in the browser**: small data, one tab, methods you can look
inside while they run.
- **Rules in:** ideas people meet when learning; runs that take seconds; internals you can read at any step; small
  simulations that keep an idea (a few simulated clients for federated averaging); answers checked against a reference.
- **Stated limits, not work items:** speed for big models (GPU, WASM, workers), large or distributed data, pretrained
  weights and other large downloads, vision and audio at scale. Vision is worth naming as a limit. It does not need to
  scale.
- **Also not in this plan:** new views or components, work for outside users, anything new made mandatory.
- **Rendering:** not everything needs to be renderable. The numbers a picture would need should be there to take.
- **How it runs:** try one small item, go on once it has proved its shape. Local tests in lanes, one join, one full check.

**The test for a new model.** It is _in_ when all six hold, _later_ when the idea is niche or waits on another item,
_out_ when it fails 2 or 5, or teaches nothing that an item already here does not.
1. It teaches an idea people meet when learning ML.
2. It runs in a tab, on small data, in seconds.
3. It has internals worth watching, best of all a way to go wrong (collapse, forgetting, drift, overfitting).
4. It is mostly built from pieces that exist.
5. It needs no large download.
6. It can be checked against a reference, a simple baseline or a known truth.

Sizes: S up to 500 lines with tests, M 500 to 2,000, L more. "Missing" was read from the joined release branch
(`agent-jn1-join`, 7b37b1383). Model gaps were searched by name; recording gaps mostly rest on the surveys in
`docs/observability/capability/`, so a lane checks its item before building it.

## 2. Step zero: finish the release

- **Full check:** let the running one finish and fix what it finds.
- **Four recording faults** (still in the code, all in `trace/`):
  - a fork with a new seed keeps the parent's key, so it repeats the parent
  - a keyed session saves `seed: 0`, so seeking a saved run gives another state
  - a run holding NaN or Infinity cannot be parsed back
  - after 1,000,000 events recording stops with no mark, and the run still ends `completed`
- **The fifth fault in the capability map** (CSV numbers read as categories) is lane F's first item.
- **Two sampler examples** still filter by `logDensity` and `treeDepth`. Warm-up is now `adapt/...`, so it left their tapes.
- **`llms.txt` never mentions `withObservables`.** Add two lines to `packages/engine/llms.header.md`, run `make agent-index`.
- **Release** on your word (decisions 1 and 2).

## 3. The work

### 3.0 Shared bases, before any lane starts (one agent)

These files are used by several lanes. Change them once, then leave them alone.

| Change                                                                                                       | Where                                              | Size   | Done when                                                                      |
| ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------- | ------ | ------------------------------------------------------------------------------ |
| The solver slot passes on the minimiser's own records (step halvings, gradient norm, trust radius, CG steps) | `optim/solvers.ts`, `optim/slot.ts`                | S      | a logistic fit can read them; nothing new is written when off                  |
| The trainer base walks the whole module tree and lets an estimator fit ask for `fit`'s callbacks             | `learn/bases/_trainer.ts`, `observable-trainer.ts` | S to M | a sequence model is more than one "layer"; an mlp fit can ask for update sizes |
| An estimator session answers with `observed` and passes `stop` through                                       | `learn/bases/observable.ts`, `_session.ts`         | S      | the model at step t can say why it answers                                     |
| Runs inside runs keep their record, in sessions and in `race`; readers default to the outer run              | `trace/logging.ts`, `nesting.ts`, `query.ts`       | M      | an inner path survives and does not mix into the outer series                  |

For all four: with nothing switched on, existing tapes and results do not change.

### 3.1 Candidate models

| Candidate                                                               | Verdict    | Why                                                                         |
| ----------------------------------------------------------------------- | ---------- | --------------------------------------------------------------------------- |
| Forecaster with backtest (naive, ETS, ARIMA, regressor on lags)         | **in** (F) | where leakage and baselines are learnt; every part exists                   |
| Recommender (popularity, item-kNN, implicit ALS)                        | **in** (F) | a familiar idea; beating popularity is the lesson                           |
| Autoencoder, denoising, VAE, then VQ-VAE                                | **in** (G) | latent space, posterior and codebook collapse; losses exist, no model does  |
| GCN node classifier                                                     | **in** (G) | the basic graph idea; over-smoothing to watch; no trained graph model today |
| Federated averaging over simulated clients                              | **in** (G) | client drift on uneven data; a simulation is enough                         |
| Continual learning (plain, rehearsal, EWC)                              | **in** (G) | forgetting is easy to see on small tasks                                    |
| Dirichlet process mixture by collapsed Gibbs                            | **in** (G) | watch clusters appear and die                                               |
| Physics-informed fit of a small ODE                                     | **in** (G) | loss terms pull against each other; losses and `fit` exist                  |
| DLinear, N-HiTS, DeepAR                                                 | later      | after the forecaster has proved its shape                                   |
| Graph classification (batched graphs, pooling)                          | later      | needs batching; node classification first                                   |
| SimCLR, mean teacher, siamese or prototype networks                     | later      | most losses exist; wait for the autoencoder to prove the trainer shape      |
| Neural ODE; sequential recommender (SASRec)                             | later      | each builds on an item above or on the sequence trainer                     |
| Time-varying survival and treatments; BART; heteroscedastic and deep GP | later      | real ideas, met less often                                                  |
| Drift report, data checks, a common `partialFit`                        | later      | drift detectors and online learners already exist                           |
| TabNet, FT-Transformer                                                  | out        | at tab sizes they teach little beyond the MLP, boosting and the transformer |
| PatchTST, temporal fusion transformer, Informer                         | out        | need scale before they differ from simpler forecasters                      |
| Object detection networks (DETR, YOLO)                                  | out        | data, compute and a pretrained backbone: the vision limit                   |
| Pretrained weights (safetensors, GGUF, GPT-2, BERT, ResNet)             | out        | large downloads                                                             |
| GPU, WASM, workers; sparse input to learners                            | out        | speed and scale; `toDense` covers small text                                |
| PNG, JPEG, WAV decoders; ONNX; formula strings                          | out        | the browser decodes; the rest serves other tools or convenience             |

Already there, so not listed: diffusion, flows, GANs, LoRA, distillation, pruning, quantisation, DPO, masked language
modelling, BPE, Hopfield, reservoir, active learning, conformal prediction.

### 3.2 Lanes

Each lane owns its folders, so lanes can run side by side. The first item of each is the **trial**. Do not edit by hand
`index.ts` barrels, `llms.txt`, `index/`, `api-surface.txt` or the changelog: the join does them. Shared test tables and
`docs/structure.md` only get rows added, so expect small conflicts there.

#### Lane A: inside classic models

Owns `linear`, `trees`, `ensembles`, `cluster`, `svm`, `kernel-methods`, `gp`, `gam`, `manifold`, `decomposition`, `metrics`,
`explain/shapley.ts`, `learn` (apart from the files lanes B and D own), `embedding`, `covariance`, `survival`.

| Item                                                                                                                                                     | Size | What you can then see or do                      | Reuses                                         | Done when                                                                      |
| -------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- | ------------------------------------------------ | ---------------------------------------------- | ------------------------------------------------------------------------------ |
| **A1 (trial)** coefficients of logistic and other GLM fits at each solver step                                                                           | S    | watch the boundary form, see a step rejected     | the solver slot records                        | typed read through `withObservables`; last step equals the fitted coefficients |
| A2 residuals, leverage, Cook's distance on a linear fit                                                                                                  | S    | find the row that drags the line                 | `linear/diagnostics.ts`                        | equals those functions                                                         |
| A3 states computed then dropped: DBSCAN core and border, OPTICS core distance, affinity propagation messages, t-SNE bandwidths, SMO bias, robust weights | M    | why a point is noise or an exemplar              | the algorithms' state                          | each readable and checked against the fit                                      |
| A4 per-feature account for one row of a tree or forest                                                                                                   | M    | ask a forest why                                 | TreeSHAP (moves down to avoid an import cycle) | parts sum to the prediction                                                    |
| A5 per-row terms of a metric; margin to flip; leaf neighbours; which quantity each `query/std` is                                                        | S    | rank the worst rows, see how close a call was    | existing paths and metrics                     | hand-worked cases                                                              |
| A6 an end status on the 41 `learn` fits that record none, and a session for the methods that iterate but cannot be stepped (the scoring found 18)        | M    | tell whether a fit finished, and step through it | the reasons and sessions other methods have    | the scoring script finds none left                                             |

**Go on when** A1 reads well, costs nothing when off and needed no new base change.

#### Lane B: inside networks

Owns `nn`, `stochastic`, `learn/mlp.ts`, `learn/sequence-model.ts`, `learn/kan.ts`, `explain/residual.ts` and the lens files.

| Item                                                                                         | Size   | What you can then see or do                     | Reuses                             | Done when                                            |
| -------------------------------------------------------------------------------------------- | ------ | ----------------------------------------------- | ---------------------------------- | ---------------------------------------------------- |
| **B1 (trial)** gradient norm, update size and share of zeros per layer from an estimator fit | M      | spot a dead or exploding layer                  | `callbacks.ts`, the trainer change | a planted dead ReLU layer shows all zeros            |
| B2 divergence locator: name the first non-finite layer or parameter                          | S      | "where did it go NaN"                           | taps, checkpoints                  | names a planted fault                                |
| B3 taps in recurrent, GCN and SAGE layers; hidden state and gradient by position             | M      | the vanishing gradient, over-smoothing by layer | taps, `dirichletEnergy`            | on a copy task an RNN's gradient falls with distance |
| B4 on request at step t: per-row loss, gradient noise, sharpness                             | S to M | find hard or mislabelled rows                   | `dp-sgd`, `landscape.ts`           | a flipped label ranks near the top                   |
| B5 lens, probes and patching on the library's own sequence trainer                           | M      | watch a circuit form                            | `explain/residual.ts`              | lens opens a `sequenceModelTrainer` model            |
| B6 loss by noise level, mode coverage, learning-rate range test                              | S      | what is hard, mode collapse, pick a step size   | existing metrics, `sweep`          | each equals the function on the same samples         |

```ts
// proposed: opt-in, chosen by name pattern
const sites: SiteRequest = {
  '*.weight': ['gradNorm', 'updateRatio'],
  '*.relu': ['zeros'],
}
const fitted = mlpClassifier({ hidden: [32, 32] }).fit(data, { sites })
```

**Go on when** B1 works on an mlp and a sequence model without a per-layer edit.

#### Lane C: inside probabilistic methods

Owns `dynamics`, `probprog`, `sampling`, `message-passing`, `pgm`.

| Item                                                                                                                                          | Size   | What you can then see or do                 | Reuses                              | Done when                          |
| --------------------------------------------------------------------------------------------------------------------------------------------- | ------ | ------------------------------------------- | ----------------------------------- | ---------------------------------- |
| **C1 (trial)** linear Kalman filter: covariance, innovation and its variance, gain; smoother on the tape                                      | S      | when the filter trusts data or model        | values `kalman.ts` already computes | matches the reference              |
| C2 MCMC: leapfrog steps and acceptance on the tape; name each position column (today NUTS records two chains' parameters as one unnamed list) | S      | cost per useful draw; which number is which | kept rows, sampler stats            | a reader gets site and chain names |
| C3 message passing: name the factor skipped, damped or improper; evidence per factor                                                          | S to M | why EP stalls                               | `engine/_update.ts`, `evidence.ts`  | a planted bad factor is named      |
| C4 VI quality: k-hat and per-site ELBO terms                                                                                                  | M      | is the approximation any good               | the diagnostics that exist          | agrees with the posterior's own    |
| C5 Baum-Welch state posteriors; stepped forward-backward and Viterbi                                                                          | M      | watch the hidden states settle during EM    | `pgm`                               | equals the one-call results        |
| C6 NUTS: why a tree stopped, where it diverged                                                                                                | M      | see the funnel                              | `nuts.ts`                           | the funnel marks its bad points    |

**Go on when** C1 matches the reference and a default tape is unchanged.

#### Lane D: decisions, search and environments

Owns `agents`, `rl`, `search`, `games`, `tune`, `logic`, `symbolic`, `environments`, `worlds`, `learn/bases/agent.ts`.

| Item                                                                                                                                 | Size | What you can then see or do                                          | Reuses                               | Done when                                            |
| ------------------------------------------------------------------------------------------------------------------------------------ | ---- | -------------------------------------------------------------------- | ------------------------------------ | ---------------------------------------------------- |
| **D1 (trial)** the action and state taken on the training tape; the point tried in Bayesian optimisation and TPE                     | S    | what the agent did when its value jumped; where the optimiser looked | transition built in `rl/training.ts` | the recorded actions replay the episode              |
| D2 a ready session for any observable agent                                                                                          | M    | ask the agent at step 4,000 what it would do now                     | `defineAgentMethod`                  | `agentAt` and `fork` work from `trainAgent`'s agents |
| D3 solver state: tree-search visits, MAP-Elites archive, genetic population, CFR current strategy, POMDP alpha vectors, CSP domains  | M    | why a search is stuck, where diversity went                          | state already held                   | each equals the state                                |
| D4 grid environments expose their world; the 9 model environments draw as their ordinary versions do; an episode as a list of scenes | S    | lay a learnt policy over the grid; play an episode                   | `toScene`, existing renders          | all 62 give a non-empty scene                        |
| D5 one name for the temporal difference error (three today)                                                                          | S    | compare agents on one path                                           |                                      | one path in both training loops                      |
| D6 why the answer is no: SAT reasons; a mark when a symbolic budget cut the answer                                                   | M    | explain a failure                                                    | `_cdcl.ts`, `_budget.ts`             | a small unsatisfiable case names its clauses         |

```ts
// proposed: data only, no component
const frames: readonly Scene[] = episodeFrames(env, policy, key(0))
```

**Go on when** D1 adds nothing to a default run and the replay matches.

#### Lane E: comparing and revisiting runs

Owns `trace` once step zero and 3.0 are in.

| Item                                                            | Size   | What you can then see or do                    | Reuses               | Done when                                          |
| --------------------------------------------------------------- | ------ | ---------------------------------------------- | -------------------- | -------------------------------------------------- |
| **E1 (trial)** first step and path where two runs differ        | S      | when did seed 2 go wrong                       | `diffRuns`           | finds a planted change; nothing for identical runs |
| E2 zoom: re-run a window with everything recorded               | S      | run cheaply, look closely                      | checkpoints, `start` | same end state as the first run                    |
| E3 edited fork: change the state at step t and carry on         | S      | "what if it had done otherwise"                | `fork`               | an identity edit reproduces the run                |
| E4 a run carries its key, settings, data shape and column names | S to M | read a saved run without the code that made it | the `run` event      | round trip keeps them                              |

```ts
// proposed
const parted: Difference | undefined = firstDifference(runA, runB, { tolerance: 1e-9 })
```

**Go on when** E1 is right on a solver, an agent and a sampler.

#### Lane F: your own data, forecasting, recommending

Owns `data`, `timeseries`, a new `learn/recommender.ts`, new dataset files.

| Item                                                                               | Size | What you can then see or do                           | Reuses                                                               | Done when                                                            |
| ---------------------------------------------------------------------------------- | ---- | ----------------------------------------------------- | -------------------------------------------------------------------- | -------------------------------------------------------------------- |
| **F1 (trial)** `readTable`: number, boolean or category per column, blanks missing | S    | bring a CSV and get the right model                   | `parseCsv`, `table`                                                  | a numeric `age` column stays numeric; a mixed CSV fits `linearModel` |
| F2 forecaster: seasonal naive, ETS, ARIMA, regressor on lags; one backtest         | M    | compare against a baseline without leaking the future | `arimaFit`, `etsFit`, `timeSeriesSplit`, forecast metrics, conformal | one error table on `airPassengers`; fits match the reference         |
| F3 recommender: popularity, item-kNN, implicit ALS; hold out each user's last item | M    | see whether ALS beats popularity                      | `completion.ts`, ranking metrics, `movielensSmall`                   | recall@k reported for all three                                      |

```ts
// proposed
const data: TableData = readTable(csvText, { target: 'price' })
const candidates: readonly Forecaster[] = [seasonalNaive(12), etsForecaster(), arimaForecaster()]
const scores: BacktestTable = backtest(candidates, series, timeSeriesSplit(5))
```

**Go on when** F1 reads a real mixed CSV with no hand fixing. F2 and F3 each start as one method behind `fit`, then add the others.

#### Lane G: new small models (new files only)

Each is an estimator or trainer on the existing bases, with its own channels for the thing worth watching.

| Item                                                             | Size | What you learn from it                 | Reuses                                      | Done when                                                 |
| ---------------------------------------------------------------- | ---- | -------------------------------------- | ------------------------------------------- | --------------------------------------------------------- |
| **G1 (trial)** autoencoder and denoising autoencoder on `digits` | M    | what a bottleneck keeps                | `mlp`, `fit`, trainer base                  | a linear one comes close to PCA's error; timed at seconds |
| G2 VAE, then VQ-VAE; anomaly score from reconstruction           | M    | posterior and codebook collapse        | `negativeElbo`, `vectorQuantise`            | high beta visibly collapses latent units                  |
| G3 GCN node classifier on `karateClub`                           | S    | labels spreading; depth smooths        | `GCNConv`, B3 taps                          | compared with label propagation                           |
| G4 federated averaging and FedProx, simulated clients            | S    | client drift                           | `mergeModels`, `fit`                        | one client equals plain training                          |
| G5 continual learning: plain, rehearsal, EWC                     | M    | forgetting                             | `merging.ts` Fisher weights, replay buffers | a forgetting measure separates the three                  |
| G6 Dirichlet process mixture, collapsed Gibbs                    | S    | the number of clusters is inferred     | `mixture`, `dists`                          | recovers planted clusters                                 |
| G7 physics-informed fit of one ODE                               | S    | residual and boundary terms in tension | `losses/physics.ts`, `fit`                  | close to the exact solution                               |

**Go on when** G1 passes the six-part test as measured, not as hoped.

## 4. Order

- [ ] 0.1 Full check passes.
- [ ] 0.2 Four recording faults, two sampler examples, `llms` header. Local tests.
- [ ] 0.3 Version chosen; you say release; push, green CI, tag.
- [ ] 1.1 Shared bases (3.0), one agent, tried on one method each.
- [ ] 2.1 Trials. Suggested first: A1, B1, C1, D1 (recording), then F1, G1 (new things), then E1.
- [ ] 2.2 You look at the trials and pick which lanes go on.
- [ ] 3.1 Rest of lanes A, B, C, D (what is inside methods).
- [ ] 3.2 Rest of lanes F, G (missing models).
- [ ] 3.3 Rest of lane E.
- [ ] 4.1 One join: barrels, index, API surface, changelog.
- [ ] 4.2 One full check, then release.

Lanes are independent; how many run at once is your call (the last rule was two heavy jobs at most).

Left where they are: recording gaps in vision, signal, graphics, causal, survival, text, covariance and anomaly (apart from A6); recording
on a trigger; the other hand-written methods on the site's open list.

## 5. Open decisions

The order above also assumes: record what is already computed first, and settle looking back and inner runs before lanes.

| #   | Question                                                                                                                                                                                                        | Recommendation                                                                     | For                                                                                                                              | Against                                                                     |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| 1   | Fix the four recording faults before this release?                                                                                                                                                              | yes                                                                                | each gives a wrong or lost answer without saying so                                                                              | the release waits and tests rerun                                           |
| 2   | Version 0.1.18 or 0.2.0?                                                                                                                                                                                        | 0.2.0                                                                              | types break                                                                                                                      | the changelog and earlier notes say 0.1.18                                  |
| 3   | Forecasting and recommending in this phase? (The capability map said after it.)                                                                                                                                 | yes, as lane F                                                                     | a user misses them first; they share no files with the recording work                                                            | new things to keep, and less attention on recording                         |
| 4   | `semiGradientSarsa` breaks ties unevenly (three to one at epsilon one half, two actions): one random number decides both whether to explore and which tied action to take. Its recorded probabilities do say so | use a second draw                                                                  | that is what epsilon-greedy is taught as                                                                                         | seeded runs of this agent change                                            |
| 5   | The new flatness stopping test has two fixed numbers (a tenth, a twentieth)                                                                                                                                     | keep them fixed, not options                                                       | measured on 1,900 runs; nobody could tune them                                                                                   | a few dozen runs still say `converged` a little short of Newton's objective |
| 6   | `dpSgd`, truncated BPTT and meta-learning end `diverged` on an infinite loss with a finite gradient                                                                                                             | keep                                                                               | `fit` already does, and an infinite loss is worth seeing                                                                         | the last release finished these runs with usable weights                    |
| 7   | Should `emd` treat a +Infinity cost as a forbidden pair? Today it refuses it                                                                                                                                    | yes; throw only if no plan exists without the pair; still refuse NaN and -Infinity | the usual way to forbid a pairing                                                                                                | the solver needs a feasibility step                                         |
| 8   | The logistic gradient solver needs thousands of steps at its default step size, a few hundred at `lr: 1`                                                                                                        | keep the default and say so in the docs                                            | the default is shared by every user of the slot, a large step can diverge on unscaled features, and it is not the default solver | a first try looks broken                                                    |
| 9   | The sampler example tapes lost their warm-up in the renaming                                                                                                                                                    | add the `adapt/` names to both filters and regenerate                              | the warm-up is half the story                                                                                                    | the tapes grow back                                                         |

Older open rows in `docs/observability/decisions.md` (17 and 61 to 69) are not repeated here.
