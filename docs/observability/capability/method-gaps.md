# What omai cannot do yet

Searched 17 December 2026, worktree `agent-jn1-join` (commit 7b37b1383). Paths are under `packages/engine/src/lib/`.
Sizes: S is up to about 500 lines with tests, M is 500 to 2,000, L is more.

"Typical user" here means someone who brings their own data and wants to build a model in JavaScript. The README says
the library is for trying ideas and understanding methods, not for speed, and the order below takes that into account.

## Short version

The library is very broad. Most textbook methods are there. The large gaps are mostly between the pieces: getting data
in, a single fit-and-use object for two whole areas (forecasting, recommendation), using models made elsewhere, and speed.

## Build these three first

1. **A table reader with column types (gap 1).** It is small, every user meets it first, and today it gives a wrong
   result without an error.
2. **A forecaster object (gap 2).** ARIMA, ETS, STL, time splits, forecast metrics and conformal intervals all exist.
   The work is joining them.
3. **A recommender object (gap 5).** Matrix completion, recommender layers, ranking metrics and a MovieLens reference
   all exist. Again the work is joining them.

Smallest first slice of each, to prove it before going wider:

| | Slice | It works if |
|---|---|---|
| 1 | `readTable(csvText, { target })`: number, boolean or category per column; blanks are missing | the three-row probe below gives a numeric `age`, and a real mixed CSV fits `linearModel` |
| 2 | Seasonal naive, ETS and ARIMA behind one `fit` and `forecast(horizon)`, plus one `backtest` over `timeSeriesSplit` | one series gives one MASE table for the three |
| 3 | Popularity and implicit ALS behind `fit` and `recommend(user, k)`, holding out each user's last item | recall@k on `movielensSmall` is better for ALS than for popularity |

Why not the others yet. Pretrained weights (gap 3) would be worth more to some users, but it is not clear that a useful
model runs fast enough, so time one first. Speed (gap 4) is large work against a stated non-goal. Sparse input (gap 6)
changes what `x` may be across many estimators, and small text sets already work through `toDense`.

## The gaps, ranked by how much a typical user would miss them

| # | Gap | Size | Already there, only in part | Missing | Would reuse |
|---|---|---|---|---|---|
| 1 | Loading your own table | S | `data/archives.ts` `parseCsv`; `data/tensors.ts` `table`, `tableToXy`, `describe` | `parseCsv` returns strings and `table` reads every string as a category, so numbers are one-hot encoded. No type inference. No join or pivot of tables (group-by exists only as a feature step in `learn/preprocessing/aggregates.ts`) | those, `learn/compose.ts`, the zod schemas in `data/schema` |
| 2 | Forecasting as one workflow | M | `timeseries/`: SARIMAX, ETS, VAR, VECM, GARCH, STL; `selectArOrder`, `varSelectOrder`; time splitters; MASE, CRPS | No forecaster with `fit`. No auto ARIMA or auto ETS. No backtest loop. No "use any regressor on lags". No seasonal naive model, no Croston | `arimaFit`, `etsFit`, `timeSeriesSplit`, `metrics/forecasting.ts`, `learn/conformal.ts`, `timeseries/hierarchy.ts` |
| 3 | Models made elsewhere | M | `nn/training/serialise.ts` loads a PyTorch state dict already converted to JSON; `text/tokenizer-json.ts` reads Hugging Face tokenisers | No safetensors or GGUF reader, no name maps for known models (GPT-2, BERT, ResNet) | `serialise.ts`, `nn/blocks/transformer.ts`, `nn/decoding`, `nn/kv-cache.ts` |
| 4 | Speed | L | `tensor/backend.ts` defines a backend; `autodiff/compile.ts` replays gradients | Only the CPU backend. No GPU, WASM or worker threads; so no data-parallel training and no half precision | the backend contract, `tensor/_cpu` as the reference |
| 5 | Recommendation as one workflow | M | `numerics/linalg/completion.ts` (ALS, implicit ALS, soft-impute, SGD); `nn/blocks/recommender.ts` (FM, DeepFM, NCF, two-tower, DLRM); ranking metrics | No `fit(interactions)` then `recommend`. No popularity, item-kNN, EASE or SLIM. No per-user holdout. No sequential models (SASRec, BERT4Rec) | the three above, `InteractionData`, `losses/ranking.ts` |
| 6 | Sparse input to learners | M | `numerics/sparse` (CSR, solvers, `toDense`); `text/features.ts` returns CSR | No learner takes CSR. TF-IDF into `linearModel` throws "ragged nested array". Workaround: `toDense`, for small vocabularies only | `csr.ts` `spmv`, `asOperator`, `optim` `SmoothProblem` and solvers |
| 7 | Training on more data later, or more than fits in memory | M | `partialFit` on naive Bayes and AODE; online perceptron, passive-aggressive, Hoeffding tree, online kernels | No common `partialFit`, no general warm start for a refit, no reading a file in pieces (`data/streams.ts` only makes synthetic streams) | `data/batching.ts`, `learn/bases`, the algorithms' saved state |
| 8 | Reading images and audio | S to M | image and audio processing on arrays; `information/deflate.ts`; gzip, tar, zip, `.npy` readers | No PNG, JPEG or WAV decoder | those, `data/schema/image.ts` |
| 9 | Several graphs at once | S | GCN, GAT, SAGE, GIN, RGCN, EGNN, graph transformer; `GraphData` holds many graphs with labels | `GraphInput` is one graph. No batching and no per-graph pooling, so graph classification is done by hand | `segmentSum`, `data/batching.ts`, molecule datasets |
| 10 | Autoencoder and VAE models | S | losses (`negativeElbo`, `gaussianKl`, `vectorQuantise`); an amortised guide in `probprog`; sparse autoencoder in `explain/` | No autoencoder, VAE or VQ-VAE model you can fit | `losses/generative.ts`, `nn` `mlp` and `fit` |
| 11 | Survival with changing covariates | M | Kaplan-Meier, Cox with strata, AFT, Fine-Gray, random survival forest, `coxLoss` | `CoxData` has one time per subject: no time-varying covariates, late entry, interval censoring, recurrent events or multi-state | `survival/_cox-plan.ts`, `cox-loss.ts`, `person-period.ts` |
| 12 | Modern neural forecasters | M | N-BEATS | No DeepAR, temporal fusion transformer, PatchTST, DLinear or N-HiTS | `nn/blocks`, the object from gap 2 |
| 13 | Neural object detection | L | HOG and Haar detectors, box operations, detection metrics; ViT patch embedding, ResNet-style blocks, U-Net | No DETR, YOLO or Faster R-CNN; no pretrained backbone | `vision/boxes.ts`, `metrics/detection.ts`, gap 3 |
| 14 | Data checks and a drift report | S | `populationStabilityIndex`, drift detectors, shift estimators, schema shape checks | No expectations on columns, no all-features drift report, no saved run registry | `learn/drift.ts`, `learn/shift.ts`, `data/tensors.ts` `describe` |
| 15 | Exporting a model | L | fitted estimators save to JSON and reload (`serialiseFitted`, `revive`); `saveState` for networks | No ONNX in or out, so a model cannot be run outside omai | `autodiff/compile.ts` (it records the operations) |
| 16 | Statistics-style model writing | M | linear mixed model (`linear/mixed.ts`); GAM terms; `probprog` | No formula strings (`y ~ x + (1\|g)`); no generalised mixed model without writing a program | `gam` terms, `linear/mixed.ts`, `table` |
| 17 | Continual learning | S | `nn/merging.ts` (includes Fisher weighting), replay buffers in `rl`, drift streams | Nothing for it: no EWC, rehearsal, LwF or forgetting measures | those, `nn/training` |
| 18 | Federated learning | S | `mergeModels` can average; `learn/dp-sgd.ts` | Nothing for it: no FedAvg, FedProx or client simulation | those |
| 19 | Treatments that change over time | M | IPW, AIPW, TMLE, DML, g-computation, DiD, synthetic control, RDD, IV, causal forest; direct and indirect effects in `fairness/causal.ts` | No marginal structural models, sequential g-formula or dynamic treatment regimes | `causal/estimation.ts` |
| 20 | Deep methods for tables and anomalies | S each | classical anomaly detectors, KAN, MLP | No FT-Transformer, TabNet, deep SVDD or autoencoder anomaly detector | `nn`, gap 10 |

## Probe

Two short scripts, `probe.mts` and `probe2.mts` beside this file.

| Tried | Result |
|---|---|
| CSV `age,city,y` through `parseCsv`, `table`, `tableToXy` | features `age=30, age=41, age=52, city=Bray, city=Cork` |
| `tfidfVectorize` output into `linearModel` | throws "ragged nested array: expected a number" |
| the same after `toDense` | fits |
| exports of `timeseries` with a `fit` | `bocpdDetector`, `nonlinearFilter`, `particleFilter` only |
| 512x512 float64 `matmul`, best of 3 | 94 ms, with the full test run going, so not a benchmark |

## Searches

All with `rg -i` over `src/lib`, tests and `index.ts` left out; then the exports or file heads of what matched. "0" means
no line matched. The agent index (`llms.txt`, `index/nn.md`) was read for the domain map.

| Gap | Patterns | Result |
|---|---|---|
| 1 | `csv, parseCsv, readCsv, dataframe, groupBy, innerJoin, leftJoin, pivot, valueCounts, fromRecords, fromCsv, tableFrom, inferTypes` | `parseCsv`, `table` only |
| 2 | `interface Forecaster, forecast(horizon, autoArima, autoEts, backtest, rollingForecast, lagFeatures, makeReduction, recursive strategy, seasonalNaive, croston, prophet, defineEstimator in timeseries/` | metrics and splitters only; 0 for auto ARIMA, Croston, Prophet |
| 3, 15 | `safetensors, onnx, gguf, huggingface, fromPretrained, loadWeights, model zoo, loadStateDict` | `loadTorchStateDict`; one mention of ONNX asking the user to supply the model (`metrics/audio.ts`) |
| 4 | `webgpu, wgsl, wasm, simd, postMessage, new Worker, worker_threads, SharedArrayBuffer, Atomics, data parallel, allreduce, float16, bfloat16` | no second backend; 0 for workers and distributed |
| 5 | `recommend, matrix factorisation, implicitAls, bpr, itemKnn, userKnn, EASE, SLIM, mostPopular, SASRec, BERT4Rec, GRU4Rec, leaveOneOut, splitByUser` | completion and layers only |
| 6 | `CsrMatrix, isCsr, sparse` in `learn, linear, svm, cluster, decomposition` | no learner accepts CSR |
| 7 | `partialFit, partial_fit, warmStart, initialParams, AsyncIterable, ReadableStream, for await, out-of-core` | naive Bayes, dictionary learning; 0 for the rest |
| 8 | `decodePng, decodeJpeg, decodeWav, RIFF, createImageBitmap, decodeAudioData` | 0 decoders |
| 9 | `batchGraphs, disjointUnion, globalAddPool, graphPool, DiffPool, readout, edge offset` | `GlobalPool` is image pooling |
| 10 | `autoencoder, class VAE, VQ, fitVae, negativeElbo, vectorQuantise` | losses only |
| 11 | `interval censor, left truncation, delayed entry, start-stop, counting process, entryTime, multi-state, recurrent event` | 0 in `survival/` |
| 12 | `N-BEATS, N-HiTS, DeepAR, temporal fusion, PatchTST, Informer, DLinear, TimesNet` | N-BEATS only |
| 13 | `YOLO, Faster R-CNN, DETR, RetinaNet, anchor box, object detection` | classical detectors and metrics only |
| 14 | `data validation, expectation suite, data quality, assertSchema, schema drift, population stability, experiment tracking, run registry, model card` | PSI and drift detectors only |
| 16 | `parseFormula, patsy, formula interface, mixed effects, GLMM, random intercept` | linear mixed model only |
| 17 | `continual learning, catastrophic forgetting, EWC, elastic weight, rehearsal, LwF, iCaRL, task-incremental` | 0 |
| 18 | `federated, FedAvg, FedProx, FedSGD, SCAFFOLD, secure aggregation, client update` | 0 |
| 19 | `marginal structural, g-formula, time-varying treatment, dynamic treatment regime, mediation` | g-computation, fairness path effects |
| 20 | `TabNet, FT-Transformer, TabPFN, deep SVDD, autoencoder anomaly` | 0 |

## Looked for and found, so do not list these as missing

LoRA, diffusion and flow matching, normalising flows, GANs, distillation, pruning, GPTQ and AWQ, speculative decoding,
beam search, KV cache, Mamba, mixture-of-experts routing, DPO and GRPO, compiled gradients, gradient accumulation and
checkpointing, conformal prediction, calibration, active learning, weak supervision, DP-SGD, knowledge-graph embeddings,
offline RL, multi-agent RL, causal discovery, Fine-Gray, SARIMAX, change points, SORT and optical flow, CTC, `.npy`.

## Limits

- Absence is judged by name. Something under a name not listed above could be missed.
- Only the engine was searched in depth, not `omai-render` or `omai-meta`.
- No test suite was run. `docs/completeness` was not used.
- "How much a user would miss it" is a judgement, not a measurement.
