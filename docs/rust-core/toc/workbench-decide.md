# TOC: workbench, surface, and the decide, reason and perception groups of methods

Written 2026-11-14 by the workbench-decide agent. Source: the 577 TypeScript files of 20 domains
(metrics, losses, tune, fairness, explain, causal, data, datasets, rl, agents, environments, worlds,
games, search, problems, logic, symbolic, text, vision, graphics). Every file is mapped once in
`map/<domain>.tsv`; `map/_xref-learn.tsv` lists 25 `learn` files that these crates own. Nothing here
is built. **Every crate in this file is provisional**: the first branch of the port is the core only
(tensors, numerics, autodiff, distributions, linear algebra, a functional network layer, basic
optimisers); the tiers below it come later and may change.

How to read it:
- Paths: `tier/group/crate/module`. A crate root is written once per block, children are indented.
  `src/` is left out.
- `[N ts files]` counts TypeScript files of the twenty domains that map to the module (pieces of a
  split count in each module they land in). `[K learn files]` or `+K learn` counts cross-referenced
  learn files. `NEW` means no TypeScript behind it.
- In the map files `-` means no Rust module (action `drop` or `host-side`; the reason is in the note
  column).
- `layer: LOW` marks the crates that methods and infer depend on although they sit in workbench
  (Notes a1).

Shared vocabulary used by every crate below (owner correction, 2026-11-14):
- No master engine. Search, planning, RL, tuning, validation, constraint solving, rendering are
  separate engines with their own interfaces. They share the Stepper lifecycle, status, and building
  blocks, nothing more. A fit, a trial or a fold is anything that implements that lifecycle.
- An observer is a value passed into an engine: read-only hooks `on_init`, `on_step` (typed state
  view), typed events for intermediates, `on_done`. Cadence ("every 10 steps") is a wrapper on the
  observer. The default observer keeps the final state. Streaming observers push events to the host.
  No string channels: `events:` lines name typed events.
- Controllers (early stopping, pruners, patience) can stop or steer and are separate from observers.
- Tests are property tests and in-process comparison with external references (NumPy, SciPy, scikit-
  learn, gymnasium-style environments, OpenSpiel and others) and with the TypeScript library.
  `golden paths` are the workloads of `PLAN-core-design.md` 8.2 (numbers 1 to 12); numbers 13 and up
  are proposals of this file.

## Tier workbench/: evaluate, select and feed methods

### Group evaluate/

The model-selection and evaluation toolkit. Eleven crates, one capability each. A fit or a trial
is anything that implements the shared lifecycle (Stepper, observers, status); no single engine
is assumed. Rank: split, loss and metrics sit below methods (see Notes a1).

#### split

`workbench/evaluate/split`. Splitters: pure functions from a data shape and a key to folds. K-fold
family, groups, leave-out, time and space blocks, resampling and nested splits. A fold's key is
derived by name, so any fold can be rerun alone.
- depends on: base/foundation/{base, params}, numeric/array/tensor, numeric/random/rand, math/stats/stats
- replaces: TS learn/model-selection/{splitters, blocked-splitters, splitter-options} (3 learn files
  cross-referenced), the split half of data/rows
- laws: splitter_laws! NEW (folds partition the rows, test folds disjoint, same key same folds,
  strata proportions, group integrity, no temporal leakage)
- golden paths: 6 and 8 (folds and batches of runs are the unit of parallel work)
- layer: LOW, built before methods (metrics-style kernel; estimators use it for stacking and cross-
  fitting)
```
workbench/evaluate/split/
  splitter.rs  Splitter trait, Fold, complement, checks  [1 learn file]
  kfold.rs  K-fold, stratified, group, stratified-group, repeated  [1 learn file]
  shuffle.rs  Shuffle splits: plain, stratified, group  [1 learn file]
  holdout.rs  Hold-out and train/validation/test splits  [1 ts file +1 learn]
  leave_out.rs  Leave-one-out, leave-p-out, leave-groups-out, predefined  [1 learn file]
  temporal.rs  Time-series, sliding, expanding, blocked, purged (embargo)  [1 learn file]
  spatial.rs  Spatial block and cluster-block splits  [1 learn file]
  resample.rs  Bootstrap, subsample, jackknife as splitters with out-of-bag tests  NEW
  nested.rs  Nested splitter: inner folds keyed under each outer fold  NEW
  options.rs  The splitter option table  [1 learn file]
  pairs.rs  Index-pair interchange for hosts  [1 learn file]
```

#### loss

`workbench/evaluate/loss`. Losses used in training, grouped by what they train: supervised,
probabilistic, representation, structured, penalties. One generic scalar kernel over a `Real` trait
serves the AD form here and the metric twin (f64) in `metrics`.
- depends on: base/foundation/{base, params}, numeric/array/tensor, numeric/diff/ad, probability/dist/dist,
  math/information, math/optimise (sinkhorn)
- replaces: TS losses (18 files)
- laws: primitive_laws! on every loss (vjp and jvp against finite differences), loss_laws! NEW (zero
  at the optimum, symmetry and convexity where claimed, reduction and weight invariants)
- golden paths: 5 (MLP and CNN losses), 12 (CRF likelihood), 4 (ELBO)
- layer: LOW, built before methods (nn, agents, linear, embedding depend on it)
```
workbench/evaluate/loss/
  reduction.rs  Reduction (mean, sum, none) and weights  [1 ts file]
  vector_ops.rs  AD-safe normalise and pairwise distance  [1 ts file]
  supervised/  Losses on a prediction and a target
    regression.rs  Squared, absolute, Huber, log-cosh, pinball, expectile  [1 ts file]
    classification.rs  BCE, softmax cross-entropy, focal, label smoothing  [1 ts file]
    margin.rs  Hinge, squared hinge, exponential, modified Huber  [1 ts file]
    ranking.rs  Pairwise and listwise learning-to-rank losses  [1 ts file]
    segmentation.rs  Soft Dice, Tversky, focal and boundary overlap losses  [1 ts file]
  probabilistic/  Losses that compare distributions
    density.rs  Negative log-likelihood under any distribution  [1 ts file]
    divergence.rs  KL, JS, distillation, Sinkhorn, MMD  [1 ts file]
    generative.rs  GAN, WGAN-GP, VAE and diffusion objectives  [1 ts file]
  representation/  Losses that shape an embedding or a preference
    contrastive.rs  InfoNCE, NT-Xent, triplet, supervised contrastive  [1 ts file]
    invariance.rs  Invariant-risk and environment penalties  [1 ts file]
    preference.rs  Bradley-Terry reward loss, DPO and relatives  [1 ts file]
  structured/  Losses with their own structure
    sequence.rs  CTC and alignment-free sequence losses  [1 ts file]
    large_output.rs  Hierarchical, sampled and adaptive softmax  [1 ts file]
    physics.rs  Physics-informed residual losses (PINNs)  [1 ts file]
  penalty.rs  L1, L2, elastic net, group lasso, nuclear norm  [1 ts file]
  table.rs  Losses as option tables with knobs and properties  [1 ts file]
```

#### metrics

`workbench/evaluate/metrics`. Metrics by the sixteen evaluation categories (thirteen here, three in
metrics-media): classification, probabilistic, regression, deviance, agreement, forecasting,
distance, ranking, uplift, clustering, detection, segmentation, sequence labelling. Every metric
carries a spec (name, direction, range, inputs, category) and a result with its estimate and
breakdown.
- depends on: base/foundation/{base, contracts}, numeric/array/tensor, base/numerics/{special,
  geometry}, math/stats/stats, workbench/evaluate/loss
- replaces: TS metrics (29 of 33 files; audio, image-quality, text and _ter go to metrics-media)
- laws: metric_laws! NEW (value inside the declared range, direction, permutation and sample-weight
  invariance, label relabelling), compared in process with scikit-learn, scipy, torchmetrics,
  pycocotools and the TypeScript library
- golden paths: 9 (clustering indices on 1e5 rows)
- layer: LOW, built before methods (every estimator's score() calls it)
```
workbench/evaluate/metrics/
  metric.rs  The metric contract, specs, registry, weights  [2 ts files]
  labels.rs  Label and score inputs, sorted classes, grids  [2 ts files]
  classification/  Category 1: classification
    scores.rs  Precision, recall, F-scores, averaging, report  [1 ts file]
    summary.rs  MCC, kappa, balanced accuracy, likelihood ratios  [1 ts file]
    confusion.rs  Confusion tables, margins, rates, threshold tables  [1 ts file]
    curves.rs  ROC, DET and their areas; threshold kernels  [2 ts files]
    precision_recall.rs  PR curve, average precision, PR-gain  [1 ts file]
    operating_points.rs  Recall at precision, sensitivity at specificity  [1 ts file]
  probabilistic/  Category 2: probabilistic
    forecast.rs  Log loss, Brier and its decomposition, ECE  [1 ts file]
    scoring_rules.rs  Log score, CRPS, interval and energy scores  [1 ts file]
    generative.rs  FID, KID, inception score, precision/recall  [1 ts file]
  values/  Categories 3 to 6: numeric targets
    regression.rs  MSE, MAE, R2, explained variance, max error  [1 ts file]
    deviance.rs  Tweedie, Poisson, gamma deviance, pinball  [1 ts file]
    agreement.rs  Pearson, Spearman, Kendall, CCC, Bland-Altman  [1 ts file]
    forecasting.rs  MAPE, sMAPE, MASE, RMSSE, interval scores  [1 ts file]
    distance.rs  Minkowski, cosine, Mahalanobis, Procrustes  [1 ts file]
  ranking/  Categories 7 and 13: rankings and targeting
    ranking.rs  P@k, MAP, MRR, NDCG, ERR, rank-biased precision  [1 ts file]
    interleaving.rs  Team-draft and probabilistic interleaving  [1 ts file]
    uplift.rs  Qini, uplift curves, targeting value  [1 ts file]
    beyond_accuracy.rs  Coverage, diversity, novelty, exposure Gini  NEW
  structured/  Categories 8 to 11: structured outputs
    clustering.rs  Rand, ARI, MI family, V-measure, pair counts  [1 ts file]
    cluster_validity.rs  Silhouette, Calinski-Harabasz, Davies-Bouldin  [1 ts file]
    detection.rs  Box IoU family (owner), mAP, COCO matching  [1 ts file]
    segmentation.rs  Dice, IoU, Hausdorff, panoptic quality  [1 ts file]
    sequence_labelling.rs  Entity spans and F1 (BIO, BIOES, BILOU)  [1 ts file]
  uncertainty/  Intervals and comparisons of metrics
    intervals.rs  Intervals for any metric: bootstrap, analytic  [1 ts file]
    compare.rs  DeLong, McNemar, paired bootstrap  [1 ts file]
    streaming.rs  Metrics updated row by row, with intervals  NEW
```

#### metrics-media

`workbench/evaluate/metrics-media`. The three categories that need signal, image and language code:
audio and speech quality, image quality, text and generation metrics. A separate crate only because
it depends on methods; the contract is the one of `metrics`.
- depends on: workbench/evaluate/metrics, recipes/time/signal, methods/perception/{text, strings},
  base/numerics/{linalg, transform}, math/optimise (assignment)
- replaces: TS metrics/{audio, image-quality, text, _ter}
- laws: metric_laws! (same suite), compared in process with jiwer, sacrebleu, rouge-score, skimage,
  sewar, torchmetrics audio and the TypeScript library
- golden paths: 10 (STFT-based audio metrics on 1e6 samples)
- layer: HIGH (needs signal and text)
```
workbench/evaluate/metrics-media/
  audio.rs  SNR, SDR, SI-SDR, STOI, LSD, MCD, DNSMOS  [1 ts file]
  image.rs  MSE, PSNR, SSIM, MS-SSIM, VIF, UQI, LPIPS, spectral  [1 ts file]
  text/  Category 16: text and generation
    error_rates.rs  WER, CER, MER, word information measures  [1 ts file]
    overlap.rs  BLEU, chrF, TER, ROUGE, exact match, token F1  [2 ts files]
    model_based.rs  BERTScore, perplexity, distinct-n  [1 ts file]
```

#### score

`workbench/evaluate/score`. Scorers: a metric bound to a response (predict, probabilities, decision
scores) and a sign, looked up by scikit-learn name, plus multi-metric scoring that computes each
response once. Takes anything that can respond to data, not only estimators.
- depends on: base/foundation/{base, params}, workbench/evaluate/metrics, recipes/learn/estimator
- replaces: TS learn/scoring (cross-referenced; no file of the twenty domains)
- laws: scorer_laws! NEW (sign convention, response selection, multi-metric equals single metrics)
- golden paths: none of the 12 (cost is the metric; checked inside validate)
```
workbench/evaluate/score/
  scorer.rs  Scorer: name, response method, sign  [1 learn file]
  response.rs  predict, predict_proba, decision_function selection  [1 learn file]
  registry.rs  Scorers by scikit-learn name  [1 learn file]
  multi.rs  Multi-metric scoring, one response for many metrics  NEW
  custom.rs  Scorers from closures and plain functions  NEW
```

#### validate

`workbench/evaluate/validate`. Cross-validation for anything fitted on rows and scored on rows:
estimators, networks, agents, probabilistic programs and plain functions. A fit is anything that
implements the shared Stepper lifecycle; no single engine is assumed. Folds run as tasks on the
executor, ordered results, keys by name, every fit reports to an observer passed in.
- depends on: workbench/evaluate/{split, metrics, score}, base/foundation/{step, run},
  math/stats/stats, recipes/learn/estimator, methods/nn, engines/infer_shared/model
- replaces: TS learn/model-selection/{cross-validation, criteria, compare, adaptive, search
  (nested)}, tune/{estimators, objectives} adapters
- laws: estimator_laws! on the estimator adapter, cv_laws! NEW (1 thread and 16 threads give the
  same bits, a fold alone equals the fold inside a run, no leakage through the pipeline)
- golden paths: 6 (forest folds in parallel), 1 (GP cross-validation), 8 (the same batch-of-runs
  pattern)
- events (typed, to an observer): typed FoldObs (fold, fit time, score time, scores, child run id);
  CvObs for the whole run
```
workbench/evaluate/validate/
  learner.rs  Fit contract over the shared lifecycle, key, rows  NEW
  adapt/  Learner adapters
    estimator.rs  Estimators and pipelines  [1 ts file]
    network.rs  Networks trained with a trainer  [1 ts file]
    agent.rs  Agents trained in an environment  [1 ts file]
    program.rs  Probabilistic programs and their inference  [1 ts file]
    function.rs  Plain functions of rows and a key  NEW
  execute.rs  Folds as executor tasks: budget, cancellation, order  NEW
  results.rs  Cv results table, per fold and per metric  [1 learn file]
  cross_validate.rs  cross_validate, cross_val_score  [1 learn file]
  cross_val_predict.rs  Out-of-fold predictions  [1 learn file]
  curves.rs  Learning and validation curves, one-SE rule  [1 learn file]
  permutation.rs  Permutation test of a score  [1 learn file]
  nested.rs  Nested cross-validation  [1 learn file]
  bootstrap.rs  .632 bootstrap; NEW jackknife and delete-d  [1 learn file]
  criteria.rs  AIC, AICc, BIC, Mallows Cp, GCV, linear-smoother LOO  [1 learn file]
  compare.rs  Corrected t-test, 5x2 cv, Bayesian, Nemenyi  [1 learn file]
  adaptive.rs  Thresholdout, ladder, holdout reuse  [1 learn file]
```

#### tune

`workbench/evaluate/tune`. Hyperparameter and parameter search. Studies, trials, samplers, pruners
and multi-fidelity schedules over a `params` space; scikit-learn style search estimators on top. A
study has its own interface and is itself a Stepper, so ask and tell are native and trials run in
parallel by key. A trial is anything with the shared lifecycle (an estimator, a network trainer, an
agent, a program, a function). Pruners and early stopping are controllers, kept apart from
observers.
- depends on: workbench/evaluate/{validate, score}, base/foundation/{params, step, run},
  numeric/random/rand, math/optimise (steppers), recipes/learn/gp, engines/decide/search
- replaces: TS tune (16 files), learn/model-selection/{search, search-options} (cross-referenced;
  two GridSearchCV implementations become one)
- laws: algorithm_laws! per sampler (ask and tell are deterministic, resume equals an uninterrupted
  run), study_laws! NEW (a study re-run from its key and the same told results proposes the same
  trials, pruners never prune a best trial)
- golden paths: 1 (GP surrogate fit), 5 (network trials), 8 (batch of runs)
- events (typed, to an observer): typed TrialObs (params, intermediate values, state, cost);
  StudyObs (best so far, hypervolume)
- controllers: pruners, patience and threshold guards, successive-halving rules (they can stop or
  steer; observers cannot)
```
workbench/evaluate/tune/
  study/  Studies and trials
    study.rs  Study, Trial, state, directions, JSON  [1 ts file]
    run.rs  Running a study as a Stepper  [1 ts file]
    space_leaves.rs  Scalar leaves of a params space for samplers  [1 ts file]
  objective/  What a study optimises
    objective.rs  Objectives: function, multi-objective, context  [1 ts file]
    learner.rs  An objective from a Learner (hold-out or cv)  [1 ts file]
  sampler/  Samplers propose the next configuration
    grid.rs  Grid search in scikit-learn order  [1 ts file]
    random.rs  Random search  [1 ts file]
    quasi.rs  Sobol, Halton, Latin hypercube  [1 ts file]
    stepper.rs  CMA-ES, Nelder-Mead, evolutionary samplers  [1 ts file]
    bayes/  Gaussian-process Bayesian optimisation
      acquisition.rs  EI, PI, UCB, log forms, acquisition search  [1 ts file]
      gp.rs  GP sampler  [1 ts file]
      surrogate.rs  ARD Matern surrogate over recipes/learn/gp  [1 ts file]
    tpe/  Tree-structured Parzen estimator
      tpe.rs  TPE sampler, trial split, hypervolume subset  [1 ts file]
      parzen.rs  Parzen estimators, truncated normal kernels  [1 ts file]
  pruner/  Controllers that stop trials early (not observers)
    percentile.rs  Median and percentile pruners  [1 ts file]
    guard.rs  Threshold and patience pruners, no-op  [1 ts file]
    halving.rs  Successive-halving and Hyperband pruners  [1 ts file]
  schedule/  Multi-fidelity budgets as data
    halving.rs  Synchronous successive halving, plans  [1 ts file]
    hyperband.rs  Hyperband brackets  [1 ts file]
    asha.rs  Asynchronous successive halving  [1 ts file]
    pbt.rs  Population-based training  NEW
    bohb.rs  Hyperband with TPE proposals  NEW
  search/  scikit-learn style search estimators
    estimator.rs  SearchEstimator, FittedSearch, cv_results  [1 ts file +1 learn]
    grid.rs  parameter_grid, grid search  [1 ts file +2 learn]
    random.rs  parameter_sampler, randomised search  [1 ts file +1 learn]
    halving.rs  Halving grid and halving random search  [1 ts file]
  analysis/  Data behind study visualisations (drawing is host-side)
    history.rs  Trials table, history, intermediate values  [1 ts file]
    slices.rs  Parallel coordinates, slices, contours  [1 ts file]
    pareto.rs  Pareto front, hypervolume history  [1 ts file]
    importance.rs  Correlation, permutation, fANOVA, PED-ANOVA  [1 ts file]
```

#### calibrate

`workbench/evaluate/calibrate`. Making predictions usable: calibrators fitted on held-out scores,
threshold selection, cost-sensitive decisions, conformal intervals and sets. Calibration as a
measure lives in metrics; this crate fits and applies.
- depends on: workbench/evaluate/{metrics, validate, split}, core/params,
  math/stats/stats, recipes/learn/estimator
- replaces: TS metrics/foundations (decision half), learn/{calibration, conformal, conformal-
  options} and learn/model-selection/threshold (cross-referenced)
- laws: calibrator_laws! NEW (monotone maps stay monotone, calibrated output stays in [0,1],
  coverage holds on exchangeable data), estimator_laws! (calibrators are transformers)
- golden paths: none of the 12 (proposed: split conformal on 1e5 rows)
```
workbench/evaluate/calibrate/
  decision.rs  Expected cost and utility, Bayes decision, cost threshold  [1 ts file]
  calibrator.rs  Calibrator trait, fitted on held-out scores  [1 learn file]
  parametric.rs  Platt, temperature, beta, Dirichlet  [1 learn file]
  isotonic.rs  Isotonic and binned calibration  [1 learn file]
  threshold/  Decision thresholds
    fixed.rs  Fixed-threshold classifier  [1 learn file]
    tuned.rs  Threshold tuned by cross-validation  [1 learn file]
    cost.rs  Threshold from a cost matrix  NEW
  conformal/  Distribution-free coverage
    intervals.rs  Split, CQR, jackknife+, cross conformal  [1 learn file]
    sets.rs  Label sets, Mondrian, RAPS  [1 learn file]
    adaptive.rs  Adaptive conformal under shift  [2 learn files]
```

#### fairness

`workbench/evaluate/fairness`. Measuring and mitigating unfairness. Group, individual,
intersectional, regression and ranking measures; uncertainty and dynamics of those measures;
mitigation before, during and after training. Bootstrap and permutation loops come from stats.
- depends on: workbench/evaluate/{metrics, calibrate}, math/stats/stats, math/optimise,
  recipes/learn/estimator, engines/infer_shared/model (counterfactual fairness)
- replaces: TS fairness (15 files)
- laws: metric_laws! on every measure, fair_laws! NEW (a perfectly fair predictor scores zero gap,
  group relabelling invariance, mitigators reduce their own constraint violation on planted data)
- golden paths: none of the 12 (proposed: a reduction run over 1e5 rows)
- events (typed, to an observer): typed ReductionObs (iteration, violation, weights) for the
  exponentiated-gradient and grid reductions
```
workbench/evaluate/fairness/
  measure/  Fairness measures
    group.rs  Group rates, gaps, ratios, MetricFrame  [1 ts file]
    intersectional.rs  Subgroup rates over attribute combinations  [1 ts file]
    individual.rs  Similar people treated similarly  [1 ts file]
    regression.rs  Bounded group loss, parity for scores  [1 ts file]
    ranking.rs  Exposure and disparate treatment in rankings  [1 ts file]
    data_bias.rs  Representation and base-rate bias in data  [1 ts file]
  analyse/  What the measures mean
    inference.rs  Intervals and permutation tests of gaps  [1 ts file]
    dynamics.rs  Delayed impact and outcome curves over time  [1 ts file]
    causal.rs  Counterfactual fairness on a causal program  [1 ts file]
    frontier.rs  Accuracy-fairness Pareto frontier, selection  [1 ts file]
  mitigate/  Mitigation
    preprocess.rs  Reweighing, disparate-impact repair  [1 ts file]
    reductions.rs  Exponentiated-gradient and grid reductions  [2 ts files]
    classifiers.rs  Prejudice remover, adversarial debiasing, GerryFair  [1 ts file]
    postprocess.rs  Threshold optimiser, calibrated equalised odds, reject option  [1 ts file]
```

#### explain

`workbench/evaluate/explain`. Explanations of fitted models and data: attributions (gradient,
perturbation, Shapley), surrogates, example and counterfactual explanations, global inspection,
concepts and probes, transformer interpretability, and tests of the explanations themselves.
- depends on: workbench/evaluate/{metrics, validate}, methods/learn/{estimator, trees}, methods/nn,
  recipes/decide/game, numeric/diff/ad, math/stats/stats
- replaces: TS explain (25 files)
- laws: explain_laws! NEW (efficiency of Shapley values, completeness of integrated gradients,
  sparse autoencoder reconstruction, planted circuit recovered, deletion curves monotone on a
  planted model)
- golden paths: 5 (gradient attributions on a small network), 6 (permutation importance on a forest)
- events (typed, to an observer): typed AttributionObs for the iterative explainers (anchors, data
  Shapley, permutation importance)
```
workbench/evaluate/explain/
  attribute/  Attribution to inputs, layers and training rows
    gradients.rs  Saliency, integrated gradients, SmoothGrad  [1 ts file]
    perturbation.rs  Ablation, occlusion, screening  [1 ts file]
    shapley.rs  Shapley and interaction values, value functions  [1 ts file]
    permutation_estimates.rs  Shared running mean and error of permutation estimators  [1 ts file]
    internal.rs  Layer and neuron attributions  [1 ts file]
    valuation.rs  Data Shapley, influence, TracIn, KNN-Shapley  [1 ts file]
    outputs.rs  Target output of many rows, baselines  [1 ts file]
    modalities.rs  Feature masks for tokens, superpixels, windows  [1 ts file]
  surrogate/  Interpretable stand-ins
    local.rs  LIME and masked LIME  [1 ts file]
    anchors.rs  Anchors by bandit search  [1 ts file]
    global.rs  Global surrogate trees, fidelity  [1 ts file]
    rules.rs  Rules from trees, RuleFit  [1 ts file]
    glassbox.rs  Explainable boosting machine  [1 ts file]
  example/  Explaining by example and by change
    examples.rs  Prototypes, criticisms, nearest examples  [1 ts file]
    counterfactual.rs  Counterfactuals and recourse  [2 ts files]
  global/  Global inspection of a fitted model
    importance.rs  Permutation, conditional, drop-column importance  [1 ts file]
    effects.rs  Partial dependence, ICE, ALE, H-statistic, ANOVA  [1 ts file]
  concept/  Concepts and probes
    tcav.rs  Concept activation vectors  [1 ts file]
    probing.rs  Probing classifiers with control tasks  [1 ts file]
  mechanistic/  Transformer interpretability
    residual.rs  Residual-stream view of a language model  [1 ts file]
    lens.rs  Logit lens  [1 ts file]
    patching.rs  Activation patching, circuits  [1 ts file]
    sae.rs  Sparse autoencoders on activations  [1 ts file]
    visualise.rs  Feature visualisation by activation maximisation  [1 ts file]
    planted.rs  Hand-built transformer with a known circuit (test support)  [1 ts file]
  quality/  Testing explanations
    evaluation.rs  Faithfulness, robustness, localisation, complexity  [1 ts file]
    sanity.rs  Randomisation and sanity checks  [1 ts file]
```

#### causal

`workbench/evaluate/causal`. Causal effect estimation from data with a binary treatment: adjustment,
weighting, matching, balancing, panel designs, discontinuity, instruments, heterogeneous effects,
sensitivity. The skeleton puts it here; these are estimators, see Notes d3.
- depends on: workbench/evaluate/{validate, split}, methods/learn/{estimator, trees, linear},
  infer/graphical/{pgm, causal}, math/optimise, math/stats/stats
- replaces: TS causal (15 files)
- laws: estimator_laws! on the CATE learners, causal_laws! NEW (recovers the planted effect of
  datasets/causal within its interval, cross-fit estimates invariant to fold order, placebo tests
  give zero)
- golden paths: none of the 12 (proposed: AIPW with forest nuisances on 1e5 rows)
```
workbench/evaluate/causal/
  data.rs  CausalData: covariates, treatment, outcome  [1 ts file]
  nuisance.rs  Propensity and outcome models, cross-fitting  [2 ts files]
  estimate/  Average effects
    effects.rs  Adjustment, IPW, AIPW, doubly robust, bootstrap  [1 ts file]
    matching.rs  Nearest-neighbour and propensity matching  [1 ts file]
    balancing.rs  Entropy balancing  [1 ts file]
    graph.rs  Effects given a causal graph  [1 ts file]
  design/  Quasi-experimental designs
    panel.rs  Difference in differences, TWFE, staggered  [1 ts file]
    discontinuity.rs  Sharp and fuzzy regression discontinuity  [1 ts file]
    instrumental.rs  k-class IV, 2SLS, LIML  [1 ts file]
  heterogeneous/  Conditional effects
    meta_learners.rs  S, T, X, R, DR learners  [1 ts file]
    forest.rs  Causal and generalised random forests  [1 ts file]
    uplift_tree.rs  Uplift trees  [1 ts file]
  sensitivity.rs  Omitted-variable bias, E-values, bounds  [1 ts file]
```

### Group data/

Datasets are core. Every generator carries its truth, so any model can be shown the same way.
Five crates: typed data, the dataset machinery, the generator families, real data, preparation.

#### schema

`workbench/data/schema`. The typed data of every task: tabular, time series, events, ranking,
comparisons, trajectories, images, corpora, sequences, graphs. Constructors, validation, row and
column operations, conversions to tensors, and the truth records (generating program, densities,
posteriors, effects).
- depends on: base/foundation/{base, contracts, params}, numeric/array/tensor, numeric/random/rand
- replaces: TS data/{schema, tensors, truth, _columns, rows} (the split half)
- laws: schema_laws! NEW (constructors reject NaN labels and ragged rows, rows operations keep every
  per-row field together, round trip to tensors and Arrow is exact)
- golden paths: none of the 12 (feeds 1 to 9)
- layer: LOW, built before infer (probprog truth and nn training read it)
```
workbench/data/schema/
  kinds/  Record-like task schemas
    common.rs  Kind, metadata, provenance, recipe stamp  [1 ts file]
    tabular.rs  Regression, classification, multilabel, multioutput  [1 ts file]
    timeseries.rs  Multichannel series, times, annotations  [1 ts file]
    events.rs  Point-process events over a window  [1 ts file]
    ranking.rs  Interactions and learning-to-rank data  [1 ts file]
    comparisons.rs  Games, matches, judged comparisons  [1 ts file]
    trajectories.rs  Logged transitions for offline RL and bandits  [1 ts file]
  media/  Structured task schemas
    image.rs  Images, boxes, masks  [1 ts file]
    corpus.rs  Corpora, tokens, vocabularies, tagged sequences  [1 ts file]
    sequence.rs  Sequence-to-sequence tasks with masks  [1 ts file]
    graph.rs  Graphs, node and graph labels, splits  [1 ts file]
  coerce.rs  Concrete tensors of a dtype, checked  [1 ts file]
  columns.rs  Row operations on tensors, arrays, table columns  [1 ts file]
  rows.rs  Take, shuffle, stratify rows of any dataset kind  [1 ts file]
  construct.rs  Datasets from arrays and tensors; table builder  [1 ts file]
  truth.rs  Truth records: program, densities, posterior, effects  [1 ts file]
  interop.rs  Arrow, NumPy, DLPack, typed-array views  NEW
  describe.rs  describe() into contracts records  NEW
```

#### dataset

`workbench/data/dataset`. What a generator is (typed knobs from a params space, a key, data plus
truth), recipes that remake a dataset exactly, the tagged registry machinery, modifiers that plant a
problem and keep the truth exact, and loaders: archives, minibatches by key, samplers, streams.
- depends on: workbench/data/schema, base/foundation/{base, params, step}, numeric/array/tensor,
  numeric/random/rand
- replaces: TS data/{generator, recipes, loader, archives, batching, samplers, streams, modifiers},
  datasets/registry
- laws: generator_laws! NEW (same key and knobs give the same bytes, truth is exact on planted
  problems, modifiers compose in any order that commutes), batching laws (every row once per epoch,
  epoch order a pure function of key and epoch)
- golden paths: none of the 12 (batching feeds 5)
- events (typed, to an observer): typed StreamObs (step, drift point) for streams
- layer: LOW for generator, batching and samplers (nn training); the rest HIGH
```
workbench/data/dataset/
  generator.rs  The generator contract: knobs, key, data, truth  [1 ts file]
  recipe.rs  Generator, knobs, modifiers, seed as plain data  [1 ts file]
  registry.rs  Tagged registry machinery and queries  [1 ts file]
  stream.rs  Streams with planted drift  [1 ts file]
  loader/  Getting data in
    load.rs  Load by reference: embedded or pinned remote  [1 ts file]
    archive.rs  gzip, tar, zip  [1 ts file]
    delimited.rs  RFC 4180 CSV with quoted fields  [1 ts file]
    npy.rs  NumPy .npy arrays  [1 ts file]
    batch.rs  Minibatches, reshuffled per epoch from keys  [1 ts file]
    sampler.rs  Epoch orders as pure functions of the epoch  [1 ts file]
  modify/  Modifiers that keep the truth exact
    shared.rs  Shared helpers of the modifiers  [1 ts file]
    features.rs  Missingness (MCAR, MAR, MNAR), outliers, correlation  [1 ts file]
    images.rs  Crops, flips, cutout, mixup, cutmix  [1 ts file]
    labels.rs  Label noise, prevalence, label shift  [1 ts file]
    leaks.rs  Planted leaks and duplicates  [1 ts file]
    shift.rs  Covariate shift, concept drift, domain shift  [1 ts file]
```

#### generate

`workbench/data/generate`. The generator families, by kind of data, each with its truth: class
posteriors, regression functions, latent factors, planted structures, known effects. Replaces one
folder per application with eight folders by modality and capability. The catalogue assembles the
registry from here and from `real`.
- depends on: workbench/data/{dataset, real}, probability/dist/dist, base/numerics/{linalg, geometry},
  numeric/random/rand, recipes/time/stochastic (point processes), recipes/perception/graphics (image
  scenes)
- replaces: TS datasets (the 55 generator files)
- laws: generator_laws! (shared with dataset), truth_laws! NEW (the stated truth agrees with the
  data: Bayes error against a large sample, density integrates to one, planted structure recovered
  by an exact method)
- golden paths: none of the 12 (supplies the inputs of 1, 2, 6, 7, 9; proposed: generating 1e6 rows
  is itself timed)
```
workbench/data/generate/
  common.rs  Draws, noise, column access, metadata stamps  [1 ts file]
  catalogue.rs  The registry of every generator and real dataset  [1 ts file]
  collections.rs  Themed collections as tag queries for pickers  [1 ts file]
  tabular/  Feature matrices with targets
    classification.rs  Blobs, moons, circles, mixtures, Bayes error  [2 ts files]
    make_classification.rs  scikit-learn make_classification family  [1 ts file]
    regression.rs  Friedman problems, make_regression, sparse truth  [1 ts file]
    curves.rs  1-D and additive curves with known functions  [1 ts file]
    glm.rs  Counts and positive skewed targets, log link  [1 ts file]
    clustering.rs  Rings, anisotropic blobs, planted clusters  [1 ts file]
    rule_lists.rs  Labels from a planted rule list  [1 ts file]
  latent/  Data whose hidden structure is the truth
    factors.rs  ICA sources, shared latents, factor models  [1 ts file]
    manifolds.rs  Swiss roll, S-curve, sphere, intrinsic coordinates  [1 ts file]
    matrices.rs  Low-rank, sparse-coded, structured matrices  [1 ts file]
    covariance.rs  Gaussian data with known covariance or precision  [2 ts files]
    embeddings.rs  Planted analogies, clusters, knowledge graphs  [1 ts file]
    pgm.rs  Item-response and Potts samples with truth  [1 ts file]
    densities.rs  2-D target densities with log density and sampler  [1 ts file]
  signal/  Series, audio, events
    timeseries.rs  ARMA, seasonal, trend, uneven times  [1 ts file]
    changepoints.rs  Known regime changes  [1 ts file]
    shapelets.rs  Planted patterns: pulses in noise, shapelet classes  [2 ts files]
    audio.rs  Vowel-like utterances with formants  [1 ts file]
    hidden_markov.rs  Sequences from a hidden chain, states as labels  [1 ts file]
    events.rs  Poisson, Hawkes, inhomogeneous, marks, known intensity  [1 ts file]
  discrete/  Tokens, sequences, graphs
    corpus.rs  LDA and naive-Bayes corpora, drifting topics  [1 ts file]
    sequence_tasks.rs  Copy, sort, Dyck, addition, associative recall  [1 ts file]
    graphs.rs  Stochastic block models, graph classification  [1 ts file]
    molecules.rs  SMILES reader to atom graphs  [1 ts file]
  image/  Rendered images
    shapes.rs  Shapes, glyphs, bars and stripes, geometric scenes  [1 ts file]
    multiview.rs  Multi-view scenes for novel-view synthesis  [1 ts file]
    captions.rs  Scenes with captions and questions  [1 ts file]
  function/  Functions with known answers
    fields.rs  Neural-field signals, truth as a function  [1 ts file]
    operators.rs  Input and output function pairs, exact solutions  [1 ts file]
    objectives.rs  Optimisation test functions, minimisers  [1 ts file]
  decision/  Interactions, experiments, effects
    trajectories.rs  Logged bandit data, episodes, known policy  [1 ts file]
    experiments.rs  A/B tests with known effects  [1 ts file]
    comparisons.rs  Games from latent skills  [1 ts file]
    ranking.rs  Ratings, click logs and sessions, learning to rank  [2 ts files]
    transactions.rs  Market baskets with planted patterns  [1 ts file]
    causal.rs  Random SCMs, observational data, treatment effects  [1 ts file]
  audit/  Data made to test evaluation
    fairness.rs  Credit decisions with controllable bias  [1 ts file]
    predictions.rs  Predictions with chosen miscalibration  [1 ts file]
    weak_labels.rs  Labelling functions, crowd workers  [1 ts file]
    outliers.rs  Contaminated data with known outliers  [1 ts file]
```

#### real

`workbench/data/real`. Real datasets with provenance: UCI tables, scikit-learn and R classics, time
series, texts, graphs, font and icon outlines, pinned remote assets. A separate crate because the
embedded bytes dominate its size; nobody else should pay for them.
- depends on: workbench/data/dataset, recipes/perception/graphics (outline flattening),
  core/base
- replaces: TS datasets real-data loaders and the 56 data modules under datasets/_data,
  datasets/outlines
- laws: provenance_laws! NEW (every asset hash matches the manifest, licence and citation present,
  loader returns the documented shape and missing values as NaN)
- golden paths: none of the 12 (supplies the inputs of 6, 7)
```
workbench/data/real/
  provenance.rs  Titles, sizes, citations, sources, builders  [1 ts file]
  uci.rs  Registry entries of the UCI datasets  [1 ts file]
  classification.rs  iris, wine, digits, penguins, UCI numeric sets  [2 ts files]
  regression.rs  diabetes, mtcars, Anscombe, UCI regression sets  [2 ts files]
  tables.rs  Mixed-type tables, categorical, explicit NaN  [1 ts file]
  timeseries.rs  AirPassengers, Nile, coal, sunspots  [1 ts file]
  text.rs  Hyphenation words and patterns, public-domain texts  [2 ts files]
  graphs.rs  Karate club, Les Miserables, NetworkX graphs  [1 ts file]
  assets.rs  include_bytes! of the compressed data files  [55 ts files]
  outlines/  Closed outlines to draw with
    icons.rs  Icons, simple pictures, classic closed curves  [1 ts file]
    fonts.rs  66 font instances in dense correspondence  [2 ts files]
```

#### prepare

`workbench/data/prepare`. Preprocessing as transformers: scalers, encoders, imputers, feature
expansions, group and window aggregates, and resamplers for imbalance. Each is a fit and transform
pair that runs inside every fold of a validation (the Pipeline is in recipes/learn/estimator).
- depends on: workbench/data/schema, recipes/learn/estimator, base/numerics/{linalg, interp},
  math/stats/stats, numeric/random/rand
- replaces: TS learn/preprocessing (10 learn files, cross-referenced; no file of the twenty domains)
- laws: transformer_laws! NEW (fit then transform equals fit_transform, inverse transform round
  trips, fitting inside a fold never sees the test rows), estimator_laws!
- golden paths: none of the 12 (proposed: scaling and imputing 1e6 rows)
```
workbench/data/prepare/
  scale.rs  Standard, min-max, max-abs, robust, normalisers, power  [1 learn file]
  encode.rs  One-hot, ordinal, target and label encoders  [1 learn file]
  impute.rs  Simple, kNN, iterative imputers, indicators  [1 learn file]
  expand.rs  Polynomial, spline, binning, discretisers  [1 learn file]
  aggregate.rs  Group and window aggregate features  [1 learn file]
  resample/  Class imbalance
    common.rs  Class assembly, neighbours, interpolation  [1 learn file]
    over.rs  SMOTE family, ADASYN, random over-sampling  [2 learn files]
    under.rs  ENN, Tomek, NearMiss, condensed  [1 learn file]
    combined.rs  SMOTE with cleaning  [1 learn file]
```

## Tier surface/: the table of everything and the host shims

### Tier surface/

New. No TypeScript source maps here. Short tree.

#### registry

`surface/registry`. The table of everything exported, with its knob metadata, tags and category.
Built from the typed observables and params tables of every crate, not written by hand. Hosts and
the docs read it.
- depends on: base/foundation/{base, params, contracts}, every crate with a registry (datasets,
  environments, problems, scorers, samplers)
- replaces: NEW (the TS `make agent-index`, api-surface.txt, and the three domain registries that
  share base::Registry)
- laws: registry_laws! NEW (every public item has an entry, knob metadata round trips to a params
  space, ownership.toml has no duplicate owner)
- golden paths: none
```
surface/registry/
  table.rs  One table of exports with kind and category  NEW
  knobs.rs  Knob metadata derived from option structs  NEW
  tags.rs  Aggregates the tagged registries by tag query  NEW
  ownership.rs  ownership.toml and the check-ownership task  NEW
  index.rs  Agent index and docs generated from item docs  NEW
```

#### bindings

`surface/bindings`. Thin shims, generated. Python (pyo3) and WebAssembly (wasm-bindgen) marshal
arrays and config structs and nothing else; typed observation handles and enums are generated into
TypeScript and Python. No numerics, no loops over data.
- depends on: surface/registry, base/foundation/{contracts, run}
- replaces: NEW (hand-written TS marshalling in apps)
- laws: binding_laws! NEW (the same run through each host gives the same bytes as native)
- golden paths: none (checks 1 to 12 once through Python and WebAssembly)
```
surface/bindings/
  api.rs  The single api crate bindings depend on  NEW
  python.rs  pyo3 module, GIL released during runs  NEW
  wasm.rs  wasm-bindgen module, worker entry  NEW
  typescript.rs  Generated types, handles, enums  NEW
  schema_gen.rs  Observation schema to host types  NEW
```

## Tier methods/ (groups decide, reason, perception)

### Group decide/

Acting and choosing: environments and worlds, search, planning, games, bandits, reinforcement
learning, problem instances. Ten crates by capability. Search, planning and RL are separate
engines with their own interfaces; they share the Stepper lifecycle, observers and status, and
nothing generic above that. The old folders rl, agents, environments, worlds, games, search,
problems are inputs only.

#### env

`recipes/decide/env`. The environment contract (reset and step as pure functions of a key and state,
spaces, oracles, a scene record to render), wrappers, vectorised and multi-agent forms, the gym-
style front door and the tagged registry. Vectorised environments run on the executor with a key per
copy.
- depends on: base/foundation/{base, params, step, contracts}, numeric/random/rand
- replaces: TS rl/{env, gym, vector, wrappers, observation-wrappers, multi-agent},
  environments/registry
- laws: env_laws! NEW (same key same episode, observations lie in the space, an episode re-runs from
  its key and actions, vectorised equals sequential, wrappers keep the spaces they claim)
- golden paths: none of the 12 (proposed 13: 1e6 steps of vectorised CartPole)
- events (typed, to an observer): typed StepObs (observation, reward, done, info)
```
recipes/decide/env/
  env.rs  Env trait, spaces, spec, oracle, render record  [1 ts file]
  gym.rs  Stateful gym-style API for hosts, make  [1 ts file]
  vector.rs  Vectorised environments, keys per copy, auto reset  [1 ts file]
  wrappers/  Environment wrappers
    episode.rs  Time limits, statistics, reward normalisation  [1 ts file]
    observation.rs  Normalise, frame stack, flatten, one-hot  [1 ts file]
  multi.rs  Parallel and turn-based (AEC) multi-agent APIs  [1 ts file]
  registry.rs  Tagged environment registry built from spaces  [1 ts file]
```

#### env-suite

`recipes/decide/env-suite`. The environment definitions: classic and continuous control with
analytic dynamics written once over a `Real` scalar (so the model for planners is the same code at
the AD type), discrete toy and grid tasks, board games as turn-based environments, MinAtar,
procedural levels, matrix games.
- depends on: methods/decide/{env, world, game}, numeric/calculus/ode, numeric/diff/ad, numeric/random/rand
- replaces: TS environments (15 of 17 files; bandits go to bandit, registry to env)
- laws: env_laws!, mechanics laws NEW (frictionless energy conserved, analytic Jacobian equals AD),
  compared step for step in process with gymnasium-style environments
- golden paths: none of the 12 (13 proposed above)
```
recipes/decide/env-suite/
  control/  Continuous control
    mechanics.rs  Equations of motion over a scalar algebra  [1 ts file]
    classic.rs  CartPole, MountainCar, Pendulum, Acrobot  [1 ts file]
    continuous.rs  Point mass, reacher, quadrotor, double integrator  [1 ts file]
    models.rs  Differentiable models, the same code at the AD type  [1 ts file]
  discrete/  Small discrete tasks
    toy_text.rs  Blackjack, Taxi, exploration toy tasks  [1 ts file]
    gridworld.rs  FrozenLake, CliffWalking, four rooms  [1 ts file]
    changing_maze.rs  Blocking and shortcut mazes (Dyna-Q+)  [1 ts file]
    goal.rs  Goal reaching for hindsight replay  [1 ts file]
    prediction.rs  Random walk and prediction test beds with truth  [1 ts file]
  board/  Turn-based games as environments
    two_player.rs  Seats, turn-based wrapper from rules, planes  [1 ts file]
    games.rs  Tic-tac-toe, Connect Four, Nim  [1 ts file]
    go.rs  Go on small boards, Tromp-Taylor  [1 ts file]
  multi_agent.rs  Matrix games as parallel environments  [1 ts file]
  arcade.rs  MinAtar: five miniature Atari games  [1 ts file]
  procedural.rs  Procgen-style levels, generalisation splits  [1 ts file]
```

#### world

`recipes/decide/world`. Grid, hexagonal and graph worlds as data: cells, walls, terrains, items,
ASCII maps; rules that turn a world into a task; maze and level generators as step machines;
analysis of the cell graph; continuous motion with collision; transition tables for planners.
- depends on: base/foundation/{base, step, contracts}, structures/graph/structure, numeric/geometry/geometry,
  numeric/random/rand
- replaces: TS worlds (14 files)
- laws: world_laws! NEW (perfect mazes are connected with n-1 passages, distance fields equal
  breadth-first search, ASCII round trip, generators are Steppers whose resume equals a full run)
- golden paths: none of the 12
- events (typed, to an observer): typed CarveObs (cell, wall removed) for the generators
```
recipes/decide/world/
  world.rs  World: cells, walls, terrains, items, topologies  [1 ts file]
  topology.rs  Square, hexagonal (odd-r) and graph coordinates  [1 ts file]
  ascii.rs  ASCII maps in cell and thin-wall forms  [1 ts file]
  rules.rs  Agent states, actions, reward, cost, termination rules  [1 ts file]
  textbook.rs  FrozenLake, CliffWalking, Taxi, AIMA 4x3 as worlds  [1 ts file]
  analysis.rs  Reachability, distance fields, dead ends, choke points  [1 ts file]
  paths.rs  Greedy paths on a value, paths of a policy  [1 ts file]
  models.rs  Full stochastic model tables P[s][a]  [1 ts file]
  describe.rs  Cell graph and top-down scene as contracts records  [1 ts file]
  generate/  Generators as step machines
    mazes.rs  Backtracker, Prim, Kruskal, Wilson; carving steppers  [2 ts files]
    levels.rs  BSP dungeons, cellular caves  [1 ts file]
  continuous/  Motion in continuous worlds
    motion.rs  Disc agents, swept collision, wall-segment index  [2 ts files]
```

#### game

`recipes/decide/game`. Game theory: normal-form and extensive-form games, their solvers, learning
dynamics, cooperative games, mechanisms. One `GameRules` contract replaces three (the search Game,
the extensive-form ExtensiveGame, the environment TwoPlayerRules); Kuhn and Leduc poker exist once.
- depends on: base/foundation/{base, step}, numeric/array/tensor, math/optimise (LP, assignment),
  structures/graph/structure, numeric/random/rand
- replaces: TS games (23 files), the Game contract of search/adversarial and the two poker games of
  environments/games
- laws: game_laws! NEW (CFR average exploitability falls, equilibria satisfy no-deviation within
  tolerance, support enumeration, Lemke-Howson and LP agree on zero-sum games, Shapley efficiency),
  compared in process with OpenSpiel and nashpy
- golden paths: none of the 12 (proposed 14: CFR on Leduc, 1e4 iterations)
- events (typed, to an observer): typed CfrObs (iteration, exploitability, regret norm)
```
recipes/decide/game/
  rules.rs  GameRules: players, state, moves, chance, utilities  NEW
  normal_form/  Simultaneous-move games
    game.rs  Payoff tensors, profiles, best responses, NashConv  [2 ts files]
    classic.rs  The textbook games  [1 ts file]
    dominance.rs  Dominated strategies, iterated elimination  [1 ts file]
    enumeration.rs  Support and vertex enumeration  [1 ts file]
    lemke_howson.rs  Complementary pivoting  [1 ts file]
    zero_sum.rs  Minimax by linear programming  [1 ts file]
    correlated.rs  Correlated equilibria  [1 ts file]
  extensive/  Sequential and imperfect information
    tree.rs  Tree, info sets, policies, backward induction  [2 ts files]
    cfr.rs  CFR with regret matching and policy averages  [2 ts files]
    mccfr.rs  Monte Carlo CFR (external, outcome sampling)  [1 ts file]
    best_response.rs  Best response, exploitability  [1 ts file]
    sequence_form.rs  Realisation plans, LP solution  [1 ts file]
    poker.rs  Kuhn and Leduc poker, rules and equilibria  [2 ts files]
  learning/  Players adapting over time
    adaptive.rs  Fictitious play, best-response dynamics  [1 ts file]
    no_regret.rs  Hedge, regret matching, convergence to CCE  [1 ts file]
    evolutionary.rs  Replicator dynamics, evolutionary stability  [1 ts file]
  cooperative/  Transferable-utility games
    transferable.rs  Worth, Shapley value, Banzhaf, nucleolus  [1 ts file]
    core.rs  Core, stability solution concepts  [1 ts file]
  mechanism/  Designing the rules
    auctions.rs  First, second price, VCG, revenue  [1 ts file]
    voting.rs  Social choice, ballots, Condorcet, Arrow checks  [1 ts file]
```

#### search

`engines/decide/search`. Search over problem definitions: uninformed, informed (A*, IDA*, beam),
local, adversarial (minimax, alpha-beta, expectimax, MCTS) and population search (genetic, evolution
strategies, programs, NEAT, quality-diversity, swarms). Search is its own engine with its own
interface (a `SearchProblem` and a frontier); it shares only the Stepper lifecycle, observers and
status with other paradigms.
- depends on: base/foundation/{base, step, run}, structures/graph/structure (heaps), recipes/decide/game,
  numeric/random/rand
- replaces: TS search (17 of 24 files; csp goes to reason/constraint, planning to plan)
- laws: algorithm_laws! (resume equals uninterrupted, same key same run), search_laws! NEW (A* with
  an admissible heuristic returns the uniform-cost optimum, alpha-beta equals minimax, IDA* equals
  A*)
- golden paths: none of the 12 (proposed 15: A* on 15-puzzle instances; alpha-beta on Connect Four)
- events (typed, to an observer): typed SearchObs (expanded, frontier size, best cost)
```
engines/decide/search/
  state/  State-space search
    problem.rs  SearchProblem: actions, goal, cost, heuristic, nodes  [1 ts file]
    engine.rs  The search loop, best-first frontier, hooks, result  [2 ts files]
    uninformed.rs  BFS, DFS, depth-limited, iterative, uniform, bidirectional  [1 ts file]
    informed.rs  A*, weighted A*, IDA*, RBFS, beam  [1 ts file]
    local.rs  Hill climbing, annealing, tabu, local beam  [1 ts file]
  adversarial/  Games against an opponent
    minimax.rs  Minimax, negamax, alpha-beta, expectimax  [2 ts files]
    mcts.rs  UCT and PUCT MCTS over any simulator  [3 ts files]
  population/  Population-based search over genomes
    operators.rs  Selection, crossover, mutation operators  [1 ts file]
    genetic.rs  Genetic algorithms, evolution strategies  [1 ts file]
    programming.rs  Genetic programming on expression trees  [1 ts file]
    neat.rs  NEAT: topologies with innovation numbers  [1 ts file]
    quality_diversity.rs  MAP-Elites, novelty search  [1 ts file]
    swarm.rs  Ant colony, binary particle swarm  [1 ts file]
  refinement.rs  Pattern-lattice search for rules and subgroups  [1 ts file]
```

#### plan

`engines/decide/plan`. Planning: classical planners over STRIPS and PDDL (relaxed heuristics,
GraphPlan, partial order, HTN) and model-based planners that use an environment or a model as the
simulator (rollouts, CEM, MPPI, LQR and MPC controllers as agents).
- depends on: methods/decide/{search, env, env-suite}, recipes/time/control, numeric/diff/ad,
  math/optimise
- replaces: TS search/planning (7 files), rl/planning, agents/control
- laws: planner_laws! NEW (a returned plan replays to the goal, GraphPlan length is parallel-
  optimal, relaxed heuristics never exceed the true cost on small domains), algorithm_laws!
- golden paths: none of the 12
```
engines/decide/plan/
  classical/  Symbolic planning
    strips.rs  STRIPS actions, states, forward search  [1 ts file]
    pddl.rs  PDDL reader (STRIPS subset), grounding  [1 ts file]
    heuristics.rs  h-add, h-max, relaxed plans  [2 ts files]
    graphplan.rs  Planning graph, mutexes, extraction  [1 ts file]
    partial_order.rs  Least-commitment partial-order planning  [1 ts file]
    htn.rs  Hierarchical task network decomposition  [1 ts file]
  model_based/  Planning with a simulator
    rollout.rs  Rollout planner with a policy  [1 ts file]
    sequence.rs  CEM and MPPI sequence planners  [1 ts file]
    control.rs  LQR, swing-up, MPC and CEM agents  [1 ts file]
```

#### bandit

`engines/decide/bandit`. Multi-armed bandits in one place: arm environments with their oracle, the
theory (divergences, indices, Lai-Robbins bound), stochastic, adversarial, contextual, non-
stationary algorithms and best-arm identification.
- depends on: recipes/decide/env, base/foundation/{base, step}, math/information (KL),
  numeric/calculus/roots, probability/dist/dist, numeric/random/rand
- replaces: TS rl/bandits, agents/{bandits, best-arm, non-stationary-bandits}, environments/bandits
- laws: bandit_laws! NEW (regret on planted arms within the Lai-Robbins order, indices monotone in
  the count, Thompson posteriors equal the conjugate update), algorithm_laws!
- golden paths: none of the 12 (proposed 16: 1e6 pulls of 100 arms)
- events (typed, to an observer): typed PullObs (arm, reward, regret)
```
engines/decide/bandit/
  arms.rs  Bernoulli, Gaussian, contextual, adversarial, drifting arms  [1 ts file]
  theory.rs  Oracle regret, UCB1 and KL-UCB indices, Lai-Robbins  [1 ts file]
  stochastic.rs  Epsilon-greedy, UCB, KL-UCB, Thompson, gradient bandit  [1 ts file]
  adversarial.rs  EXP3 for adversarial rewards  [1 ts file]
  contextual.rs  LinUCB, linear Thompson  [1 ts file]
  runner.rs  run_bandit, contract, strategy table  [1 ts file]
  best_arm.rs  Fixed-confidence best-arm identification  [1 ts file]
  non_stationary.rs  Sliding-window and discounted UCB  [1 ts file]
```

#### rl

`engines/decide/rl`. Reinforcement learning without networks, as its own engine (Agent, Env,
buffers; no generic engine above it): the agent contract (as Steppers over explicit state),
policies, returns, replay buffers, rollouts and the training loop, exploration bonuses, evaluation
across runs, off-policy evaluation, tabular MDPs and exact solutions, tabular and linear-function-
approximation agents, options.
- depends on: methods/decide/{env, bandit}, base/foundation/{base, step, run}, numeric/array/tensor,
  math/stats/stats, numeric/random/rand
- replaces: TS rl (10 files), agents (tabular, approximation, hierarchical, off-policy MC, planning
  DP, random)
- laws: algorithm_laws!, rl_laws! NEW (value iteration equals the closed form on small MDPs,
  TD(lambda) forward and backward views agree, importance-sampling estimators unbiased on planted
  data, buffers never return a stale index)
- golden paths: none of the 12 (proposed 17: tabular Q-learning sweep, 1e8 steps)
- events (typed, to an observer): typed EpisodeObs (return, length), TdObs (state, action, td error)
```
engines/decide/rl/
  core/  The agent loop
    agent.rs  Agent contract: act, learn, as a Stepper  [1 ts file]
    policy.rs  Epsilon-greedy, Boltzmann, policy heads  [1 ts file]
    returns.rs  Returns, TD and n-step targets, GAE  [1 ts file]
    buffer.rs  Replay ring buffer, sum tree, prioritised replay  [1 ts file]
    rollout.rs  Rollouts, policy evaluation over episodes  [1 ts file]
    training.rs  Training loop, evaluation, controllers  [1 ts file]
    exploration.rs  Count, pseudo-count, SimHash bonuses  [1 ts file]
    baseline.rs  Random and constant agents  [1 ts file]
  eval/  Evaluating policies
    evaluation.rs  IQM, optimality gap, performance profiles  [1 ts file]
    off_policy.rs  IS, WIS, doubly robust, FQE  [1 ts file]
  dp/  Dynamic programming
    mdp.rs  Tabular MDP, Bellman backups, VI, PI  [1 ts file]
    planners.rs  Value and policy iteration as agents  [1 ts file]
  tabular/  Tabular agents
    td.rs  TD(0), TD(lambda), SARSA family, Q-learning  [1 ts file]
    monte_carlo.rs  MC control, off-policy MC  [2 ts files]
    dyna.rs  Dyna-Q, prioritised sweeping  [1 ts file]
    tables.rs  Q and value tables, tie-breaking, schedules  [2 ts files]
  approx/  Linear function approximation
    features.rs  Tile coding, one-hot, matrix features  [1 ts file]
    td.rs  Semi-gradient, gradient and emphatic TD  [1 ts file]
  hierarchy/
    options.rs  Options, SMDP and intra-option Q-learning  [1 ts file]
```

#### deep-rl

`engines/decide/deep-rl`. Reinforcement learning with networks: value-based and distributional,
policy gradient and actor-critic, offline, model-based (PETS, MBPO, Dreamer, MuZero, AlphaZero),
multi-agent, imitation, safe, goal-conditioned and intrinsic motivation. One train step shared with
nn; no hand optimiser loops (X17).
- depends on: methods/decide/{rl, env, plan}, methods/nn, workbench/evaluate/loss, numeric/diff/ad,
  math/optimise, numeric/random/rand
- replaces: TS agents (22 files), rl/models
- laws: algorithm_laws!, primitive_laws! on the networks, deep_rl_laws! NEW (re-running from the key
  and the same actions reproduces the run exactly, a learned model trained on a planted linear
  system recovers it, gradient clipping bound respected)
- golden paths: none of the 12 (proposed 24: DQN on CartPole, 1e5 steps; 5 supplies the network
  cost)
- events (typed, to an observer): typed TrainObs (loss, gradient norm, return, epsilon)
```
engines/decide/deep-rl/
  common/  Shared plumbing
    setup.rs  Spaces to sizes, batches as tensors  [1 ts file]
    networks.rs  MLP policy and value networks  [1 ts file]
  value/  Value-based
    dqn.rs  DQN, double, dueling, prioritised  [1 ts file]
    distributional.rs  C51, QR-DQN, IQN with the head contract  [2 ts files]
  policy/  Policy-based
    policy_gradient.rs  REINFORCE, A2C, PPO, TRPO with their networks  [3 ts files]
    actor_critic.rs  DDPG, TD3, SAC with off-policy batches  [2 ts files]
    decision_transformer.rs  Return-conditioned sequence policy  [1 ts file]
  offline/  Learning from a fixed dataset
    offline.rs  Dataset collection, behaviour cloning, minibatches  [2 ts files]
    q_learning.rs  Offline DQN, CQL, BCQ  [1 ts file]
    actor_critic.rs  IQL, TD3+BC, AWAC  [1 ts file]
  model/  Learning and planning with models
    model_based.rs  PETS, MBPO, Dreamer, MuZero with their world models  [3 ts files]
    ensemble.rs  Probabilistic dynamics ensembles  [1 ts file]
    dynamics.rs  Dynamics models and model environments  [1 ts file]
    alphazero.rs  Policy-value network with search  [1 ts file]
  multi/  Several agents
    competitive.rs  Independent learners, minimax-Q, self-play  [2 ts files]
    cooperative.rs  VDN, QMIX, MADDPG  [1 ts file]
  settings/  Other training signals
    imitation.rs  DAgger, GAIL, max-entropy IRL, supervised learner  [2 ts files]
    safe.rs  Constrained MDPs, Lagrangian PPO, shields  [1 ts file]
    goal.rs  Goal-conditioned, hindsight experience replay  [1 ts file]
    intrinsic.rs  Intrinsic reward: RND, ICM, count modules  [1 ts file]
```

#### problems

`recipes/decide/problems`. Problem instances with the truth known about them: sliding-tile and Hanoi
puzzles with their parity tests and optimal depths, grid and map worlds as search problems, planning
domains, tours with known optimal length. CSP and SAT instances live in reason/constraint/instances;
the registry machinery is the shared base one.
- depends on: methods/decide/{search, plan, world}, core/base, numeric/random/rand
- replaces: TS problems (6 of 8 files)
- laws: instance_laws! NEW (the stated optimum equals the solver's, solvable flags match exhaustive
  search on small sizes, same key same instance)
- golden paths: none of the 12
```
recipes/decide/problems/
  puzzles.rs  Sliding tiles, towers of Hanoi, scrambles, parity  [1 ts file]
  grid.rs  A grid world as a search problem  [1 ts file]
  maps.rs  ASCII maps with terrain costs, generated mazes  [1 ts file]
  planning.rs  Blocks world, Sussman anomaly, random domains  [1 ts file]
  tours.rs  TSP with known optimum, planted Hamiltonian cycles  [1 ts file]
  registry.rs  Tagged registry of search problems  [1 ts file]
```

### Group reason/

Logic, constraint solving and symbolic algebra. Six crates. These are discrete and exact
computations: data structures and algorithms, almost no floating point except in prob-logic.

#### constraint

`recipes/reason/constraint`. Constraint solving: CSPs (variables, domains, constraints of any arity,
AC-3, backtracking, min-conflicts), Boolean satisfiability (DPLL, CDCL with watched literals,
WalkSAT, model enumeration, MaxSAT) and instance families with known truth. Search is its own engine
in decide; this is the exact-solver side.
- depends on: base/foundation/{base, step}, numeric/random/rand, structures/graph/structure, math/optimise
  (integer programs, for the CSP bridge)
- replaces: TS search/{csp, _csp-model}, logic/{sat, _cdcl, maxsat}, problems/{puzzles, sat-
  instances, registry (half)}
- laws: solver_laws! NEW (SAT verdict equals brute force on small formulas, every model satisfies,
  an unsat core is unsatisfiable, MaxSAT optimum equals enumeration, CSP solutions satisfy every
  constraint), algorithm_laws! for the stepped solvers
- golden paths: none of the 12 (proposed 19: CDCL on random 3-SAT near the threshold, 250 variables)
- events (typed, to an observer): typed SatObs (decision, conflict, learned clause size, restart);
  typed CspObs (assignment, pruned)
```
recipes/reason/constraint/
  csp/  Constraint satisfaction
    problem.rs  Variables, domains, constraints, compiled model  [2 ts files]
    propagate.rs  AC-3 and arc consistency  [1 ts file]
    search.rs  Backtracking with MRV, forward checking, min-conflicts  [1 ts file]
  sat/  Boolean satisfiability
    cnf.rs  CNF, DIMACS reading and writing, checking  [1 ts file]
    dpll.rs  DPLL with unit propagation  [1 ts file]
    cdcl.rs  CDCL core: watched literals, first-UIP, restarts  [2 ts files]
    walksat.rs  WalkSAT and SampleSAT local search  [2 ts files]
    enumerate.rs  All models, model counting  [1 ts file]
    maxsat.rs  Unsat cores, weighted partial MaxSAT  [1 ts file]
    proof.rs  DRAT proof output and checking  NEW
  instances/  Problems with the truth known
    puzzles.rs  N-queens, Sudoku, map colouring as CSPs  [1 ts file]
    sat.rs  Random k-SAT at a ratio, planted, pigeonhole  [1 ts file]
    registry.rs  Tagged registry of constraint instances  [1 ts file]
```

#### logic

`recipes/reason/logic`. Classical logic: first-order terms and unification, propositional formulas
(parsing, normal forms, minimisation, decisions through the SAT solver), first-order resolution,
description logic ALC, argumentation frameworks, production systems and the uncertainty calculi of
expert systems.
- depends on: recipes/reason/constraint, base/foundation/{base, step}, structures/graph/structure
- replaces: TS logic (11 files: terms, unify, propositional, first-order, description,
  argumentation, production, uncertain, and the option tables)
- laws: logic_laws! NEW (parse then print round trip, unifiers are most general, truth-table verdict
  equals SAT verdict, resolution proofs check, minimal DNF equals the original function),
  algorithm_laws!
- golden paths: none of the 12
- events (typed, to an observer): typed ProofObs (clause, resolvent, subsumed) for resolution
```
recipes/reason/logic/
  term/  Terms and unification
    terms.rs  Atoms, variables, numbers, compounds, lists  [1 ts file]
    unify.rs  Unification, occurs check variants  [2 ts files]
  propositional/  Propositional logic
    formula.rs  Parse, print, evaluate, truth tables, models  [1 ts file]
    normal_forms.rs  NNF, CNF, DNF, Tseitin  [1 ts file]
    minimise.rs  Quine-McCluskey, prime implicants  [2 ts files]
    decide.rs  Satisfiable, valid, entails via SAT  [1 ts file]
  first_order/  First-order logic
    syntax.rs  Parse, print, Skolemise, clausal form  [1 ts file]
    resolution.rs  Resolution prover, proof checking, subsumption  [1 ts file]
  description.rs  Description logic ALC, tableau reasoning  [1 ts file]
  argumentation.rs  Dung frameworks, extensions and labellings  [1 ts file]
  production.rs  Working memory, rules, conflict resolution  [1 ts file]
  uncertain/  Calculi of classical expert systems
    certainty.rs  MYCIN certainty factors  [1 ts file]
    evidence.rs  Dempster-Shafer belief, plausibility, combinations  [1 ts file]
    fuzzy.rs  Fuzzy sets, t-norms, Mamdani, Sugeno, possibility  [1 ts file]
```

#### logic-programming

`recipes/reason/logic-programming`. Logic programming: a Prolog engine (SLD resolution, built-ins,
arithmetic as SWI-Prolog defaults, exceptions, a standard library written in Prolog), bottom-up
Datalog, and answer-set programming with stable models.
- depends on: recipes/reason/logic, recipes/reason/constraint, base/foundation/{base, step}
- replaces: TS logic/{parse, resolution, _builtins, _arith, _errors, _library, datalog, _relations,
  answer-sets}
- laws: prolog_laws! NEW (answers equal a reference on the classic programs, cut and negation as
  failure behave as documented, Datalog fixpoint equals naive evaluation, stable models satisfy the
  reduct test), algorithm_laws!
- golden paths: none of the 12 (proposed 20: nrev and queens benchmarks as logical inferences per
  second)
- events (typed, to an observer): typed InferenceObs (goal, depth, clause) for the Prolog engine
```
recipes/reason/logic-programming/
  prolog/  A small Prolog
    parse.rs  Tokeniser, terms, clauses, op/3, queries  [1 ts file]
    resolution.rs  SLD resolution engine, control constructs, exceptions  [2 ts files]
    builtins.rs  Deterministic and nondeterministic built-ins  [1 ts file]
    arith.rs  is/2 and comparison arithmetic  [1 ts file]
    library.rs  Standard library in Prolog (embedded asset)  [1 ts file]
  datalog/  Deductive databases
    datalog.rs  Bottom-up evaluation, semi-naive  [1 ts file]
    relations.rs  Fact store, joins, atom matching  [1 ts file]
  asp.rs  Answer sets: grounding and stable models  [1 ts file]
```

#### ilp

`recipes/reason/ilp`. Inductive logic programming: FOIL, Progol-style inverse entailment, meta-
interpretive learning, version spaces and the generalisation lattice (theta-subsumption, least
general generalisation). Uses the pattern-lattice search of decide/search.
- depends on: methods/reason/{logic, logic-programming}, engines/decide/search, core/step
- replaces: TS logic/ilp (5 files)
- laws: ilp_laws! NEW (a learned program covers every positive and no negative example on planted
  tasks, subsumption is a preorder, the least general generalisation subsumes both inputs),
  algorithm_laws!
- golden paths: none of the 12
- events (typed, to an observer): typed ClauseObs (candidate, coverage, gain)
```
recipes/reason/ilp/
  foil.rs  FOIL: top-down clause learning with gain  [1 ts file]
  progol.rs  Mode declarations, bottom clauses, search  [1 ts file]
  meta_interpretive.rs  Smallest program proving the positives  [1 ts file]
  version_spaces.rs  Find-S, candidate elimination  [2 ts files]
  generalisation.rs  Theta-subsumption, LGG, refinement  [1 ts file]
```

#### prob-logic

`recipes/reason/prob-logic`. Probabilistic, fuzzy and neural logic: Markov logic networks and their
weight learning, ProbLog-style probabilistic logic programs, fuzzy logic over tensors (logic tensor
networks), neural theorem provers and differentiable ILP. The only crate of the group that uses
floating point and gradients.
- depends on: methods/reason/{logic, logic-programming, ilp}, engines/infer/message,
  engines/infer_shared/model, methods/nn, numeric/diff/ad
- replaces: TS logic/{markov-logic, mln-learning, problog, fuzzy-logic, neural-theorem-prover, diff-
  ilp}
- laws: primitive_laws! on the differentiable connectives, prob_logic_laws! NEW (MLN marginals equal
  enumeration on small domains, ProbLog probabilities equal exact weighted model counting, fuzzy
  connectives satisfy their t-norm axioms)
- golden paths: none of the 12
- events (typed, to an observer): typed LearnObs (weights, pseudo-likelihood, gradient norm)
```
recipes/reason/prob-logic/
  markov/  Markov logic
    network.rs  Grounding, ground Markov network, inference  [1 ts file]
    learning.rs  Weight learning  [1 ts file]
  problog.rs  Probabilistic logic programs, exact inference  [1 ts file]
  fuzzy.rs  Differentiable fuzzy logic over tensors  [1 ts file]
  neural/  Neural-symbolic
    theorem_prover.rs  Soft unification, backward chaining  [1 ts file]
    diff_ilp.rs  Differentiable ILP  [1 ts file]
```

#### symbolic

`recipes/reason/symbolic`. A computer algebra system in the style of SymPy: canonical expressions
with exact rationals, assumptions, polynomials and factorisation, simplification, calculus
(derivatives, bounded integration, limits, series), equation solving, matrices, parsing and LaTeX in
and out, and compilation to numeric functions over tensors. Work is metered by a budget.
- depends on: base/foundation/{base, step}, numeric/array/tensor (compile only), structures/discrete/discrete
  (big integers)
- replaces: TS symbolic (33 files)
- laws: symbolic_laws! NEW (simplify, expand and factor preserve the value at sample points,
  differentiate agrees with AD and finite differences, integrate then differentiate returns the
  integrand, parse and print round trip, series agrees with numeric evaluation), algorithm_laws! for
  the stepped passes
- golden paths: none of the 12
- events (typed, to an observer): typed RewriteObs (rule, before, after) for simplification passes
```
recipes/reason/symbolic/
  expr/  Expressions
    expr.rs  Canonical expression tree, raw nodes, structural key  [2 ts files]
    canon.rs  Canonicalising constructors  [1 ts file]
    assume.rs  Three-valued assumption queries  [1 ts file]
    order.rs  Printing order, ordered terms  [1 ts file]
    functions.rs  exp, log, roots, abs, gamma; automatic evaluation  [2 ts files]
    trig.rs  Trigonometric, hyperbolic and inverse functions  [1 ts file]
    conditions.rs  Relations, logical connectives, piecewise  [1 ts file]
  number/  Exact numbers and evaluation
    rational.rs  Exact rationals on big integers  [1 ts file]
    numeric.rs  Real and complex evaluation under an environment  [1 ts file]
    budget.rs  Work units for every public operation  [1 ts file]
    compile.rs  Lambdify: expression to a function over tensors  [1 ts file]
  poly/  Polynomials
    sparse.rs  Sparse multivariate over the rationals  [1 ts file]
    dense.rs  Dense univariate over integers and mod p  [1 ts file]
    polynomials.rs  Degrees, division, gcd, lcm, resultants  [1 ts file]
    factor.rs  Factorisation over the rationals  [1 ts file]
    rational_functions.rs  together, cancel, partial fractions  [1 ts file]
  calculus/  Calculus
    differentiate.rs  Derivatives, gradients, Jacobians, Hessians  [1 ts file]
    integrate.rs  Heuristic integrator, elementary table, partial fractions  [2 ts files]
    limits.rs  Limits by substitution and leading term  [1 ts file]
    series.rs  Taylor and Laurent, residues, Pade, Laurent arithmetic  [2 ts files]
  algebra/  Rewriting and solving
    simplify.rs  simplify, expand, collect, cancel, apart, size measures  [3 ts files]
    trigsimp.rs  Fu-style trigonometric beam search  [1 ts file]
    solve.rs  Equation solving, systems  [1 ts file]
    matrices.rs  Determinants, inverses, null spaces  [1 ts file]
  io/  Text in and out
    parse.rs  Infix parser  [1 ts file]
    latex_parse.rs  LaTeX subset parser  [1 ts file]
    print.rs  Text and LaTeX output  [1 ts file]
```

### Group perception/

Text, vision and graphics, decided by what they are. Strings and text are algorithm and data-
structure work with light numerics. Vision is numerical image processing and geometry. Graphics
is a deterministic renderer: core, with only the display of its pixel buffer host-side. Four
crates.

#### strings

`recipes/perception/strings`. Algorithms on sequences of symbols: edit distances and similarity
measures, the edit-distance family as one stepped table, alignment, approximate search, phonetic
codes, spelling correction, fingerprinting and winnowing, record linkage, n-grams and shingles. Used
by text, by the text metrics, by embeddings.
- depends on: base/foundation/{base, step}, numeric/random/rand (hashes), math/information (sketches)
- replaces: TS text/{_sequence, similarity, dp-tables, dp-options, alignment, approximate-search,
  phonetic, spelling, fingerprinting, linkage, shingles, hashing}
- laws: string_laws! NEW (metric axioms where claimed, the DP table equals a recursive definition on
  small inputs, alignment score equals the traced path score, fuzzy search finds every string within
  k edits), compared in process with rapidfuzz, jellyfish and nltk behaviour
- golden paths: none of the 12 (proposed 21: all-pairs edit distance on 1e4 words)
- events (typed, to an observer): typed TableObs (cell, value) for the stepped table
```
recipes/perception/strings/
  sequence.rs  Sequences compared: code points or tokens  [1 ts file]
  similarity.rs  Levenshtein, Damerau, Jaro-Winkler, LCS, ratios  [1 ts file]
  dp_tables.rs  Edit-distance family as one stepped table  [2 ts files]
  alignment.rs  Needleman-Wunsch, Smith-Waterman, affine gaps  [1 ts file]
  approximate.rs  Fuzzy search within k edits, BK-tree, Myers  [1 ts file]
  phonetic.rs  Soundex, Metaphone  [1 ts file]
  spelling.rs  Noisy-channel spelling correction  [1 ts file]
  fingerprint.rs  Rolling hashes, winnowing, near duplicates  [1 ts file]
  linkage.rs  Blocking, comparison, record linkage  [1 ts file]
  shingles.rs  N-grams, skip-grams, character shingles  [1 ts file]
```

#### text

`recipes/perception/text`. Language processing without neural networks: Unicode normalisation,
tokenisers (regex, Treebank, tweets, Punkt sentences), subword models (BPE, WordPiece, Unigram) and
the Hugging Face tokenizer pipeline with its JSON format, vocabularies, n-gram language models with
smoothers, vectorisers, retrieval, keywords, CRF feature templates, stemming, grammars and parsers.
- depends on: recipes/perception/strings, base/foundation/{base, step, params},
  numeric/linalg/sparse, structures/graph/structure, math/information (hashing vectoriser)
- replaces: TS text (36 of 48 files)
- laws: algorithm_laws! for the stepped algorithms (BPE training, Punkt, chart parsing),
  tokenizer_laws! NEW (decode of encode round trips, offsets map back into the text, a
  tokenizer.json encodes like the reference), compared in process with nltk, scikit-learn and the
  Hugging Face tokenizers crate
- golden paths: none of the 12 (proposed 22: BPE training on 1e7 characters; TF-IDF of 1e6
  documents)
- events (typed, to an observer): typed MergeObs (pair, count) for BPE; ChartObs (span, rule) for
  parsing
```
recipes/perception/text/
  normalise/  Normalising text
    unicode.rs  NFC, NFD, NFKC, NFKD, case folding, accents  [2 ts files]
    classes.rs  Character classes of the reference regexes  [1 ts file]
    stopwords.rs  Stop-word lists and removal  [1 ts file]
  token/  Splitting text
    tokenise.rs  Regex, whitespace, word, character tokenisers  [1 ts file]
    treebank.rs  Penn Treebank tokenisation  [1 ts file]
    tweet.rs  Social-media tokenisation, HTML entities  [2 ts files]
    sentences.rs  Punkt sentence splitting  [2 ts files]
    vocabulary.rs  Token vocabularies, cut-offs, special tokens  [1 ts file]
  subword/  Subword models
    bpe.rs  Byte-pair encoding: training and encoding  [2 ts files]
    wordpiece.rs  WordPiece, longest-match  [1 ts file]
    unigram.rs  Unigram model, EM, Viterbi over the segmentation lattice  [2 ts files]
    common.rs  Shared helpers, observable types  [2 ts files]
  pipeline/  Hugging Face tokenizer pipeline
    tokenizer.rs  Added tokens, model, post-processor, decoder  [1 ts file]
    components.rs  Normalisers, pre-tokenisers, decoders  [1 ts file]
    json.rs  Loading tokenizer.json  [1 ts file]
  model/  Statistical models of text
    language_model.rs  N-gram models: Kneser-Ney, Witten-Bell, add-k  [1 ts file]
    collocations.rs  Collocation scores and finders  [1 ts file]
    statistics.rs  Zipf, Heaps, lexical diversity  [1 ts file]
    representations.rs  Co-occurrence, PMI, count-based word vectors  [1 ts file]
  features/  Text to features
    vectorise.rs  Bag of words, TF-IDF, analysers  [1 ts file]
    feature_dicts.rs  DictVectorizer, FeatureHasher  [1 ts file]
    retrieval.rs  Positional inverted index, BM25, TF-IDF scoring  [1 ts file]
    keywords.rs  RAKE, extractive summaries  [1 ts file]
    templates.rs  CRF++, Wapiti and CRFsuite feature templates  [2 ts files]
  morph/  Word forms
    stem.rs  Porter, Snowball, Lancaster stemmers  [1 ts file]
    lemmatise.rs  Rule-based lemmatisation  [1 ts file]
    hyphenation.rs  Liang's algorithm  [1 ts file]
  grammar/  Syntax
    parsing.rs  CFGs, CYK, Earley, chart, trees  [2 ts files]
    pcfg.rs  Viterbi parse, inside-outside  [1 ts file]
    dependency.rs  Dependency parsing  [1 ts file]
```

#### vision

`recipes/perception/vision`. Classical computer vision in the style of OpenCV and scikit-image:
image processing (colour, filters, histograms, thresholds, denoising, edges), features (FAST, SIFT-
like, descriptors, matching, line segments), shapes and regions (contours, components, hulls,
moments, snakes, segmentation, GrabCut), multiple-view geometry (cameras, calibration, epipolar,
stereo, structure from motion) and detection and tracking. Pure numerics on an `Image` view; drawing
is host-side.
- depends on: numeric/array/tensor, base/numerics/{linalg, transform, geometry}, recipes/time/signal
  (image filters), methods/learn/{mixture, ensembles}, workbench/evaluate/metrics (box IoU, low
  rank), math/optimise (Levenberg-Marquardt)
- replaces: TS vision (38 of 40 files; draw is host-side, _refine merges into linalg)
- laws: vision_laws! NEW (filters equal the dense convolution, a pyramid of a constant image is
  constant, contours of a drawn polygon recover its vertices, calibration recovers a planted camera,
  stereo recovers a planted disparity), compared in process with OpenCV and scikit-image
- golden paths: none of the 12 (proposed 23: SIFT-like keypoints on a 2048x2048 image; stereo block
  matching)
- events (typed, to an observer): typed StageObs (stage, image) for the Canny stages; GreedyObs
  (pick, suppressed) for NMS and Hough peaks
```
recipes/perception/vision/
  image/  Image processing
    raster.rs  Image view: channels last, OpenCV point order  [1 ts file]
    colour.rs  Colour spaces as cvtColor defines them  [1 ts file]
    balance.rs  Gamma, white balance, tone  [1 ts file]
    blur.rs  Gaussian, box, median, bilateral  [1 ts file]
    pyramid.rs  pyrDown, pyrUp, Laplacian pyramids  [1 ts file]
    histogram.rs  Histograms, equalisation, CLAHE  [1 ts file]
    threshold.rs  Fixed, Otsu, Li, adaptive thresholds  [1 ts file]
    denoise.rs  Non-local means, inpainting  [1 ts file]
    edges.rs  Canny in stages, Sobel, Hough lines  [1 ts file]
    patches.rs  Patch extraction and reconstruction  [1 ts file]
    seams.rs  Seam carving  [2 ts files]
  features/  Keypoints and descriptors
    fast.rs  FAST corners  [1 ts file]
    scale_space.rs  Gaussian scale space, DoG extrema (SIFT)  [1 ts file]
    descriptors.rs  Gradient-histogram descriptors  [1 ts file]
    matching.rs  Brute-force matching, cross-check, ratio test  [1 ts file]
    lines.rs  Line segment detector  [2 ts files]
  shape/  Regions and shapes
    contours.rs  Border following, hierarchy, simplification  [2 ts files]
    components.rs  Connected components, flood fill  [3 ts files]
    hull.rs  Convex hull in OpenCV's convention  [1 ts file]
    fitting.rs  Min-area rectangle, ellipse, circle fits  [1 ts file]
    moments.rs  Spatial, central, Hu moments  [1 ts file]
    snakes.rs  Active contours  [1 ts file]
    segmentation.rs  SLIC, watershed, region growing, mean shift  [2 ts files]
    grabcut.rs  GrabCut with Gaussian mixtures  [1 ts file]
  geometry/  Multiple-view geometry
    camera.rs  Pinhole and lens distortion, projection  [1 ts file]
    calibration.rs  Zhang calibration, stereo rectification  [1 ts file]
    homography.rs  Perspective and affine transforms, RANSAC  [1 ts file]
    epipolar.rs  Essential and fundamental matrices  [1 ts file]
    stereo.rs  Block matching and semi-global disparity  [1 ts file]
    sfm.rs  Structure from motion in steps  [1 ts file]
    refine.rs  Joint refinement with Levenberg-Marquardt  [1 ts file]
  detect/  Detection and tracking
    boxes.rs  Box formats, NMS, soft-NMS, clipping  [3 ts files]
    hog.rs  HOG sliding-window detector  [1 ts file]
    haar.rs  Haar features, Viola-Jones cascade  [1 ts file]
    tracking.rs  SORT, mean shift, optical-flow tracking  [2 ts files]
    background.rs  Running average, mixture of Gaussians  [1 ts file]
```

#### graphics

`recipes/perception/graphics`. A deterministic software renderer: cameras and projection, ray-
surface intersection, bounding-volume hierarchies, Whitted ray tracing, Monte Carlo path tracing
(progressive, by key), rasterisation, grid ray casting, lights, shading, textures, tone mapping,
test scenes and outline flattening. Core, not host-side: it is a pixel loop that parallelises by
tile with a key per tile, and datasets and neural fields need its views. Only showing the buffer is
host-side.
- depends on: base/array/{tensor, small}, numeric/geometry/geometry, base/foundation/{contracts, step},
  numeric/random/rand, numeric/diff/ad (differentiable forms)
- replaces: TS graphics (14 of 16 files; _vec3 and _ops vanish into small and tensor)
- laws: render_laws! NEW (hits equal analytic intersections, BVH equals brute force, a closed
  furnace conserves energy, same key same image on 1 and 16 threads), primitive_laws! on the
  differentiable shading terms
- golden paths: none of the 12 (proposed 18: path-trace a Cornell box at 256x256 and 64 samples per
  pixel)
- events (typed, to an observer): typed SampleObs (samples per pixel, image, standard error) for
  progressive rendering
```
recipes/perception/graphics/
  camera.rs  Pinhole and orthographic, view and projection  [1 ts file]
  lights.rs  Point, directional, area lights, samples  [1 ts file]
  shading.rs  Lambert, Phong, microfacet shading terms  [1 ts file]
  textures.rs  Linear images, wrapping, bilinear, mipmaps  [1 ts file]
  tonemapping.rs  Exposure, Reinhard, ACES, gamma  [1 ts file]
  scenes.rs  Cornell box and classic test scenes  [1 ts file]
  outlines.rs  SVG paths to polylines, arc-length resampling  [1 ts file]
  trace/  Renderers and queries
    intersect.rs  Spheres, planes, triangles, boxes, tests  [1 ts file]
    bvh.rs  Bounding-volume hierarchies  [1 ts file]
    raytracing.rs  Whitted ray tracing  [1 ts file]
    pathtracing.rs  Monte Carlo path tracing  [1 ts file]
    progressive.rs  Progressive rendering, doubling samples  [1 ts file]
    raycasting.rs  Grid ray casting by DDA  [1 ts file]
    rasterise.rs  Triangle rasterisation, clipping, depth  [1 ts file]
```

## Notes

### Status and numbers

- **Provisional.** The first branch of the port is the core only. Everything in this file is later;
  the tree and the complete file mapping are kept so the plan can be revised, not because anything
  here is decided.
- 577 TypeScript files in 20 domains, each mapped once. Actions: port 417, new-shape 71, merge-into-
  owner 45, split 35, drop 8, host-side 1. No file was left out.
- 38 crates, 579 modules. By group (crates / modules): evaluate 11 / 178, data 5 / 97, surface 2 /
  10, decide 10 / 131, reason 6 / 73, perception 4 / 90. Of the modules, 26 are NEW (nothing in
  TypeScript), 38 hold only `learn` files (cross-reference), 63 receive two or more TypeScript
  files.
- 25 `learn` files belong to these crates and are listed in `map/_xref-learn.tsv`: model-selection
  (11), scoring, calibration, conformal and its options, preprocessing (10). The learn agent must
  not map them elsewhere.
- Method: inventory summaries for all files, export lists for about 60, the top of about 40 source
  files, import counts per domain. No file was read in full; splits inside one file follow its
  export list. Duplicates marked `suspected` were not compared line by line.
- The file is about 1,580 lines because 579 modules and 109 folders alone take 725. Fewer lines
  would hide modules.

### (a) TypeScript that did not fit, and what I propose

- **a1. Layering: five workbench crates are used by lower tiers.** `skeleton.md` puts `metrics`,
  `loss`, splitters and the data schema in tier workbench, which is above methods. The code says
  otherwise: `metrics` is imported by 31 files in 13 other domains (`learn/estimator.ts` for
  `score()`, ensembles, kernel-methods, linear, gam, trees, probprog), `losses` by 29 files in 6
  domains (agents, nn, learn, fields), splitters by `ensembles/stacking.ts` and six learn files,
  `data` by `nn/training/fit.ts`, `learn/bases/trainer.ts` and `probprog/truth.ts`.
  `docs/structure.md` already lists `losses`, `metrics`, `data` as machinery under the constructed
  domains. Proposal: keep the folders where the owner asked for them and rank by crate. A layers
  file gives five crates the rank "after math, before infer": `evaluate/split`, `evaluate/loss`,
  `evaluate/metrics`, `data/schema`, and the generator, batching and sampler parts of
  `data/dataset`. Their `layer:` lines say LOW. Everything else in workbench is HIGH. `metrics` has
  three categories that need signal and text (audio, image, text), so those form `metrics-media`,
  HIGH. `data/generate` is a dev-dependency of method tests (the old `*-method.ts` demos), not a
  dependency. Alternative: move the five to `math/learning-kit/` and re-export from
  `workbench/evaluate` as a facade.
- **a2. Group order inside methods.** `learn/embedding` imports `text`; `nn/kan/symbolic.ts` imports
  `symbolic`; `learn/patterns/subgroups.ts` imports `search/refinement`;
  `learn/bases/{agent,_agent}.ts` import rl and agents. The group order (learn, nn, time, decide,
  reason, perception) forbids all four. Proposal: the rule is the crate graph, the group order is a
  listing. `strings`, `text` and `symbolic` depend on nothing above base and math, so they rank
  below learn. `learn/bases` are the dead abstractions of audit X17 and are not ported.
  `refinement.rs` stays in `decide/search` with a note; moving it to `methods/learn/patterns` is the
  cleaner home.
- **a3. Dropped (8)**: `causal/_dense.ts` (wls, invert, covariance: linalg and stats own them, X01),
  `graphics/_ops.ts`, `graphics/_vec3.ts` (numeric/array/small), `metrics/_format.ts` (Rust formats
  ties to even like Python), `search/_draw.ts` (a buffered key stream is the base/random stream),
  `text/hashing.ts` (murmur3 and FNV: base/random, X14), `tune/_replay.ts` (optimisers are Steppers,
  ask and tell are native), `vision/_refine.ts` (matrix helpers, X01 and X27). **Host-side (1)**:
  `vision/draw.ts` (drawing into images for exposition; nothing in vision uses it).
  `worlds/drawing.ts` is ported only as the records it builds (a cell graph and a top-down scene);
  drawing them is host.
- **a4. Files that changed home** (capability over old folder): CSP (`search/csp`, `_csp-model`) and
  SAT go to `reason/constraint`; STRIPS and PDDL to `decide/plan`; CSP and SAT instances to
  `reason/constraint/instances`; both bandit files, the bandit agents and the bandit environments to
  `decide/bandit`; `rl/models` to `deep-rl/model`; `rl/planning` to `plan` and
  `search/adversarial/mcts`; `agents/control` to `plan`; `agents/planning` is split across `rl/dp`,
  `search/adversarial` and `deep-rl/model/alphazero`; Kuhn and Leduc poker out of
  `environments/games` into `game/extensive/poker`; `tune/objectives` and `tune/estimators` into
  `validate/adapt`; `metrics/foundations` into `metrics/uncertainty` and `calibrate/decision`;
  `metrics/{audio,image-quality,text,_ter}` to `metrics-media`;
  `datasets/{timeseries,corpus,graphs}` split into synthetic (generate) and real (real); `data/rows`
  split with the hold-out splitters; `data/modifiers` out of `schema` into `dataset/modify` (they
  are generators' companions, and `schema` should stay types only).
- **a5. Graphics is core, not host-side** (decision asked of me). Its renderers are deterministic
  pixel loops that parallelise by tile with a key per tile. `datasets/multiview.ts` renders ground-
  truth views with them, `fields` (NeRF, splats) use their cameras and rays, and
  `datasets/outlines/*` use their outline flattening. Only displaying the pixel buffer is host-side.
  Scene and image records are in contracts. Text is algorithm work on strings (numerics only in the
  language models and vectorisers). Vision is numerical image processing and geometry. Drawing
  helpers are the only host-side piece.
- **a6. Source of the real data.** The 56 vendored data modules come from Python scripts
  (`oracle/datasets`). They stay build inputs that produce compressed assets; the design does not
  depend on the oracle or on fixtures.

### (b) Capabilities the plan needs that the TypeScript lacks (NEW in the tree)

- **evaluate**: a fit contract over the shared lifecycle with adapters for plain functions
  (`validate/learner.rs`, `adapt/function.rs`); folds as executor tasks with ordered results, budget
  and cancellation (`execute.rs`); multi-metric scoring and scorers from closures (`score/multi.rs`,
  `custom.rs`); jackknife and delete-d (`validate/bootstrap.rs`); bootstrap, subsample and out-of-
  bag splitters (`split/resample.rs`); nested splitter (`split/nested.rs`); population-based
  training and BOHB (`tune/schedule`); threshold from a cost matrix (`calibrate/threshold/cost.rs`);
  streaming metrics and beyond-accuracy ranking metrics (both planned in the catalogue); law suites
  `splitter_laws!`, `metric_laws!`, `cv_laws!`, `study_laws!`, `calibrator_laws!`, `fair_laws!`,
  `loss_laws!`.
- **data**: interop views (Arrow, NumPy, DLPack, typed arrays), `describe()` records for every
  dataset kind, asset provenance checks, `generator_laws!` and `truth_laws!` (the stated truth
  agrees with the data).
- **decide**: one `GameRules` contract; a `Simulator` view so MCTS runs over an environment or a
  game; `env_laws!`; typed events for every engine; vectorised environments stepped on the executor
  with a key per copy.
- **reason**: DRAT proof output and checking for SAT. Nothing else is missing.
- **surface**: the registry, `ownership.toml` checking, knob metadata and the generated bindings
  (all NEW).
- Not added, but I see the gap: an SMT or integer-programming bridge for the CSP solver; a model
  checker; rules for constrained Bayesian optimisation in `tune`.

### (c) Duplicates merged

- Two GridSearchCV and RandomizedSearchCV: `tune/wrappers.ts` (on studies) and `learn/model-
  selection/search.ts` (on `evaluateCandidates`) become `tune/search/*`. Their grid and sampler
  helpers merge with `tune/sampler`.
- MCTS three times (`search/adversarial.ts`, `rl/planning.ts`, `agents/planning.ts`) and alpha-beta
  twice (`search`, `agents/planning`, audit X22): one `search/adversarial`, agents are thin
  adapters.
- Game rules three times (search `Game`, `ExtensiveGame`, `TwoPlayerRules`) become `game::rules`.
  Kuhn and Leduc exist in `environments/games.ts` and `games/extensive-form/poker.ts`: one, in
  `game`.
- Value iteration and policy evaluation in `rl/mdp.ts`, `agents/planning.ts` and
  `datasets/trajectories.ts` (X22): one, `rl/dp/mdp.rs`.
- Bootstrap and permutation loops (X16): `fairness/inference.ts` (three), `causal/estimation.ts`,
  `rl/evaluation.ts`, `explain/inspection.ts`, `tune/importance.ts`, `metrics/foundations.ts` all
  call `math/stats` resampling.
- Loss and metric twins (X25): the scalar error kernels live in `loss/supervised/regression.rs` over
  a `Real` trait; `metrics/values/regression.rs` calls them with `f64`. Tweedie deviance: owner
  `dist` (X20).
- Divergences: four KL copies in `rl/bandits.ts`, one in `losses/generative.ts` (X20): owner
  `math/information` or `dist`.
- Mazes: `worlds/generators.ts`, `worlds/analysis.ts` and `environments/procedural.ts` define
  `generateMaze` and `deadEnds` (X22): one, `world/generate/mazes.rs`. Union-find in
  `worlds/_carving.ts` (X21): `math/graph`.
- Real UCI data: two loader pairs merged (`classification-real`+`-uci`, `regression-real`+`-uci`);
  fonts and their data.
- Smaller merges into an owner module: 45 files in all (private helpers into the public module they
  serve).
- Suspected, not compared line by line: `worlds/_geometry.ts` against the geometry spatial indexes;
  `search/{local,evolutionary,swarm}` against `math/optimise` global methods (X23);
  `tune/surrogate.ts` against the GP crate (kept as a thin adapter); `explain/shapley.ts` coalition
  Shapley against `game/cooperative`; `agents/control.ts` `lqr` against `time/control`;
  `worlds/textbook.ts` against `environments/gridworlds.ts`.

### (d) Questions for the owner

1. a1: rank the five crates by crate (my proposal), or move them to a `math` group with a facade?
2. `causal` is estimation (matching, IV, DiD, forest, uplift trees), not evaluation. Keep it in
   `workbench/evaluate` as the skeleton and the infer agent assume, or move it to `methods/learn`?
3. Graphics as core (a5) or host-side as the skeleton says?
4. The 25 `learn` files: do they belong to workbench as in `map/_xref-learn.tsv`, or to the learn
   agent?
5. Where do the dataset and truth wire records live: `contracts` (as the skeleton says) with the
   typed constructors in `data/schema`, or both in one place?
6. Are gymnasium-style observation and action spaces (Box, Discrete, Dict) in
   `core/params`? `decide/env` assumes so; the TypeScript `space` domain holds both
   kinds.
7. Tier order for `text`, `strings` and `symbolic` (a2): a rank by crate, or a reorder of the
   groups?
8. `refinement.rs` in `decide/search` or in `methods/learn/patterns`?
9. `data/real`: embed the 56 files (a few MB compressed, I did not measure) or fetch with pinned
   hashes only?
10. `datasets/objectives.ts` (optimisation test functions) and the solver matrix of `math/optimise`:
    one owner?
11. New workloads beyond the twelve, for the decide, reason and perception crates: 13 vectorised
    CartPole, 14 CFR on Leduc, 15 A* on the 15-puzzle, 16 a bandit with 100 arms, 17 tabular
    Q-learning sweep, 18 Cornell box path tracing, 19 CDCL near the 3-SAT threshold, 20 Prolog
    benchmarks, 21 all-pairs edit distance, 22 BPE and TF-IDF, 23 SIFT-like keypoints, 24 DQN on
    CartPole. Adopt, or keep the twelve?
12. A facade crate `workbench/evaluate` (prelude re-exporting split, metrics, score, validate,
    tune)? It would be the twelfth entry of the group.
13. Paths of crates outside my tiers (`recipes/learn/estimator`, `recipes/learn/gp`,
    `recipes/time/signal`, `methods/nn`, `math/optimise`, `math/information`) follow `skeleton.md`;
    reconcile with the other tocs at merge. Infer paths follow `toc/infer.md`.

### (e) Observers, controllers and typed events (owner correction applied)

- Observers are values passed into an engine; hooks are read-only. A crate here defines the typed
  events of its own engine and nothing generic: `FoldObs`, `TrialObs`, `StepObs`, `CfrObs`,
  `PullObs`, `SatObs`, `MergeObs`, `SampleObs`. Cadence wraps an observer. The default observer
  keeps the final state.
- Controllers are separate values: `tune/pruner` (percentile, guard, halving), patience rules in
  training loops and search budgets. A consumer that needs an observable (an explainer reading a
  loss, a pruner reading a score) declares it with the `Reports*` traits of `engines/infer_shared/core`;
  the host's observer is unioned with those needs.
- `validate` and `tune` treat a fit or a trial as anything that implements the shared lifecycle.
  They assume no engine. `decide/search`, `plan` and `rl` have their own interfaces
  (`SearchProblem`, planner, `Agent` and `Env`).
- The string-path contracts of the TypeScript (`*-contract.ts`, `*-options.ts`) become typed events
  and `params` tables inside the module of each algorithm; their files map as new-shape or split.
- Tests are property tests and in-process comparison with NumPy, SciPy, scikit-learn, OpenCV, nltk,
  OpenSpiel, gymnasium-style environments and the TypeScript library. No fixture or conformance
  corpus is part of this design.
