# Review of the ml-concepts engine gaps

A review of `ml-concepts/OMAI_ENGINE_GAPS.md` (2026-11-28), the list an agent wrote while moving the figures of the AI Field
Notes from the aifn engine (0.2.10) to omai-engine 0.1.13. That list has 8 bugs, 8 slow paths and about 90 requests. This
note sorts them into what the engine should have, what the site should write from engine calls, and what is not needed.
The earlier survey of the same move is in this folder (`README.md`, `gaps.md`).

## What the list is

About 1,800 figure files moved; 292 have a gap (118 with nothing on omai, 174 partly). The ml-concepts rules say the engine
owns all maths, that a widget may not hold numerics, models or training loops, and that an agent which finds something
missing writes an API sketch and waits. Under that rule every figure helper becomes an engine request: a simulator with the
truths one caption quotes, a study assembled from cross-validation calls, the memory of one model at one precision, a
font drawn pixel for pixel as aifn drew it. So the list mixes three things:

1. **Engine capability**: defects, slow paths, general methods and their options (blobs with given centres, a Bayesian
   optimisation loop, exact label propagation).
2. **Figure scaffolding**: code that composes engine calls for one figure or one note (most simulators, studies, cost
   calculators, illustration helpers, training runs of one model).
3. **Parity with aifn**: "must reproduce aifn's numbers exactly", needed only because prose quotes seeded results.

Only the first belongs in the engine. The list was also measured against 0.1.13; `main` has 178 commits since then
(numerics, linear algebra, autodiff and tensor fixes, the variational programme), so the bugs and timings need a recheck
before work starts.

## Recommendation

Change five things of approach first (they remove about half the list), then fix the bugs, then add a short list of core
capabilities. Everything else waits until a note needs it, and is then judged on its own.

1. **Figure code lives in the site.** ml-concepts keeps compute modules in `_shared/` (run in the worker) that compose
   engine calls. The engine takes a method when it is general: it has a reference (a paper, scipy, scikit-learn), a test
   against it, and more than one plausible user.
2. **No parity with aifn.** Seeded numbers in prose are re-run on omai and re-quoted. Parity is kept with references
   (scipy, scikit-learn, PyTorch), not with another engine's random streams, tables or quirks.
3. **Speed at the root.** The slow paths are mostly per-call overhead on small tensors (P-7, P-1, P-2) and state copied
   at every step (`rademacherAlgorithm` builds `[...s.values, sup]` each step). Fix those; do not add a scalar twin of
   every API. A scalar path is added only where a measurement after the root fix still needs it.
4. **One way to record sub-step events.** ILP, rule learners, unification, beam search and tree search all want "what
   happened inside this step". One mechanism in `trace` (an algorithm emits typed events within a step, the tape keeps
   them) serves all of them, instead of a bespoke event field on each state.
5. **A trainer that takes any loss.** `fit` takes `loss(prediction, target)` and a `penalty(params, step)`;
   `alternatingAlgorithm` trains players against one another; callbacks log and keep the best checkpoint. Missing: a
   loss over the parameters and a batch (VAE, PINN, contrastive and preference losses), readouts kept at chosen steps (a
   field on a grid, samples), and phases (Adam, then L-BFGS). With these, TR-1 to TR-7 become site compositions.

## Triage

Verdicts: **fix** (a defect), **now** (engine, small, core), **next** (engine, core, larger), **have** (in omai already, or
on `main`), **site** (compose in ml-concepts from engine calls), **later** (engine, when a note needs it), **drop**.

### Bugs and speed

| ID                                                   | Verdict | Note                                                                              |
| ---------------------------------------------------- | ------- | --------------------------------------------------------------------------------- |
| B-1 group delay                                      | fix     | Numerator and denominator separately, or from zpk                                 |
| B-2 Dirichlet energy                                 | fix     | Edge-sum form; the GCN normalisation as an option                                 |
| B-3 spline features, degree 0                        | fix     | Evaluate at the clamped value for every degree                                    |
| B-4 version space without the empty hypothesis       | fix     |                                                                                   |
| B-5 `pca` default components                         | fix     | `null` keeps min(n, d)                                                            |
| B-6 `norm` of a 3-D tensor                           | fix     | Follow numpy: flat 2-norm when no axis is given; batched by axis                  |
| B-7 basis pursuit by ADMM                            | fix     | Say when it has not converged; `method: 'linprog'`                                |
| B-8 rule `accuracy` is precision                     | fix     | Rename to `precision`, add rule accuracy                                          |
| P-7, P-1, P-2 small-tensor overhead                  | next    | Measure the cost of one op on a scalar, then a fast path; recheck the rows after  |
| P-3 `linprog` on small programs                      | next    | Setup overhead; measure after P-7                                                 |
| P-6 AdaBoost by revive                               | drop    | Gone with ST-8                                                                    |
| P-8 elastic-net paths                                | next    | Warm-started paths (coordinate descent along the penalties); group lasso the same |
| Copies per step (`rademacherAlgorithm`, VMD spectra) | fix     | Grow in place; O(n) not O(n²)                                                     |
| P-4, P-5 and the rest of P-8                         | later   | Recheck after P-7; most are within 2x to 3x                                       |

### Datasets

| ID                                         | Verdict | Note                                                                                                     |
| ------------------------------------------ | ------- | -------------------------------------------------------------------------------------------------------- |
| DS-1 simulators for figures                | site    | Composed from `random` and `dists`; Weibull PH survival and the bandit logs are general enough for later |
| DS-2 `blobs` centres, counts, spreads      | now     | scikit-learn `make_blobs` parity                                                                         |
| DS-3 tuning testbeds                       | site    | The SVM tables are aifn data; `forrester` (a standard two-fidelity test function) is engine, small       |
| DS-4 glyphs and shapes                     | site    | Make the digit font public (now); pixel parity is dropped                                                |
| DS-5 Gaussian classes with the Bayes truth | now     | Posterior, score and exact Bayes error: general and used often                                           |
| DS-6 `moons` spacing                       | now     | One option                                                                                               |
| DS-7 `contextualSbm` by edge probabilities | now     | The usual parametrisation                                                                                |
| DS-8 pinwheel with labels, Gaussian ring   | now     | Small                                                                                                    |
| DS-9 time series                           | next    | AR regimes and uneven sampling are general; the ECG record and the motif series are site                 |
| DS-10 classification tasks                 | site    | `checkerboard` is engine, small                                                                          |
| DS-11 regression curves                    | now     | One `curve({ fn, range, design, n, noise })` replaces most of the list                                   |
| DS-12 data verbs                           | now     | `shuffle`, label noise on any dataset, resampling to a prevalence                                        |
| DS-13 to DS-15                             | later   | Knobs on demand                                                                                          |

### Stepped algorithms

| ID                              | Verdict      | Note                                                                                                                                                                                             |
| ------------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| ST-1 ILP traces                 | later        | On the sub-step events (change 4); event counts as aifn had them are dropped                                                                                                                     |
| ST-2 rule learners              | later        | On the sub-step events; CBA, BRCG and C4.5 rules are new methods, judged one at a time                                                                                                           |
| ST-3 Bayesian optimisation loop | next         | One algorithm with the posterior in its state; batch, constraints and forests later                                                                                                              |
| ST-4 traces                     | now and site | HMC trajectory recording and decoding records (beam tree, distributions) are engine; the scan and flash-attention steppers are illustrations (site); the clutter EP is already a showcase lesson |
| ST-5 linear-model steps         | later        | `SGDRegressor` stepping first; the ridge hypergradient is site (autodiff has the implicit gradient)                                                                                              |
| ST-6 TPE, schedules, PBT        | next         | TPE and a schedule simulator; BOHB and PBT later                                                                                                                                                 |
| ST-7 unification and SLD steps  | later        | On the sub-step events                                                                                                                                                                           |
| ST-8 AdaBoost staged decisions  | now          | Gradient boosting has `stagedDecisionFunction`; AdaBoost should too                                                                                                                              |
| ST-9 CMA-ES population          | now          | Two fields on the state                                                                                                                                                                          |

### Neural networks and training

| ID                             | Verdict       | Note                                                                                                                                                                                          |
| ------------------------------ | ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| NF-1 cost models               | next          | Parameters, multiply-adds and receptive field from a spec or a shape-only pass; the LLM serving and fine-tuning calculators are site                                                          |
| NF-2 layers                    | now and later | GATv2 as a `gatConv` variant, PairNorm, DropEdge and stochastic rounding in `quantise` are small; deformable convolution, capsules and DiffPool later; coverage and capacity helpers are site |
| NF-3 recurrent and state-space | later         | Delta rule, RG-LRU, mLSTM and HiPPO are real layers, added if the sequence chapter grows; the parity and scan-order helpers are site                                                          |
| NF-4 attention                 | now and later | Mask builders (sliding, dilated, strided, global, BigBird) now; `linearAttention` exists and gains its states; random features, LSH, Linformer and Nyström later                              |
| TR-1 classifiers and probes    | next and site | An `mlpClassifier` estimator (scikit-learn parity) is engine; the dual encoder, grokking and low-rank runs are site on the trainer                                                            |
| TR-2 generative models         | have and site | `alternatingAlgorithm` and the generative losses exist; the flow guides exist in `probprog`; a mixture density network is engine, later                                                       |
| TR-3 physics-informed networks | site          | On the trainer with phases; the PDE losses exist                                                                                                                                              |
| TR-4 to TR-7                   | site          | On the trainer; `vectorQuantise`, `ODEBlock` and the preference losses exist                                                                                                                  |

### Semi-supervised, statistics and learning

| ID                                 | Verdict      | Note                                                                                                       |
| ---------------------------------- | ------------ | ---------------------------------------------------------------------------------------------------------- |
| SS-1 self-training state           | next         | Per-round state and the per-class criteria on the existing algorithm                                       |
| SS-2 `predictProba`                | have and now | `multinomial` has it; the binomial linear model gets it too                                                |
| SS-3 exact label propagation       | now          | The harmonic solution (Zhu et al. 2003) and the closed form of label spreading                             |
| SS-4 to SS-7                       | later        | Semi-supervised EM is a small option on the Gaussian mixture EM when a note needs it                       |
| SP-1 closed forms                  | site         | Short formulas                                                                                             |
| SP-2 P-splines on a fixed range    | now          | A `range` option on the basis; the GAM fit gives edf and GCV                                               |
| SP-3 bounded sample means          | site         |                                                                                                            |
| SP-4 Kolmogorov-Smirnov details    | now          | Expose the exact law (`kstwo`) and the statistic's location and sign                                       |
| SP-5 model comparison              | have and now | WAIC, LOO, stacking and pseudo-BMA exist; add DIC                                                          |
| SP-6 null law on exact tests       | later        | Optional                                                                                                   |
| SP-7 quasi-random designs          | now          | `sobol` exists; scrambled Halton and the star discrepancy                                                  |
| LM-1 studies                       | site         | `NestedResult` exposing its folds is engine, small                                                         |
| LM-2 preprocessing and calibration | now and next | ZCA whitening and SMOTE provenance now; the transformed-target regressor next; Dirichlet calibration later |
| LM-3 ridge LOO and GCV over a grid | now          | One SVD (scikit-learn `RidgeCV`)                                                                           |
| LM-4, LM-5                         | later        |                                                                                                            |

### Dynamics, tuning, ratings, graphs and the long tail

| ID                                  | Verdict       | Note                                                                                                                                                                    |
| ----------------------------------- | ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| DY-1, DY-2, DY-6                    | site          | Figure helpers; the maps need P-7, not new functions                                                                                                                    |
| DY-3 control and filtering builders | later         | A constant-velocity model builder is small and general                                                                                                                  |
| DY-4 changepoints and alignment     | now and later | DTW with squared cost now; LB_Keogh and BOCPD regression segments later                                                                                                 |
| DY-5 multistep stability            | later         | Small                                                                                                                                                                   |
| TU-1 acquisitions                   | next          | Max-value entropy search, q-EI and two-objective EHVI, with ST-3                                                                                                        |
| TU-2 study analysis                 | later         | fANOVA is a method; the rest is site                                                                                                                                    |
| TU-3 multi-fidelity GP              | later         |                                                                                                                                                                         |
| RP-1 ratings                        | next          | TrueSkill through time by EP: the pieces exist (`trueskillUpdate`, the skill models, the EP engine) and it shows the engine's strength; the chess-site ladders are site |
| RP-2 grid worlds                    | now           | A grid world from ASCII rows; the named maps are site                                                                                                                   |
| RP-3 switch doubly robust           | later         | Small                                                                                                                                                                   |
| GR-1 graphs                         | now and later | Link-prediction heuristics (NetworkX parity) now; rewiring and temporal graphs later                                                                                    |
| GR-2 Weisfeiler-Leman               | next          | Joint refinement across graphs is the standard test; 2-FWL and subgraph bags later                                                                                      |
| LT-5 non-convex thresholding        | now           | SCAD, MCP and hard-threshold prox operators                                                                                                                             |
| LT-1 to LT-4, LT-6, LT-7            | later         |                                                                                                                                                                         |
| LT-8 smaller wishes                 | site          | Each judged when the file is touched                                                                                                                                    |

## Order of work

1. Recheck the bugs and the timed rows on `main` (it is 178 commits past 0.1.13).
2. Fix B-1 to B-8 and the per-step copies.
3. Measure the cost of one op on small tensors and write the fast-path design (change 3), then the paths (P-7, P-1,
   P-2, P-3, P-8).
4. The small core additions marked **now**, in one batch.
5. The trainer with any loss, readouts and phases (change 5), and `mlpClassifier`.
6. The Bayesian optimisation loop with its acquisitions (ST-3, TU-1), then TPE and the schedule simulator (ST-6).
7. TrueSkill through time by EP (RP-1) and Weisfeiler-Leman across graphs (GR-2).
8. The sub-step event design (change 4), then the logic and rule traces a note asks for.
9. The cost model (NF-1) and neural layers, as the notes ask for them.

## Decisions

**D1. Figure code lives in the site.**
Recommendation: ml-concepts keeps compute modules that compose engine calls; the engine takes general methods only.
For: removes about half the list; keeps the engine's surface general and tested against references; figures can move
without waiting for an engine release.
Against: the site holds more code to maintain; the ml-concepts rule "the engine owns the maths" has to change; a helper
written in two notes may be duplicated until it is promoted.

**D2. No parity with aifn.**
Recommendation: re-run seeded results on omai and re-quote them in the prose.
For: frees the engine from another engine's random streams and quirks; a reference (scipy, scikit-learn) is a better
standard than a predecessor.
Against: prose that quotes numbers has to be revisited; figures may differ from their earlier pictures.

**D3. Speed at the root, not scalar twins.**
Recommendation: reduce per-call overhead for small tensors and remove per-step copies; add a scalar path only after a
measurement.
For: one fix speeds every caller; no second API to keep in step.
Against: it may not close a 100x gap for scalar loops; the figures wait for a measurement first.

**D4. One sub-step event mechanism.**
Recommendation: algorithms emit typed events within a step into the trace.
For: one design serves ILP, rule learners, unification, beam search and tree search; the player reads one shape.
Against: a design change in `trace` before any of those traces lands.

**D5. A trainer that takes any loss.**
Recommendation: extend `fit` with a loss over the parameters and a batch, readouts at chosen steps and phases.
For: one extension turns seven trainer requests into site compositions.
Against: the site writes more training setup; a bespoke trainer per model would give each figure exactly its readouts.
