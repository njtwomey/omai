# Periodic engine review, December 2026: pass 2, area 2, the models in learn

Worktree agent-dx6-contract at 89ecf8b49 (after design stages 1 to 6), local only. Read, measured and probed. Nothing in
any repository was changed. Probes and their outputs are in
/private/tmp/claude-501/s/270216840478/scratchpad/review/probes/pass2/. Python references are scikit-learn 1.9.1, scipy
1.18.1 and numpy 2.5.4 from the repository's .venv. Paths are relative to packages/engine/src/lib unless they start with
packages/ or docs/. Pass 1 is docs/code-review/findings/periodic-2026-12-pass1.md (F1 to F17). The design review is
periodic-2026-12-design.md (D1 to D9).

## 1. Summary

**learn is still the largest model domain, and it is now six domains in one folder.** After stage 5 it no longer holds the
estimator protocol, but it holds 64,700 lines in 129 files, 145 indexed estimators and 43 algorithms. They fall into six
families: the scikit-learn toolkit (preprocessing, model selection, composition, calibration, conformal prediction,
feature selection), classical models (neighbours, naive Bayes, discriminants), 37 neural-network models, semi-, weak-
and active supervision, recommenders, and a mix of shift, drift, privacy and theory. The network models make up 15,200
lines and 59 of the 65 imports of nn from learn. 32 of their 37 estimators have no reference fixture.

**The core of the toolkit is correct.** Of 55 comparisons with scikit-learn, 47 agree to 1e-6 (or raise the same error). 4 differ because of scikit-learn's own artefacts, and 4 are findings below (P2-04, P2-07 and P2-15 twice). The comparisons cover the scalers,
power and quantile transforms, binning, polynomial features, imputers, the neighbours (ties and exact matches
included), the four naive Bayes families, LDA and QDA (shrinkage and regularisation too), Platt and isotonic calibration,
k-fold and stratified k-fold, the univariate scores, the dummies, the conformal quantile, one-vs-rest and one-vs-one,
cross-validation scores, self-training and label propagation. Seeds, seek and fork behave on every sampled family. Pass
1's F1, F2 and F3 no longer reproduce in learn.

**Inputs are not checked the same way by every base.** The classical models reject NaN, a non-finite target, an empty
matrix and a wrong number of columns, all with the same clear messages. The trainer base (nn/trainer), on which 37 learn
estimators stand, checks none of these. A NaN or infinite target becomes a class of its own, and a single class gets a
probability matrix with two columns.

**Construction is one form in the documentation and five in the code.** A misspelt option is kept and ignored by one
estimator and dropped by another. Wrong types and unknown strategies are accepted. Resamplers have no hyper and no
with. varianceThreshold takes a bare number. Wrappers take the base estimator either as the first argument or inside the
options, and the slot has four names. This is the stage-6 leftover. In learn it shows up as 437 per-field defaults in
72 files plus 55 spreads of a defaults object, with no check of names anywhere (estimator/options.ts:40).

**The end status is set by how a loop stops, not by what happened.** Every algorithm that counts rows, problems or
edges returns converged from done. The staged wrappers (one-vs-rest, one-vs-one, output codes, the multilabel and
multi-output wrappers) report converged even when every member stopped at its budget. They also do not nest their
members' runs, while calibratedClassifierCV does both correctly. The stage-6 rule is in the summary of estimator but
nothing enforces it on done.

**The solver is a slot in some estimators and not in their siblings.** Neighbourhood components analysis, LMNN, KLIEP
and uLSIF take a solver from smoothSolvers. puClassifier, labelProportionClassifier, meanMapClassifier and
entropyMinimisation call L-BFGS directly. plattScaling and betaCalibration run a private Newton loop that stops
silently after 100 iterations.

Counts: 7 design issues; 18 defects (5 bugs, 6 risks, 7 nits), 16 CONFIRMED (15 by probe, 1 by reading) and 2 PLAUSIBLE by reading;
9 decisions.

## 2. The map of learn after stages 5 and 6

### 2.1 What it holds

| Family                                                                                                                                                 | Lines  | Estimators                   | Without a reference fixture | Imports of nn |
| ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------ | ---------------------------- | --------------------------- | ------------- |
| Toolkit: compose, multiclass, multilabel, multi-output, calibration, conformal, feature selection, scoring, sweep, dummy                               | 12,518 | 30                           | 5                           | 2             |
| preprocessing/ (scalers, encoders, features, imputers, resamplers)                                                                                     | 7,627  | 35                           | 5                           | 0             |
| model-selection/ (splitters, cross-validation, searches, criteria, thresholds)                                                                         | 5,264  | 2                            | 0                           | 0             |
| Classical models: neighbours, naive Bayes, discriminants, prototypes, metric learning, ML-kNN                                                          | 5,059  | 15                           | 4                           | 0             |
| Neural-network models: mlp, kan, autoencoders, VAEs, contrastive, few-shot, graph networks, neural ODE, PINNs, Bayes by backprop, continual, federated | 15,170 | 37                           | 32                          | 59            |
| Semi-, weak and active supervision; coresets                                                                                                           | 7,907  | 17                           | 11                          | 0             |
| Recommenders, link prediction, click models, similarity                                                                                                | 2,882  | 9                            | 6                           | 1             |
| Shift, drift, density ratio, domain adaptation, privacy and its attacks, DP-SGD, learning theory, knockoffs, selective inference                       | 8,321  | 0 (algorithms and functions) | n/a                         | 3             |
| Total                                                                                                                                                  | 64,748 | 145                          | 63                          | 65            |

160 test files sit next to them, 35 of them golden. learn imports 25 domains. Most imports go to estimator (258),
tensor, base, random, trace and space. nn has 65.

### 2.2 What depends on it

22 domains import learn. Most of them import model-selection (109 import lines) or preprocessing (93). Eleven imports
reach private files:
- explain to learn/_shared.ts (6). runOptionsFor is the fitRunOptions of estimator under another name (stage 5 notes).
- mixture to learn/_classify.ts (3): classifierFromScores and scoredAnswers, helpers that turn scores into an answer.
- ensembles/stacking.ts to learn/_staged.ts (1): brokenFit and BROKEN_BASE.
- tune/estimators.ts to learn/model-selection/_candidate.ts (1).

All of these are contract-level helpers, and they belong in estimator. Outside the engine, three gallery recipes and
one proof of concept import omai-engine/learn.

Import closures, measured with probes/pass2/closure.mjs:

| Entry                        | Files | Lines   | Has nn |
| ---------------------------- | ----- | ------- | ------ |
| learn/index.ts               | 1,433 | 488,028 | yes    |
| learn/mlp.ts                 | 1,267 | 409,174 | yes    |
| learn/preprocessing/index.ts | 878   | 283,684 | no     |
| learn/neighbours.ts          | 861   | 274,956 | no     |
| estimator/index.ts           | 854   | 271,085 | no     |

D5 took nn out of the contract. But the contract itself loads 271,000 lines in 21 domains, among them optim, signal,
graph, text and sketches (closure2.mjs). Importing the learn barrel still loads nn. This is a note for area 1 and D5,
outside this pass.

### 2.3 Does the content belong there?

The toolkit, preprocessing and model selection are what the summary of learn describes, and they belong there. The
rest would each fit better elsewhere:
- The network models are estimators on nn's trainer base. They account for 59 of learn's 65 nn imports, and they are
  why the learn barrel loads nn.
- The recommenders and click models are a domain of their own.
- Drift detection belongs with streams or anomaly, and privacy, theory and knockoffs with their own subjects.

The summary of learn (learn/index.ts:1-5) still opens with "the estimator protocol", which moved out in stage 5. It
leaves out the networks, the recommenders and most of the rest.

## 3. What works and should be kept

- **Parity with scikit-learn where it counts.** These agree to 1e-6 (ref.mjs against ref.py, cmp.mjs against cmp.py,
  cal2.mjs against cal2.py, mlp-lda.mjs against lda_ref.py):
  - StandardScaler, MinMaxScaler and MaxAbsScaler on a constant and a zero column; RobustScaler; Normalizer with a zero
    row; Yeo-Johnson and Box-Cox.
  - KBinsDiscretizer (quantile and uniform strategies); PolynomialFeatures, interaction-only too.
  - SimpleImputer (mean, median, most frequent with a tie); KNNImputer.
  - kNN classification with a vote tie; kNN regression with exact-match distance weights and distance ties;
    NearestCentroid with shrinkage.
  - Gaussian, multinomial, complement and Bernoulli naive Bayes; LDA (plain, auto shrinkage, singular within-class
    covariance); QDA with regParam.
  - Platt scaling (against _sigmoid_calibration); isotonic calibration; CalibratedClassifierCV over LDA (sigmoid and
    isotonic).
  - KFold and StratifiedKFold; f_classif with a constant feature; chi2; f_regression.
  - The dummy prior, median and quantile; the split-conformal quantile.
  - cross_val_score; one-vs-rest probabilities; one-vs-one predictions; SelfTrainingClassifier; LabelPropagation; and
    LabelSpreading wherever scikit-learn returns a number.
- **The classical models validate their input in one way.** naiveBayes, discriminantAnalysis, the neighbours,
  nearestCentroid and prototypeClassifier each reject an empty matrix, NaN in x, a non-finite target, NaN in a query
  and a wrong number of columns. The messages name the estimator and the row and column (edges-clf.mjs). This comes from
  estimator/validation.ts, and it is the model to copy.
- **Repeatability holds.** With the same key, mlp (full batch and minibatch), dummy stratified, selfTraining,
  calibratedClassifierCV with shuffled folds, kan and Bayes by backprop give the same model, and another key gives
  another. A session run to its end equals fit. Seeking to step k equals advancing to k. A fork without a seed
  continues the straight run, and a fork with a new seed changes the minibatch draws (repeat.mjs, repeat2.mjs,
  f3.mjs, f2.mjs). Pass 1's F1 (trainer fork seeds), F2 (stabilitySelection) and F3 (seek without serialise on
  puClassifier and entropyMinimisation) no longer reproduce.
- **calibratedClassifierCV is the composite done right.** It passes parent to every member's fit, so the members'
  runs nest under its run (one calibrated-classifier/fit run with three entropy-minimisation runs under it). It also
  carries a member's completed status and reason up to its own end (ovr-status.mjs).
- **The solver slot where it was applied.** neighbourhoodComponentsAnalysis (metric-learning.ts:383,
  smoothSolverConfig), largeMarginNearestNeighbour (familySolvers, metric-learning.ts:660), KLIEP and uLSIF
  (density-ratio.ts:427, 705) and nceEstimator (noise-contrastive.ts:144) take any solver of smoothSolvers.
- **Plain fits stay cheap.** The row-streamed fits (naiveBayes, discriminantAnalysis, kNN) cost 5 to 22 ms on 2,000
  rows and record two events when nothing is watched (cost.mjs). The per-row steps appear only in a session.

## 4. Design issues, ranked

### 4.1 Hyperparameters are not checked, and construction has five shapes (the stage-6 leftover)

**What.** Stage 6 made estimatorOptions the one entry for hyperparameters (estimator/options.ts:33-41), but it checks
only that the argument is an object. It then applies the estimator's own update, or else returns { ...base, ...given }.
Nothing compares the names or types with the declared hyper. Under it, learn's factories merge their defaults in two
ways: a spread of a defaults object (55 times in 37 files) or per-field hyper.x ?? value (437 reads in 72 files). They
do not agree on what an unknown name does. Construction itself takes five shapes:
- factory(hyper) with every default visible in hyper: kNeighboursClassifier().hyper lists all six.
- factory(hyper) with only what was given in hyper: selectKBest({ k: 1 }).hyper is { k: 1 }.
- factory(bare number) whose hyper is empty: varianceThreshold(threshold = 0), feature-selection.ts:331.
- wrapper(base, hyper) for oneVsRest, oneVsOne, selfTraining, s3vm, coTeaching, selfPacedLearning, elkanNoto,
  multipleInstanceSvm, the multilabel and multi-output wrappers, ensembleOfChains and rakel; and wrapper({ estimator,
  ... }) for calibratedClassifierCV, both threshold classifiers, rfe, rfecv, sequentialFeatureSelector, selectFromModel,
  attributeClassifier and iterativeImputer. The slot is named base, estimator, regressor (transformedTargetRegressor) or
  selector (stabilitySelection).
- resampler(options) with no hyper and no with: smote, editedNearestNeighbours, nearMiss, smoteEnn and the others
  (resampler-hyper.mjs: smote().hyper is undefined, typeof smote().with is 'undefined').

**Evidence** (options.mjs, edges-clf.mjs, ref.mjs, resampler-hyper.mjs):
- kNeighboursClassifier({ nNeighbours: 1 }) keeps nNeighbours in hyper and fits with nNeighbors 5: it predicts 1 at
  0.4, where k = 1 gives 0. The API's names are British (kNeighboursClassifier, neighbours.ts) but the option is
  American (nNeighbors), so the misspelling is likely.
- standardScaler({ withMeen: false }) drops the unknown name: hyper is { withMean: true, withStd: true }.
- standardScaler({ withMean: 'no' }) centres the data, because the string is truthy.
- dummyClassifier({ strategy: 'nope' }) fits, and predictProba returns rows of zeros (finding P2-05).
- mlpClassifier({ epoch: 3 }) trains for 200 epochs.
- varianceThreshold({ threshold: 0.5 }) throws "no feature has variance above [object Object]".
- calibratedClassifierCV(naiveBayes(), { cv: 2 }) fails at fit with "stratifiedKFold: n_splits=5 exceeds the members
  of every class".
- The iterative base does check its configuration against the hyperSpace: kNN with nNeighbors 0, -1 or 2.5 throws "the
  configuration is outside the method's space". But the message names no option, and the space is built around the
  current value (neighbours.ts:702 int(1, Math.max(50, h.nNeighbors))), so the check is a side effect of the search space.

**Consequence.** A typo or a wrong type changes the model with no error. Searches cannot vary what is not in hyper
(varianceThreshold's threshold, a resampler's k). Generic tools such as clone with changes, a page's controls or a
search over a pipeline's steps work for some estimators and not for their siblings.

**Options.**
(a) Make estimatorOptions strict. The allowed names are the keys of the defaults (every factory passes its full
defaults), checked against the declared hyperSpace for types and ranges. An unknown or ill-typed option throws an
OmaiError naming the option. Resamplers and positional factories move to the same form.
(b) Warn on unknown names and keep going.
(c) Leave it as it is.

Recommendation: (a). For: one change at the edge, in a function every base already calls. The defaults are already
there in most factories, and it turns silent typos into errors. Against: every factory has to pass its full defaults
(the per-field ?? defaults move into the defaults objects), and some estimators carry extra keys on purpose (the slot
of a wrapper, metricOptions), so the allowed names need declaring.

### 4.2 The end status follows the mechanism, not the meaning

**What.** The rule of stage 6 (estimator/index.ts) says converged means the estimator's own stop test held, and that
a count or a budget ends completed with a reason. In practice, done decides the status, and many done functions return
'converged' when a count is reached:
- _classify.ts:140, rowsAlgorithm: every row is read. Used by the neighbours, discriminantAnalysis and others.
- naive-bayes.ts:456 and 1158: every row is read.
- naive-bayes.ts:917: the tree has d - 1 edges.
- _staged.ts:74: every problem of one-vs-rest, one-vs-one, output codes, nested dichotomies or the multilabel and
  multi-output wrappers is solved.
- weak-supervision.ts:1848: elkanNoto.
- hart-condensing.ts:178 ends 'stopped' when it reaches its cap, but the rule keeps stopped for a stop from outside.

The staged wrappers also fit their members without parent (_staged.ts:57: fit(..., { key, explain: false })). So the
members' runs and statuses are lost, and only brokenFit is checked.

**Evidence** (status.mjs, runs.mjs, ovr-status.mjs):
- kNeighboursClassifier and naiveBayes fits end converged with no reason.
- oneVsRest(entropyMinimisation({ maxIter: 1 })) ends converged with no reason and no nested run, although the base
  alone ends completed: "maximum number of iterations (3) reached".
- calibratedClassifierCV of the same base ends completed with that reason and nests three member runs.
- R4 cannot catch any of this: converged needs no reason.

**Consequence.** For these estimators the tape says more than is true. A one-vs-rest model whose members did not
converge reports convergence. Siblings that do the same job (calibratedClassifierCV against oneVsRest) report
differently.

**Options.**
(a) Make status a property of the run's meaning. A count returns completed with a reason. Composites take the worst of
their members' statuses (diverged, then completed, then converged) and pass parent to every member's fit, through one
helper in estimator (memberFit) used by _staged.ts, calibration, compose and the selection wrappers.
(b) Add a conformance rule: an algorithm whose done fires on a count (detectable as no metric of kind change or
stationarity, plus a fixed budget) must end completed.
(c) Leave it.

Recommendation: (a), with (b) as its test. For: the rule already exists in words, the fix is local (seven done
functions and one helper), and calibratedClassifierCV shows the working shape. Against: about 40 run schemas and tapes
move from converged to completed, and pinned examples are retaken.

### 4.3 learn mixes six families, and the network models pull nn into it

**What.** See 2.1. The neural-network family is 15,170 lines, 37 estimators and 59 of the 65 nn imports. The
recommenders, the privacy attacks, the drift detectors and the learning theory are unrelated subjects in one flat
folder of 95 files. Four helpers that other domains need are private files of learn (2.2).

**Consequence.** The learn barrel loads nn (488,000 lines against 284,000 for preprocessing), the summary no longer
describes the domain, and a reader cannot tell where a new estimator goes. docs/structure.md has to explain the mix.

**Options.**
(a) Move the network models to a domain beside nn (nn/models, or a domain such as networks that depends on nn), and
the recommenders and click models to one of their own. Move _classify's scoredAnswers and classifierFromScores,
_staged's brokenFit and _shared's runOptionsFor into estimator, where explain, mixture and ensembles can import them
publicly. Leave drift, privacy and theory for a later pass.
(b) Only the helpers.
(c) Leave it.

Recommendation: (a), in two steps: the helpers first (small), then the networks. For: learn becomes the toolkit its
summary describes. The 11 private imports end, and the toolkit stops loading nn. Against: about 40 files move, docs and
the agent index change, and the pocs and recipes that import kanRegressor and mlp from learn change their imports.

### 4.4 "A model is an objective, the solver is a slot" is applied unevenly

**What.** These siblings take their solver from smoothSolvers or familySolvers:
- neighbourhoodComponentsAnalysis, metric-learning.ts:383.
- largeMarginNearestNeighbour, metric-learning.ts:660.
- KLIEP and uLSIF, density-ratio.ts:427, 705.
- nceEstimator, noise-contrastive.ts:144.

These are fused to one solver:
- puClassifier (weak-supervision.ts:1610), labelProportionClassifier (:2042), meanMapClassifier (:2261) and
  entropyMinimisation (semi-supervised.ts:2524) call lbfgsAlgorithm directly.
- plattScaling and betaCalibration use logisticNewton (calibration.ts:197-238). This is a loop of 100 iterations,
  not an Algorithm, so it is not traced, and it returns its last iterate without saying whether it converged.
- svdppRecommender is SGD only (pass 1).

There are hidden loops as well:
- labelModel computes its class priors with 25 fixed EM iterations inside params (weak-supervision.ts:1111). They are
  not on the tape and their convergence is not checked.
- pairwiseCoupling iterates up to max(100, k) times (coupling.ts:82). It is a prediction-time routine and acceptable.

**Consequence.** The objective of a PU or label-proportion classifier cannot be solved any other way, and its tape
shows L-BFGS's internals (solver/pairs, solver/curvature) rather than the risk the model minimises (tape.mjs:
puClassifier logs solver/loss, gradNorm, step, nfev, alpha, pairs, x, grad, lineSearch and curvature). A Platt map
that stopped at 100 iterations looks like one that converged.

**Options.** (a) Expose each of the four objectives as a SmoothProblem with solver from smoothSolvers, as
metric-learning.ts does, and make logisticNewton a mode of a calibration familySolvers table (Newton as the default)
that runs as an Algorithm. (b) Keep the solvers and report non-convergence. Recommendation: (a). For: it is the
repository's own rule, the pattern is in the same domain, and the calibrators gain a tape. Against: plattScaling is a
plain function and not an estimator, so it needs a run to record into, and the four objectives need a SmoothProblem
wrapper each.

### 4.5 Input validation is owned by the base, and the trainer base has none

**What.** estimator/validation.ts gives requireTargets, encodeLabels and matrixView, and every observable base that
uses them rejects bad input. The trainer base reads classes with [...new Set(toFlat(y))].sort((a, b) => a - b). This
line appears twice: nn/trainer/observable-trainer.ts:327-329 and nn/trainer/_define-trainer.ts:270-272. mlp.ts:118
sizes the output layer as Math.max(2, distinct labels). Neither checks that targets are finite or x is free of NaN.
The semi-supervised estimators read -1 as "unlabelled" (semi-supervised.ts:130). With labels in float64, -1 is a valid
class for every other classifier.

**Evidence.** Defects P2-01, P2-02 and P2-10 (trainer-edges.mjs, labels.mjs).

**Consequence.** The same data gives an error from naiveBayes, a NaN class from mlp, and a different model from
labelSpreading.

**Options.** (a) The trainer base calls requireTargets and encodeLabels (the label encoder), and matrixView for x,
like the observable bases. One-class data either throws, as semiSupervisedClassifier does, or gets one output. (b) A
validation wrapper declared per kind, applied by every base (the D7 idea for losses, applied to estimators).
Recommendation: (a) now, (b) when D7's valueTypes wrapper exists. For: the helpers exist, and the fix sits in one base
for 37 estimators. Against: a few planted tests that pass odd labels may need new data.

### 4.6 Option vocabulary drift

**What.**
- The iteration budget is called maxIter in 6 learn files, maxIterations in 6, iterations in 6, nIter in 2 and
  maxSteps in s3vm. Some files use two names: weak-supervision.ts uses maxIter and iterations, density-ratio.ts
  iterations and maxIterations, preprocessing/imputation.ts maxIter and nIter. optim's own summary
  (optim/index.ts:15-17) says maxIterations is the name and maxSteps is the run's cap.
- The neighbour count is nNeighbors under British estimator names.
- entropyMinimisation caps its run at maxIter + 2 (semi-supervised.ts:2484), so its reason reports 3 when the user
  asked for 1.

**Consequence.** With 4.1 unfixed, a wrong guess at a name is silent. With 4.1 fixed, it becomes an error, which is
better, but the inconsistency remains.

**Options.** (a) One name per concept (maxIterations, tol, nNeighbors or nNeighbours), renamed with a codemod, with the
old names rejected by 4.1(a) with a "did you mean" message. (b) Accept aliases. Recommendation: (a). For: the optim
convention already exists. Against: it breaks callers, though external use is not a goal.

### 4.7 Reference coverage of the new estimators

**What.** 63 of 145 estimators are named in no golden test. They are concentrated in the networks (32 of 37), semi-
and weak supervision (11 of 17) and the recommenders (6 of 9). Most of the networks have no deterministic reference,
but several of the rest have one in the .venv already: imbalanced-learn (installed) for smoteEnn and smoteTomek with a
fixed neighbour set, numpy closed forms for laplacianRls, kernelFisherDiscriminant, prototypeClassifier, the echo state
network's ridge readout, itemKnn and userKnn similarities, popularityRecommender and elkanNoto's c, and mapie
(installed) for the conformal variants.

**Recommendation.** Fixtures for the closed-form ones. Planted-structure property tests (as kan.planted.test.ts does)
for the networks.

### Judgement on float64 labels (stage 6)

Keep float64. Labels are the classes as given, which is scikit-learn's behaviour: 0.1 + 0.2 and 0.3 are two classes
in both (labels.mjs). labelEncoder returns float64 codes. The costs are small: int32 label channels on fit tapes
(spectral, dtw-kmeans, dp) disagree with float64 predictions, and the -1 sentinel of the semi-supervised estimators
collides with a valid class (P2-10). The sentinel is the part to fix (decision P2-D7).

## 5. Defects, ranked

### P2-01. Trainer-base classifiers turn a NaN or infinite target into a class and accept NaN inputs

- Where: nn/trainer/observable-trainer.ts:327-329 and nn/trainer/_define-trainer.ts:270-272 (classesOf); learn/mlp.ts,
  kan.ts, bayes-by-backprop.ts, neural-ode.ts, semi-supervised-network.ts.
- Category: correctness. Severity: bug. CONFIRMED.
- Failure: x has six rows, y = [0, NaN, 1, 1, 0, 1]:
  - mlpClassifier gives classes [0, NaN, 1], a three-column predictProba, and predicts NaN for [[0, 1], [5, 5]]. The
    fit ends completed, "all 2 epochs done".
  - kanClassifier, bayesByBackpropClassifier and neuralOdeClassifier do the same.
  - y with Infinity gives classes [0, 1, Infinity], and kanClassifier predicts Infinity. semiSupervisedClassifier
    accepts Infinity.
  - NaN in x is accepted: mlp predicts class 0, and the regressors predict NaN.
  - naiveBayes, the neighbours and the discriminants throw "targets must be finite" and "NaN at row 0, column 0".
- Evidence: probes/pass2/trainer-edges.mjs, status.mjs, mlp-lda.mjs.
- Fix: in the trainer base, read targets with requireTargets and the classes with encodeLabels, and check x with
  matrixView (estimator/validation.ts), as the observable bases do. Keep one classesOf.

### P2-02. A one-class fit of a trainer classifier gives two probability columns for one class

- Where: learn/mlp.ts:118 (classCount = Math.max(2, ...)); the same in kan, bayes-by-backprop and neural-ode.
- Category: correctness. Severity: bug. CONFIRMED.
- Failure: y = [1, 1, 1, 1] gives classes [1] and predictProba([[0, 1]]) = [0.40, 0.60]. Column 0 belongs to class 1
  and column 1 to nothing. Its width does not match classes, so scorers that pass labels (neg_log_loss, roc_auc_ovr)
  read the wrong column. scikit-learn's MLPClassifier fits one class and returns one column of ones. prototypeClassifier
  returns [1]. semiSupervisedClassifier throws.
- Evidence: trainer-edges.mjs, mlp-lda.mjs.
- Fix: either throw for fewer than two classes, as semiSupervisedClassifier does, or return a one-column matrix of
  ones as scikit-learn does. Never return more columns than classes.

### P2-03. The staged wrappers report converged when their members did not converge, and do not nest their members' runs

- Where: learn/_staged.ts:57 (members fitted without parent) and :74 ('converged' whenever no member is broken). Used
  by oneVsRest, oneVsOne, outputCode, nestedDichotomies, binaryRelevance, classifierChain, labelPowerset,
  multiOutputClassifier and multiOutputRegressor, regressorChain and independentOutputs.
- Category: observability. Severity: bug. CONFIRMED.
- Failure: entropyMinimisation({ maxIter: 1 }) alone ends completed, "maximum number of iterations (3) reached".
  oneVsRest of the same base ends converged with no reason, and its tape holds one run (its own). In
  calibratedClassifierCV the same base nests three member runs and ends completed with the reason.
- Evidence: probes/pass2/ovr-status.mjs, runs.mjs.
- Fix: fit members with innerFitOptions(options, key, options.parent), as calibration.ts does, and end with the worst
  member status: completed with the members' reason, or diverged.

### P2-04. kBinsDiscretizer with strategy 'kmeans' leaves an empty bin

- Where: learn/preprocessing/features.ts:547-556 (kmeansCodebook from uniform centres, an empty cluster kept at its
  starting place).
- Category: correctness. Severity: bug. CONFIRMED against scikit-learn.
- Failure: x = [0, 0, 0, 0, 1, 2, 3, 3, 10], nBins 3:
  - omai's edges are [0, 3.0625, 7.5, 10] and the codes [0, 0, 0, 0, 0, 0, 0, 0, 2]. Bin 1 is empty because its
    centre stayed at 5.
  - scikit-learn's edges are [0, 1.433, 6.333, 10] and its codes [0, 0, 0, 0, 0, 1, 1, 1, 2].
- Evidence: probes/pass2/ref.mjs, ref.py, kbins.mjs, ref2.py.
- Fix: run the 1-D k-means with empty-cluster relocation, as scikit-learn's KMeans does (move an empty centre to the
  point farthest from its centre), or reuse cluster's kMeans for the 1-D case. Add the case to the features fixture.

### P2-05. dummyClassifier accepts an unknown strategy and returns rows of zeros as probabilities

- Where: learn/dummy.ts:58-75 (switch with no default); estimator/options.ts:40.
- Category: correctness. Severity: bug. CONFIRMED.
- Failure: dummyClassifier({ strategy: 'nope' }) fits. predictProba gives all-zero rows that are not distributions,
  and predict returns the first class: 0, where the prior rule gives 1 on y = [0, 0, 1, 1, 1]. scikit-learn raises.
  dummy.ts:54 also builds the matrix with new Array(n * k).fill(0), which the no-hand-built-arrays rule forbids.
- Evidence: probes/pass2/options.mjs.
- Fix: throw for a strategy outside the five (or let 4.1(a) do it), and build the probabilities with tensor ops.

### P2-06. Unknown option names are accepted, and treated in two different ways

- Where: estimator/options.ts:33-41; the factories (for example neighbours.ts:697, preprocessing/scalers.ts).
- Category: design. Severity: risk. CONFIRMED.
- Failure: kNeighboursClassifier({ nNeighbours: 1 }) keeps the misspelt key and uses k = 5: predict([[0.4]]) gives 1
  where k = 1 gives 0. standardScaler({ withMeen: false }) drops the key. mlpClassifier({ epoch: 3 }) trains 200
  epochs. naiveBayes({ likelihod: 'bernoulli' }) stays Gaussian.
- Evidence: options.mjs.
- Fix: decision P2-D1.

### P2-07. Construction shapes differ among siblings; varianceThreshold takes a bare number and cannot be tuned

- Where: learn/feature-selection.ts:331 (varianceThreshold(threshold = 0), hyper {}); calibration.ts:800 against
  multiclass.ts:266; preprocessing/resampling.ts:131-595 (resamplers have no hyper and no with).
- Category: design. Severity: risk. CONFIRMED.
- Failure: varianceThreshold({ threshold: 0.5 }) throws "no feature has variance above [object Object]".
  varianceThreshold(0.5).hyper is {}, so no search can vary it. calibratedClassifierCV(naiveBayes(), { cv: 2 }), the
  shape oneVsRest takes, fails at fit with a stratifiedKFold message. smote().hyper and smote().with are undefined.
- Evidence: ref.mjs, resampler-hyper.mjs, edges-clf.mjs.
- Fix: decision P2-D2.

### P2-08. Wrong types pass

- Where: estimator/options.ts:40; the direct bases have no type check.
- Category: correctness. Severity: risk. CONFIRMED.
- Failure: standardScaler({ withMean: 'no' }) centres the data ([[1], [3]] gives -1 for 1).
- Evidence: options.mjs.
- Fix: check types against the hyperSpace or the defaults (P2-D1).

### P2-09. Row-, edge- and problem-count fits end converged with no reason

- Where: learn/_classify.ts:140; naive-bayes.ts:456, 917, 1158; _staged.ts:74; preprocessing/hart-condensing.ts:178
  ('stopped' for a cap).
- Category: observability. Severity: risk. CONFIRMED.
- Failure: kNeighboursClassifier().fit and naiveBayes().fit end { status: 'converged' } with no reason. The rule in
  estimator/index.ts calls this a count: completed, "every row is read". R4 does not catch it, because converged needs
  no reason.
- Evidence: status.mjs, tape.mjs.
- Fix: decision P2-D3.

### P2-10. The semi-supervised estimators read -1 as unlabelled, so a {-1, 1} labelling silently becomes one class

- Where: learn/semi-supervised.ts:130 (UNLABELLED = -1), used by selfTraining, labelSpreading, labelPropagation and
  the other semi-supervised estimators.
- Category: correctness. Severity: risk. CONFIRMED.
- Failure: fully labelled data with y in {-1, 1}:
  - labelSpreading and selfTraining(naiveBayes) give classes [1] and predict 1 everywhere.
  - semiSupervisedClassifier throws "needs labelled rows of at least two classes".
  - kNN, naiveBayes, oneVsRest and calibratedClassifierCV return classes [-1, 1].
    scikit-learn has the same sentinel, so this is parity. But in a library whose labels are float64 values as given, -1
    is a common binary class.
- Evidence: labels.mjs.
- Fix: decision P2-D7 (NaN or an explicit unlabelled option). At least, throw when every row would be unlabelled for
  one class value while other rows are labelled.

### P2-11. Platt and beta calibration stop silently after 100 Newton steps and are not traced

- Where: learn/calibration.ts:197-238 (logisticNewton), 269, 310, 313.
- Category: observability. Severity: risk. PLAUSIBLE (read; the separable case is documented to return the last
  iterate).
- Failure: with targets 'labels' on separable scores, or on badly scaled scores, the loop ends at iteration 100 and
  returns beta with no status. The caller and the tape cannot tell this from convergence. The loop also runs on
  Float64Array buffers filled element by element.
- Fix: decision P2-D6 (a Newton mode run as an Algorithm, with a status in the calibrator's params).

### P2-12. labelModel estimates class priors with a fixed, untraced 25-step EM inside params

- Where: learn/weak-supervision.ts:1109-1119.
- Category: observability. Severity: nit. PLAUSIBLE.
- Failure: the priors come from 25 iterations whatever their change, computed after the run, so they are not on the
  tape and nothing reports whether they converged. The step builds new Array(k).fill(1 / k).
- Fix: make the prior refinement part of labelModelAlgorithm's state (or its own phase), with a tolerance.

### P2-13. kNN with nNeighbors above the number of rows is clamped silently

- Where: learn/neighbours.ts:513 (k = Math.min(h.nNeighbors, index.size)).
- Category: correctness. Severity: nit. CONFIRMED.
- Failure: nNeighbors 10 on 5 rows predicts with all 5. scikit-learn raises "Expected n_neighbors <= n_samples_fit".
  The clamp is useful while a session absorbs rows (the memory holds fewer than k), so it should apply only there.
- Evidence: options.mjs.
- Fix: throw at the end of fit when k exceeds the rows, and keep the clamp for intermediate steps.

### P2-14. entropyMinimisation's reason misstates the budget

- Where: learn/semi-supervised.ts:2484 (maxSteps: maxIter + 2).
- Category: observability. Severity: nit. CONFIRMED.
- Failure: maxIter 1 ends with "maximum number of iterations (3) reached".
- Evidence: ovr-status.mjs.
- Fix: report the user's budget, or make maxIter the number of solver iterations and keep the + 2 internal.

### P2-15. calibratedClassifierCV over naive Bayes differs from scikit-learn, because naiveBayes has a decisionFunction

- Where: learn/calibration.ts responseOf (fitted.decisionFunction ?? fitted.predictProba).
- Category: correctness (parity). Severity: nit. CONFIRMED.
- Failure: on 16 rows with cv 4, omai's sigmoid-calibrated probabilities are [0.675, 0.325, ...] and scikit-learn's
  are [0.755, 0.245, ...]. scikit-learn's GaussianNB has no decision_function, so it calibrates predict_proba[:, 1],
  while omai calibrates naiveBayes's log-odds. With LDA as the base, where both use the decision function, they agree
  to 1e-9.
- Evidence: cmp.mjs, cmp.py, cal2.mjs, cal2.py.
- Fix: document it in calibratedClassifierCV's TSDoc, or add a response option ('auto', 'decision', 'proba').

### P2-16. The summary of learn still says it holds the estimator protocol

- Where: learn/index.ts:1-5.
- Category: rule (self-documenting code). Severity: nit. CONFIRMED by reading.
- Fix: rewrite the summary for what learn holds after stage 5 (and after 4.3, if adopted).

### P2-17. rfe cannot wrap discriminantAnalysis

- Where: learn/feature-selection-wrappers.ts (rfe needs featureImportances).
- Category: correctness (parity). Severity: nit. CONFIRMED.
- Failure: rfe({ estimator: discriminantAnalysis(), nFeatures: 1 }) throws "discriminant-analysis reports no
  featureImportances". scikit-learn's RFE uses LDA's coef_.
- Evidence: runs.mjs.
- Fix: give the linear discriminant a coefficient-based featureImportances, or let rfe fall back to coefficients.

### P2-18. The configuration check does not say which option is outside the space

- Where: the iterative base's check against hyperSpace (message "the configuration is outside the method's space").
- Category: design. Severity: nit. CONFIRMED.
- Failure: kNeighboursClassifier({ nNeighbors: 0 }) says only "k-neighbours-classifier: the configuration is outside
  the method's space".
- Evidence: options.mjs.
- Fix: name the option, the value and the allowed range (part of P2-D1).

## 6. Looked at, nothing found

- The scalers, transforms, binning (quantile and uniform), polynomial features, imputers, neighbours, naive Bayes,
  LDA and QDA, calibrators, splitters, univariate scores, dummies and conformal quantile against scikit-learn: see 3.
  The quantile transformer gives 0.25 where scikit-learn gives 0.333 at a tied training value. This comes from
  scikit-learn's own percentile rounding (its quantile is 1.9999999999999998), not from omai.
- LDA with a singular within-class covariance gives 0.5 and 0.5, like scikit-learn's svd and lsqr solvers. QDA gives
  0.5 where scikit-learn raises, which is acceptable.
- LabelSpreading at a query with no neighbours: omai gives 0.5 and 0.5 where scikit-learn gives NaN. omai's is the
  better answer. A radius regressor at a query with no neighbours gives NaN, while scikit-learn 1.9.1 returns 0 on
  integer targets because it casts the NaN to an integer (radius.py). omai's NaN is the documented behaviour.
- Repeatability, seek and fork on mlp, kan, Bayes by backprop, dummy stratified, selfTraining, calibratedClassifierCV
  (shuffled folds), puClassifier, entropyMinimisation and stabilitySelection. Pass 1's F1, F2 and F3 are fixed for learn.
- The cost of a plain fit for the row-streamed models: linear in rows, with two run events.
- The banned calls (Math.random, Date.now, console) in learn's source: none.
- Labels: every sampled classifier predicts float64 (stage 6 holds).
- Not looked at in this pass: the correctness of the network models beyond input handling; the privacy attacks; the
  theory, drift and knockoff algorithms; the recommenders beyond the fixture count. In learn's source, 613 lines still
  match a hand-built-array pattern (new Float64Array, Array.from({ length }), .fill(0)), led by weak-supervision (61),
  discriminant (35), naive-bayes (30) and active-learning (29). This is the known parked rule debt, not counted as
  findings here.

## 7. Decisions for the owner

**P2-D1. Strict hyperparameters at the edge (4.1, P2-05, P2-06, P2-08, P2-18).** Recommendation: estimatorOptions
rejects unknown names and wrong types, checked against the full defaults and the hyperSpace, with a message that names
the option (and a "did you mean" for near names). For: it removes a class of silent errors in one function every base
already calls. Against: every factory has to pass its full defaults, and wrappers declare their slot names.

**P2-D2. One construction shape for wrappers, selectors and resamplers (4.1, P2-07).** Recommendation: every
estimator, wrapper and resampler is factory(hyper) with a with. A wrapper's base goes in hyper under one name,
estimator (as calibratedClassifierCV, rfe and selectFromModel already do), and there are no positional
hyperparameters. For: generic tools, pages and searches then work for all, and D6's promise holds. Against: about 25
call shapes change, and with the positional form gone, oneVsRest(est) becomes oneVsRest({ estimator: est }).

**P2-D3. Status by meaning, composites by their members (4.2, P2-03, P2-09).** Recommendation: counts end completed
with a reason. One estimator helper fits a member under parent and folds its status, used by the staged wrappers,
compose and the selection wrappers. A conformance rule checks that converged comes from a stop test. For: the tape
stops overstating, and siblings agree. Against: about 40 tapes and run schemas change status.

**P2-D4. Validation in the trainer base (4.5, P2-01, P2-02).** Recommendation: the trainer base uses requireTargets,
encodeLabels and matrixView, and has one classesOf. Fewer than two classes throws. For: 37 estimators get the classical
models' checks at once. Against: none of substance.

**P2-D5. Split learn (4.3).** Recommendation: first move the four private helpers used by other domains into
estimator, then move the network models beside nn and the recommenders to a domain of their own. Rewrite the summary.
For: learn becomes the toolkit, the barrel stops loading nn, and the 11 private imports end. Against: about 40 files
move, and docs, the index, pocs and recipes change imports.

**P2-D6. Solver slots for the fused estimators and calibrators (4.4, P2-11).** Recommendation: puClassifier,
labelProportionClassifier, meanMapClassifier and entropyMinimisation take solver from smoothSolvers. Platt and beta
calibration run Newton as a mode of a calibration solver table, run as an Algorithm with a status. For: it is the
repository's rule, and the pattern is in metric-learning.ts. Against: four SmoothProblem wrappers, and a run for
plattScaling, which is a function today.

**P2-D7. The unlabelled marker (P2-10).** Options: (a) NaN marks an unlabelled row, which suits float64 labels and
collides with no class. (b) Keep -1 as the default for parity with scikit-learn, add an unlabelled hyperparameter, and
throw when -1 marks every row of what looks like a class of a fully labelled problem. Recommendation: (b), because the
gallery and the docs follow scikit-learn, and the check catches the silent case. For (a): cleaner. Against (a): breaks
the scikit-learn convention and every semi-supervised example.

**P2-D8. Reference fixtures for the closed-form estimators without one (4.7).** Recommendation: fixtures for
laplacianRls, kernelFisherDiscriminant, prototypeClassifier, echoStateNetwork's readout, the item and user kNN
recommenders, popularityRecommender, elkanNoto, smoteEnn and smoteTomek (imbalanced-learn), and the conformal variants
(mapie). Planted-structure tests for the networks. For: 63 of 145 have no reference today. Against: oracle work, and
fixtures for the random resamplers need a fixed neighbour set.

**P2-D9. One name per option (4.6).** Recommendation: maxIterations for the iteration budget (optim's convention),
nNeighbors kept or renamed nNeighbours once for the whole engine, applied by codemod with P2-D1's "did you mean". For:
names become guessable. Against: a breaking rename; external users are not a goal.

Suggested order: P2-D4 and P2-D3 first (small, and they fix bugs), then P2-D1 with P2-D2 and P2-D9 together (one pass
over the factories), then P2-D6, then P2-D5 and P2-D8.
