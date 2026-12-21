# Examples

Each folder is a program. `main.tsx` computes with `omai-engine` (a traced run, an estimator session) and draws the
result with `omai-render`; `figure.svg` is its figure and `tape.json` the tape of the run behind it, which the
site's player can replay. `make readme-examples` runs them all and writes these files (`make readme-examples-check`
fails when they are stale). The folders are grouped by family, the engine domain the model lives in
(`svm/classification`). To add an example, add a folder `<family>/<name>` with a `main.tsx` that follows
`_shared/contract.ts`; nothing else lists it. This file is generated.

# In the README

## Bijections between distributions

A Normal through exp is a log-normal; a coupling layer turns a Gaussian into a banana. The density stays exact.

![A Normal, the map exp, the log-normal it gives, and a coupling layer turning a Gaussian into a banana](dists/bijectors/figure.svg)

[dists/bijectors/main.tsx](dists/bijectors/main.tsx), [dists/bijectors/README.md](dists/bijectors/README.md)

## Optimisers, first and second order

Gradient descent, momentum and Adam against BFGS, L-BFGS and Newton on the Rosenbrock function: the paths and the loss from the recorded runs.

![Six optimisers on the Rosenbrock function: their paths over the function and the loss against the step on a log axis](optim/optimisers/figure.svg)

[optim/optimisers/main.tsx](optim/optimisers/main.tsx), [optim/optimisers/README.md](optim/optimisers/README.md), tape: [tape-gradient-descent.json](optim/optimisers/tape-gradient-descent.json), tape: [tape-momentum.json](optim/optimisers/tape-momentum.json), tape: [tape-adam.json](optim/optimisers/tape-adam.json), tape: [tape-bfgs.json](optim/optimisers/tape-bfgs.json), tape: [tape-lbfgs.json](optim/optimisers/tape-lbfgs.json), tape: [tape-newton.json](optim/optimisers/tape-newton.json)

## Support vectors and the margin

A kernel support vector classifier with a small and a large C: the score, the boundary, the margins and the support vectors.

![Two support vector classifiers on the two-moons data: the score as a heat map with the boundary and margins as contours, and the support vectors ringed](svm/classification/figure.svg)

[svm/classification/main.tsx](svm/classification/main.tsx), [svm/classification/README.md](svm/classification/README.md), tape: [tape-small-c.json](svm/classification/tape-small-c.json), tape: [tape-large-c.json](svm/classification/tape-large-c.json)

## Pause, jump back, compare with the truth

A support vector classifier as a session: its decision surface at step 3 and at the end, and the best possible accuracy.

![The decision surface of a support vector classifier at step 3 and at the end](trace/session/figure.svg)

[trace/session/main.tsx](trace/session/main.tsx), [trace/session/README.md](trace/session/README.md), tape: [tape.json](trace/session/tape.json)

## A decision tree and the regions it cuts

A classification tree on two iris measurements, drawn by the library as its splits and as the regions of the plane.

![A decision tree on iris petal length and width, drawn as a tree of splits beside the regions of the plane it makes](trees/classification/figure.svg)

[trees/classification/main.tsx](trees/classification/main.tsx), [trees/classification/README.md](trees/classification/README.md), tape: [tape.json](trees/classification/tape.json)

# By family

## agents

### Which arm to pull

Epsilon-greedy, UCB1 and Thompson sampling on a five-armed bandit: the regret curves and how often each arm was pulled.

![Cumulative regret of three bandit strategies over 400 pulls, and the number of pulls of each of the five arms](agents/bandit/figure.svg)

[agents/bandit/main.tsx](agents/bandit/main.tsx), [agents/bandit/README.md](agents/bandit/README.md), tape: [tape-epsilon-greedy.json](agents/bandit/tape-epsilon-greedy.json), tape: [tape-ucb1.json](agents/bandit/tape-ucb1.json), tape: [tape-thompson.json](agents/bandit/tape-thompson.json)

## autodiff

### Second order: grad of grad, Hessians and Newton

grad(grad(f)), hessian and hvp; Newton reaches the minimum in 12 steps where gradient descent needs 2662.

![Newton's path against gradient descent on the Rosenbrock function, with the curvature at two points](autodiff/newton/figure.svg)

[autodiff/newton/main.tsx](autodiff/newton/main.tsx), [autodiff/newton/README.md](autodiff/newton/README.md), tape: [tape-newton.json](autodiff/newton/tape-newton.json), tape: [tape-gradient-descent.json](autodiff/newton/tape-gradient-descent.json)

## causal

### Effects that differ from unit to unit

A causal forest grown tree by tree on confounded data: the effect along a covariate, and the average effect it gives.

![The treatment effect a causal forest estimates along the first covariate against the true effect, and its average effect as the trees arrive against the naive difference and the truth](causal/forest/figure.svg)

[causal/forest/main.tsx](causal/forest/main.tsx), tape: [tape.json](causal/forest/tape.json)

## decomposition

### Principal components of the iris data

PCA found one component per step: the flowers in the first two components, the variance each explains, the loadings.

![PCA of the iris data: the rows in the plane of the first two components coloured by species, the variance explained and the loadings](decomposition/pca/figure.svg)

[decomposition/pca/main.tsx](decomposition/pca/main.tsx), [decomposition/pca/README.md](decomposition/pca/README.md), tape: [tape.json](decomposition/pca/tape.json)

## dists

### Bijections between distributions

A Normal through exp is a log-normal; a coupling layer turns a Gaussian into a banana. The density stays exact.

![A Normal, the map exp, the log-normal it gives, and a coupling layer turning a Gaussian into a banana](dists/bijectors/figure.svg)

[dists/bijectors/main.tsx](dists/bijectors/main.tsx), [dists/bijectors/README.md](dists/bijectors/README.md)

## dynamics

### Tracking a moving target

A Kalman filter following a target round a circle through noisy position readings, one reading at a time.

![A target going round a circle, its noisy readings and the estimate of a Kalman filter following it](dynamics/kalman/figure.svg)

[dynamics/kalman/main.tsx](dynamics/kalman/main.tsx), tape: [tape.json](dynamics/kalman/tape.json)

### Chaos: nearby paths part

The Lorenz equations from seven starting points one part in a thousand apart: the paths separate and follow different turns of the butterfly.

![Seven paths of the Lorenz system started a hair apart, seen from the front, with fading tails](dynamics/lorenz/figure.svg)

[dynamics/lorenz/main.tsx](dynamics/lorenz/main.tsx)

### Predators and prey, from an equation

The Lotka-Volterra differential equations solved with an adaptive ODE solver: the two populations, the loop they trace, and the step sizes the solver chose.

![Prey and predator populations over time, the closed loop they trace in the prey and predator plane, and the solver step size against time](dynamics/ode/figure.svg)

[dynamics/ode/main.tsx](dynamics/ode/main.tsx), [dynamics/ode/README.md](dynamics/ode/README.md), tape: [tape.json](dynamics/ode/tape.json)

## ensembles

### Bayesian trees and their uncertainty

BART on Friedman 1 as a session: the noise and the split shares by sweep, and credible intervals checked.

![The noise standard deviation and training error of a BART sampler by sweep, the share of splits on each feature at the end, and the posterior mean with 90% intervals against the true function on fresh rows](ensembles/bart/figure.svg)

[ensembles/bart/main.tsx](ensembles/bart/main.tsx), tape: [tape.json](ensembles/bart/tape.json)

## estimator

### Make your own model

Huber regression written from scratch: its algorithm, channels, probe and estimator, in one file.

![A line with outliers: the least-squares line, a Huber line after one step and at the end, the points shaded by their weight, the coefficient change by step, and the rows down-weighted by fold](estimator/custom-model/figure.svg)

[estimator/custom-model/main.tsx](estimator/custom-model/main.tsx), tape: [tape.json](estimator/custom-model/tape.json)

## fairness

### Approving fairly, step by step

Exponentiated gradient makes a tree approve two groups at nearly the same rate: the rates, the error and the gap.

![The share of each group approved by an unconstrained tree and by the fair mixture, and the mixture’s error and largest gap between the groups over the rounds of the reduction](fairness/reduction/figure.svg)

[fairness/reduction/main.tsx](fairness/reduction/main.tsx), tape: [tape.json](fairness/reduction/tape.json)

## fields

### A picture stored in a network

A neural field fitted to a small picture: the picture, the field decoded at each stage of the fit, and its PSNR.

![A 24 by 24 picture, the neural field fitted to it decoded on the same grid, and the peak signal-to-noise ratio rising over the steps](fields/image/figure.svg)

[fields/image/main.tsx](fields/image/main.tsx), tape: [tape.json](fields/image/tape.json)

## gam

### A neural additive model, from its spline bases

A learnable spline with no smoothness penalty: the weighted basis functions and their sum come up to the points as it trains (learning.gif).

![A spline fitted with no smoothness penalty: its weighted basis functions and their sum against the data, the truth and the classic GAM, and the training loss](gam/neural/figure.svg)

[gam/neural/main.tsx](gam/neural/main.tsx), [gam/neural/README.md](gam/neural/README.md), animation: [learning.gif](gam/neural/learning.gif), tape: [tape.json](gam/neural/tape.json)

## games

### Rock, paper, scissors, two ways

Replicator dynamics and fictitious play from the same start: their paths on the simplex, and NashConv.

![The paths of the replicator dynamics and of fictitious play on the simplex of rock, paper and scissors, and their distance from the equilibrium over the steps](games/rock-paper-scissors/figure.svg)

[games/rock-paper-scissors/main.tsx](games/rock-paper-scissors/main.tsx), tape: [tape-population.json](games/rock-paper-scissors/tape-population.json), tape: [tape-learners.json](games/rock-paper-scissors/tape-learners.json)

## gp

### A Gaussian process, tuned by a gradient

grad of the marginal likelihood written as a plain function, and a Gaussian process fitted on that gradient.

![A Gaussian process on noisy sine data, before and after its hyperparameters are learned, each with its uncertainty band](gp/regression/figure.svg)

[gp/regression/main.tsx](gp/regression/main.tsx), [gp/regression/README.md](gp/regression/README.md), tape: [tape.json](gp/regression/tape.json)

## graph

### Communities spreading through a graph

Label propagation on a planted block model: the labels spreading sweep by sweep, and how well they match.

![A graph of planted communities coloured by the labels label propagation gives it, and the adjusted Rand index against the planted communities rising over the sweeps](graph/communities/figure.svg)

[graph/communities/main.tsx](graph/communities/main.tsx), tape: [tape.json](graph/communities/tape.json)

## information

### Compressing a text by pointing back

LZ77 one token a step on a rhyme: the bits written against plain bytes and the entropy, and the matches.

![The bits LZ77 writes for a rhyme against plain bytes and the order-0 entropy, and the length of each match along the text](information/lz77/figure.svg)

[information/lz77/main.tsx](information/lz77/main.tsx), tape: [tape.json](information/lz77/tape.json)

## learn

### Cross-validation, fold by fold

A network cross-validated on five folds: the training and held-out loss of every fold, read off the tape.

![The training loss and the held-out loss of a small network on each of five cross-validation folds, by epoch](learn/cross-validation/figure.svg)

[learn/cross-validation/main.tsx](learn/cross-validation/main.tsx), tape: [tape.json](learn/cross-validation/tape.json)

## logic

### A logic program and its proof search

A small Prolog family database; the query is answered by SLD resolution and the search tree is drawn from the run.

![The search tree of the query grandparent(tom, W): the answers, and the branches that fail and backtrack](logic/prolog/figure.svg)

[logic/prolog/main.tsx](logic/prolog/main.tsx), [logic/prolog/README.md](logic/prolog/README.md), tape: [tape.json](logic/prolog/tape.json)

### Two SAT solvers on a hard puzzle

Six pigeons cannot each have their own hole in five holes. Two SAT solvers, DPLL and CDCL, both prove it, and their traces differ.

![Conflicts and decision level against steps for the DPLL and CDCL solvers on the pigeonhole formula with six pigeons and five holes](logic/sat/figure.svg)

[logic/sat/main.tsx](logic/sat/main.tsx), [logic/sat/README.md](logic/sat/README.md), tape: [tape-dpll.json](logic/sat/tape-dpll.json), tape: [tape-cdcl.json](logic/sat/tape-cdcl.json)

## manifold

### Handwritten digits in two dimensions

600 handwritten digits, each 64 numbers, placed on a plane by PCA, t-SNE and UMAP and coloured by the digit.

![The same 600 handwritten digits placed on a plane by PCA, t-SNE and UMAP, each point coloured by its digit](manifold/digits/figure.svg)

[manifold/digits/main.tsx](manifold/digits/main.tsx), [manifold/digits/README.md](manifold/digits/README.md), tape: [tape.json](manifold/digits/tape.json)

## metrics

### The metrics of a classifier

The ROC curve, the precision-recall curve, the precision-recall gain curve and the contingency table of a support vector classifier on held-out data.

![The ROC, precision-recall and precision-recall gain curves of a classifier, and its contingency table with totals and rates](metrics/roc/figure.svg)

[metrics/roc/main.tsx](metrics/roc/main.tsx), [metrics/roc/README.md](metrics/roc/README.md), tape: [tape.json](metrics/roc/tape.json)

## mixture

### A Gaussian mixture, step by step

Expectation-maximisation for three overlapping Gaussians: the density, the log likelihood and the soft assignments.

![A Gaussian mixture fitted by EM: the density it gives the plane with the rows coloured by component, and the log likelihood over the steps](mixture/gaussian-mixture/figure.svg)

[mixture/gaussian-mixture/main.tsx](mixture/gaussian-mixture/main.tsx), [mixture/gaussian-mixture/README.md](mixture/gaussian-mixture/README.md), tape: [tape.json](mixture/gaussian-mixture/tape.json)

## networks

### A small neural network, trained and watched

A multilayer perceptron on the two moons: the loss at every step, and the decision surface at the start, the middle and the end.

![The training loss of a small network on two moons, and its decision surface at the start, the middle and the end of training](networks/classification/figure.svg)

[networks/classification/main.tsx](networks/classification/main.tsx), [networks/classification/README.md](networks/classification/README.md), tape: [tape.json](networks/classification/tape.json)

### Two moons from six labels

Semi-supervised networks (supervised baseline, VAT, FixMatch) as sessions: held-out accuracy and confidence by step.

![The decision surface of a network trained with virtual adversarial training from six labels, the held-out accuracy of three methods by step, and their confidence on the unlabelled rows by step](networks/few-labels/figure.svg)

[networks/few-labels/main.tsx](networks/few-labels/main.tsx), tape: [tape.json](networks/few-labels/tape.json)

## optim

### Optimisers, first and second order

Gradient descent, momentum and Adam against BFGS, L-BFGS and Newton on the Rosenbrock function: the paths and the loss from the recorded runs.

![Six optimisers on the Rosenbrock function: their paths over the function and the loss against the step on a log axis](optim/optimisers/figure.svg)

[optim/optimisers/main.tsx](optim/optimisers/main.tsx), [optim/optimisers/README.md](optim/optimisers/README.md), tape: [tape-gradient-descent.json](optim/optimisers/tape-gradient-descent.json), tape: [tape-momentum.json](optim/optimisers/tape-momentum.json), tape: [tape-adam.json](optim/optimisers/tape-adam.json), tape: [tape-bfgs.json](optim/optimisers/tape-bfgs.json), tape: [tape-lbfgs.json](optim/optimisers/tape-lbfgs.json), tape: [tape-newton.json](optim/optimisers/tape-newton.json)

## pgm

### Weighing samples against the evidence

Likelihood weighting in a textbook Bayesian network: the estimates closing in on the exact posterior as samples arrive.

![A Bayesian network with one variable observed, the posterior of the others exact and estimated by likelihood weighting, and the largest error falling as samples arrive](pgm/likelihood-weighting/figure.svg)

[pgm/likelihood-weighting/main.tsx](pgm/likelihood-weighting/main.tsx), tape: [tape.json](pgm/likelihood-weighting/tape.json)

## probprog

### Bayesian logistic regression, approximated four ways

The weight posterior by NUTS, Laplace and two variational fits, and the predicted probability beside the true boundary.

![The weight posterior of a Bayesian logistic regression by NUTS, Laplace and two variational fits, and the predicted probability with the true boundary](probprog/logistic/figure.svg)

[probprog/logistic/main.tsx](probprog/logistic/main.tsx), [probprog/logistic/README.md](probprog/logistic/README.md), tape: [tape.json](probprog/logistic/tape.json)

## recommenders

### Recommending from what people used

Implicit ALS on consumption counts: the scores it learns, and how often a held-out item is in its top ten.

![What forty users used, the scores implicit ALS gives them, and recall at ten on held-out items rising over the sweeps above recommending the most popular items](recommenders/implicit-als/figure.svg)

[recommenders/implicit-als/main.tsx](recommenders/implicit-als/main.tsx), tape: [tape.json](recommenders/implicit-als/tape.json)

## rl

### An agent learning

Q-learning on the cliff-walking gridworld: the return of each episode, drawn from the recorded run.

![Episode returns while Q-learning learns to walk along the cliff](rl/qlearning/figure.svg)

[rl/qlearning/main.tsx](rl/qlearning/main.tsx), [rl/qlearning/README.md](rl/qlearning/README.md), tape: [tape.json](rl/qlearning/tape.json)

## sampling

### A random walk against Hamiltonian Monte Carlo

Two samplers on a twisted density: a random walk takes blind steps, Hamiltonian Monte Carlo follows the slope.

![The draws of a random-walk sampler and of Hamiltonian Monte Carlo over the contours of a banana-shaped density](sampling/hmc/figure.svg)

[sampling/hmc/main.tsx](sampling/hmc/main.tsx), tape: [tape.json](sampling/hmc/tape.json)

### A sampler on a banana

NUTS on a twisted Gaussian: the draws over the true density, the trace of one coordinate, R-hat and effective sample size.

![Draws of four NUTS chains over the contours of the banana density, and the trace of the first coordinate](sampling/nuts/figure.svg)

[sampling/nuts/main.tsx](sampling/nuts/main.tsx), [sampling/nuts/README.md](sampling/nuts/README.md), tape: [tape.json](sampling/nuts/tape.json)

## search

### Three ways out of a maze

Breadth-first, greedy best-first and A* on one generated maze: the cells each search reached, in order, and the path it found.

![A maze searched three ways, breadth-first, greedy best-first and A*, with the cells each search reached tinted and its path drawn](search/maze/figure.svg)

[search/maze/main.tsx](search/maze/main.tsx)

### RRT* shortens its path as samples arrive

RRT and RRT* on a wall with a gap: the tree, the best path length by sample, and the known optimum.

![The tree RRT* grew on a map with a wall and a gap, with its path; the length of the best path by sample for three runs of RRT* and for RRT, against the shortest path; and the nodes rewired by sample](search/motion-planning/figure.svg)

[search/motion-planning/main.tsx](search/motion-planning/main.tsx), tape: [tape.json](search/motion-planning/tape.json)

## signal

### A drawing from rotating circles

A closed curve as the sum of turning circles: its Fourier coefficients, chained tip to tip, draw it again.

![A chain of rotating circles whose tip traces a heart-shaped curve](signal/fourier/figure.svg)

[signal/fourier/main.tsx](signal/fourier/main.tsx)

## survival

### Late entry in a Cox model

Cox regression on left-truncated data, with and without the entry times: Newton steps and baseline hazard.

![The coefficients of two Cox fits by Newton step against the true log hazard ratios, and the baseline cumulative hazard of each fit against the true one](survival/late-entry/figure.svg)

[survival/late-entry/main.tsx](survival/late-entry/main.tsx), tape: [tape-entry.json](survival/late-entry/tape-entry.json), tape: [tape-naive.json](survival/late-entry/tape-naive.json)

## svm

### A one-class SVM draws the edge of the data

A one-class support vector machine with a small and a large nu on blobs with outliers: its region, its edge and the rows it flags.

![Two one-class support vector machines on blobs with scattered outliers: the score as a heat map with the edge of the region as a contour, and the flagged rows ringed](svm/anomaly/figure.svg)

[svm/anomaly/main.tsx](svm/anomaly/main.tsx), tape: [tape-small-nu.json](svm/anomaly/tape-small-nu.json), tape: [tape-large-nu.json](svm/anomaly/tape-large-nu.json)

### Support vectors and the margin

A kernel support vector classifier with a small and a large C: the score, the boundary, the margins and the support vectors.

![Two support vector classifiers on the two-moons data: the score as a heat map with the boundary and margins as contours, and the support vectors ringed](svm/classification/figure.svg)

[svm/classification/main.tsx](svm/classification/main.tsx), [svm/classification/README.md](svm/classification/README.md), tape: [tape-small-c.json](svm/classification/tape-small-c.json), tape: [tape-large-c.json](svm/classification/tape-large-c.json)

### Support vector regression and its tube

A kernel support vector regressor with a narrow and a wide tube: the fit, the tube, and the support vectors on or outside it.

![Two support vector regressions of a noisy sine: the fitted curve inside its tube, the true sine dashed, and the support vectors ringed](svm/regression/figure.svg)

[svm/regression/main.tsx](svm/regression/main.tsx), tape: [tape-narrow.json](svm/regression/tape-narrow.json), tape: [tape-wide.json](svm/regression/tape-wide.json)

## timeseries

### Finding the moment a stream changes

Bayesian online changepoint detection read back from its tape: the stream, its prediction, and the belief about how long the current stretch has lasted.

![A stream whose mean shifts twice with the changes a detector found, its prediction, and the run-length belief over time and at one step](timeseries/changepoints/figure.svg)

[timeseries/changepoints/main.tsx](timeseries/changepoints/main.tsx), tape: [tape.json](timeseries/changepoints/tape.json)

### Choosing a forecaster, fold by fold

Automatic ARIMA as a session, then a stepped backtest against ETS, Theta and the seasonal naive forecast.

![A seasonal series with the forecasts of the last fold, the criterion of every ARIMA model tried, and the running mean absolute error of four forecasters by backtest step](timeseries/forecast/figure.svg)

[timeseries/forecast/main.tsx](timeseries/forecast/main.tsx), tape: [tape-search.json](timeseries/forecast/tape-search.json), tape: [tape-backtest.json](timeseries/forecast/tape-backtest.json)

## trace

### Pause, jump back, compare with the truth

A support vector classifier as a session: its decision surface at step 3 and at the end, and the best possible accuracy.

![The decision surface of a support vector classifier at step 3 and at the end](trace/session/figure.svg)

[trace/session/main.tsx](trace/session/main.tsx), [trace/session/README.md](trace/session/README.md), tape: [tape.json](trace/session/tape.json)

## trees

### A decision tree and the regions it cuts

A classification tree on two iris measurements, drawn by the library as its splits and as the regions of the plane.

![A decision tree on iris petal length and width, drawn as a tree of splits beside the regions of the plane it makes](trees/classification/figure.svg)

[trees/classification/main.tsx](trees/classification/main.tsx), [trees/classification/README.md](trees/classification/README.md), tape: [tape.json](trees/classification/tape.json)

## vision

### Finding edges, stage by stage

The Canny detector one stage a step: smoothing, gradient, thinning, thresholds and the edges growing.

![An image of shapes, the image of each Canny stage in turn, and the edge pixels found drawn over the image](vision/canny/figure.svg)

[vision/canny/main.tsx](vision/canny/main.tsx), tape: [tape.json](vision/canny/tape.json)

