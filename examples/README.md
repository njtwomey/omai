# Examples

Each folder is a program. `main.tsx` computes with `omai-engine` (a traced run, an estimator session) and draws the
result with `omai-render`; `figure.svg` is its figure and `tape.json` the tape of the run behind it, which the
site's player can replay. `make readme-examples` runs them all and writes these files (`make readme-examples-check`
fails when they are stale). To add an example, add a folder with a `main.tsx` that follows
`_shared/contract.ts`; nothing else lists it. This file is generated.

# In the README

## Bijections between distributions

A Normal through exp is a log-normal; a coupling layer turns a Gaussian into a banana. The density stays exact.

![A Normal, the map exp, the log-normal it gives, and a coupling layer turning a Gaussian into a banana](bijectors/figure.svg)

[bijectors/main.tsx](bijectors/main.tsx), [bijectors/README.md](bijectors/README.md)

## A decision tree and the regions it cuts

A classification tree on two iris measurements, drawn by the library as its splits and as the regions of the plane.

![A decision tree on iris petal length and width, drawn as a tree of splits beside the regions of the plane it makes](decision-tree/figure.svg)

[decision-tree/main.tsx](decision-tree/main.tsx), [decision-tree/README.md](decision-tree/README.md), tape: [tape.json](decision-tree/tape.json)

## Optimisers, first and second order

Gradient descent, momentum and Adam against BFGS, L-BFGS and Newton on the Rosenbrock function: the paths and the loss from the recorded runs.

![Six optimisers on the Rosenbrock function: their paths over the function and the loss against the step on a log axis](optimisers/figure.svg)

[optimisers/main.tsx](optimisers/main.tsx), [optimisers/README.md](optimisers/README.md), tape: [tape-gradient-descent.json](optimisers/tape-gradient-descent.json), tape: [tape-momentum.json](optimisers/tape-momentum.json), tape: [tape-adam.json](optimisers/tape-adam.json), tape: [tape-bfgs.json](optimisers/tape-bfgs.json), tape: [tape-lbfgs.json](optimisers/tape-lbfgs.json), tape: [tape-newton.json](optimisers/tape-newton.json)

## Pause, jump back, compare with the truth

A support vector classifier as a session: its decision surface at step 3 and at the end, and the best possible accuracy.

![The decision surface of a support vector classifier at step 3 and at the end](session/figure.svg)

[session/main.tsx](session/main.tsx), [session/README.md](session/README.md), tape: [tape.json](session/tape.json)

## Support vectors and the margin

A kernel support vector classifier with a small and a large C: the score, the boundary, the margins and the support vectors.

![Two support vector classifiers on the two-moons data: the score as a heat map with the boundary and margins as contours, and the support vectors ringed](svm/figure.svg)

[svm/main.tsx](svm/main.tsx), [svm/README.md](svm/README.md), tape: [tape-small-c.json](svm/tape-small-c.json), tape: [tape-large-c.json](svm/tape-large-c.json)

# More

## Which arm to pull

Epsilon-greedy, UCB1 and Thompson sampling on a five-armed bandit: the regret curves and how often each arm was pulled.

![Cumulative regret of three bandit strategies over 400 pulls, and the number of pulls of each of the five arms](bandit/figure.svg)

[bandit/main.tsx](bandit/main.tsx), [bandit/README.md](bandit/README.md), tape: [tape-epsilon-greedy.json](bandit/tape-epsilon-greedy.json), tape: [tape-ucb1.json](bandit/tape-ucb1.json), tape: [tape-thompson.json](bandit/tape-thompson.json)

## Bayesian trees and their uncertainty

BART on Friedman 1 as a session: the noise and the split shares by sweep, and credible intervals checked.

![The noise standard deviation and training error of a BART sampler by sweep, the share of splits on each feature at the end, and the posterior mean with 90% intervals against the true function on fresh rows](bart-uncertainty/figure.svg)

[bart-uncertainty/main.tsx](bart-uncertainty/main.tsx), tape: [tape.json](bart-uncertainty/tape.json)

## Finding the moment a stream changes

Bayesian online changepoint detection read back from its tape: the stream, its prediction, and the belief about how long the current stretch has lasted.

![A stream whose mean shifts twice with the changes a detector found, its prediction, and the run-length belief over time and at one step](changepoints/figure.svg)

[changepoints/main.tsx](changepoints/main.tsx), tape: [tape.json](changepoints/tape.json)

## A Gaussian mixture, step by step

Expectation-maximisation for three overlapping Gaussians: the density, the log likelihood and the soft assignments.

![A Gaussian mixture fitted by EM: the density it gives the plane with the rows coloured by component, and the log likelihood over the steps](clustering/figure.svg)

[clustering/main.tsx](clustering/main.tsx), [clustering/README.md](clustering/README.md), tape: [tape.json](clustering/tape.json)

## Cross-validation, fold by fold

A network cross-validated on five folds: the training and held-out loss of every fold, read off the tape.

![The training loss and the held-out loss of a small network on each of five cross-validation folds, by epoch](cross-validation/figure.svg)

[cross-validation/main.tsx](cross-validation/main.tsx), tape: [tape.json](cross-validation/tape.json)

## Make your own model

Huber regression written from scratch: its algorithm, channels, probe and estimator, in one file.

![A line with outliers: the least-squares line, a Huber line after one step and at the end, the points shaded by their weight, the coefficient change by step, and the rows down-weighted by fold](custom-model/figure.svg)

[custom-model/main.tsx](custom-model/main.tsx), tape: [tape.json](custom-model/tape.json)

## Handwritten digits in two dimensions

600 handwritten digits, each 64 numbers, placed on a plane by PCA, t-SNE and UMAP and coloured by the digit.

![The same 600 handwritten digits placed on a plane by PCA, t-SNE and UMAP, each point coloured by its digit](embedding/figure.svg)

[embedding/main.tsx](embedding/main.tsx), [embedding/README.md](embedding/README.md), tape: [tape.json](embedding/tape.json)

## Two moons from six labels

Semi-supervised networks (supervised baseline, VAT, FixMatch) as sessions: held-out accuracy and confidence by step.

![The decision surface of a network trained with virtual adversarial training from six labels, the held-out accuracy of three methods by step, and their confidence on the unlabelled rows by step](few-labels/figure.svg)

[few-labels/main.tsx](few-labels/main.tsx), tape: [tape.json](few-labels/tape.json)

## Choosing a forecaster, fold by fold

Automatic ARIMA as a session, then a stepped backtest against ETS, Theta and the seasonal naive forecast.

![A seasonal series with the forecasts of the last fold, the criterion of every ARIMA model tried, and the running mean absolute error of four forecasters by backtest step](forecast-search/figure.svg)

[forecast-search/main.tsx](forecast-search/main.tsx), tape: [tape-search.json](forecast-search/tape-search.json), tape: [tape-backtest.json](forecast-search/tape-backtest.json)

## A drawing from rotating circles

A closed curve as the sum of turning circles: its Fourier coefficients, chained tip to tip, draw it again.

![A chain of rotating circles whose tip traces a heart-shaped curve](fourier/figure.svg)

[fourier/main.tsx](fourier/main.tsx)

## A neural additive model, from its spline bases

A learnable spline with no smoothness penalty: the weighted basis functions and their sum come up to the points as it trains (learning.gif).

![A spline fitted with no smoothness penalty: its weighted basis functions and their sum against the data, the truth and the classic GAM, and the training loss](gam-neural/figure.svg)

[gam-neural/main.tsx](gam-neural/main.tsx), [gam-neural/README.md](gam-neural/README.md), animation: [learning.gif](gam-neural/learning.gif), tape: [tape.json](gam-neural/tape.json)

## A Gaussian process, tuned by a gradient

grad of the marginal likelihood written as a plain function, and a Gaussian process fitted on that gradient.

![A Gaussian process on noisy sine data, before and after its hyperparameters are learned, each with its uncertainty band](gp/figure.svg)

[gp/main.tsx](gp/main.tsx), [gp/README.md](gp/README.md), tape: [tape.json](gp/tape.json)

## Tracking a moving target

A Kalman filter following a target round a circle through noisy position readings, one reading at a time.

![A target going round a circle, its noisy readings and the estimate of a Kalman filter following it](kalman/figure.svg)

[kalman/main.tsx](kalman/main.tsx), tape: [tape.json](kalman/tape.json)

## Late entry in a Cox model

Cox regression on left-truncated data, with and without the entry times: Newton steps and baseline hazard.

![The coefficients of two Cox fits by Newton step against the true log hazard ratios, and the baseline cumulative hazard of each fit against the true one](late-entry/figure.svg)

[late-entry/main.tsx](late-entry/main.tsx), tape: [tape-entry.json](late-entry/tape-entry.json), tape: [tape-naive.json](late-entry/tape-naive.json)

## Bayesian logistic regression, approximated four ways

The weight posterior by NUTS, Laplace and two variational fits, and the predicted probability beside the true boundary.

![The weight posterior of a Bayesian logistic regression by NUTS, Laplace and two variational fits, and the predicted probability with the true boundary](logistic/figure.svg)

[logistic/main.tsx](logistic/main.tsx), [logistic/README.md](logistic/README.md), tape: [tape.json](logistic/tape.json)

## Chaos: nearby paths part

The Lorenz equations from seven starting points one part in a thousand apart: the paths separate and follow different turns of the butterfly.

![Seven paths of the Lorenz system started a hair apart, seen from the front, with fading tails](lorenz/figure.svg)

[lorenz/main.tsx](lorenz/main.tsx)

## RRT* shortens its path as samples arrive

RRT and RRT* on a wall with a gap: the tree, the best path length by sample, and the known optimum.

![The tree RRT* grew on a map with a wall and a gap, with its path; the length of the best path by sample for three runs of RRT* and for RRT, against the shortest path; and the nodes rewired by sample](motion-planning/figure.svg)

[motion-planning/main.tsx](motion-planning/main.tsx), tape: [tape.json](motion-planning/tape.json)

## A small neural network, trained and watched

A multilayer perceptron on the two moons: the loss at every step, and the decision surface at the start, the middle and the end.

![The training loss of a small network on two moons, and its decision surface at the start, the middle and the end of training](neural-network/figure.svg)

[neural-network/main.tsx](neural-network/main.tsx), [neural-network/README.md](neural-network/README.md), tape: [tape.json](neural-network/tape.json)

## Second order: grad of grad, Hessians and Newton

grad(grad(f)), hessian and hvp; Newton reaches the minimum in 12 steps where gradient descent needs 2662.

![Newton's path against gradient descent on the Rosenbrock function, with the curvature at two points](newton/figure.svg)

[newton/main.tsx](newton/main.tsx), [newton/README.md](newton/README.md), tape: [tape-newton.json](newton/tape-newton.json), tape: [tape-gradient-descent.json](newton/tape-gradient-descent.json)

## Predators and prey, from an equation

The Lotka-Volterra differential equations solved with an adaptive ODE solver: the two populations, the loop they trace, and the step sizes the solver chose.

![Prey and predator populations over time, the closed loop they trace in the prey and predator plane, and the solver step size against time](ode/figure.svg)

[ode/main.tsx](ode/main.tsx), [ode/README.md](ode/README.md), tape: [tape.json](ode/tape.json)

## Principal components of the iris data

PCA found one component per step: the flowers in the first two components, the variance each explains, the loadings.

![PCA of the iris data: the rows in the plane of the first two components coloured by species, the variance explained and the loadings](pca/figure.svg)

[pca/main.tsx](pca/main.tsx), [pca/README.md](pca/README.md), tape: [tape.json](pca/tape.json)

## A logic program and its proof search

A small Prolog family database; the query is answered by SLD resolution and the search tree is drawn from the run.

![The search tree of the query grandparent(tom, W): the answers, and the branches that fail and backtrack](prolog/figure.svg)

[prolog/main.tsx](prolog/main.tsx), [prolog/README.md](prolog/README.md), tape: [tape.json](prolog/tape.json)

## An agent learning

Q-learning on the cliff-walking gridworld: the return of each episode, drawn from the recorded run.

![Episode returns while Q-learning learns to walk along the cliff](qlearning/figure.svg)

[qlearning/main.tsx](qlearning/main.tsx), [qlearning/README.md](qlearning/README.md), tape: [tape.json](qlearning/tape.json)

## The metrics of a classifier

The ROC curve, the precision-recall curve, the precision-recall gain curve and the contingency table of a support vector classifier on held-out data.

![The ROC, precision-recall and precision-recall gain curves of a classifier, and its contingency table with totals and rates](roc/figure.svg)

[roc/main.tsx](roc/main.tsx), [roc/README.md](roc/README.md), tape: [tape.json](roc/tape.json)

## A sampler on a banana

NUTS on a twisted Gaussian: the draws over the true density, the trace of one coordinate, R-hat and effective sample size.

![Draws of four NUTS chains over the contours of the banana density, and the trace of the first coordinate](sampler/figure.svg)

[sampler/main.tsx](sampler/main.tsx), [sampler/README.md](sampler/README.md), tape: [tape.json](sampler/tape.json)

## A random walk against Hamiltonian Monte Carlo

Two samplers on a twisted density: a random walk takes blind steps, Hamiltonian Monte Carlo follows the slope.

![The draws of a random-walk sampler and of Hamiltonian Monte Carlo over the contours of a banana-shaped density](samplers/figure.svg)

[samplers/main.tsx](samplers/main.tsx), tape: [tape.json](samplers/tape.json)

## Two SAT solvers on a hard puzzle

Six pigeons cannot each have their own hole in five holes. Two SAT solvers, DPLL and CDCL, both prove it, and their traces differ.

![Conflicts and decision level against steps for the DPLL and CDCL solvers on the pigeonhole formula with six pigeons and five holes](sat/figure.svg)

[sat/main.tsx](sat/main.tsx), [sat/README.md](sat/README.md), tape: [tape-dpll.json](sat/tape-dpll.json), tape: [tape-cdcl.json](sat/tape-cdcl.json)

