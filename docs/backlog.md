# omai: the full backlog and plan

Written 17 December 2026, late evening. It covers the release branch `agent-jn1-join` (5f8f1da1e) and the eight work branches.
No test was run for it. "Done, not joined" means the work is on a branch that is not yet part of the release branch.

## The short answer

The short plan was not the whole list. Most of what older documents call missing is built. What is left is a set of
clear holes, mostly whole tasks you cannot do yet:
- classify or cluster whole time series, or fit a structural or regime-switching model (being built now);
- train an image or vector encoder without labels, or train semi-supervised;
- classify whole graphs, or load the usual graph datasets;
- ask for a LeNet, ResNet or ViT by name;
- force a boosted model to be monotone; check a dataset for leaks, drift and label errors in one report;
- check a Bayesian model with LOO-PIT; infer from a simulator with a network;
- plan a path with RRT; optimise with constraints or cheap and dear fidelities;
- fit survival data whose covariates change; load the textbook Bayesian networks.

A lot of finished work is waiting: 42 items are done but not joined, among them the forecaster, the recommender,
the autoencoders, the GCN classifier and the CSV reader. Joining them is the most useful next step.

## What "complete" could mean (a proposal to argue with)

Every kind of task a standard course in machine learning asks for (supervised, unsupervised, deep, probabilistic,
reinforcement, causal) can be done with omai, in one tab, on small data, in seconds. You can watch the method work.
Its numbers have been compared with a trusted reference wherever a learner would compare them.
It does not mean every method that other libraries have.
- **in**: needed for that.
- **later**: a variant, a specialist method, or research-leaning. Worth doing, not needed.
- **out**: scale, file codecs, trained weights, new drawing work, or not about learning ML.

## Counts

One item is one row: one capability, often a bundle of related asks. Rows are very unequal. A single "done" row such as
"linear, trees, boosting, SVM ..." stands for hundreds of functions. So these fractions say how much of the _list_ is
closed, not how much of the library exists.

### Function (what you can do)

| area                                    | total | done | partial | being built | to do | later | out |
| --------------------------------------- | ----- | ---- | ------- | ----------- | ----- | ----- | --- |
| Time series and forecasting             | 11    | 3    | 0       | 6           | 0     | 2     | 0   |
| Supervised learning on tables           | 10    | 1    | 0       | 0           | 3     | 6     | 0   |
| Clustering, reduction, anomalies        | 8     | 3    | 1       | 0           | 1     | 3     | 0   |
| Neural networks                         | 7     | 2    | 1       | 0           | 2     | 2     | 0   |
| Learning with few or no labels          | 9     | 3    | 2       | 0           | 3     | 1     | 0   |
| Generative models                       | 4     | 1    | 0       | 0           | 1     | 2     | 0   |
| Language and text                       | 6     | 1    | 0       | 0           | 3     | 2     | 0   |
| Graph learning                          | 6     | 2    | 0       | 0           | 3     | 1     | 0   |
| Recommenders and ranking                | 4     | 2    | 0       | 0           | 1     | 1     | 0   |
| Reinforcement learning, games, planning | 6     | 1    | 0       | 0           | 3     | 2     | 0   |
| Probabilistic and Bayesian              | 8     | 1    | 0       | 0           | 3     | 4     | 0   |
| Causal, survival, fairness, uncertainty | 8     | 1    | 0       | 0           | 3     | 4     | 0   |
| Covariance and graphs from data         | 7     | 1    | 0       | 0           | 0     | 5     | 1   |
| Optimisation and tuning                 | 4     | 1    | 0       | 0           | 2     | 1     | 0   |
| Vision, audio, signal, graphics         | 6     | 1    | 0       | 0           | 2     | 2     | 1   |
| Science, numerics, charts               | 7     | 1    | 0       | 0           | 2     | 2     | 2   |
| Data                                    | 4     | 2    | 1       | 0           | 0     | 1     | 0   |
| The course site's other asks            | 7     | 2    | 0       | 0           | 0     | 4     | 1   |
| **all function**                        | 122   | 29   | 5       | 6           | 32    | 45    | 5   |

### Around the function

| area                       | total | done | partial | being built | to do | later | out |
| -------------------------- | ----- | ---- | ------- | ----------- | ----- | ----- | --- |
| Finishing the short plan   | 35    | 30   | 2       | 0           | 3     | 0     | 0   |
| Joining and releasing      | 4     | 0    | 0       | 0           | 4     | 0     | 0   |
| Faults found               | 12    | 1    | 0       | 0           | 9     | 2     | 0   |
| Run endings and stepping   | 3     | 1    | 1       | 0           | 0     | 1     | 0   |
| Recording what is computed | 9     | 0    | 0       | 0           | 0     | 9     | 0   |
| Reference checks           | 5     | 0    | 0       | 0           | 2     | 3     | 0   |
| Docs and examples          | 4     | 1    | 0       | 0           | 3     | 0     | 0   |
| **all of these**           | 72    | 33   | 3       | 0           | 21    | 15    | 0   |

### The fraction done

- Function only: 29 of 72 "in" items are done (40%). 10 of those 29 are not joined.
- Everything: 62 of 129 "in" items are done (48%). 42 of those 62 are not joined.
- Counting "later" items too: 62 of 189 (33%).

How much I checked: 113 of 194 items by searching the code (names, files and terms), 58 from lane reports and
commits, 23 from documents only.

### The older lists, row by row

| source                                                        | rows  | where they stand                                                                                                                                                                                           |
| ------------------------------------------------------------- | ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Method catalogue, rows marked TODO                            | 435   | 217 have every named piece now, 51 have some, 33 have none by that name, 134 name nothing to look up. I searched a sample of the last three by other names and found most built. I did not check them all. |
| Completeness survey against other libraries, by feature group | 168   | 53 done, 8 partial or being built, 40 to do, 61 later, 6 out (each group is mapped to one item below)                                                                                                      |
| Your course site's asks                                       | 166   | 62 done, 95 open, 9 answered with "build it on the site". Its newest page adds 4 open asks (image resizing and tiling); its 7 drawing faults are fixed.                                                    |
| `docs/algorithm-gaps.md`                                      | 77    | all closed by its own status; not re-checked one by one                                                                                                                                                    |
| Scored methods (the four questions)                           | 1,150 | reference check: 306 yes, 2 no, 842 unknown; 88 cannot be stepped                                                                                                                                          |

# Part 1: function, by area

"Wave" points to the order in Part 2. "Done when" is the test for the item. An empty wave means not scheduled.

### Time series and forecasting

Have: Forecast a series behind one fit (seasonal naive, ETS, ARIMA) with one backtest and prediction intervals (done, not joined) [TS1]. Forecast with any regressor on lagged values (done, not joined) [TS2]. Find change points and motifs, decompose a series (STL), cointegration, VAR, GARCH [TS3].

| id   | what you cannot do yet, or only partly                                                                                              | state                      | call, and why                                        | size | folders               | done when                                                 | wave |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------- | -------------------------- | ---------------------------------------------------- | ---- | --------------------- | --------------------------------------------------------- | ---- |
| TS4  | Let the library choose ARIMA and ETS orders (auto ARIMA, auto ETS). Each order is given by hand today                               | being built                | in: a learner's first question about ARIMA           | M    | timeseries            | orders picked by AICc match statsmodels on fixtures       | 0    |
| TS5  | Theta and Croston forecasters. Intermittent demand has no method                                                                    | being built                | in: common baselines                                 | S    | timeseries            | fixtures against statsmodels                              | 0    |
| TS6  | Structural time series: level, trend and season as states you can watch being filtered. Kalman filter exists, no forecaster over it | being built                | in: shows what a state is                            | M    | timeseries            | the states play; matches statsmodels UnobservedComponents | 0    |
| TS7  | Markov switching regression and autoregression. Only a dataset named regimeSwitching                                                | being built                | in: regimes are a standard lesson                    | M    | timeseries            | matches statsmodels; regime probabilities per step        | 0    |
| TS8  | An additive forecaster with trend changes, seasons and holidays (Prophet-like). Missing                                             | being built                | in: widely met                                       | M    | timeseries            | components add back to the fit; planted break found       | 0    |
| TS9  | Classify and cluster whole series (DTW neighbours, soft-DTW, barycentre averaging, DTW k-means, ROCKET). Not possible today         | being built                | in: a whole kind of task is missing                  | M    | timeseries, distances | fixtures against dtw-python; each fit steps               | 0    |
| TS10 | Neural forecasters beyond N-BEATS (DLinear, N-HiTS, DeepAR). Only N-BEATS                                                           | not built                  | later: short plan says later; DLinear is nearly free | M    | nn/blocks, timeseries | same backtest as the classical ones                       |      |
| TS11 | Time-series pieces for probabilistic programs (random walk, AR, GARCH priors). Written by hand today                                | not built (from documents) | later: convenience                                   | S    | probprog              | a model using each recovers planted values                |      |

### Supervised learning on tables

Have: Linear and GLM family, trees, forests, boosting, SVM, neighbours, naive Bayes, GP, GAM, calibration, conformal, multi-label, resampling [SL1].

| id   | what you cannot do yet, or only partly                                                                                                                 | state     | call, and why                             | size | folders                       | done when                                             | wave |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | --------- | ----------------------------------------- | ---- | ----------------------------- | ----------------------------------------------------- | ---- |
| SL3  | Tell a boosted model that an effect must be monotone, or which features may interact; use categories as they are. No constraint option                 | not built | in: asked by the site; common in practice | M    | ensembles                     | a monotone fit is monotone on a grid; matches sklearn | 1D   |
| SL4  | Encode categories and dates: weight of evidence, leave-one-out, quantile encoders; date parts and cyclical features. Target and ordered encoders exist | not built | in: the step after loading a CSV          | S    | learn/preprocessing           | round trip in a pipeline on a table from readTable    | 1D   |
| SL5  | LOESS diagnostics, Fourier and wavelet bases, mixture discriminant, leaf refresh, holdout blending. Some exist in part                                 | not built | in: named by the site                     | S    | gam, linear, learn, ensembles | each site sketch runs                                 | 4P   |
| SL6  | Interpretable models: FIGS, shrunk trees, optimal trees, scoring systems, concept bottleneck, BRCG, MACE, ProtoSelect. Rule lists and surrogates exist | not built | later: good for teaching, many small ones | M    | trees, rules, explain         | one fixture or recovery test each                     |      |
| SL7  | Bayesian additive regression trees. trees/bayesian samples single trees                                                                                | not built | later: large; short plan says later       | L    | trees/bayesian                | matches a reference on a toy                          |      |
| SL8  | MARS; feature filters (constant, duplicate, correlated). Missing                                                                                       | not built | later: small                              | S    | learn, linear                 | fixtures                                              |      |
| SL9  | Stream learners: adaptive random forest, rolling regression, GEE. Hoeffding tree and online linear exist                                               | not built | later: less central                       | M    | trees, linear                 | beats a plain tree after a planted drift              |      |
| SL10 | Regression specification and normality tests, diagnostic plots. Some diagnostics exist                                                                 | not built | later: statistics course extras           | S    | stats/tests, linear           | fixtures against statsmodels                          |      |
| SL11 | Multiple imputation with pooled estimates. The iterative imputer gives one draw                                                                        | not built | later                                     | S    | learn/preprocessing           | pooled errors match statsmodels                       |      |

### Clustering, reduction, anomalies

Have: Clustering, mixtures, PCA family, ICA, NMF, LDA, manifold methods, detectors (isolation forest, LOF, HBOS, COPOD, ECOD, PCA) [UN1]. Dirichlet process mixture by collapsed Gibbs (done, not joined) [UN2]. Cluster categorical and mixed tables (k-modes, k-prototypes) (done, not joined) [UN5].

| id  | what you cannot do yet, or only partly                                                                                        | state     | call, and why                                  | size | folders                | done when                                          | wave |
| --- | ----------------------------------------------------------------------------------------------------------------------------- | --------- | ---------------------------------------------- | ---- | ---------------------- | -------------------------------------------------- | ---- |
| UN3 | More anomaly detectors: deep SVDD, autoencoder score, half-space trees for streams. The VAE rebuild score exists (not joined) | partial   | in: the neural and streaming kinds are missing | S    | anomaly                | each has a planted-outlier test and query channels | 2F   |
| UN4 | Find anomalies in a series from forecast or filter residuals. Matrix profile only                                             | not built | in: ties two things that exist                 | S    | anomaly, timeseries    | a planted spike is found; after lane ts1           | 2F   |
| UN6 | Tensor decompositions (CP, Tucker). Missing                                                                                   | not built | later: less central                            | M    | decomposition          | recovers planted factors                           |      |
| UN7 | OPTICS xi extraction, HDBSCAN prediction, regularised CCA, deep embedded clustering. Oblique rotations are done (not joined)  | partial   | later: small site asks                         | S    | cluster, decomposition | each matches sklearn or a sketch                   |      |
| UN8 | HDP topic model, nonlinear ICA by contrastive learning. Missing                                                               | not built | later: advanced                                | M    | decomposition, mixture | planted recovery                                   |      |

### Neural networks

Have: Differentiation, layers, optimisers, schedules, trainers, compiled gradients, KAN, equivariant and set layers, operator networks [NN1]. See why training fails: first NaN located, learning-rate range test, loss by noise level, mode coverage (done, not joined) [NN2].

| id  | what you cannot do yet, or only partly                                                                                              | state     | call, and why                            | size | folders         | done when                                                                         | wave |
| --- | ----------------------------------------------------------------------------------------------------------------------------------- | --------- | ---------------------------------------- | ---- | --------------- | --------------------------------------------------------------------------------- | ---- |
| NN3 | Ask for a small LeNet, VGG, ResNet or ViT by name and train it on digits. Only blocks; each network is assembled by hand            | not built | in: the names every course uses          | S    | nn/blocks       | each trains on the digit data to a stated accuracy in seconds, layers inspectable | 1A   |
| NN4 | gMLP unit, hypernetwork, activation patterns and linear regions. Missing                                                            | not built | in: small, visual                        | S    | nn              | example and test each                                                             | 1A   |
| NN5 | Physics-informed networks beyond the damped oscillator (heat, Burgers, Poisson). Oscillator exists (not joined)                     | partial   | in: the problems every PINN lesson uses  | S    | learn, datasets | error against the exact solution                                                  | 4O   |
| NN6 | Newer layers and attention variants (deformable conv, capsules, Linformer, Nystrom, LSH, mLSTM, RG-LRU), layer cost models. Missing | not built | later: course-site asks; many small ones | M    | nn              | shape, gradient check, reference fixture                                          |      |
| NN7 | Neural ODE classifier trainer, operator-learning helpers. ODE adjoint and operator blocks exist                                     | not built | later: plan says later                   | S    | nn, dynamics    | trains on two moons                                                               |      |

### Learning with few or no labels

Have: Active learning, weak supervision, positive-unlabelled, noisy labels, domain adaptation, MAML and Reptile [FL1]. Autoencoder, denoising, variational and vector-quantised autoencoders (done, not joined) [FL2]. Continual learning (plain, rehearsal, EWC) and federated averaging (FedAvg, FedProx) (done, not joined) [FL3].

| id  | what you cannot do yet, or only partly                                                                                                                                                     | state     | call, and why                                 | size | folders             | done when                                                    | wave |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------- | --------------------------------------------- | ---- | ------------------- | ------------------------------------------------------------ | ---- |
| FL4 | Train an encoder with no labels (SimCLR, BYOL, SimSiam, MAE) and see whether it learnt. Losses exist, and trainers for graphs and masked language models. None for images or plain vectors | not built | in: the largest missing idea in deep learning | M    | nn/training, learn  | a linear probe on the frozen encoder beats one on raw pixels | 1B   |
| FL5 | Semi-supervised training: mean teacher, FixMatch, and the site's low-density and constraint methods. Self-training and label propagation exist                                             | partial   | in: standard chapter                          | M    | learn               | uses unlabelled rows to beat supervised on two moons         | 2E   |
| FL6 | Learn a metric with a network: miners and proxy losses, dual encoder with frozen towers. Contrastive and triplet losses and linear metric learning exist                                   | not built | in: embeddings are everywhere                 | M    | losses, learn, data | retrieval recall rises on held-out classes                   | 2E   |
| FL7 | Few-shot by prototypes and matching networks. Prototype loss and episodes exist; no trainer                                                                                                | partial   | in: cheap, well known                         | S    | learn               | 5-way accuracy on held-out classes                           | 2E   |
| FL8 | Check a dataset before training: leaks, drift, label errors, near duplicates, in one report. Pieces exist, no report                                                                       | not built | in: useful first step for any learner         | M    | data, learn         | each planted fault in data/modifiers is reported             | 2H   |
| FL9 | Other continual methods (SI, LwF, iCaRL), self-paced learning, stopping rules for active learning, older metric learners. Missing                                                          | not built | later: extras                                 | S    | learn               |                                                              |      |

### Generative models

Have: GANs, normalising flows, diffusion, flow matching, restricted Boltzmann machines, autoregressive transformers [GE1].

| id  | what you cannot do yet, or only partly                                                                      | state     | call, and why                          | size | folders    | done when                                   | wave |
| --- | ----------------------------------------------------------------------------------------------------------- | --------- | -------------------------------------- | ---- | ---------- | ------------------------------------------- | ---- |
| GE2 | Conditional VAE and residual quantiser. Missing                                                             | not built | in: natural next step from the new VAE | S    | learn, nn  | samples follow the condition; codes rebuild | 4O   |
| GE3 | Energy-based classifier (JEM), RealNVP stack, semi-supervised GAN and VAE, mixture density network. Missing | not built | later: site asks                       | M    | nn, learn  | reference or planted density                |      |
| GE4 | Score distillation (SDS, VSD). Missing                                                                      | not built | later: niche                           | S    | stochastic | toy 2-D check                               |      |

### Language and text

Have: Tokenisers, n-grams, word vectors, parsing, retrieval, small transformers with cache and decoding, LoRA, quantisation [TX1].

| id  | what you cannot do yet, or only partly                                                                       | state     | call, and why                      | size | folders        | done when                                  | wave |
| --- | ------------------------------------------------------------------------------------------------------------ | --------- | ---------------------------------- | ---- | -------------- | ------------------------------------------ | ---- |
| TX2 | Tag words with parts of speech and names on a small tagged corpus. Taggers exist, no tagged corpus or recipe | not built | in: the classic sequence task      | S    | text, datasets | held-out tag accuracy on a bundled corpus  | 2G   |
| TX3 | Word alignment for translation (IBM models). Missing                                                         | not built | in: EM lesson every NLP course has | S    | text           | fixtures against nltk; alignments per step | 2G   |
| TX4 | Run preference training on a toy task (DPO, group-relative) and watch the policy move. Losses exist; no run  | not built | in: how chat models are tuned      | M    | learn, agents  | reward rises on the toy                    | 2G   |
| TX5 | Sentiment lexicon, language identification, document vectors, word mover's distance. Missing                 | not built | later: older methods               | S    | text           |                                            |      |
| TX6 | Small image-text model (zero-shot by contrast). Zero-shot estimator exists                                   | not built | later: after FL4                   | M    | learn          | zero-shot accuracy on rendered shapes      |      |

### Graph learning

Have: Graph algorithms, node2vec, GCN, SAGE, GAT, GIN, link scores and edge splits, self-supervision on graphs [GR1]. Label the nodes of one graph with a GCN behind fit (done, not joined) [GR2].

| id  | what you cannot do yet, or only partly                                                                                | state     | call, and why                                            | size | folders         | done when                                      | wave |
| --- | --------------------------------------------------------------------------------------------------------------------- | --------- | -------------------------------------------------------- | ---- | --------------- | ---------------------------------------------- | ---- |
| GR3 | Classify whole graphs (molecules): batch graphs and pool them. Cannot batch graphs; only global max and top-k pooling | not built | in: a whole kind of task is missing                      | M    | data, nn, learn | accuracy on a small graph set; pooling visible | 1C   |
| GR4 | Load the usual small graph datasets (Cora, CiteSeer, MUTAG). Only the karate club                                     | not built | in: every graph lesson uses them; owner decides bundling | S    | datasets        | loaders with truth and licence note            | 1C   |
| GR5 | Predict links with a graph autoencoder (GAE, VGAE). Scores and splits exist                                           | not built | in: short, teaches well                                  | S    | nn, learn       | AUC above the neighbourhood scores             | 1C   |
| GR6 | More graph layers (Chebyshev, APPNP, GINE), rewiring, temporal graphs, WL tests, cuts and connectivity. Missing       | not built | later: extras                                            | M    | nn, graph       | fixtures                                       |      |

### Recommenders and ranking

Have: Ranking metrics, learning to rank, ratings, click models, matrix factorisation [RC1]. Recommend items behind fit and recommend (matrix factorisation, item neighbours, popularity) (done, not joined) [RC2].

| id  | what you cannot do yet, or only partly                            | state     | call, and why                      | size | folders   | done when                          | wave |
| --- | ----------------------------------------------------------------- | --------- | ---------------------------------- | ---- | --------- | ---------------------------------- | ---- |
| RC3 | EASE, SLIM, user neighbours, SVD++, LightGCN. Missing             | not built | in: EASE is a few lines and strong | S    | learn     | beats popularity on the same split | 4M   |
| RC4 | Recommend the next item from a session (GRU4Rec, SASRec). Missing | not built | later: plan says later             | M    | nn, learn | hit rate on click sessions         |      |

### Reinforcement learning, games, planning

Have: Bandits, tabular and deep RL, offline, model-based, AlphaZero, cooperative agents, imitation, preference reward, CFR, search, planning, evolution [RL1].

| id  | what you cannot do yet, or only partly                                                                                                                  | state     | call, and why                            | size | folders             | done when                                              | wave |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | ---------------------------------------- | ---- | ------------------- | ------------------------------------------------------ | ---- |
| RL2 | Plan a path in continuous space (RRT, PRM) and more grid search (Theta*, D* Lite, LRTA*, AND-OR). A* family only                                        | not built | in: very visual; robotics lesson         | M    | search              | path length and nodes expanded against A*; steps drawn | 3K   |
| RL3 | Masked and recurrent PPO. Only a taxi action mask                                                                                                       | not built | in: common need                          | S    | agents              | solves a partially observed corridor                   | 3K   |
| RL4 | Gittins index. Missing                                                                                                                                  | not built | in: asked by site                        | S    | agents              | matches published table                                | 3K   |
| RL5 | More board games and worlds (Othello, Hex, chess, lunar lander, particle worlds), MAPPO, opponent shaping. Go, Connect Four, tic-tac-toe, MinAtar exist | not built | later: each is work with little new idea | M    | environments, games | rules tests                                            |      |
| RL6 | More evolutionary and repeated games. Replicator dynamics exists                                                                                        | partial   | later: extras                            | S    | games               | fixtures                                               |      |

### Probabilistic and Bayesian

Have: Probabilistic programs: MCMC, SMC, VI, EP, message passing, Laplace, diagnostics, reparametrisation, Bayesian networks [PB1].

| id  | what you cannot do yet, or only partly                                                                                                              | state     | call, and why                              | size | folders                      | done when                                       | wave |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | ------------------------------------------ | ---- | ---------------------------- | ----------------------------------------------- | ---- |
| PB2 | Check a fitted model with LOO-PIT, leave-future-out, Bayesian R2, prior and likelihood sensitivity. Missing                                         | not built | in: the second half of a Bayesian workflow | S    | probprog/validation          | matches ArviZ on fixtures                       | 3I   |
| PB3 | Infer from a simulator with a neural posterior. ABC only                                                                                            | not built | in: modern, small, visual                  | M    | probprog, nn                 | recovers planted parameters; calibration passes | 3I   |
| PB4 | Multivariate Student t, Rayleigh, Burr, Lomax, Zipf, Skellam and other named distributions. Missing                                                 | not built | in: cheap breadth                          | S    | dists                        | fixtures against scipy                          | 3I   |
| PB5 | Multi-output, deep and heteroscedastic Gaussian processes. Coregionalisation kernel and sparse GP exist                                             | partial   | later: advanced                            | M    | gp, kernels                  | fixtures                                        |      |
| PB6 | Reversible jump, Bayesian quadrature, experimental design. Missing                                                                                  | not built | later: advanced                            | M    | sampling, probprog           | planted answers                                 |      |
| PB7 | The open limits of EP (14 rows in ep-gaps.ts). Listed in the code with plans                                                                        | partial   | later: engine depth, not new use           | L    | message-passing, probprog/ep | each row covered or closed                      |      |
| PB8 | The open limits of variational inference (REBAR, wake-sleep, VOGN, network Laplace, Bayesian convolution, DAIS and others). Listed in vi-gaps files | partial   | later: engine depth                        | M    | probprog/variational         | each row closed                                 |      |

### Causal, survival, fairness, uncertainty

Have: Causal effects, causal forests, discovery, survival (Kaplan-Meier, Cox, AFT, forests, competing risks), fairness, conformal [CA1].

| id  | what you cannot do yet, or only partly                                                                         | state     | call, and why                      | size | folders              | done when                                | wave |
| --- | -------------------------------------------------------------------------------------------------------------- | --------- | ---------------------------------- | ---- | -------------------- | ---------------------------------------- | ---- |
| CA2 | Survival data with covariates that change over time and late entry. Missing                                    | not built | in: common in real survival data   | S    | survival             | matches lifelines on start-stop data     | 3J   |
| CA4 | Learn who to treat (policy tree) and check effect estimates on held-out data. Uplift tree and forests exist    | not built | in: turns estimates into decisions | S    | causal               | regret falls on planted data             | 3J   |
| CA5 | Load the textbook Bayesian networks (Asia, Alarm, Sachs) and BIF files. Missing                                | not built | in: every PGM lesson               | S    | pgm, datasets        | structure learning run against the truth | 3J   |
| CA3 | Treatments over time: g-formula, marginal structural models, dynamic regimes. Missing                          | not built | later: plan says later             | M    | causal               | planted truth                            |      |
| CA6 | Causal attribution and root cause, additive noise direction, exact structure search, structure scores. Missing | not built | later: extras                      | M    | causal, pgm/learning | planted graphs                           |      |
| CA7 | Conformal risk control, Venn-Abers, fairness reductions for error rate and group loss. Missing                 | not built | later: extras                      | S    | learn, fairness      | coverage on fixtures                     |      |
| CA8 | Real survival datasets. Missing                                                                                | not built | later: small                       | S    | datasets             | loader and licence                       |      |

### Covariance and graphs from data

Have: Covariance and precision: shrinkage (linear, nonlinear, to targets), repair, thresholding, robust (MCD, Tyler), POET, rank based, graphical lasso with selection, neighbourhood graphs [CV1].

| id  | what you cannot do yet, or only partly                                                                          | state     | call, and why                 | size | folders                 | done when                           | wave |
| --- | --------------------------------------------------------------------------------------------------------------- | --------- | ----------------------------- | ---- | ----------------------- | ----------------------------------- | ---- |
| CV2 | Covariance that moves: EW and online updates, HAC errors, DCC. Missing                                          | not built | later: finance-leaning        | M    | covariance, linear      | fixtures against statsmodels/pandas |      |
| CV3 | Joint, time-varying and latent graphical lasso; SCAD and MCP penalties. Missing                                 | not built | later: research-leaning       | M    | covariance              | planted graphs                      |      |
| CV4 | Tests and forecast scores for covariance matrices. Mauchly and Box M exist                                      | partial   | later: specialist             | S    | stats/tests, covariance | fixtures                            |      |
| CV5 | More robust scatter and missing-data covariance (OGK, M-estimators, cellwise, EM). Missing beyond MCD and Tyler | not built | later: specialist             | M    | covariance              | planted outliers                    |      |
| CV6 | Geometry of positive definite matrices (affine-invariant, log-Euclidean means). Missing                         | not built | later: niche                  | M    | numerics/geometry       | fixtures against geomstats          |      |
| CV7 | Finance covariance inputs (Gerber). Missing                                                                     | not built | out: finance, not learning ML | S    | covariance              |                                     |      |

### Optimisation and tuning

Have: Solvers, LP and QP, online learning, evolution, NSGA-II, TPE, Hyperband, GP and multi-objective Bayesian optimisation [OP1].

| id  | what you cannot do yet, or only partly                                                          | state     | call, and why                                    | size | folders        | done when                      | wave |
| --- | ----------------------------------------------------------------------------------------------- | --------- | ------------------------------------------------ | ---- | -------------- | ------------------------------ | ---- |
| OP2 | Bayesian optimisation with forests, constraints, cheap-and-dear fidelities and batches. GP only | not built | in: the site asks; real tuning needs constraints | M    | tune           | beats random on the testbeds   | 3L   |
| OP3 | Population based training and BOHB. Missing                                                     | not built | in: asked by site                                | S    | tune           | matches the site's toy problem | 3L   |
| OP4 | Study analysis, portfolios, test problems, Sobol sensitivity. Partly                            | not built | later: extras                                    | S    | tune, datasets | fixtures                       |      |

### Vision, audio, signal, graphics

Have: Filters, spectra, wavelets, audio features, image features, geometry, tracking, stereo, segmentation, path tracing, NeRF, splats [VS1].

| id  | what you cannot do yet, or only partly                                                                                                               | state                      | call, and why                                       | size | folders                | done when                             | wave |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- | --------------------------------------------------- | ---- | ---------------------- | ------------------------------------- | ---- |
| VS2 | Augment images, points and tables the standard ways (random affine, RandAugment, jitter). Basic augmentations exist                                  | not built                  | in: used in every training lesson                   | S    | data/modifiers, vision | seeded output; boxes move with pixels | 2H   |
| VS3 | Resize with area, bicubic and Lanczos; letterbox and crop to shape; overlapping tiles and stitching; zone plate. resize does nearest and linear only | not built                  | in: newest site asks                                | S    | signal/image, vision   | fixtures against Pillow/OpenCV        | 2H   |
| VS4 | Region properties, detection targets, class activation maps, Radon transform, LIME for images and text. Components and detection metrics exist       | not built                  | later: extras                                       | S    | vision, explain        | fixtures                              |      |
| VS5 | Audio extras (weightings, Griffin-Lim, LFCC). Missing                                                                                                | not built                  | later: extras                                       | S    | signal/audio           | fixtures against librosa              |      |
| VS6 | Trained detectors, pretrained weights, PNG, JPEG and WAV reading. Missing                                                                            | not built (from documents) | out: needs large downloads or codecs; plan says out | L    |                        |                                       |      |

### Science, numerics, charts

Have: ODEs, PDEs, control, filtering, chaos, automata, numerics, symbolic algebra [SC1].

| id  | what you cannot do yet, or only partly                                                                              | state     | call, and why                         | size | folders          | done when                                         | wave |
| --- | ------------------------------------------------------------------------------------------------------------------- | --------- | ------------------------------------- | ---- | ---------------- | ------------------------------------------------- | ---- |
| SC2 | Neuron models (Hodgkin-Huxley, Izhikevich, FitzHugh-Nagumo, integrate and fire). Missing                            | not built | in: very visual bridge to networks    | S    | dynamics         | spike trains match a reference; phase plane draws | 4N   |
| SC3 | Total correlation, variation of information, partial information decomposition. Entropy and mutual information only | not built | in: finishes the information chapter  | S    | information      | fixtures against dit or by hand                   | 4N   |
| SC4 | Reaction-diffusion, delay equations, molecular dynamics, Lambert problem. Missing                                   | not built | later: not ML                         | M    | dynamics         | reference solutions                               |      |
| SC5 | NaN-aware reductions, set operations, product quantisation. Partly                                                  | not built | later: convenience                    | S    | tensor, numerics | fixtures against numpy                            |      |
| SC6 | Sparse matrix formats, full computer algebra, graph export of models. Missing                                       | not built | out: speed or not ML                  | -    |                  |                                                   |      |
| VZ1 | New chart types for diagnostics (MCMC plots, silhouette, lift). Records exist for several                           | not built | out: visualisation is not the concern | M    | render           |                                                   |      |

### Data

Have: Read a CSV into typed columns (done, not joined) [DA1]. Generators that carry their truth; text, image and tabular datasets; save and reload a fitted model [DA2].

| id  | what you cannot do yet, or only partly                                                                                            | state     | call, and why             | size | folders  | done when                             | wave |
| --- | --------------------------------------------------------------------------------------------------------------------------------- | --------- | ------------------------- | ---- | -------- | ------------------------------------- | ---- |
| DA3 | Generators the site asks for (tuning surfaces, glyphs, time series, sets and molecules, classification tasks). Many exist in part | partial   | in: unblocks site figures | M    | datasets | each with truth, seeded               | 4P   |
| DA4 | Learn one row at a time from more models (partial fit). Online linear and naive Bayes only                                        | not built | later: less central       | S    | learn    | same result as fit on stationary data |      |

### The course site's other asks

Have: Options the course site asked for and its wrong results (7 faults, 29 options) [SL2]. Site asks already answered (multistep stability, co-ranking, control limits, edit distance detail and others) and the 7 drawing faults [SI1].

| id  | what you cannot do yet, or only partly                                                                                                                                             | state                      | call, and why                                       | size | folders                | done when                               | wave |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- | --------------------------------------------------- | ---- | ---------------------- | --------------------------------------- | ---- |
| SI2 | Traces for the site's sketches: rule learners, logic programming, inference and sequence algorithms, linear paths. Results exist; step records do not                              | partial (from documents)   | later: site decides which it still needs            | M    | rules, logic, linear   | the sketch is replaced by a library run |      |
| SI3 | Statistics and model-selection studies and small helpers (LM, SP, DY, RP, LT, TU, NF rows). Partly                                                                                 | not built (from documents) | later: many tiny ones; do in passing                | M    | stats, learn, dynamics | sketch replaced                         |      |
| SI4 | Other small options (stochastic range, perplexity trace, quantisation range, histogram distribution, walk counts, knowledge graph models, density detector, UMAP directed). Partly | not built                  | later: small                                        | S    | several                | per request                             |      |
| SI5 | Speed requests (13 rows). One done                                                                                                                                                 | not built (from documents) | later: speed is not a goal, but slider drag is felt | M    | several                | site timings met                        |      |
| SI6 | Site asks the library answered with "compose it on the site" (9 entries)                                                                                                           | not built (from documents) | out                                                 | -    | site                   |                                         |      |

# Part 2: the order

Rules for every wave:
- At most four lanes. A lane owns its folders. In `learn/` a lane only adds its own new files.
- `index.ts`, barrels, the agent index, the API surface and the changelog are left to whoever joins.
- A lane that makes a method also makes it observable and steppable, adds a reference check, and adds one example where
  it is a new kind of task (items E2a, K1, O1, O2). It checks the unchecked methods in the files it opens.
- Only local tests.
- Before a branch is joined, a second agent that did not write it reads the diff, runs its tests on the joined code,
  and tries each "done when" from outside. Findings are fixed or written down.
- Where the shape is unknown, build the smallest case first and go on only if it works.

## Wave 0: join what is built

One joining lane and up to three readers. Finish the lanes still running (time series and site asks).
Join in this order: trace, bases, inside, classic, networks, new models, time series, site. Wire what the lanes left
for the join (inner runs in the race sweep and sessions, the data card, fork options, the autoencoder's transformed
query, observables for agents). Fix faults F3 to F6 and F8, and mark the stale TODOs (O3).
**Go on when** one full check passes on the joined branch. Release on your word.

## Wave 1: whole tasks that are missing

| lane                      | items                 | folders                                                           | first                                         | go on when                                                                    |
| ------------------------- | --------------------- | ----------------------------------------------------------------- | --------------------------------------------- | ----------------------------------------------------------------------------- |
| A networks by name        | NN3, NN4              | nn/blocks, nn/module                                              | LeNet first                                   | LeNet reaches its stated accuracy on the digit data in seconds; then the rest |
| B learning without labels | FL4, B4               | nn/training, new files in learn                                   | SimCLR on digits with a linear probe          | the probe beats a probe on raw pixels; if not, stop and report                |
| C graphs                  | GR3, GR4, GR5         | graph, nn/functional/graph.ts, data, datasets, new files in learn | batch two graphs and match them one at a time | batched and single outputs agree; then pooling; then a classifier             |
| D tables                  | SL3, SL4, A2, F1, F12 | ensembles, linear, learn/preprocessing                            | monotone trees only                           | a monotone fit is monotone on a grid and matches sklearn                      |

## Wave 2: learn from less, and take data in

| lane                         | items             | folders                                           | first                                  | go on when                                                   |
| ---------------------------- | ----------------- | ------------------------------------------------- | -------------------------------------- | ------------------------------------------------------------ |
| E semi-supervised and metric | FL5, FL6, FL7, F2 | losses, new files in learn (after lane B)         | mean teacher on two moons              | beats the supervised fit on the same few labels              |
| F anomalies and series       | UN3, UN4          | anomaly, timeseries (after time series is joined) | forecast residual score                | a planted spike is found                                     |
| G text                       | TX2, TX3, TX4     | text, datasets/corpus, agents                     | IBM model 1                            | matches nltk on a small fixture                              |
| H pictures and data checks   | VS2, VS3, FL8     | data, vision, signal/image                        | the report on data with planted faults | each planted fault is reported and clean data is not flagged |

## Wave 3: Bayesian, causal, planning, tuning

| lane                         | items             | folders                         | first                                  | go on when                                        |
| ---------------------------- | ----------------- | ------------------------------- | -------------------------------------- | ------------------------------------------------- |
| I checking and simulation    | PB2, PB3, PB4, K2 | probprog, dists, sampling       | neural posterior on one Gaussian model | it recovers the exact posterior; then calibration |
| J survival, policy, networks | CA2, CA4, CA5     | survival, causal, pgm, datasets | start-stop Cox                         | matches lifelines                                 |
| K planning and agents        | RL2, RL3, RL4     | search, agents                  | RRT on one map                         | a collision-free path, drawn step by step         |
| L tuning                     | OP2, OP3          | tune                            | forest surrogate                       | beats random search on the testbeds               |

## Wave 4: the rest of "in"

| lane                     | items                                        | folders                                     | first            | go on when                                   |
| ------------------------ | -------------------------------------------- | ------------------------------------------- | ---------------- | -------------------------------------------- |
| M recommenders           | RC3                                          | learn/recommender.ts                        | EASE             | beats popularity on the same split           |
| N science                | SC2, SC3                                     | dynamics, information                       | one neuron model | spike times match a reference                |
| O generative and physics | GE2, NN5                                     | learn/vae.ts, learn physics files, datasets | conditional VAE  | samples follow the condition                 |
| P site asks              | SL5, DA3 (and SI2 rows the site still needs) | gam, linear, datasets                       | one sketch       | the site sketch is replaced by a library run |

Folder notes: in wave 2 lane H owns `data`, so lane E keeps its samplers in `losses`. In wave 4 lanes M and O both add to
`learn`, in different files. After wave 4, take "later" items by what you want to use.

# Part 3: the rest (correctness, endings, recording, faults, docs)

These matter, and each is tied to the function above. They are not the point of the plan.

## Which methods deserve a reference check

842 methods have no proof either way. Do not treat them as equal. Most are reached by some test.

| item | what                                                                                    | unchecked methods | call  |
| ---- | --------------------------------------------------------------------------------------- | ----------------- | ----- |
| K1   | numbers a learner will compare with sklearn, statsmodels or scipy                       | 244               | in    |
| K2   | inference against exact answers                                                         | 150               | in    |
| K3   | optimisers, numerics, dynamics                                                          | 131               | later |
| K4   | agents, search, logic, graphs, games, rules (known-answer behaviour tests, not goldens) | 196               | later |
| K5   | explanations, networks, vision and the rest                                             | 121               | later |

The split is by domain folder, so it is rough. K1 includes all of `learn`, where some entries are wrappers that need no
check of their own. The list is in `backlog/unchecked-methods.tsv`.

### Finishing the short plan

Have, on branches and not joined (30): S0a, S0b, S30a, S30b, S30c, A1, A3, A4, A5, A6, B1, B2, B3, B5, B6, C1, C2, C3, C4, C5, C6, D1, D2, D3, D4, D5, D6, E1, E2, E3. The words for each are in `backlog/items.tsv`.

| id   | item                                                                                                               | state     | call, and why | size | folders     | done when                                  | wave |
| ---- | ------------------------------------------------------------------------------------------------------------------ | --------- | ------------- | ---- | ----------- | ------------------------------------------ | ---- |
| S0c  | Release 0.1.18: one full check on the final commit, then merge, push and tag on the owner's word                   | not built | in            | S    | root        | CI green and tag                           | 0    |
| S30d | Runs inside runs keep their record. Done in trace; the race sweep and estimator sessions still to wire at the join | partial   | in            | S    | learn/bases | race logs inner steps; sessions take inner | 0    |
| A2   | Residuals, leverage and Cook's distance on a linear fit. Not in any lane report                                    | not built | in            | S    | linear      | channels match statsmodels influence       | 1D   |
| B4   | Per-row loss, gradient noise and sharpness on request. Not assigned to a lane                                      | not built | in            | S    | nn/training | values match a direct computation          | 1B   |
| E4   | A run says what data it was given. Done in trace; learn bases still to pass the data card                          | partial   | in            | S    | learn/bases | every estimator run carries it             | 0    |

### Joining and releasing

| id  | item                                                                                                 | state     | call, and why | size | folders         | done when                                       | wave |
| --- | ---------------------------------------------------------------------------------------------------- | --------- | ------------- | ---- | --------------- | ----------------------------------------------- | ---- |
| J1  | Join the eight branches and wire what they left for the join. tr1, sb1, in1, nw1, la1, lb1, sr1, ts1 | not built | in            | M    | many            | one branch builds; each lane's tests pass on it | 0    |
| J2  | Independent review of each branch before it is joined                                                | not built | in            | M    | all             | findings fixed or listed                        | 0    |
| J3  | Barrels, agent index, API surface, changelog                                                         | not built | in            | S    | root            | checks pass                                     | 0    |
| J4  | Move the fault commits onto the release branch, decide the VI digest baseline                        | not built | in            | S    | probprog, trace | full check green                                | 0    |

### Faults found

Have: Faults fixed on the way: seek from another run's checkpoint, RTS smoother inputs, pipeline NaN, ARIMA errors (done, not joined) [F11].

| id  | item                                                                                                             | state                      | call, and why | size | folders               | done when                   | wave  |
| --- | ---------------------------------------------------------------------------------------------------------------- | -------------------------- | ------------- | ---- | --------------------- | --------------------------- | ----- |
| F1  | solver {kind: 'coordinateDescent'} silently runs IRLS                                                            | not built                  | in            | S    | linear                | throws or runs it           | 1D    |
| F2  | mse broadcasts [n, 1] against [n] without saying                                                                 | not built                  | in            | S    | losses                | throws on the shape         | 2E    |
| F3  | A distribution fit gives NaN standard errors and no reason                                                       | not built                  | in            | S    | stats                 | reason on the result        | 0     |
| F4  | The classifier decision surface fails on graph input                                                             | not built                  | in            | S    | learn                 | works or refuses by name    | 0     |
| F5  | Node 24.22.1 gives wrong numbers with its mid-tier compiler                                                      | not built                  | in            | S    | tooling, docs         | documented and pinned       | 0     |
| F6  | validationCurve may drop a dotted parameter (not reproduced by me)                                               | not built (from documents) | in            | S    | learn/model-selection | test settles it             | 0     |
| F7  | Owner calls: status of fixed-draw NUTS runs; funnel Laplace start worse than random                              | not built                  | in            | S    | probprog              | decision recorded           | owner |
| F8  | ctx.log outside a session ignores the trace policy's schedule                                                    | not built                  | in            | S    | trace                 | document it                 | 0     |
| F12 | The channel query/std of linear models is described as the predictive spread; it includes the noise of a new row | not built                  | in            | S    | linear                | the words match the value   | 1D    |
| F9  | Panels re-render on every player step (review rows RD-12, RD-14)                                                 | not built (from documents) | later         | M    | render                | one memoised panel measured |       |
| F10 | No single rule for NaN and Infinity inputs (review row ND-11)                                                    | partial (from documents)   | later         | M    | many                  | one rule, tested            |       |

### Run endings and stepping

Have: Every one-call learn fit ends with a status (41) (done, not joined) [E1a].

| id  | item                                                                                                                                                                                                                   | state     | call, and why | size | folders                                               | done when                        | wave       |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | ------------- | ---- | ----------------------------------------------------- | -------------------------------- | ---------- |
| E2a | Step the iterative methods that cannot be stepped. 88 of 1,150 scored methods on the old count; la1 then added 11 sessions and left 7 (dynamics ensemble, pipeline, linear model, graph CRF, the two halving searches) | partial   | in            | M    | learn, linear, decomposition, anomaly, manifold, tune | each iterative one has a session | every lane |
| E3a | Prove the honest end of each run with a bad-input case. 712 methods end with a status but no such case                                                                                                                 | not built | later         | L    | all                                                   | rows per family                  |            |

### Recording what is computed

| id  | item                                                                                                              | state                      | call, and why | size | folders                   | done when        | wave |
| --- | ----------------------------------------------------------------------------------------------------------------- | -------------------------- | ------------- | ---- | ------------------------- | ---------------- | ---- |
| R1  | Classic models: intervals, margins, distance from training data, calibration scores. A2 and A5 are the first part | partial (from documents)   | later         | M    | linear, learn, metrics    | channels         |      |
| R2  | Agents: gradient size, model error, gap to the optimal value, visit counts, search retries                        | not built (from documents) | later         | M    | agents, rl, search        | channels         |      |
| R3  | Networks: optimiser velocity, second moment, effective step; per-operation profile                                | not built (from documents) | later         | S    | optim, nn                 | channels         |      |
| R4  | Record on a trigger, part of a tensor, a live session from a saved run, replay check                              | not built (from documents) | later         | M    | trace                     | one example each |      |
| R5  | Probabilistic and control: NUTS path, Laplace covariance, grid posterior, PSIS-LOO, QP and Riccati internals      | not built (from documents) | later         | M    | probprog, optim, dynamics | channels         |      |
| R6  | Vision: tracker state, cost volume, feature pyramid                                                               | not built (from documents) | later         | S    | vision                    | channels         |      |
| R7  | Signal and graphics: pitch difference function, beat score, per-pixel variance, BVH visits                        | not built (from documents) | later         | S    | signal, graphics          | channels         |      |
| R8  | Causal, survival and text: what each fit computes and does not report                                             | not built (from documents) | later         | M    | causal, survival, text    | channels         |      |
| R9  | Covariance and anomaly: channel tables exist; fill what the survey rows ask                                       | partial                    | later         | S    | covariance, anomaly       | channels         |      |

### Reference checks

| id  | item                                                                                                                                                                                                              | state     | call, and why | size | folders                                              | done when                                        | wave       |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | ------------- | ---- | ---------------------------------------------------- | ------------------------------------------------ | ---------- |
| K1  | Reference checks where a learner compares numbers with sklearn, statsmodels or scipy. linear, trees, ensembles, clustering, covariance, reduction, kernels, time series, anomaly, manifold, GAM, GP, SVM, mixture | not built | in            | M    | those folders                                        | a golden test reaches each; rows in the appendix | every lane |
| K2  | Check inference against exact answers (samplers, VI, EP, graphical models)                                                                                                                                        | not built | in            | M    | probprog, sampling, stochastic, message-passing, pgm | a golden or exact-posterior test each            | 3I         |
| K3  | Check optimisers, numerics and dynamics against scipy                                                                                                                                                             | not built | later         | M    | optim, numerics, dynamics                            | goldens                                          |            |
| K4  | Known-answer behaviour tests for agents, search, logic, games, patterns, rules                                                                                                                                    | not built | later         | M    | agents, search, logic, games, patterns, rules        | learns or finds the planted answer               |            |
| K5  | Explanations, fairness, sketches and the rest                                                                                                                                                                     | not built | later         | S    | explain, fairness, sketches, others                  | goldens or planted truth                         |            |

### Docs and examples

Have: TSDoc with a checked example on every export [O4].

| id  | item                                                                                                            | state     | call, and why | size | folders  | done when              | wave       |
| --- | --------------------------------------------------------------------------------------------------------------- | --------- | ------------- | ---- | -------- | ---------------------- | ---------- |
| O1  | One runnable example per new kind of task (forecast, recommend, autoencode, classify graphs, pretrain)          | not built | in            | S    | examples | figure and tape        | every lane |
| O2  | structure.md lists the new files. The lanes' additions not checked by me                                        | not built | in            | S    | docs     | no file without a home | every lane |
| O3  | Delete or mark stale TODOs in the catalogue, completeness and structure.md. They report built things as missing | not built | in            | S    | docs     | each TODO is true      | 0          |

# Part 4: decisions for you

| #   | decision                                                                                                                       | recommendation                                                | for                                                        | against                                                      |
| --- | ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------------------ |
| 1   | What "complete" means                                                                                                          | the proposal above: tasks, not parity with other libraries    | a list that can be finished                                | some well-known methods stay "later"                         |
| 2   | Join before building more                                                                                                      | yes                                                           | 42 finished items become usable; lanes stop drifting apart | a few lanes' worth of waiting                                |
| 3   | When to release, and the number                                                                                                | after the join, as 0.2.0                                      | many new areas and changed behaviour                       | a larger release; a fault is harder to trace; the site waits |
| 4   | Whole-graph classification: the short plan said later                                                                          | move to in                                                    | a whole kind of task, mostly from existing layers          | needs batching, which touches `data`                         |
| 5   | Neural forecasters (DLinear, N-HiTS, DeepAR)                                                                                   | keep later                                                    | the classical set is being built first                     | they are what people now hear about                          |
| 6   | Ship small real datasets (Cora, CiteSeer, MUTAG, textbook networks, survival)                                                  | yes, small ones, on their own import path, with licence notes | lessons match the books                                    | package size; each licence must be read                      |
| 7   | The course site's 99 open asks                                                                                                 | only those that block a figure, and you name them             | most are small one-off helpers                             | the site keeps its own copies                                |
| 8   | Reference checks                                                                                                               | require K1 and K2; leave K3 to K5                             | puts checks where a wrong number misleads                  | some methods stay unproven                                   |
| 9   | What is out: trained detectors and weights, image and audio file reading, GPU, sparse formats, new chart types, finance inputs | confirm out                                                   | none of them helps you learn in a tab                      | some demos will want a real photo                            |
| 10  | A run with a fixed number of NUTS draws: does it end "completed"?                                                              | yes                                                           | matches the rule already applied elsewhere                 | callers that test for "converged" change                     |
| 11  | `ctx.log` outside a session ignores the trace policy                                                                           | document it, change nothing                                   | no behaviour change                                        | a surprise stays                                             |
| 12  | Laplace start on the funnel is worse than a random start (from the progress log)                                               | write the limit down                                          | it is a property of the start on that shape                | a user can still pick it and be misled                       |

# What I could not verify

- Nothing was run. "Done" on a branch rests on the lane's report and on the files and names being there. It does not say
  the work is correct.
- A search by name or term can miss a thing built under another name, so a "to do" row may partly exist. It can also
  find a name whose behaviour is thin.
- The lanes for time series and site asks were still working while I wrote. Their states here are as of 23:06 and will
  be out of date soon. Unfinished files are counted as "being built", not done.
- The completeness survey's "absent" names are older than the code. I regrouped them and searched by group, not name by
  name (15,438 names).
- The course site's large gap file: I read headings and the newest entries, and used its open list of 12 December and
  omai's replies for the rest.
- `structure.md` and catalogue TODOs: checked by sample. Render gap lists, the design and performance notes and the
  paper plan were not read for items.
- Sizes are judgement. S is up to about 500 lines with tests, M 500 to 2000, L more.

# Files beside this one

- `backlog/items.tsv`: every item with all its fields, and which survey groups and site asks it holds.
- `backlog/survey-groups.tsv`: the 168 feature groups, each mapped to an item.
- `backlog/site-requests.tsv`: the site's asks and their state.
- `backlog/catalogue-todos.tsv`: the 435 catalogue TODO rows with the name check.
- `backlog/unchecked-methods.tsv`: the 842 methods without a reference verdict.
