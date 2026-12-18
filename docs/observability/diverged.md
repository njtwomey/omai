# The audit of `diverged`

Run on 2026-12-17 because the owner was concerned that runs end `diverged` when they should not. Since release 0.1.17 many
runs had been made to end `diverged` on a number that is not finite, and an infinity often means something (a forbidden
action, an unreachable state, a reward without bound). Both halves compared the last release with the new code on the same
inputs. A rows were wrong and are fixed; B rows are judgement calls, not changed; "not probed" is what remains.

## Half 1

probprog, optim, linear, nn, pgm, message-passing, sampling, stochastic, gp, gam, covariance, cluster, decomposition, mixture, learn, trees, ensembles, svm, kernel-methods, fairness, information, stats, survival.

Worktree: /Users/nialltwomey/workspace/whitebox-js/.claude/worktrees/agent-dv1-diverged

### Commits

- In main already: 415833dc7, e4278123a (svm), d82a2f5a0 (cluster), 420b2ba14 (optim), ba7db967c (nn attacks), 7021bc8f2 (stochastic).
- NOT in main (to merge): 0dcc1c202 (probprog sbc), 5251bd6fd (optim + base/penaltyOf), 583bf7a3d (linear), 97d2159f0 (covariance), 80af08382 (nn).
  No file in them was changed on main since the branch point, so no conflict is expected (merge not run). 5251bd6fd must go first: the next two import penaltyOf.
- Gate per commit: tsc, biome, type-definitions, banned, layers, barrels, the changed examples, the touched test files. Full suite not run.
- linear/quantity.test.ts fails on this branch point for a reason that is not ours; main has the fix (f3daadbda).

### A (wrong, fixed)

| area       | call                                                         | input                                            | baseline                    | new (before the fix)                                                                                       |
| ---------- | ------------------------------------------------------------ | ------------------------------------------------ | --------------------------- | ---------------------------------------------------------------------------------------------------------- |
| svm        | linearSvc (3 classes), svc squaredHinge pairs, gradTol 1e-12 | 3 blobs                                          | every class solved          | ended at the first failed line search, later classes zero                                                  |
| cluster    | affinityPropagationAlgorithm                                 | similarity -Infinity (forbidden pair)            | converged, right labels     | diverged at step 1, no labels                                                                              |
| optim      | linearSvmDualCd, linearSvrDualCd                             | C = Infinity                                     | hard-margin weights         | diverged at step 0, zero weights                                                                           |
| nn         | pgd, carliniWagner, square, deepFool attacks                 | masked classes (-Infinity logits) or one NaN row | ran every step              | whole batch ended diverged                                                                                 |
| stochastic | diffusion sampler                                            | one lost sample                                  | other samples finished      | all stopped half-denoised                                                                                  |
| probprog   | sbcMethod                                                    | fit fails on some datasets                       | every replication run       | stopped at the first failed fit (still ends diverged, now after all; borderline A, I first listed it as B) |
| optim      | lassoCoordinateDescent, Gram form                            | lambda = Infinity                                | zeros                       | diverged at step 0; from a warm start it returned the warm start                                           |
| linear     | groupLasso                                                   | infinite group weight                            | converged, that group zero  | diverged at step 0, ALL coefficients zero                                                                  |
| linear     | groupLasso, multiTaskLasso                                   | alpha = Infinity                                 | zeros                       | diverged (same zeros)                                                                                      |
| linear     | huber                                                        | alpha = Infinity                                 | converged, intercept fitted | diverged after step 1, intercept unfitted                                                                  |
| covariance | graphicalLasso                                               | alpha = Infinity                                 | diagonal precision          | diverged at step 1, dense inverse                                                                          |
| nn         | hopfieldRecallAlgorithm                                      | exponential interaction, beta 1000 or Infinity   | converged                   | diverged early (energy -Infinity)                                                                          |
| nn         | modernHopfieldAlgorithm                                      | beta = 0                                         | mean of the patterns        | diverged at step 0, returned the start                                                                     |
| nn         | ringAttentionAlgorithm                                       | key or query -Infinity (forbidden pair)          | completed                   | diverged on the same finite output                                                                         |

### B (judgement, not changed)

| area          | call                                                                  | input                           | baseline -> new                                                                | recommendation                                     |
| ------------- | --------------------------------------------------------------------- | ------------------------------- | ------------------------------------------------------------------------------ | -------------------------------------------------- |
| decomposition | pca power, sparsePca                                                  | constant data                   | 2 components -> diverged after 1                                               | judge at the last component                        |
| decomposition | factorAnalysis                                                        | constant data                   | 300-step cap -> diverged at step 1                                             | leave                                              |
| cluster       | claraAlgorithm                                                        | precomputed +Infinity           | some seeds were right after bad samples -> diverged on the first infinite cost | keep sampling while the cost is +Infinity          |
| information   | LDPC minSum                                                           | infinite LLRs                   | wrong word 'converged' -> diverged                                             | older fault; clamp LLRs                            |
| svm, gp       | smooth solvers gradTol 1e-12; gpRegression; gpClassifier tol=Infinity |                                 | converged -> failed, same numbers                                              | count a precision-limited line search as converged |
| nn            | generate (greedy)                                                     | a +Infinity logit               | tokens with NaN logprob -> diverged after 1 step                               | keep                                               |
| nn, learn     | raw averagingAlgorithm, mcDropoutAlgorithm                            | one member NaN                  | ran on -> stops (the estimator and predict calls throw on both)                | same verdict pattern as the attacks                |
| sampling      | variance reduction                                                    | NaN control variate             | plain/antithetic/strata ran -> all stop                                        | leave                                              |
| fairness      | gridReductionAlgorithm                                                | a NaN point                     | no best point -> diverged                                                      | leave                                              |
| probprog      | abcSmc                                                                | observed summary infinite       | stopped at step 1 -> diverged at step 1; reason says 'not numbers'             | wording only                                       |
| probprog      | MCMC drivers (read, not run)                                          | one chain's position non-finite | other chains ran on -> all end                                                 | stop only when none is left                        |

### C (right: baseline gave garbage as a success), seen running

NaN or meaningless results reported completed/converged: sgdRegressor (unscaled data; infinite eta0, powerT); klms, qklms, norma (infinite step or lambda); miniBatchNmf, LDA, linearSvc interceptScaling, histGradientBoosting learningRate (infinite knobs); affinityPropagation preference +-Infinity; PAM precomputed +Infinity (-1 medoids); SMC and tempered SMC where no particle meets a constraint; importance and nested on impossible or +Infinity-region models; emd with an infinite cost; bootstrap with a NaN statistic; differential evolution on a NaN objective; rate distortion with -Infinity distortion; soft Viterbi with +-Infinity; tv2d lambda 0 or Infinity.

### Callers that behave differently

- 'failed' where it said 'converged' (svm, gp).
- adaBoost and rusBoost sessions end 'stopped' where they ended 'completed'.
- glsarAlgorithm ends 'completed' where it ended 'converged'.
- linearSvc/linearSvr params.converged is false for a diverged problem.
- deterministicSvi on truncated or +Infinity-region models: 'failed' -> 'diverged'.
- After the infinite-penalty fixes, lasso, multi-task lasso and graphical lasso converge in 0-1 steps where the baseline ran to its cap.

### Coverage

- 191 listed lines, 3 of them type signatures: 188 real conditions. (The "193" in the first pass counted 5 non-conditions and missed 3.)
- Last clean tally (instrumented, part way through pass 2): 175 reached; 55 with a non-finite value seen; 39 fired. About 118 had then been reached with finite values only. Later probes were not re-counted.
- Sites never reached then (line numbers at the start of the audit): covariance/scatter.ts:160, learn/dp-sgd.ts:530, linear/bayesian.ts:449, linear/solvers.ts:580, nn/pruning-iterative.ts:162, nn/training/meta-learning.ts:380, nn/training/neural-process.ts:246, nn/training/truncated-bptt.ts:462, probprog/engines/smc.ts:190, probprog/inference/evidence-methods.ts:560, probprog/inference/hybrid.ts:731. (ring-attention and sbc-method were reached afterwards.)

### STILL TO PROBE (pick up here)

1. The 11 unreached sites above.
2. One-chain-non-finite in _mcmc-driver.ts, nuts-method.ts, hybrid.ts (read only).
3. message-passing: infinite observations and censoring bounds, a factor whose density is NaN (read: the verdict only relabels at the end).
4. Infinite knobs the sweep could not reach: fairness bounds (eps), stats, information, survival, sampling; GP search bounds +-Infinity; the probprog estimator sweep (killed at 200 s); dp-sgd clip = Infinity; counts-like knobs were excluded by name.
5. pgm: sequence tagger transition constraints with -Infinity; Gaussian EP sites.
6. stats fit with zeros (gamma, beta: +Infinity likelihood); trees Bayesian sampler on constant y beyond the pass-1 dataset.
7. nn training loops with infinite user losses (alternating, meta-learning, neural process, TBPTT), rbm, swag; diffusion and flow trainers.
8. learn meta-estimators needing a base estimator (30); decompositions cca, pls*, incremental and Oja PCA, random projection, truncated SVD factory, sparse coder; randomSurvivalForest, gradientBoostingSurvival, trAdaBoost, discreteHazard, spectralBiclustering.
9. No large inputs; no full test suite, make check or make verify.

### Older faults seen, not fixed (not caused by these commits)

- gridReductionAlgorithm with ONE group never returns (fairness/in-processing.ts, gridReductionRun: basis size 0, so the 'while (grid.length < size)' loop cannot fill). Permitted as a separate commit with a test; not started.
- groupLasso solver 'fista' with an infinite group weight gives NaN on both trees (now ends diverged).
- rate distortion with +Infinity distortion: D is NaN. min-sum decoder with infinite LLRs. tv2d at lambda 0/Infinity.
- tempered SMC with -Infinity log likelihoods can stay at temperature 0 with log evidence 0 and report completed.
- nn: deepFool does not move rows with masked classes; klDivergence with masked logits is NaN.

### Probe scripts

/private/tmp/claude-501/s/270216840478/scratchpad/dv1/ (run with node --no-maglev --conditions=source --experimental-transform-types); est2.ts <area> is the infinite-knob sweep, pp.ts the probprog methods, h.ts the two-tree helper.

## Half 2

vision, numerics, explain, search, games, rl, dynamics, agents, timeseries, manifold, trace, exposition, text, graph, signal, graphics, anomaly, embedding, systems, fields, causal, logic.

### A (wrong; fixed)

| area    | call                                                                                      | input                                                             | baseline                                         | new (before fix)                                                                             | done                                                                                           |
| ------- | ----------------------------------------------------------------------------------------- | ----------------------------------------------------------------- | ------------------------------------------------ | -------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| search  | localBeamSearch                                                                           | one of k starts has a NaN value, goal reachable                   | finds goal (status goal, 4 steps)                | stops after 1 step, returns the NaN start, status budget                                     | diverged only when every beam value is NaN; test                                               |
| search  | stepBeamSearch                                                                            | one candidate score NaN among good ones (leads the sort as a tie) | full depth, best = 155                           | stops at step 1, best = the NaN-scored state                                                 | diverged only when every frontier score is NaN; test                                           |
| games   | iteratedElimination (and its algorithm)                                                   | forbidden action, payoff -Infinity                                | eliminates correctly                             | diverged at step 0, nothing eliminated, silently                                             | only a NaN payoff is refused; test                                                             |
| games   | multiplicativeWeights                                                                     | forbidden action (-Inf) with the opponent payoffs finite          | correct strategies                               | diverged at step 0, returns uniform                                                          | only NaN payoffs, or NaN/+Inf regrets; test                                                    |
| games   | sampledShapley                                                                            | one coalition worth +/-Infinity                                   | all samples, values +/-Inf (correct)             | stops at first infinite marginal; other players value from 1 draw, SE 0, reports all samples | judged after the last order, diverged only for a NaN mean; test                                |
| rl      | mcts / mctsAlgorithm                                                                      | env reward -Inf (forbidden) or +Inf                               | all simulations                                  | diverged after 1-4 sims; with +Inf goal picks the wrong move                                 | only NaN mean; test                                                                            |
| rl      | rolloutPlanner                                                                            | one action leads to a -Inf reward                                 | all rollouts for every action                    | stops at first batch, other values from 1 rollout                                            | only NaN total; test                                                                           |
| rl      | evaluatePolicy / rolloutAlgorithm, trainingAlgorithm                                      | one episode returns -Inf (or NaN, for evaluation)                 | all episodes, mean -Inf                          | 1 episode only                                                                               | infinite returns are fine; evaluation judged after all episodes; test                          |
| rl      | pointBasedValueIteration                                                                  | a reward of -Inf                                                  | converges to the correct vectors                 | diverged at iteration 1, alphas empty                                                        | non-finite change allowed when a reward is -Inf; empty vectors at convergence = diverged; test |
| vision  | softNmsAlgorithm                                                                          | a score of -Inf (ruled-out box), +Inf, or an infinite box         | converged                                        | same result, status diverged                                                                 | judge NaN only; test (label only; no vision caller reads it)                                   |
| vision  | regionGrowingAlgorithm                                                                    | +Inf wall pixels                                                  | converged                                        | same labels, status diverged                                                                 | NaN only; test                                                                                 |
| vision  | houghPeaksAlgorithm                                                                       | -Inf cells masked out of the accumulator                          | completed                                        | same peaks, status diverged                                                                  | NaN only; test                                                                                 |
| explain | pertinentNegative / pertinentPositive / prototypeCounterfactual                           | a model not defined past some point, a long step (NaN delta)      | the next round starts again and finds the answer | ended at once; result none                                                                   | only a lost first move ends it; test                                                           |
| agents  | banditAlgorithm / runBandit, successiveElimination, lucb (and the other best-arm methods) | one arm pays -Inf                                                 | all pulls; best arm found                        | diverged at the first pull of it, no recommendation                                          | NaN only; test                                                                                 |
| agents  | selfPlayAlgorithm                                                                         | a game scoring a loss -Inf                                        | all generations                                  | diverged after 1                                                                             | NaN only; test                                                                                 |
| agents  | daggerAlgorithm                                                                           | episode return -Inf (the fit reads only the expert actions)       | all iterations                                   | diverged after 2                                                                             | NaN only for the return; test                                                                  |

### Both infinities in one run (second round, seen run)

+Infinity and -Infinity rewards together make a mean that is not a number although every reward is a number.
| call                                                                                                       | baseline                                                                                           | branch after round 1              | done                                                          |
| ---------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | --------------------------------- | ------------------------------------------------------------- |
| mcts (corridor, edge -Inf, goal +Inf, state 2)                                                             | 100 sims, action 1                                                                                 | diverged after 3                  | fixed (29640b163): judged by reward and value, not the mean   |
| rolloutPlanner                                                                                             | all 30 batches                                                                                     | diverged after 3                  | fixed                                                         |
| cem (elites holding both)                                                                                  | 5 iterations, value +Inf                                                                           | diverged after 2, value NaN       | fixed: judged by the scores                                   |
| pointBasedValueIteration, +Inf reward alone (missed in round 1)                                            | 500 backups, value +Inf                                                                            | diverged after 1, partial vectors | fixed                                                         |
| daggerAlgorithm                                                                                            | 3 iterations                                                                                       | diverged after 1                  | fixed (69c678257)                                             |
| evaluatePolicy, trainAgent, ucb1 bandit, successive elimination, lucb, iteratedElimination, pbvi with both | same                                                                                               | same                              | nothing to do                                                 |
| sampledShapley                                                                                             | all samples, NaN for the player with no mean, converged                                            | same values, diverged at the end  | kept (the estimate is not a number)                           |
| multiplicativeWeights, regretMatching                                                                      | NaN or wrong uniform strategies                                                                    | diverged at step 1                | kept (baseline unusable)                                      |
| selfPlayAlgorithm (tabular Q)                                                                              | all generations, Q table all NaN, greedy policy all zeros                                          | diverged after 1                  | kept (baseline unusable)                                      |
| medianElimination, trackAndStop                                                                            | median: recommends the arm with no mean, or a worse one, in 5 of 9 settings; track-and-stop throws | diverged at the first such arm    | kept (baseline unreliable); reason text now names both causes |

In the release an action whose mean is not a number wins every later argmax, so mcts and rolloutPlanner return it
whatever its quality (seen: action 0 pays +-Inf, action 1 pays 1: both trees return 0 and mcts never tries 1). The
branch now does the same as the release.
Read only for both signs: vision, beam search and contrastive verdicts test values one at a time, not sums.

### A, second round: explain (3fb1b52e5)

| call                              | input                                                   | baseline                    | before                | done                           |
| --------------------------------- | ------------------------------------------------------- | --------------------------- | --------------------- | ------------------------------ |
| samplingShapley (algorithm), sage | a model output of +-Inf, estimate infinite but a number | completed, same values      | diverged, same values | NaN only; test                 |
| permutationImportance (algorithm) | a scorer that answers -Inf to a shuffle                 | completed, drop +Inf        | diverged              | NaN only; test                 |
| dataShapley (algorithm)           | emptyUtility -Inf                                       | completed, +Inf values      | diverged              | NaN only                       |
| anchors (algorithm)               | a model answering logits of +-Inf                       | completed, precision 1 rule | diverged, same rule   | NaN only; test                 |
| faceCounterfactual (algorithm)    | scores of -Inf everywhere, nothing accepted             | converged, none             | diverged, none        | NaN only (now completed); test |
| growingSpheres (algorithm)        | the same                                                | completed, none             | diverged, none        | NaN only; test                 |

Explain, probed with no change: wachter (both trees give an invalid result; baseline a NaN point), diverseCounterfactuals
(same, also with +-Inf regions), sae, transcoder, crossLayerTranscoder, superposition (infinite or NaN inputs throw in
both; 1e200 inputs give NaN in baseline, now diverged), data Shapley with a -Inf scorer (NaN values in both), sanity
(an infinite map entry: similarity 0 or NaN in baseline, now diverged: kept), featureVisualisation (objective with an
infinite constant offset: baseline runs on, now ends at once; kept, contrived). Read only: tunedLens (no input gives
an infinite logit), trepan (no verdict added).

### A, second round: rl (b3b959622)

| call                                            | input                         | baseline                             | before                                              | done                                                      |
| ----------------------------------------------- | ----------------------------- | ------------------------------------ | --------------------------------------------------- | --------------------------------------------------------- |
| tabularFqe, fittedQEvaluation, fittedQIteration | a logged reward of +-Infinity | other values right (1.99), completed | diverged after 1 backup, other values half made (1) | NaN values only when a reward is infinite; test (tabular) |

RL probed with no change: valueIteration, policyEvaluation, policyIteration with +Inf or -Inf rewards (baseline all
NaN or the same throw), pomdpValueIteration with +Inf (baseline returns empty layers), primalDualPolicyGradient with a
+Inf cost (throws in both). modifiedPolicyIteration not probed with these.

### Games: cfr and mccfr, probed (B)

An infinite utility at one leaf: the release runs all iterations and returns uniform (or NaN) strategies for the player
who meets it (wrong: it should avoid or take that action), the other player's strategy right in some games; the branch
ends at iteration 1 to 7 with everything near uniform. Recommendation: make the node values skip zero-probability
actions (0 times -Inf), then end only on a NaN regret.

### Agents, probed (no A case beyond round 1 and DAgger above)

| call                        | input tried                         | baseline                           | new                      | verdict |
| --------------------------- | ----------------------------------- | ---------------------------------- | ------------------------ | ------- |
| tabularAdversarialImitation | MDP reward +-Inf                    | throws                             | throws                   | same    |
| offline behaviourCloning    | -Inf rewards in the data (not read) | completed                          | completed                | same    |
| offline cql                 | -Inf rewards in the data            | 155 of 172 weights NaN, completed  | diverged                 | C       |
| grpo                        | one response rewarded +-Inf         | throws                             | diverged, NaN logits     | C       |
| fictitiousSelfPlay          | a loss of -Inf                      | 504 of 1596 weights NaN, completed | diverged after 1 episode | C       |
| alphaZero                   | a loss of -Inf (nim)                | identical run                      | identical                | same    |

Read only: max-ent IRL (no rewards read), fitDynamicsEnsemble (fits states only, so only NaN or overflowing data ends it).

### Dynamics, probed (no A case)

| call                                                                | input tried                                                      | baseline                           | new                     | verdict                                            |
| ------------------------------------------------------------------- | ---------------------------------------------------------------- | ---------------------------------- | ----------------------- | -------------------------------------------------- |
| ilqr                                                                | cost +Inf past a wall, first rollout inside it                   | "converged" after 1 with cost +Inf | diverged at 0           | C                                                  |
| rlsAlgorithm                                                        | a direction never excited, forgetting 0.5 (covariance overflows) | theta NaN, completed               | diverged                | C                                                  |
| bootstrapParticleAlgorithm                                          | one observation no particle can explain                          | evidence NaN, converged            | diverged                | C                                                  |
| bocpdAlgorithm                                                      | outlier 1e200                                                    | run lengths all zero, converged    | diverged one step early | C                                                  |
| pidLoopAlgorithm                                                    | unbounded actuator, gain 1e200                                   | NaN                                | diverged                | C                                                  |
| heatFemAlgorithm                                                    | an infinite initial node                                         | NaN                                | diverged                | C                                                  |
| flowAlgorithm                                                       | dy/dt = y^2, no stop rule                                        | y +Inf, completed                  | diverged                | C                                                  |
| flowAlgorithm                                                       | the caller's stop rule stops on a state of -Inf                  | stopped                            | diverged                | B: contrived; recommend asking the stop rule first |
| kalman, em, nbody, symplectic, finite and bounded rows of the above |                                                                  | same                               | same                    |                                                    |

### A, second round: text and logic (1d64d38b2, 9c856dd0c)

| call                      | input                                                                     | baseline                                           | before                               | done                                                                                                                                         |
| ------------------------- | ------------------------------------------------------------------------- | -------------------------------------------------- | ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| dpAlgorithm (levenshtein) | a weight of Infinity forbidding an operation, so no edit sequence is left | converged, cost Infinity                           | diverged, same cost                  | NaN only; test                                                                                                                               |
| hingeMrfAdmmAlgorithm     | a potential of weight Infinity (hard constraint), not squared             | converged in 10 steps, truth [1, 0], objective NaN | diverged at step 0, truth [0.5, 0.5] | a satisfied potential costs 0, so the objective is a number; test. Status and truth match the release, the objective is now 1 instead of NaN |

### Areas with no A case, second round

| area                                               | what was run                                                                                                                 | result                                                                                                                                 |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| manifold                                           | SOM, SMACOF, classical MDS with Inf and NaN; t-SNE, UMAP, PaCMAP, TriMap with duplicates and an outlier; Isomap disconnected | t-SNE, UMAP, PaCMAP, TriMap identical; Inf input throws; Inf or NaN dissimilarities give NaN in the release (C); Isomap throws in both |
| graph                                              | eigenvector, Katz, PageRank, HITS, DeGroot, spectral embedding on empty, edgeless, isolated-node, zero-weight graphs         | identical, 42 of 42                                                                                                                    |
| anomaly                                            | LOF, COF, kNN with duplicates, identical rows and a 1e200 row                                                                | duplicates identical; 1e200 is the B row below                                                                                         |
| causal                                             | double machine learning (plr, irm): healthy, constant outcome, separable treatment, Inf outcome                              | identical                                                                                                                              |
| text                                               | Fellegi-Sunter up to 1200 fields, BPE and unigram training with zero and huge counts                                         | identical, except where the release's model or objective is NaN, or the counts overflow to Infinity (C)                                |
| rl                                                 | modifiedPolicyIteration with a +-Inf reward                                                                                  | release NaN values throughout (C): the reward tensor gives 0 times Inf                                                                 |
| embedding, fields, graphics, adaptive filter, PCFG | read only                                                                                                                    | losses computed stably from counts, indices or images; no input that legitimately holds an infinity reaches a verdict                  |

### Converged flags: what reads differently (by the diff against origin/main; not run)

No one-call result has a `converged` field that reads false where it read true: none of the places that derive one
from a run status runs a method whose verdict changed (89 places, matched by the algorithm each one runs).
What a user does see is the status itself (session.status, run.status, a sweep record's status):
| call                                                                                | field                                        | when it now reads completed instead of converged                            |
| ----------------------------------------------------------------------------------- | -------------------------------------------- | --------------------------------------------------------------------------- |
| hdbscanAlgorithm and the hdbscan session                                            | status                                       | every run                                                                   |
| pidLoopAlgorithm, recedingHorizonAlgorithm                                          | status                                       | every run                                                                   |
| bocpdAlgorithm, peltAlgorithm, the bocpdDetector session                            | status                                       | every run                                                                   |
| binarySegmentationAlgorithm                                                         | status                                       | when a number of change points is asked for                                 |
| extended, unscented and ensemble Kalman, pfAlgorithm                                | status                                       | every run                                                                   |
| stateSpaceFilterMethod                                                              | session status                               | every run; its posterior still says status 'converged', so the two disagree |
| timeStepAlgorithm, heatFemAlgorithm, fokkerPlanckAlgorithm, spectralEtdrk4Algorithm | status                                       | every run that reaches the end time                                         |
| faceCounterfactualAlgorithm                                                         | status                                       | no acceptable point found                                                   |
| glsarAlgorithm                                                                      | status (glsar().converged was already false) | at the maxIter cap                                                          |
| gpRegression, sparseGp, gpClassifier                                                | fit status                                   | the best hyperparameter or inner solver run stopped at its cap              |
| svc, nuSvc, svr, nuSvr, oneClassSvm, svdd with a smooth solver                      | fit status                                   | the solver stopped at its cap                                               |

No code in the library branches on these statuses in a way that changes a value: the places that test them build the
reason text.

### B (judgement; not changed)

| area     | call                                                                                     | input                                            | baseline                                                               | new                                                                      | recommendation                                                                                                     |
| -------- | ---------------------------------------------------------------------------------------- | ------------------------------------------------ | ---------------------------------------------------------------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| search   | mcts                                                                                     | one rollout utility NaN                          | 500 sims (NaN child absorbs most visits)                               | stops at first NaN (6 sims); the one-call returns no status, so silently | make one-call mcts throw, or skip NaN returns and keep searching                                                   |
| search   | tabuSearch                                                                               | NaN value at initial state, goal reachable       | status goal but state/value still the NaN start                        | 1 step, status budget                                                    | let a number replace a NaN best (bestValue tracking), then drop the early end                                      |
| search   | neatAlgorithm                                                                            | first genome of a generation has NaN fitness     | bestFitness NaN for good, run can still set solved (best genome wrong) | diverged at once, same best genome                                       | track best with a NaN-skipping max                                                                                 |
| numerics | univariateSpline                                                                         | y ~1e160 (residual overflows)                    | keeps inserting knots                                                  | diverged at init                                                         | leave; absurd scale                                                                                                |
| games    | fictitiousPlay, bestResponseDynamics, psro                                               | -Infinity payoff                                 | actionValues gives 0 * -Inf = NaN, plays action 0 (right only by luck) | diverged at step 0                                                       | skip zero-weight profiles in actionValues, then refuse only NaN payoffs                                            |
| games    | replicatorDynamics                                                                       | state blows up (NaN)                             | one row per time point, NaN rows                                       | returns fewer rows than time points                                      | pad with the last row, or document                                                                                 |
| vision   | slicAlgorithm                                                                            | NaN or Inf pixel                                 | skips the pixel, converges in 2 updates                                | diverged after 1 update                                                  | judge at the end like the other vision methods, so the answer matches                                              |
| vision   | anisotropicDiffusionAlgorithm                                                            | NaN or Inf pixel                                 | all iterations, NaN spreads from the pixel                             | diverged after 1 iteration, rest of image barely smoothed                | keep (tested contract); document                                                                                   |
| vision   | canny, seamCarve, meanShiftSegmentation, meanShift, klt, running average, MOG background | NaN or Inf pixel                                 | converged/completed, same result                                       | same result, status diverged                                             | keep: label only, no caller reads it                                                                               |
| agents   | tabularIql                                                                               | -Inf reward in the data                          | V of that state NaN, policy right, 100 iterations                      | diverged after 1, Q not converged                                        | recommend: leave -Inf actions out of the expectile, then watch NaN only (expectile with -Inf is NaN in both trees) |
| games    | cfr, mccfr                                                                               | an infinite utility at one leaf                  | runs to the end, uniform or NaN strategy for the player who meets it   | ends at iteration 1 to 7                                                 | make node values skip zero-probability actions, then end on a NaN regret only                                      |
| anomaly  | LOF, COF, kNN                                                                            | a row at 1e200 (squared distance overflows)      | completed, that row scores Infinity, others right                      | same scores, status diverged                                             | watch NaN only, as COF already does for its factor                                                                 |
| dynamics | flowAlgorithm                                                                            | caller's stop rule stops on a state of -Infinity | stopped                                                                | diverged                                                                 | ask the stop rule first                                                                                            |
| agents   | epsilon-greedy with a NaN arm                                                            | NaN reward from one arm                          | run completes, regret NaN, other arms still learnt                     | diverged at first pull of it                                             | keep: NaN reward is invalid                                                                                        |

### Counts

- Places listed: about 190 verdict lines added since origin/main across the 22 areas.
- Probed in both trees: about 130 entry points in round 1; round 2 added the areas above (entry points not re-tallied).
- A: 30 table rows, all fixed (round 1: 16; round 2: 5 both-infinities, 6 explain, 1 fitted Q, 1 DP table, 1 hinge MRF).
- B: 14 rows, unchanged (the round-1 explain row was fixed in round 2 and removed).
- C (the release gave NaN, garbage or no answer): the other cases that differed, not tallied.

### What a wrong diverged costs

- The run ends at that step with its partial state. Nothing is thrown (eigsh, solveDare and score calibration throw).
- Seen with a toy estimator: fit returns a model built from the partial state, with no flag; a session stays diverged and advance does nothing more.
- One-call forms mostly return no status, so the partial result is silent.
- Read, not run: a sweep records the status and the last logged metrics; a tune trial fails only if its objective throws or returns NaN.

### Not probed

- Judged by reading, not run: embedding (word2vec, GloVe, Poincare), fields (field, splat and NeRF training), graphics
  (ray casting, ray tracing, path tracing), the adaptive filter, PCFG training, signal decompositions and Horn-Schunck,
  max-ent IRL, fitDynamicsEnsemble, tunedLens, trepan.
- Within probed areas, not every entry point was given every kind of bad input (both signs of Infinity together was
  checked for the rl, agents and explain rows that were fixed or listed).

### Seen on the way (not diverged, not changed)

- Same in both trees, found while probing (pre-existing, not from this work): dpAlgorithm with an infinite insertion
  weight fills the table with NaN (0 times Infinity); hingeMrfAdmmAlgorithm with a squared potential of weight Infinity
  gives NaN truth values, and hingeMrfMap throws on an infinite weight with its default solver; unigram training with a
  word of count 0 gives a NaN model; tabularMdp gives NaN values for an infinite reward.

  3fb1b52e5 (explain), b3b959622 (rl fitted Q), 1d64d38b2 (text), 9c856dd0c (logic).
- Ran, for what each commit changed: engine tsc, biome, type-definitions --check, banned, the changed files' examples
  and tests. layers and barrels-check ran after the both-infinities commits.
- Not run: make verify, make check, make agent-index (line numbers moved), the full suite.
- New: games/_payoffs.ts (private), a corridor environment in testing/rl.ts.

## Third pass (17 December)

Each call was run on release 0.1.17 and on the branch unless said otherwise.

### A (wrong, fixed)

| area               | entry                                             | input                     | was                          | commit    |
| ------------------ | ------------------------------------------------- | ------------------------- | ---------------------------- | --------- |
| sampling, probprog | MCMC driver, NUTS, hybrid                         | one chain of several lost | every chain ended with it    | 4b53a212b |
| games              | fictitious play, best responses, PSRO, CFR, MCCFR | a payoff of -Infinity     | diverged                     | 253b2b46a |
| decomposition      | power and sparse PCA                              | constant data             | diverged after one component | 544ea1b9e |
| vision             | slicAlgorithm                                     | a NaN or infinite pixel   | stopped early                | 33e089dba |

The NUTS change is by reading: no input found reaches it.

### Decided by the owner and built

- A solver that cannot get more precise ends `converged` within tolerance, else `stopped` (`failed` only if it never
  moved). Conjugate gradient (f8ad16af2) and L-BFGS (1b1e57ad8) now take a first step shorter than their search floor
  when every trial overshot. Runs that had failed there now go on; multiclass linearSvc on features scaled by 1000 and
  10000 reaches Newton's weights. At a scale of 1e6 L-BFGS now moves, where it failed with zero
  weights before, and ends stopped with the intercept unfitted.
- A stop short of the absolute gradient test (L-BFGS's ftol, or a line search of a smooth solver that can do no better)
  is `converged` only when no component of the gradient above the tolerance is still far from flat: one that started at
  1 or more has come down to a tenth of its start, and one that started smaller has |g| max(1, |x|) within a twentieth of
  max(1, |f|). Otherwise it is `stopped`. Weights and steps are unchanged. In 1900 runs (squared hinge, logistic and
  ridge at scales 0.001 to 1e6) none within 1e-3 (relative) of Newton's objective changed status; 148 L-BFGS runs further
  from it went from converged to stopped. 38 such runs stay converged: 32 with objectives below 0.01, and 6 with an
  objective of 0.1 that is 0.45% above Newton's. A per-component test against `gradTol` itself was measured and not used:
  it stopped 277 of the 384 ftol stops that had reached the optimum.
- A candidate with a NaN value is passed over, or ranked last where the search's success is reaching a goal; the run
  finishes its budget, counts `candidates: { succeeded, nan }` and says so in the end reason; diverged only when no
  candidate gave a number (808483794): local and evolutionary searches, swarms, quality-diversity, the beam searches,
  MCTS, rollout, CEM, MPPI and decoding beam search.
- gridReduction with a single group refuses instead of never returning (114f290e7).
- `tol` of linearSvc and linearSvr is documented as to which solvers read it (bed83e222). The `converged: false` of
  dual coordinate descent is its 1000-sweep cap, as sklearn warns on the same problems.

### The eleven conditions never reached: all run, no A case

covariance scatter (branch not reached: a singular scatter throws first), maximiseEvidence, IRLS, the particle filter,
bridge sampling, dp-sgd, truncated BPTT, meta-learning, neural process, iterative pruning. The hybrid's was run with
the chains above.

### Infinite inputs, no A case

Message passing (infinite observations, uniform and truncated-normal priors with infinite ends; comparison thresholds,
cuts and censoring times refuse an infinity on both), GP search bounds, rate distortion, the information bottleneck,
fairness bounds, fitDistribution, the estimator knob sweep of gp and survival, diffusion, flow-matching, consistency and
GAN trainers, rbm, swag, Bayesian trees on constant targets.

### Never run before, now run, no A case

cca, PLS, incremental and Oja PCA, random projection, truncated SVD, sparse coder, random survival forest, gradient
boosting survival, discrete hazard, trAdaBoost, spectral biclustering, word2vec, GloVe, Poincare embedding, ray casting,
Whitted and path tracing, the adaptive filters, VMD, Horn-Schunck, PCFG training, max-ent IRL, tunedLens,
fitDynamicsEnsemble.

### B (judgement, not changed)

- dp-sgd, truncated BPTT and meta-learning end diverged at a +Infinity loss whose gradient is finite, where the release
  finished with usable weights. `fit` already did so on the release, and existing tests assert it for these loops.
- Iterative magnitude pruning ends diverged when a trained parameter is infinite; the release finished.
- incrementalPca of all-constant data ends diverged (explained shares 0 over 0) with the release's parameters.
- gpClassifier with `tol: Infinity` ends stopped, where the release said converged: the same steps and predictions, and
  the hyperparameter search did end on a failed line search.

### Still unprobed

- learn meta-estimators that need a base estimator. By grep, learn/ has diverged conditions of its own only in dp-sgd
  and MC dropout.
- Infinite knobs of sampling and stats beyond those above; the probprog estimator sweep; sequence tagger parameters of
  -Infinity (its `allowed` constraints are booleans).
- Since done: novelty search, the global minimisers of `optim/minimize`, a study, `tpeAlgorithm` (which threw) and
  `bayesianOptimisationAlgorithm` (which threw) pass over a NaN candidate and count it, as the other searches do.
  `dualAnnealing` still throws when it finds no finite value at its start, as scipy does, and the search wrappers
  (`gridSearchCv` and the rest) still throw when every candidate failed. NSGA-II was not looked at.

### Older faults seen, not fixed (the same on both trees)

- dp-sgd with `clipNorm: Infinity` gives NaN parameters (0 times Infinity).
- exponentiatedGradientReduction with `epsilon: Infinity` throws a TypeError.
- A Gaussian observation of +-Infinity, and a uniform prior with an infinite end, end converged with NaN evidence.
- `linearSvc.with({ solver: { kind: 'lbfgs' } })` throws "outside the method's space" at fit; the full value from
  `solverConfigOf` works.
