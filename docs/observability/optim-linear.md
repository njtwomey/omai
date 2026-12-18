# Observability audit: optim and linear (pilot)

Written 2026-12-15 on main at `156388f39`. Read-only audit of `packages/engine/src/lib/optim` and `packages/engine/src/lib/linear`. The
definitions (what an observable is, the checklist items C1 to F5, the finding ids) are in [README.md](README.md). Structure and
correctness findings are in `docs/code-review/` and are cited, not repeated: `findings/failure-convention.md` (the status
vocabulary), `findings/optim-losses.md` (F1, F2, F6, F7), `findings/core-autodiff-trace-efficiency.md` (AT-3).

## 1. Numbers

| what                                                                               | count                                                                                                                                                                                                                                                                                     |
| ---------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| source files in the slice (no tests)                                               | 144 (54,954 lines)                                                                                                                                                                                                                                                                        |
| entries tagged `@index algorithm` or `@index estimator`                            | 131 (optim 80, linear 51)                                                                                                                                                                                                                                                                 |
| exports returning an `Algorithm` (static scan)                                     | 126                                                                                                                                                                                                                                                                                       |
| of those run by the harness                                                        | 121 (the other five are internal cores and example helpers: `smoNuSourceOf`, `nuSmoCore`, `slotAlgorithm`, `slotted`, and `loggedSolverOf`, which runs through `loggedSolver`)                                                                                                            |
| algorithm cases run                                                                | 127 (optim 99, of which 7 are the modes of `loggedSolver`; linear 28)                                                                                                                                                                                                                     |
| iterative estimators run (`iterative<...>`: `.method` and `.session`)              | 31                                                                                                                                                                                                                                                                                        |
| plain estimator fits run (`fit` only)                                              | 17 (9 are configurations of `linearModel`)                                                                                                                                                                                                                                                |
| cases run in all                                                                   | 175, none errored                                                                                                                                                                                                                                                                         |
| read only, not run                                                                 | the results-only wrappers (`linprog`, `quadprog`, `conicProgram`, `milp`, `minimize`, `curveFit` and kin: a few were called with failure inputs, section 3), the optimisers and schedules (`sgd`, `adam`, `muon`...), the diagnostics and inference files of `linear`, and the loss files |
| files with a `defineContract` in the slice                                         | 6 of 144: five declare one (`optim/solvers.ts`, `optim/line-search-algorithms.ts`, `optim/convolutional-sparse.ts`, `linear/bayesian.ts`, `linear/bayesian-online.ts`, the last twice) and `optim/index.ts` mentions it in its doc comment; the rest use a native `schema` plus `observe` |
| algorithm cases with a native schema                                               | 116 of 127 (the other 11: the 7 `loggedSolver` modes, 3 line searches, `bayesianOnlineAlgorithm`, all contract-based)                                                                                                                                                                     |
| metrics declared (116 schemas)                                                     | 470: 470 described, 145 with a direction, 0 with a unit                                                                                                                                                                                                                                   |
| tensors declared                                                                   | 181: 181 described, 35 with a shape                                                                                                                                                                                                                                                       |
| messages declared                                                                  | 38: 38 described, 1 with a payload shape                                                                                                                                                                                                                                                  |
| contract paths of the 31 iterative estimators                                      | 262: 231 described (the 31 undescribed are all `fit/iteration/end`); 53 of 90 scalars with a direction; 0 with a unit; 44 of 44 tensors with a shape                                                                                                                                      |
| runs that end with a reason string on the tape                                     | 0 of 175                                                                                                                                                                                                                                                                                  |
| algorithm runs where `observe` was called with no tracer                           | 0 of 127                                                                                                                                                                                                                                                                                  |
| declared but never emitted                                                         | 18 methods (O-F06)                                                                                                                                                                                                                                                                        |
| emitted but undeclared                                                             | 3 methods (O-F12; `minimizer(sgd)` is in both lists)                                                                                                                                                                                                                                      |
| end statuses of the 127 algorithm cases                                            | converged 102, completed 24, failed 1 (`mixedAlgorithm` on the pilot's test data)                                                                                                                                                                                                         |
| plain estimator fits that leave no tape at all, with a tracer and every channel on | 10 of 17: 8 estimators plus `linearModel` OLS and ridge                                                                                                                                                                                                                                   |

## 2. Inventory

### 2.1 Present, renamed, absent, not applicable (116 algorithms with a native schema)

N/A sets are in the generator: the stop-test value is n/a for a set of 38 derivative-free, combinatorial, online, one-dimensional
and resampling methods listed under the matrix, 21 of which have none; objective is n/a for 14 (matching, transport, multi-objective, greedy pursuit, MILP,
LARS path). Evaluation counts and step are not judged n/a in this pilot (see section 8: the N/A rules have to be written per kind
before the full audit).

| checklist item                                    | present, canonical name         | present, other name   | absent                                                                                                                              | n/a        | notes                                                                                                                                        |
| ------------------------------------------------- | ------------------------------- | --------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | ---------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| S1 objective                                      | 22 (`objective`)                | 72 (nine other names) | 8                                                                                                                                   | 14         | absent: `consensusAdmm`, `tv2d`, `glsarAlgorithm`, `sAlgorithm`, `mmAlgorithm`, `robustLinearAlgorithm`, `theilSenAlgorithm`, `surAlgorithm` |
| S2 / S6 stop-test value (gradient size or change) | 47 (`gradNorm`)                 | 44                    | 4                                                                                                                                   | 21         | absent: `qpActiveSet`, `bayesianLinearAlgorithm`, `maximiseEvidenceAlgorithm`, `sgdAlgorithm`                                                |
| S3 step                                           | 49 (`step`)                     | 9                     | 58                                                                                                                                  | not judged |                                                                                                                                              |
| S5 evaluation counts                              | 40 (`nfev`)                     | 7                     | 69                                                                                                                                  | not judged | 45 of 89 optim and 2 of 27 linear algorithms have any                                                                                        |
| S4 / S9 messages                                  | 34 methods declare at least one |                       |                                                                                                                                     |            | 13 kinds in all: `lineSearch` (8 methods), `curvature` (4), 11 method-specific kinds                                                         |
| S7 iterate tensor (role `param`)                  | 99                              |                       | 17 (8 with no tensor at all: `milp`, `knapsack`, `galeShapley`, `emd`, `brent`, `golden`, `fminbound`, `maximiseEvidenceAlgorithm`) |            | names: section 5                                                                                                                             |
| C2 direction on the objective                     | 91 of the 94 with an objective  |                       | 3                                                                                                                                   |            |                                                                                                                                              |
| C3 iteration counter other than the step index    | 3 (`epoch`)                     |                       | 113                                                                                                                                 |            |                                                                                                                                              |
| C4 tolerance on the tape                          | 0                               |                       | 127                                                                                                                                 |            | run `config` holds only options the caller passed (O-F01)                                                                                    |
| C5 / S10 stop reason                              | 0                               |                       | 127                                                                                                                                 |            | O-F01                                                                                                                                        |
| C7 unit on any scalar                             | 0 of 470                        |                       |                                                                                                                                     |            | O-F09                                                                                                                                        |
| C8 `observe` not called with no tracer            | 127 of 127                      |                       | 0                                                                                                                                   |            | the cost question for a sparse subscription is O-F13                                                                                         |
| C9 declared equals emitted                        | 96 of 116                       |                       | 18 declared never emitted, 3 emitted undeclared                                                                                     |            | O-F06, O-F12                                                                                                                                 |
| C10 a record or view                              | none for solver convergence     |                       |                                                                                                                                     |            | the nearest is `metricSeries` plus `modelRunConvergence` (O-F11)                                                                             |

### 2.2 Matrix: algorithms (127 cases)

Columns: **end** is the status and step count of the harness run (budget 30 steps unless the case set another). **objective**,
**stop-test value** (gradient size or change between iterates, `n/a` where the generator's N/A set applies), **step**, **evaluations**
are the declared metric names in each canonical class, `-` meaning none. **messages** and **tensors** are the declared message kinds
and tensor names. **flags**: `D` declared and never seen in the run; `U` seen and never declared; `C` the run had child runs (penalty,
barrier, augmented Lagrangian, basin hopping, dual annealing, MILP: their events are counted apart); `S` no native schema: the row is
built from what the contract-based method emitted (end summary and run channels are empty for these, O-F10).

N/A set for the stop-test value: `nelderMead`, `powell`, `cobyla`, `hookeJeeves`, `compassSearch`, `cmaes`, `differentialEvolution`,
`dualAnnealing`, `particleSwarm`, `simulatedAnnealing`, `basinHopping`, `knapsack`, `hungarian`, `galeShapley`, `auction`, `nsga2`, `experts`,
`exp4`, `online` (hedge), `banditGradientDescent`, the three perceptron algorithms, `brent`, `golden`, `fminbound`, `lmsAlgorithm`,
`ltsAlgorithm`, `theilSenAlgorithm`, `subsetAlgorithm`, the four greedy pursuits, `larsAlgorithm`, `sAlgorithm`, both barycenters.

| method                          | folder | end status, steps | objective           | stop-test value                               | step                         | evaluations               | messages             | tensors                          | flags |
| ------------------------------- | ------ | ----------------- | ------------------- | --------------------------------------------- | ---------------------------- | ------------------------- | -------------------- | -------------------------------- | ----- |
| gradientDescent                 | optim  | converged 5       | loss                | gradNorm                                      | step/alpha                   | nfev                      | lineSearch           | x/grad                           | -     |
| conjugateGradient               | optim  | converged 1       | loss                | gradNorm                                      | step                         | nfev                      | lineSearch           | x/grad                           | -     |
| coordinateDescent               | optim  | converged 1       | loss                | gradNorm/maxChange                            | step                         | nfev                      | -                    | x/grad                           | -     |
| newton                          | optim  | converged 1       | loss                | gradNorm                                      | step/tau                     | nfev                      | lineSearch           | x/grad                           | -     |
| newtonCg                        | optim  | converged 2       | loss                | gradNorm/update                               | step                         | nfev/cgIterations         | lineSearch           | x/grad                           | -     |
| bfgs                            | optim  | converged 3       | loss                | gradNorm                                      | step/alpha                   | nfev                      | lineSearch/curvature | x/grad                           | -     |
| lbfgs                           | optim  | converged 2       | loss                | gradNorm                                      | step/alpha                   | nfev                      | lineSearch/curvature | x/grad                           | -     |
| lbfgsFlat                       | optim  | converged 2       | loss                | gradNorm                                      | step/alpha                   | nfev                      | lineSearch/curvature | x/grad                           | -     |
| lbfgsb                          | optim  | converged 2       | loss                | gradNorm/projectedGradNorm                    | step                         | nfev                      | lineSearch/curvature | x/grad/cauchy                    | -     |
| owlqn                           | optim  | converged 3       | loss/smoothLoss     | gradNorm                                      | step/alpha                   | nfev/evaluations          | curvature            | x/grad                           | -     |
| trustRegion                     | optim  | converged 3       | loss                | gradNorm                                      | step/radius/rho              | nfev/subproblemIterations | step                 | x/grad                           | -     |
| trustRegionOn                   | optim  | converged 3       | loss                | gradNorm                                      | step/radius/rho              | nfev/subproblemIterations | step                 | x/grad                           | -     |
| projectedGradient               | optim  | converged 2       | loss                | gradNorm/projectedGradNorm                    | step                         | nfev                      | -                    | x/grad                           | -     |
| subgradient                     | optim  | completed 60      | loss                | gradNorm                                      | step                         | nfev                      | -                    | x/grad                           | -     |
| mirrorDescent                   | optim  | converged 1       | loss                | gradNorm                                      | step                         | nfev                      | -                    | x/grad                           | -     |
| dualAscent                      | optim  | converged 2       | loss                | gradNorm/violation                            | step                         | nfev                      | -                    | x/y                              | D     |
| frankWolfe                      | optim  | converged 2       | loss                | gradNorm/gap                                  | step                         | nfev                      | step                 | x/grad                           | -     |
| nelderMead                      | optim  | converged 42      | loss                | gradNorm                                      | step/simplexSize/valueSpread | nfev                      | move                 | x/simplex                        | D     |
| powell                          | optim  | converged 2       | loss                | gradNorm/largestDecrease                      | step                         | nfev                      | -                    | x/directions                     | D     |
| cobyla                          | optim  | converged 39      | loss                | gradNorm/maxcv                                | step/rho                     | nfev                      | action               | x/simplex                        | D     |
| slsqp                           | optim  | converged 2       | loss                | gradNorm/violation                            | step/alpha                   | nfev                      | -                    | x/grad/multipliers               | -     |
| hookeJeeves                     | optim  | converged 22      | loss                | gradNorm                                      | step/stepSize                | nfev                      | move                 | x                                | D     |
| compassSearch                   | optim  | converged 28      | loss                | gradNorm                                      | step/mesh                    | nfev                      | -                    | x                                | D     |
| cmaes                           | optim  | completed 40      | loss                | gradNorm                                      | step/sigma/spread            | nfev                      | -                    | x/mean                           | D     |
| differentialEvolution           | optim  | completed 30      | loss/meanEnergy     | gradNorm                                      | step                         | nfev                      | -                    | x/population                     | D     |
| dualAnnealing                   | optim  | completed 30      | loss                | gradNorm                                      | step/temperature             | nfev/restarts             | -                    | x/current                        | DC    |
| particleSwarm                   | optim  | completed 30      | loss                | gradNorm                                      | step                         | nfev                      | -                    | x/positions                      | D     |
| simulatedAnnealing              | optim  | completed 60      | loss                | gradNorm                                      | step/temperature             | nfev                      | -                    | x/current                        | D     |
| basinHopping                    | optim  | completed 10      | loss                | gradNorm                                      | step/stepSize                | nfev                      | hop                  | x/current                        | DC    |
| penaltyMethod                   | optim  | converged 7       | loss                | gradNorm/violation                            | step                         | nfev/innerSteps           | -                    | x/grad                           | C     |
| barrierMethod                   | optim  | converged 9       | loss                | gradNorm/violation                            | step                         | nfev/innerSteps           | -                    | x/grad                           | C     |
| augmentedLagrangian             | optim  | converged 6       | loss                | gradNorm/violation                            | step                         | nfev/innerSteps           | -                    | x/grad                           | C     |
| gaussNewton                     | optim  | converged 1       | loss/cost           | gradNorm                                      | step                         | nfev                      | lineSearch           | x/grad                           | -     |
| levenbergMarquardt              | optim  | converged 2       | loss/cost           | gradNorm                                      | step/delta                   | nfev                      | -                    | x/grad                           | -     |
| trf                             | optim  | converged 5       | loss/cost           | gradNorm/projectedGradNorm                    | step/delta                   | nfev                      | -                    | x/grad                           | -     |
| dogbox                          | optim  | converged 1       | loss/cost           | gradNorm/projectedGradNorm                    | step/delta                   | nfev                      | -                    | x/grad                           | -     |
| nnls                            | optim  | converged 1       | cost                | optimality                                    | -                            | -                         | -                    | x                                | -     |
| bvls                            | optim  | converged 0       | cost                | optimality                                    | -                            | -                         | -                    | x                                | -     |
| minimizer(sgd)                  | optim  | completed 40      | loss                | gradNorm                                      | -                            | -                         | -                    | params.x/grad.x                  | DU    |
| gradient(stochastic)            | optim  | converged 19      | loss                | gradNorm                                      | step/lr                      | nfev                      | -                    | x/grad                           | -     |
| sag                             | optim  | converged 28      | loss                | change                                        | -                            | evaluations               | -                    | x                                | -     |
| saga                            | optim  | converged 20      | loss                | change                                        | -                            | evaluations               | -                    | x                                | -     |
| svrg                            | optim  | converged 32      | loss                | change                                        | -                            | evaluations               | -                    | x                                | -     |
| proximalGradient(ista)          | optim  | converged 2       | loss                | gradNorm                                      | step                         | nfev/trials               | -                    | x/grad                           | -     |
| chambollePock                   | optim  | converged 30      | loss                | gradNorm/primalResidual/dualResidual          | step                         | nfev                      | -                    | x/y                              | D     |
| admm                            | optim  | converged 1       | objective           | primalResidual/dualResidual                   | rho                          | -                         | -                    | x/z/u                            | -     |
| consensusAdmm                   | optim  | converged 30      | -                   | primalResidual/dualResidual                   | -                            | -                         | -                    | z                                | -     |
| tv2d                            | optim  | converged 2       | -                   | change                                        | -                            | -                         | -                    | x                                | -     |
| matchingPursuit                 | optim  | completed 20      | -                   | residualNorm                                  | -                            | -                         | select               | x                                | -     |
| orthogonalMatchingPursuit       | optim  | converged 1       | -                   | residualNorm                                  | -                            | -                         | select               | x                                | -     |
| cosamp                          | optim  | converged 1       | -                   | residualNorm                                  | -                            | -                         | select               | x                                | -     |
| iht                             | optim  | converged 1       | -                   | residualNorm                                  | -                            | -                         | select               | x                                | -     |
| lassoCd                         | optim  | converged 2       | objective           | gap/maxUpdate                                 | -                            | -                         | -                    | x                                | -     |
| lassoCdGram                     | optim  | converged 2       | objective           | gap/maxUpdate                                 | -                            | -                         | -                    | x                                | -     |
| ksvd                            | optim  | converged 2       | error               | change                                        | -                            | -                         | -                    | dictionary                       | -     |
| mod                             | optim  | converged 5       | error               | change                                        | -                            | -                         | -                    | dictionary                       | -     |
| onlineDictionaryLearning        | optim  | completed 10      | error               | change                                        | -                            | -                         | -                    | dictionary                       | -     |
| convolutionalSparseCode         | optim  | completed 30      | loss                | gradNorm                                      | step                         | nfev/trials               | -                    | x/grad                           | -     |
| convolutionalDictionaryLearning | optim  | completed 8       | objective/fit       | change                                        | -                            | -                         | -                    | filters/codes                    | U     |
| simplex                         | optim  | converged 3       | objective           | infeasibility/primalResidual/dualResidual/gap | -                            | -                         | pivot                | x                                | D     |
| lpInteriorPoint                 | optim  | converged 4       | objective           | infeasibility/primalResidual/dualResidual/gap | -                            | -                         | pivot                | x                                | D     |
| qpActiveSet                     | optim  | converged 5       | objective           | -                                             | step                         | -                         | workingSet           | x                                | -     |
| qpInteriorPoint                 | optim  | converged 6       | objective           | dualResidual/primalResidual                   | -                            | -                         | -                    | x                                | -     |
| boxQp                           | optim  | converged 1       | loss                | projectedGradient                             | step                         | -                         | -                    | x                                | -     |
| conicBarrier                    | optim  | converged 11      | objective           | gap                                           | -                            | newtonSteps               | -                    | x                                | -     |
| milp                            | optim  | converged 9       | -                   | gap                                           | -                            | -                         | node                 | -                                | C     |
| knapsack                        | optim  | converged 12      | -                   | n/a                                           | -                            | -                         | node                 | -                                | -     |
| smo                             | optim  | converged 2       | objective           | violation                                     | -                            | -                         | workingSet           | alpha                            | -     |
| nuSmo                           | optim  | converged 6       | objective           | violation                                     | -                            | -                         | workingSet           | alpha                            | -     |
| linearSvmDualCd                 | optim  | converged 5       | primal              | gap/violation                                 | -                            | -                         | -                    | w                                | -     |
| linearSvrDualCd                 | optim  | converged 2       | primal              | gap/violation                                 | -                            | -                         | -                    | w                                | -     |
| hungarian                       | optim  | converged 2       | -                   | n/a                                           | -                            | -                         | -                    | u/v                              | -     |
| auction                         | optim  | converged 41      | value               | n/a                                           | epsilon                      | -                         | bid                  | prices                           | -     |
| galeShapley                     | optim  | converged 3       | -                   | n/a                                           | -                            | proposals                 | proposal             | -                                | -     |
| emd                             | optim  | converged 0       | cost                | reducedCost                                   | -                            | -                         | -                    | -                                | -     |
| sinkhorn                        | optim  | converged 1       | -                   | marginalError                                 | -                            | -                         | -                    | f/g                              | -     |
| sinkhornUnbalanced              | optim  | completed 50      | -                   | marginalError                                 | -                            | -                         | -                    | f/g                              | -     |
| gromovWasserstein               | optim  | converged 2       | loss                | change                                        | step                         | -                         | -                    | plan                             | -     |
| entropicGromovWasserstein       | optim  | converged 1       | loss                | change                                        | -                            | -                         | -                    | plan                             | -     |
| sinkhornBarycenter              | optim  | converged 29      | -                   | n/a                                           | spread                       | -                         | -                    | barycenter                       | -     |
| freeSupportBarycenter           | optim  | converged 2       | -                   | displacement                                  | displacement                 | -                         | -                    | x                                | -     |
| nsga2                           | optim  | completed 5       | -                   | n/a                                           | -                            | -                         | -                    | objectives/population            | D     |
| banditGradientDescent           | optim  | completed 1       | loss/cumulativeLoss | n/a                                           | -                            | -                         | -                    | play/centre/estimate             | D     |
| experts(hedge)                  | optim  | completed 3       | loss/cumulativeLoss | n/a                                           | -                            | -                         | -                    | probabilities                    | -     |
| exp4                            | optim  | completed 2       | expectedLoss        | n/a                                           | -                            | -                         | -                    | armProbabilities                 | -     |
| online(hedge)                   | optim  | completed 3       | loss/cumulativeLoss | n/a                                           | -                            | -                         | -                    | play                             | -     |
| bracket                         | optim  | converged 1       | phi                 | -                                             | alpha                        | -                         | -                    | interval                         | S     |
| brent                           | optim  | converged 4       | loss                | n/a                                           | width                        | -                         | step                 | -                                | -     |
| golden                          | optim  | converged 39      | loss                | n/a                                           | width                        | -                         | step                 | -                                | -     |
| fminbound                       | optim  | converged 5       | loss                | n/a                                           | width                        | -                         | step                 | -                                | -     |
| backtracking                    | optim  | converged 2       | phi                 | -                                             | alpha                        | -                         | -                    | interval                         | S     |
| hagerZhang                      | optim  | converged 2       | phi                 | -                                             | alpha                        | -                         | -                    | interval                         | S     |
| loggedSolver:gradientDescent    | optim  | converged 5       | objective           | gradNorm                                      | step                         | -                         | -                    | -                                | S     |
| loggedSolver:conjugateGradient  | optim  | converged 1       | objective           | gradNorm                                      | step                         | -                         | -                    | -                                | S     |
| loggedSolver:newton             | optim  | converged 1       | objective           | gradNorm                                      | step                         | -                         | -                    | -                                | S     |
| loggedSolver:bfgs               | optim  | converged 3       | objective           | gradNorm                                      | step                         | -                         | -                    | -                                | S     |
| loggedSolver:lbfgs              | optim  | converged 2       | objective           | gradNorm                                      | step                         | -                         | -                    | -                                | S     |
| loggedSolver:coordinateDescent  | optim  | converged 1       | objective           | gradNorm                                      | step                         | -                         | -                    | -                                | S     |
| loggedSolver:gradient           | optim  | completed 60      | objective           | gradNorm                                      | step/lr                      | -                         | -                    | -                                | S     |
| ardAlgorithm                    | linear | converged 4       | logEvidence         | change                                        | alpha                        | -                         | -                    | coefficients/precisions          | -     |
| bayesianOnlineAlgorithm         | linear | converged 40      | log-evidence        | -                                             | -                            | -                         | -                    | mean/covariance/observation      | S     |
| bayesianLinearAlgorithm         | linear | converged 40      | logEvidence         | -                                             | -                            | -                         | -                    | mean/covariance                  | -     |
| maximiseEvidenceAlgorithm       | linear | converged 9       | logEvidence         | -                                             | -                            | -                         | -                    | -                                | U     |
| expectileAlgorithm              | linear | converged 3       | objective           | gradient/gradNorm                             | step                         | -                         | -                    | parameters                       | -     |
| glsarAlgorithm                  | linear | converged 2       | -                   | change                                        | -                            | -                         | -                    | rho/parameters                   | -     |
| groupLassoAlgorithm             | linear | completed 50      | objective           | kkt                                           | -                            | -                         | -                    | coefficients                     | -     |
| multiTaskLassoAlgorithm         | linear | converged 1       | objective           | kkt                                           | -                            | -                         | -                    | coefficients                     | -     |
| larsAlgorithm                   | linear | converged 4       | -                   | n/a                                           | alpha                        | -                         | event                | coefficients                     | -     |
| lmsAlgorithm                    | linear | converged 1       | objective           | n/a                                           | -                            | tried                     | -                    | coefficients/subset              | -     |
| ltsAlgorithm                    | linear | converged 5       | objective           | n/a                                           | -                            | -                         | -                    | coefficients/subset              | -     |
| mixedAlgorithm                  | linear | failed 8          | deviance            | gradient/gradNorm                             | step                         | -                         | -                    | theta                            | -     |
| sAlgorithm                      | linear | converged 17      | -                   | n/a                                           | -                            | -                         | -                    | coefficients/weights             | -     |
| mmAlgorithm                     | linear | converged 29      | -                   | change                                        | -                            | -                         | -                    | coefficients/weights             | -     |
| multinomialAlgorithm            | linear | converged 8       | objective           | gradient/gradNorm                             | step                         | -                         | -                    | coefficients                     | -     |
| perceptronAlgorithm             | linear | completed 400     | mistakes            | n/a                                           | -                            | -                         | -                    | weights                          | -     |
| kernelPerceptronAlgorithm       | linear | converged 200     | mistakes            | n/a                                           | -                            | -                         | -                    | alpha                            | -     |
| passiveAggressiveAlgorithm      | linear | completed 200     | mistakes/loss       | n/a                                           | -                            | updates                   | -                    | weights                          | -     |
| ordinalAlgorithm                | linear | converged 8       | objective           | gradient/gradNorm                             | step                         | -                         | -                    | parameters                       | -     |
| robustLinearAlgorithm           | linear | converged 11      | -                   | change                                        | -                            | -                         | -                    | coefficients/weights             | -     |
| theilSenAlgorithm               | linear | converged 18      | -                   | change                                        | -                            | -                         | -                    | coefficients                     | -     |
| huberAlgorithm                  | linear | converged 56      | objective           | change                                        | -                            | -                         | -                    | coefficients                     | -     |
| sgdAlgorithm                    | linear | completed 100     | loss                | -                                             | -                            | -                         | -                    | coefficients                     | -     |
| irlsAlgorithm                   | linear | converged 8       | objective           | change                                        | -                            | -                         | -                    | coef                             | -     |
| subsetAlgorithm                 | linear | converged 3       | criterion           | n/a                                           | -                            | -                         | -                    | support                          | -     |
| surAlgorithm                    | linear | completed 4       | -                   | change                                        | -                            | -                         | -                    | parameters/sigma                 | -     |
| tobitAlgorithm                  | linear | converged 8       | objective           | gradient/gradNorm                             | step                         | -                         | -                    | parameters                       | -     |
| countModelAlgorithm             | linear | converged 15      | objective           | gradient/gradNorm                             | step                         | -                         | -                    | parameters/structuralProbability | -     |

Declared never seen (flag D), with the run's evidence: `dualAscent`, `nelderMead`, `powell`, `cobyla`, `hookeJeeves`, `compassSearch`,
`cmaes`, `differentialEvolution`, `dualAnnealing`, `particleSwarm`, `simulatedAnnealing`, `basinHopping`, `chambollePock` declare `gradNorm`
and the tensor `grad` and emit neither; `minimizer(sgd)` declares tensors `params` and `grad` and emits `params.x` and `grad.x`;
`simplex` declares `infeasibility`, `primalResidual`, `dualResidual`, `gap` and in three runs (feasible, infeasible, unbounded) never emits
the last three; `lpInteriorPoint` declares `phase`, `infeasibility` and the message `pivot`; `nsga2` declares `hypervolume`;
`banditGradientDescent` declares `regret`.

### 2.3 Matrix: iterative estimators (31, each with `.method` and `.session`)

Every one is built with `iterative<...>(` (`learn/bases/iterative.ts:228`). Its contract is derived: `solver/<name>` for each channel of
the algorithm's schema, `fit/iteration/end` (an event), `model/params` (derived), the kind's probes (`model/decision-surface` is
`dear`, `model/predictions` cheap; a `*` below marks a `dear` probe), and the particular's own paths. Columns: **default fit** is
the tape a plain `est.fit(data)` leaves (`logs` defaults of the particular, or `off`); **all-paths tape** is a session with
`logs: 'all'` in eager mode (all declared non-derived paths, derived probes sampled); **result fields** are the members of the
fitted `params` that report convergence or fit (`converged`, `iterations`, `objective`, `status`, `logLikelihood`, `logEvidence`, `aic`,
`bic`, `criterionValue`, `reason`, `solver`).

| estimator                  | default fit: status, steps | default fit events   | all-paths tape: events / size | solver scalars                         | solver tensors                   | own paths                                                                                | result fields                              | exposition       |
| -------------------------- | -------------------------- | -------------------- | ----------------------------- | -------------------------------------- | -------------------------------- | ---------------------------------------------------------------------------------------- | ------------------------------------------ | ---------------- |
| ardRegression              | converged 4                | 2 (no logs defaults) | 50 / 96 KB                    | alpha/change/active/logEvidence        | coefficients/precisions          | -                                                                                        | iterations/logEvidence                     | -                |
| expectileRegressor         | converged 3                | 14                   | 38 / 18 KB                    | objective/gradient/gradNorm/step       | parameters                       | -                                                                                        | objective/iterations/converged             | coefficientTable |
| glsar                      | converged 4                | 17                   | 40 / 23 KB                    | change                                 | rho/parameters                   | -                                                                                        | logLikelihood/iterations/converged         | coefficientTable |
| heteroscedasticRegressor   | converged 9                | 12                   | 68 / 38 KB                    | change                                 | parameters/gamma                 | -                                                                                        | logLikelihood/iterations/converged         | coefficientTable |
| groupLasso                 | converged 114              | 462                  | 719 / 346 KB                  | objective/kkt/active                   | coefficients                     | -                                                                                        | objective/iterations/converged             | -                |
| multiTaskLasso             | converged 1                | 10                   | 18 / 47 KB                    | objective/kkt/active                   | coefficients                     | -                                                                                        | objective/iterations/converged             | -                |
| lars                       | converged 4                | 17                   | 44 / 98 KB                    | alpha/active                           | coefficients                     | -                                                                                        | -                                          | -                |
| lassoLarsIC                | converged 4                | 17                   | 44 / 99 KB                    | alpha/active                           | coefficients                     | -                                                                                        | -                                          | -                |
| leastMedianOfSquares       | converged 1                | 10                   | 19 / 12 KB                    | objective/tried                        | coefficients/subset              | -                                                                                        | objective                                  | -                |
| leastTrimmedSquares        | converged 7                | 34                   | 69 / 51 KB                    | objective/active                       | coefficients/subset              | -                                                                                        | objective/iterations                       | -                |
| mixedModel                 | failed 8                   | 38                   | 92 / 125 KB                   | deviance/gradient/sigma2/gradNorm/step | theta                            | -                                                                                        | logLikelihood/aic/bic/iterations/converged | coefficientTable |
| mmEstimator                | converged 30               | 188                  | 302 / 140 KB                  | scale/active/change/rejected           | coefficients/weights             | -                                                                                        | iterations/converged                       | -                |
| sEstimator                 | converged 18               | 78                   | 159 / 96 KB                   | scale/active                           | coefficients/weights             | -                                                                                        | iterations                                 | -                |
| multiTaskRidge             | converged 1                | 6                    | 19 / 8 KB                     | objective/gradient/gradNorm/step       | -                                | -                                                                                        | -                                          | -                |
| multinomial                | converged 8                | 29                   | 87 / 43 KB                    | objective/gradient/gradNorm/step       | coefficients                     | -                                                                                        | logLikelihood/iterations/converged         | coefficientTable |
| kernelPerceptron           | converged 200              | 605                  | 1518 / 506 KB                 | mistakes/epoch/support                 | alpha                            | -                                                                                        | -                                          | -                |
| passiveAggressive          | completed 800              | 2405                 | 3270 / 637 KB                 | mistakes/loss/updates/epoch            | weights                          | -                                                                                        | -                                          | -                |
| passiveAggressiveRegressor | completed 200              | 605                  | 3420 / 777 KB                 | mistakes/loss/updates/epoch            | weights                          | -                                                                                        | -                                          | -                |
| perceptron                 | completed 800              | 1604                 | 2468 / 540 KB                 | mistakes/epoch                         | weights                          | -                                                                                        | -                                          | -                |
| ordinal                    | converged 8                | 29                   | 87 / 41 KB                    | objective/gradient/gradNorm/step       | parameters                       | -                                                                                        | logLikelihood/iterations/converged         | coefficientTable |
| ransacRegressor            | converged 100              | 406                  | 817 / 254 KB                  | inliers/required/trialInliers          | sample/consensus                 | -                                                                                        | -                                          | -                |
| robustLinearModel          | converged 11               | 62                   | 108 / 55 KB                   | scale/change/rejected                  | coefficients/weights             | -                                                                                        | iterations/converged                       | -                |
| huber                      | converged 56               | 230                  | 410 / 122 KB                  | objective/scale/change                 | coefficients                     | -                                                                                        | objective/iterations/converged             | -                |
| theilSen                   | converged 18               | 40                   | 109 / 38 KB                   | change                                 | coefficients                     | -                                                                                        | iterations/converged                       | -                |
| sgdRegressor               | completed 50               | 154                  | 715 / 197 KB                  | loss/nonzero                           | coefficients                     | -                                                                                        | converged                                  | -                |
| subsetRegression           | converged 3                | 14                   | 32 / 69 KB                    | criterion/size                         | support                          | -                                                                                        | criterionValue                             | -                |
| sur                        | completed 1                | 8                    | 716 / 430 KB                  | change                                 | parameters/sigma                 | -                                                                                        | iterations/converged                       | coefficientTable |
| tobit                      | converged 8                | 29                   | 83 / 120 KB                   | objective/gradient/gradNorm/step       | parameters                       | -                                                                                        | logLikelihood/iterations/converged         | coefficientTable |
| hurdle                     | converged 4                | 22                   | 53 / 24 KB                    | objective/gradient/gradNorm/step       | parameters/structuralProbability | -                                                                                        | logLikelihood/iterations/converged         | coefficientTable |
| zeroInflated               | converged 15               | 66                   | 158 / 62 KB                   | objective/gradient/gradNorm/step       | parameters/structuralProbability | -                                                                                        | logLikelihood/iterations/converged         | coefficientTable |
| bayesianOnlineLinear       | converged 40               | 242                  | 460 / 1603 KB                 | -                                      | -                                | blr/mean/blr/covariance/blr/log-evidence/blr/surprise/blr/predictive-std/blr/observation | logEvidence                                | -                |

All 31 declared non-derived paths appear on the all-paths tape (no declared-never-seen at this level); the cheap probes
`model/params` and `model/predictions` answered for all 31 (`bayesianOnlineLinear` also `model/weights` and `model/lines`). `ardRegression`
alone has no `logs` defaults, so its default `fit` leaves only `run` and `end` (2 events); the others keep their main paths. The
default `fit` of the online learners keeps one event per sample and path (`passiveAggressive` 2405 events, `perceptron` 1604,
`kernelPerceptron` 605, `passiveAggressiveRegressor` 605, `bayesianOnlineLinear` 242 for the pilot's 40 to 200 rows): the tape grows
with the stream (O-F14). Logging-on against logging-off time for the 31 estimators is 220 ms against 68 ms in total at pilot sizes.

### 2.4 Matrix: plain estimators (17 fits: `defineEstimator` and `defineExplainedEstimator`)

These have `fit` only: no `.method`, no `.session` (checked: `hasMethod` false for all 17). A fit was run with a tracer and the
all-channels policy; the count is the events the tape got.

| estimator                    | events with tracer | channels seen                                                   | result fields                                    | exposition       |
| ---------------------------- | ------------------ | --------------------------------------------------------------- | ------------------------------------------------ | ---------------- |
| adaptiveLasso                | 0                  | -                                                               | -                                                | -                |
| relaxedLasso                 | 0                  | -                                                               | -                                                | -                |
| bayesianLogistic             | 0                  | -                                                               | logLikelihood/logEvidence                        | -                |
| deming                       | 0                  | -                                                               | -                                                | -                |
| totalLeastSquares            | 0                  | -                                                               | -                                                | -                |
| gls                          | 0                  | -                                                               | logLikelihood                                    | coefficientTable |
| negativeBinomialRegression   | 0                  | -                                                               | solver/reason/iterations/converged/objective/aic | coefficientTable |
| quantileRegressor            | 0                  | -                                                               | objective/status                                 | -                |
| linearModel:ols              | 0                  | -                                                               | solver/reason/iterations/converged/objective     | coefficientTable |
| linearModel:ridge            | 0                  | -                                                               | solver/reason/iterations/converged/objective     | coefficientTable |
| linearModel:lasso            | 22                 | objective/gap/maxUpdate/x                                       | solver/reason/iterations/converged/objective     | coefficientTable |
| linearModel:elasticNet       | 22                 | objective/gap/maxUpdate/x                                       | solver/reason/iterations/converged/objective     | coefficientTable |
| linearModel:logistic(auto)   | 38                 | objective/change/halvings/coef                                  | solver/reason/iterations/converged/objective     | coefficientTable |
| linearModel:logistic(lbfgs)  | 120                | loss/gradNorm/step/nfev/alpha/pairs/x/grad/lineSearch/curvature | solver/reason/iterations/converged/objective     | coefficientTable |
| linearModel:logistic(newton) | 57                 | loss/gradNorm/step/nfev/tau/x/grad/lineSearch                   | solver/reason/iterations/converged/objective     | coefficientTable |
| linearModel:logistic(sgd)    | 359                | loss/gradNorm/step/nfev/lr/x/grad                               | solver/reason/iterations/converged/objective     | coefficientTable |
| linearModel:poisson          | 26                 | objective/change/halvings/coef                                  | solver/reason/iterations/converged/objective     | coefficientTable |

`linearModel`, the central estimator, appears here: it has no `.session`, so a session viewer cannot drive it. With an L1 penalty,
a non-Gaussian family or a smooth solver it does write a tape through the `tracer` option (events above); in the closed-form cases
(OLS, ridge: `solver: cholesky` or `svd`) it writes none. Its `params` always carry `solver`, `reason` (why the solver was chosen,
for example "least squares, more rows than columns: Cholesky of the normal equations"; not why it stopped), `iterations`, `converged`
and `objective`.

### 2.5 Estimator checklist counts (48 estimator cases: 31 iterative, 17 plain; counts are of estimators, not fits)

| item                                             | present                                                                                                                             | absent                                  | notes                                                                                                                                                                                                                                                                                                                                                                        |
| ------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| E1 the inner solver's tape under `solver/<name>` | 31 iterative, plus 7 of 9 `linearModel` configs                                                                                     | closed-form and the 8 plain estimators  |                                                                                                                                                                                                                                                                                                                                                                              |
| E2 fit quality on the tape                       | 0 (the likelihood or objective is the solver's `objective`)                                                                         | 48                                      | result fields carry `logLikelihood` in 10, `aic` in 2 (`mixedModel`, `negativeBinomialRegression`)                                                                                                                                                                                                                                                                           |
| E3 residuals, leverage, influence                | 0                                                                                                                                   | 48                                      | the functions exist (`linear/diagnostics.ts`: `olsInfluence`, `leverage`, `studentizedResiduals`, `cooksDistance`, `regressionDiagnostics` at line 603; `linear/glm-diagnostics.ts`: `glmResiduals`, `glmInfluence`) and are called by nothing else (searched)                                                                                                               |
| E4 effective degrees of freedom                  | 0                                                                                                                                   | 48                                      | result fields carry a residual dof in 4 (`glsar`, `heteroscedasticRegressor`, `lassoLarsIC`, `gls`); `effectiveDegreesOfFreedom` is in `learn/theory.ts:1445`                                                                                                                                                                                                                |
| E5 regularisation applied                        | 0 on tape                                                                                                                           | 48                                      | `ardRegression` has `alpha` as a solver scalar (a learned precision, not a penalty); `lars` and `lassoLarsIC` carry `alpha` in `params`                                                                                                                                                                                                                                      |
| E6 data shapes                                   | 0                                                                                                                                   | 48                                      | `n`, `nFeatures`, `examples` in 6 result records; rank and condition number nowhere (`conditionIndices` and `varianceInflationFactors` exist in `linear/diagnostics.ts`)                                                                                                                                                                                                     |
| E7 parameter path                                | 29 of 31 (a `solver/<coefficients>` tensor)                                                                                         | 2                                       |                                                                                                                                                                                                                                                                                                                                                                              |
| E8 solver chosen, and why                        | 0 on tape; `solver` and `reason` in the result of the 9 `linearModel` configs and of `negativeBinomialRegression`                   |                                         |                                                                                                                                                                                                                                                                                                                                                                              |
| E9 coefficient table                             | 21 of 48 results return a `coefficientTable` (10 of the 31 iterative; 9 `linearModel` configs, `gls`, `negativeBinomialRegression`) | 27                                      | no other exposition record kind is returned by any of the 48                                                                                                                                                                                                                                                                                                                 |
| C5 convergence information on the result         | 27 have `converged`, 29 have `iterations`, 1 has `status` (`quantileRegressor`)                                                     | 20 have none of `converged` or `status` | the 20: `ardRegression`, `lars`, `lassoLarsIC`, `leastMedianOfSquares`, `leastTrimmedSquares`, `sEstimator`, `multiTaskRidge`, `kernelPerceptron`, `passiveAggressive`, `passiveAggressiveRegressor`, `perceptron`, `ransacRegressor`, `subsetRegression`, `bayesianOnlineLinear`, `adaptiveLasso`, `relaxedLasso`, `bayesianLogistic`, `deming`, `totalLeastSquares`, `gls` |

### 2.6 Path functions

`glmPath` (`linear/glm-path.ts:133`), `cvGlmPath` (`glm-path.ts:283`) and `larsPath` (`lars.ts:356`) were
called with a tracer and every channel on. `glmPath` wrote no events and no run (0 events); it returns `alphas`, `coefs`, `intercepts`,
`deviance`, `df`, `nullDeviance`, `alphaMax` as arrays. `larsPath` returns `events` (enter and leave records) in its own array, not on a
tape. `cvGlmPath` returns `path` and `curve`. The `lars` estimator and the `larsAlgorithm` do emit the `event` message per step
(`lars.ts:277`) and a `regularisationPath` record exists (`linear/paths.ts:183`, `:236`; `crossValidationCurve` at `:435`). So the active
set and the entering and leaving events exist for LARS and not for the GLM path (O-F05).

## 3. Failure: what each failure leaves

Run by `p5-failure.ts` (raw output `out-failure.json`). "Tape" is the harness tape with every channel on.

| input                                                        | what the method returns                                                      | what the tape holds                                                                                              |
| ------------------------------------------------------------ | ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `bfgs`, objective NaN at the start                           | status `diverged`, 0 steps, 1 evaluation                                     | `run`, one set of metrics, `end`; the summary values are null; no reason                                         |
| `bfgs` facade, same input                                    | `status: 'diverged'`, `converged: false`, `message: 'stopped: diverged'`     | as above (the message is on the result)                                                                          |
| `bfgs` with a budget of 2 steps                              | `completed`                                                                  | metrics and `lineSearch` messages for 2 steps; no reason. The facade says "maximum number of iterations reached" |
| `bfgs` started at the minimiser                              | `converged` at 0 steps (gradient norm 1.1e-16)                               | one set of metrics                                                                                               |
| `lbfgs` facade, normal                                       | `converged`, message "gradient norm below tolerance"                         | the message is on the result only                                                                                |
| `gradientDescent`, fixed step 1e300 on a linear objective    | `completed` at step 20, loss -4e301                                          | 20 steps of metrics; no divergence status                                                                        |
| `simplex`, infeasible program                                | `failed`, 2 steps                                                            | `phase` 1, `infeasibility` 2 in the summary: infeasibility readable, but only by phase                           |
| `simplex`, unbounded program                                 | `failed`, 2 steps                                                            | `phase` 2: told apart from infeasible only by the phase                                                          |
| `linprog`, same programs                                     | `status: 'infeasible'` and `'unbounded'` with message                        | not on a tape                                                                                                    |
| `lpInteriorPoint`, infeasible                                | `failed`, 3 steps                                                            | residuals near 1.8e-10, `gap` 0.99999; no word                                                                   |
| `milp`, infeasible                                           | `failed`, 1 step                                                             | `pivot` and `node` messages; `phase` 1, `infeasibility` 2 in the summary; no reason                              |
| `backtracking` on an ascent direction                        | `failed`, 0 steps                                                            | `run` and `end` only; summary `{}`                                                                               |
| `mixedAlgorithm` on the pilot's test data                    | `failed` at step 8                                                           | metrics up to the failure, `end.status = 'failed'`, no reason                                                    |
| `linearModel` OLS, NaN in `x`                                | throws `OmaiError('value')`: "NaN at row 3, column 0 (impute first)"         | no tape (by the failure convention)                                                                              |
| `huber`, NaN in `x`                                          | throws, same wording                                                         | no tape                                                                                                          |
| `linearModel` OLS, two identical columns                     | returns, `converged: true`, `solver: cholesky`, coefficients 1.008 and 1.008 | nothing: no tape for closed form; no rank or condition number anywhere                                           |
| `linearModel` OLS, 1 row and 2 columns                       | returns, `solver: svd`, coefficients 0 and 0, `converged: true`              | nothing                                                                                                          |
| `linearModel` logistic, separable data, IRLS                 | `converged: false`, `iterations: 1000`                                       | an IRLS tape; no reason                                                                                          |
| `linearModel` logistic, separable, L-BFGS with a budget of 3 | `converged: false`, `iterations: 3`                                          | an L-BFGS tape                                                                                                   |
| `linearModel` lasso with a budget of 1                       | `converged: false`, `iterations: 1`                                          | a coordinate-descent tape                                                                                        |
| `lars`, two identical columns                                | returns a path (coefficients 2.015 and 0)                                    | 8 events on the default tape; the second column never enters, but nothing says it was collinear                  |
| `quantileRegressor`, two identical columns                   | `status: 'optimal'`                                                          | no tape                                                                                                          |

What holds: the status vocabulary is in force on the tape (every one of the 127 runs ended with one of the five statuses), a
non-finite objective ends `diverged` at once, and invalid input throws before any run. What does not: no reason on the tape (O-F01);
a method can end `completed` while the objective runs off to minus infinity (O-F08); a rank-deficient or under-determined design is
silent (O-F03, O-F04); an infeasible and an unbounded program both end `failed` and differ only in a phase number.

## 4. Cost of logging

Two questions: is anything computed when nobody subscribes, and what does a sparse subscription cost.
- **No subscriber.** `runAlgorithm` does not call `observe` without a tracer (0 calls in 127 runs, counted by wrapping `observe`). A
  session with `logs: 'off'` keeps only checkpoints. For the contract methods, `ctx.log(path, expression)` evaluates the expression before the call, so the guard
  is `ctx.wants(path)`. In the slice, `ctx.wants` guards all 6 `ctx.log` calls of `bayesian-online.ts`, the one interval of
  `line-search-algorithms.ts` and `scalar.ts`, and nothing in `solvers.ts` (4 unguarded calls, `:408-411`, including `dnrm2(r.grad)` every
  step), `bayesian.ts` (4, `:406-409`) or `convolutional-sparse.ts` (4, `:669-672`).
- **Measured** (`p6-cost.ts`, milliseconds; median of 5 runs in the `observe` cells and of 3 in the 100,000-parameter cells; the script was run three times and the ranges are over those runs). `loggedSolver` gradient descent, n = 100,000, 10 steps: no
  tracer 20.6 to 26.8, session `off` 22.0 to 28.5, session `defaults` 21.5 to 22.5, session subscribed to `solver/objective` only 21.1 to
  22.4: nothing measurable, so the unguarded `dnrm2` is not a cost at this size (it is O(n) against a gradient that costs O(n)). `observe`
  of the minimise family, 40 steps, everything on against no tracer: L-BFGS n = 5000: 0.99 against 1.39 ms; fixed-step gradient
  descent n = 5000: 6.8 against 9.2; L-BFGS n = 2000 (an earlier run): 0.62 against 1.19; at n = 200 the four policies are within noise
  (about 0.3 ms). With only `loss` subscribed the cost was between the two (1.45 and 7.2 ms in the first two cells), so the pilot
  cannot separate the cost of building the channels from the cost of recording them; AT-3's own measurement (in
  `core-autodiff-trace-efficiency.md`) stands, and this only shows that the effect is at most about 1.2 to 1.9 times on these
  methods at these sizes.
- **Not measured.** `lineSearchMessage` (`optim/minimize/_shared.ts:167`) builds a trial-points payload every step inside `observe`
  whether or not anyone wants `lineSearch`: suspected to be the dearest part of `observe` for the quasi-Newton methods, not measured.

## 5. Name variants

Counts are the methods (of the 116 with a native schema) that declare each name; a method can declare two names in one class.

| quantity                | names in use (methods declaring each, of the 116 schema methods)                                                                                                                                                  | distinct names                    | what differs                                                                                                                                                                                                                                             |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| objective value         | `loss` 55, `objective` 22, `cost` 7, `error` 3, `primal` 2, `smoothLoss` 1, `meanEnergy` 1, `value` 1, `deviance` 1, `criterion` 1; contract methods: `solver/objective` (7 modes), `ls/phi` (3 line searches)    | 10 (12 with the contract methods) | the same role under ten names; `loss` is also the per-step loss of the online learners                                                                                                                                                                   |
| size of the gradient    | `gradNorm` 47, `gradient` 6, `projectedGradNorm` 4, `optimality` 2, `kkt` 2, `projectedGradient` 1                                                                                                                | 6                                 | `gradNorm` is the infinity norm in 40 methods, the Euclidean norm in 6 (whose description says "the stop is on its infinity norm") and 1 more (Euclidean over all leaves); `gradient` (6 methods) is the same infinity norm that `gradNorm` is in the 40 |
| feasibility and duality | `violation` 9, `gap` 9, `primalResidual` 6, `dualResidual` 6, `residualNorm` 4, `infeasibility` 2, `marginalError` 2, `maxcv` 1, `reducedCost` 1                                                                  | 9                                 | different measures, so differing names are mostly right here                                                                                                                                                                                             |
| change between iterates | `change` 18, `maxUpdate` 2, `maxChange` 1, `update` 1, `displacement` 1, `largestDecrease` 1                                                                                                                      | 6                                 | norms not compared method by method                                                                                                                                                                                                                      |
| step                    | `step` 49, `alpha` 8, `rho` 4, `width` 3, `delta` 3, `stepSize` 2, `radius` 2, `spread` 2, `temperature` 2, `tau` 1, `simplexSize` 1, `valueSpread` 1, `mesh` 1, `sigma` 1, `lr` 1, `epsilon` 1, `displacement` 1 | 17                                | `step` names the accepted step length, a trust radius or a simplex size (the comment at `optim/minimize/_shared.ts:27` says "what the method calls its step"); `alpha` is the line-search step in the same methods that report `step`                    |
| evaluation counts       | `nfev` 40, `evaluations` 4, `innerSteps` 3, `subproblemIterations` 2, `trials` 2, `cgIterations` 1, `newtonSteps` 1, `restarts` 1, `proposals` 1, `tried` 1, `updates` 1                                          | 11                                | `nfev` is function evaluations; the others count other things; `ngev` and `nhev` are on `MinimizeResult` only                                                                                                                                            |
| iteration counter       | none declared: the step index is the only counter; `epoch` in 3 online methods                                                                                                                                    | 1                                 |                                                                                                                                                                                                                                                          |
| iterate tensor          | `x` 60, `coefficients` 13, `parameters` 6, `weights` 5, `coef` 1, `theta` 1, `mean` 2                                                                                                                             | 7                                 | the same object (the coefficient vector) as `x` in a minimiser, `coef` in IRLS, `coefficients` in LARS and the group lasso, `parameters` in the likelihood models, `weights` in the perceptrons                                                          |
| gradient tensor         | `grad` 41                                                                                                                                                                                                         | 1                                 | consistent                                                                                                                                                                                                                                               |
| evidence                | `logEvidence` 3 (ARD, Bayesian linear, evidence maximisation); `evidence/logEvidence` (extra, undeclared); `blr/log-evidence` (online, contract)                                                                  | 3                                 | camel case against kebab case in two places                                                                                                                                                                                                              |
| predictive spread       | `meanPredictiveStd` (Bayesian linear), `blr/predictive-std` (online)                                                                                                                                              | 2                                 |                                                                                                                                                                                                                                                          |

The same estimator takes different names by solver. `linearModel` with an L1 penalty logs `objective`, `gap`, `maxUpdate`, `x` (coordinate
descent); with a logistic family under IRLS it logs `objective`, `change`, `halvings`, `coef`; under L-BFGS it logs `loss`, `gradNorm`, `step`,
`nfev`, `alpha`, `pairs`, `x`, `grad` and the `lineSearch` and `curvature` messages; with SGD `loss`, `gradNorm`, `step`, `nfev`, `lr`, `x`, `grad`
(out-linear-est.json). A viewer that wants "the objective of this fit" has to try four names.

A viewer already depends on the names: `modelRunConvergence` in `packages/render/src/views/model-run.ts:345` draws only series whose
name is one of `change`, `evidence`, `elbo`, `logEvidence`, `objective`, `divergences` (so a series called `loss`, `cost` or `deviance` is
skipped), and pages name paths directly (`solver/objective`, `solver/gradNorm` in `apps/site/src/gallery/recipes/pages/01-linear-classifier.tsx:87-90`;
`solver/gradient` in the CRF page; `solver/deviance` in the GAM page).

## 6. Ranked gaps

### State on 2026-12-16

What the gap pass after this audit left of the ranked findings. The conformance test of optim and linear now has one
exemption: `consensusAdmmAlgorithm` has no objective, because the problem is given only by its proximal operators.

| finding | state                           | what is left                                                                                                          |
| ------- | ------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| O-F01   | fixed                           | a run that ends on a count (all LMS starts tried, all rows seen) still says `converged`: the owner's call             |
| O-F02   | fixed                           |                                                                                                                       |
| O-F03   | open                            | no estimator reports residuals, leverage, degrees of freedom or the rank of the design                                |
| O-F04   | partly                          | every fit of linear leaves a tape with an end when given a tracer; a session for the closed forms is the owner's call |
| O-F05   | fixed                           | the GLM paths write one step per penalty once the path is fitted, not one as each is solved                           |
| O-F06   | fixed                           |                                                                                                                       |
| O-F07   | open                            | `ngev` and `nhev` are on no tape                                                                                      |
| O-F08   | partly                          | non-finite states end `diverged`; where an overflowing but finite loss should count as diverged is the owner's call   |
| O-F09   | fixed for directions and shapes | no units                                                                                                              |
| O-F10   | open                            | contract-based methods end with an empty summary                                                                      |
| O-F11   | open                            | no record for a solver's convergence                                                                                  |
| O-F12   | fixed                           | the two names of the CDL and evidence series are both declared                                                        |
| O-F13   | open                            |                                                                                                                       |
| O-F14   | open                            | the owner's call                                                                                                      |


Ranked by value, then by cost. Value: high, medium, low. Cost: S under an hour a method, M a day for a family, L days or a core
change. "Searched" says what was looked for before proposing, and what the fix reuses.

### O-F01. No stop reason and no tolerance on the tape (C1, C4, C5, S10, F1)

- **Value** high. **Cost** M (the core S, the vector family M, the rest S each).
- **Evidence.** `EndEvent` is `{ status, steps, summary: Record<string, number> }` (`trace/events.ts:194-200`, the schema at `:293-299`),
  so a string cannot ride in the summary. `Algorithm.done` returns a status and nothing else (`trace/algorithm.ts:123-124`). The
  vector family already holds a reason: `VectorState.stop?: { status, message }` (`optim/minimize/_shared.ts:30`), and it reaches
  only `MinimizeResult.message` ("gradient norm below tolerance", "maximum number of iterations reached", "stopped: diverged": p5). A hook's
  `stop(reason)` takes a reason (`trace/contract.ts:340`) and the session drops it: `stop: (): void => { stopped = 'stopped' }`
  (`trace/session.ts:303-306`). 0 of 175 runs carry a reason. The run event's `config` is `{}` for a default `bfgs` and `{ gradTol: 1e-8 }` only
  when the caller passed it (p8; `configOf` at `_shared.ts:202-211` copies passed options), so the tolerance in force is on no tape.
- **What is missing.** Why the run ended (which test fired, the value against its tolerance) and the tolerances in force.
  Today a `completed` run (24 of 127) does not say how far it was from its tolerance, and `failed` stands for infeasible,
  unbounded, singular and numerical failure alike (section 3).
- **Fix.** (1) An optional `reason?: string` on `EndEvent` and its schema (additive). (2) An optional `reason?(state, t)` on
  `Algorithm`, asked once when `done` returns a status, and passed to `run.end`; the session's `control.stop` keeps its argument.
  (3) The vector family (the 27 files that use `vectorSchema`) feeds `stop.message` through one adapter in `_shared.ts` (suspected:
  not every method of those files sets `stop`); the other algorithms add a string at their `done` site. (4) `configOf` is called with the options after defaults are applied, so `gradTol`,
  `maxIterations` and the other tolerances are on the run event. Reason strings should come from a short closed set per kind
  (`gradTol`, `budget`, `nonFinite`, `infeasible`, `unbounded`) plus the free message. Zero cost on the hot path: the reason is built
  once, at the end.
- **Searched.** `rg reason packages/engine/src/lib/trace` finds only the two `stop(reason)` signatures above; no existing field to reuse.
  The `failure-convention.md` vocabulary (five statuses) is kept; this adds the reason beside it.
- **Status (2026-12-15, branch `agent-o1a-reason`, merged as `57c958c89`).** Done: `EndEvent.reason`; `Algorithm.reason(state, t, status)` (a string or a
  `StopReason` with `stopValue` and `stopTolerance`, which join the end summary under those two names); the runner words a budget end
  and a non-finite end itself; a hook's `stop(reason)` and a session's `stop()` keep their words; the vector family through
  `vectorReason` (one adapter in `_shared.ts`) and its `config` now holds the tolerances in force and `maxIterations`; the programming
  solvers, the online learners, the pursuits, the bracket and line-search algorithms give theirs. Left: the converged-only algorithms
  with a plain tolerance test (dictionary learning, transport, the SMO and dual coordinate solvers, most of `lib/linear`), which
  say nothing for a converged run; `runAnytime`'s own `run.end`; the viewers (`omai-render`) do not show the reason yet.

### O-F02. One quantity, many names; the same name for two quantities (C2, S1, S2, S3, S5)

- **Value** high. **Cost** M.
- **Evidence.** Section 5: ten names for the objective, six for the size of the gradient, 17 for the step, 11 for evaluation
  counts, seven for the coefficient tensor; `gradNorm` is an infinity norm in 40 schema methods and a Euclidean norm in 7 (the slot family: `optim/slot.ts:152-170`
  declares and logs `dnrm2`; the description says so in words), and the 7 `loggedSolver` modes log `dnrm2` too (`solvers.ts:409`). `modelRunConvergence` draws six fixed names
  (`packages/render/src/views/model-run.ts:345`) so `loss`, `cost` and `deviance` series are not drawn; site pages hardcode paths.
- **What is missing.** A way to ask for "the objective" or "the stop-test value" of any method without knowing its names.
- **Fix, recommended: tag, do not rename.** An additive optional `quantity` on a metric declaration
  (`quantity: 'objective' | 'stationarity' | 'step' | 'change' | 'evaluations' | 'evidence'`), read by viewers, by the
  conformance test and by `modelRunConvergence`. In the minimise family one edit in `vectorSchema` (`_shared.ts:34`, referenced in 27 files)
  tags `loss`, `gradNorm`, `step`, `nfev` for all the methods that use it. Rename only where it is cheap and clearly a slip: the Euclidean
  `gradNorm` in `slot.ts` and `solvers.ts` (log the infinity norm the stop uses, or call it `gradNorm2`).
  For: additive, keeps stored tapes and pages working, one tag per declaration. Against: two names stay alive; a tag can be
  forgotten (the conformance rule R3 catches that). The alternative, renaming `loss` (55), `cost` and the rest to `objective`, breaks
  every page that names a path and every saved tape, and touches 100 or more algorithms.
- **Searched.** `rg quantity packages/engine/src/lib/trace`: nothing. The metric declaration type is `TraceSchema` (`trace/schema.ts`).

- **Status (2026-12-15, branch `agent-o2a-quantity`, commit `a517ceed9`).** Done by tag; nothing is renamed and no logged value changes.
  `MetricQuantity` (`objective`, `stationarity`, `step`, `change`, `evaluations`, `evidence`; the vocabulary is in README.md, 2.8) is an optional
  field of `MetricChannel` and of `scalar()`; `contractSchema` copies it and the run event records it with the schema (`channels` is JSON, so
  a tape without it still validates and answers nothing); `metricsOfQuantity(schema | run event | run, quantity)` in `trace/query.ts` returns
  the names. Tagged: 111 of the 288 metric declarations of `optim` and `linear`, in 57 files (36 and 21): the shared `vectorSchema` (the 27
  files that use it), the slot family (`slot.ts`, so every model on `slotAlgorithm`), `solverContract` (the `loggedSolver` modes), `ls/phi`,
  the evidence contracts, and the native metrics named `loss`, `objective`, `cost`, `primal`, `deviance`, `incumbent`, `criterion` (objective);
  `gradNorm`, `gradient`, `projectedGradNorm`, `projectedGradient`, `kkt`, `optimality` and the `violation` of SMO and dual coordinate descent
  (stationarity); `step`, `alpha` and `stepSize` where they are a step length; `change`, `maxUpdate`, `maxChange`, `update`; `nfev`,
  `evaluations` (cumulative); `logEvidence`.
  Left untagged (177), because the meaning is not exactly the quantity: components and best-so-far values of an objective (`smoothLoss`,
  `best`, `current`, `meanEnergy`, `meanValue`, `smooth`, `merit`, `fit`, `error` of dictionary learning, `scale` of the S and MM
  estimators, `value` of the auction); the per-round and cumulative losses and the regrets of the online learners; duality and feasibility
  measures (`gap` 8, `dual` 4, `primalResidual`, `dualResidual`, `violation` of the penalty, convex and SLSQP methods, `maxcv`,
  `infeasibility`, `marginalError`, `residualNorm`, `reducedCost`, `bound`); trust radii, meshes, learning rates and the other step-like
  settings (`radius`, `delta`, `rho`, `mesh`, `lr`, `sigma`, `width`, `tau`, `temperature`, `simplexSize`, `displacement`, `largestDecrease`, `ls/alpha`,
  `stepSize` of basin hopping); counts of other things (`trials`, `innerSteps`, `cgIterations`, `newtonSteps`, `restarts`, `tried`, `updates`, `proposals`)
  and the per-step `evaluations` of OWL-QN. The Bayesian `meanPredictiveStd` and `blr/predictive-std` differ from each other, so they have none.
  The `gradNorm` question: the tag says `stationarity` for both norms and the description says which. Euclidean: `slotAlgorithm` (in these
  folders `ordinal`, `multinomial`, `mixed`, `tobit`, `zero-inflated`, `gls`, `expectile`, which also declare their own `gradient`, the
  largest entry; 12 more files in other domains), the `loggedSolver` modes (`solver/gradNorm`) and `minimizer` (global over the leaves).
  Infinity: `vectorSchema` and the `gradient` of the likelihood models. Other measures under the same tag: the projected gradient (`constrained`,
  `lbfgsb`, `least-squares-bounded`, `quadratic`; the Coleman-Li scaled gradient in `least-squares-trf`), the KKT violation (`group-lasso`,
  `least-squares-linear`, SMO, dual coordinate descent). An optional `norm: 'inf' | 'l2'` beside the quantity was not added: it would need a
  value for every one of these measures and the scaled and KKT ones are neither.
  Not done: `modelRunConvergence` (`omai-render`) still draws six fixed names and needs `metricsOfQuantity` on the run event for `objective`,
  `change` and `evidence` (a later round); rule R3 of the conformance test is not written; 19 tagged `objective` and `stationarity` metrics
  have no direction yet (R2, O-F09); the other domains' declarations (the callers of `slotAlgorithm`, the estimators of `learn`) are untagged
  except through the shared `vectorSchema`, `slotAlgorithm` and `solverContract`. Stored tapes: the schema is in the example tapes of `optimisers`
  and `newton`, which were regenerated (they also pick up the O-F01 reason, which they had not yet); no other stored tape or fixture holds a
  tagged schema.

### O-F03. No fit-quality observable for any estimator, though the functions exist (E2 to E6)

- **Value** high. **Cost** M.
- **Evidence.** Section 2.5: of 48 estimator cases, 0 expose residuals, leverage, effective degrees of freedom, the regularisation
  applied (a chosen penalty, a path index) or data shapes on a tape or as a probe. The contracts hold `solver/...`, `model/params`,
  `model/predictions`, `model/decision-surface` and nothing about fit. The functions exist: `linear/diagnostics.ts` (`olsInfluence`
  :189, `leverage` :238, `studentizedResiduals` :259, `cooksDistance` :285, `varianceInflationFactors` :491, `conditionIndices` :543,
  `regressionDiagnostics` :603), `linear/glm-diagnostics.ts` (`glmResiduals` :77, `glmInfluence` :142), `learn/theory.ts:1445`
  (`effectiveDegreesOfFreedom`). A search for four of them (`regressionDiagnostics`, `olsInfluence`, `glmResiduals`, `studentizedResiduals`) outside tests finds only their own two files.
- **What is missing.** The wiring: a viewer can see the solver's objective fall but not the residuals of the fit, the leverage,
  the rank of the design or the effective degrees of freedom.
- **Fix.** Derived probes, cost `dear` where they are O(n p) or more: `model/residuals`, `model/leverage`, `model/dof`, `model/shape` (rows,
  columns, rank, condition number). They go in `kindProbes('regressor' | 'classifier', ...)` (`learn/bases/kinds.ts:49-82`), so one
  edit reaches every estimator on the iterative base of that kind (how many of the 31 are regressors or classifiers was not counted), plus per-particular
  `contract()` entries for the likelihood models (`fit/logLikelihood`, `fit/aic`). No new numerical code.
- **Searched.** `rg "export function (residuals|leverage|hatValues|cooksDistance|influence|vif|conditionNumber|effectiveDegrees...)"`
  over `linear`, `stats`, `learn`, `numerics`, `exposition`: the list above. `exposition/linear.ts` has `coefficientTable` only.
- **Status (2026-12-16, branch `agent-o17b-gaps`).** Open. Every route to it goes through the estimator bases of `learn`, which another agent is changing, and it adds channel names to some 40 estimators. Question for the owner: should every linear regressor offer `fit/residuals`, `fit/leverage`, `fit/dof` and `fit/rank` as fit channels, off unless switched on?

### O-F04. The central estimator has no session, and closed-form fits leave no tape (C1, E1, E8)

- **Value** high. **Cost** L (a design decision first).
- **Evidence.** 10 of 17 plain fits wrote no event with a tracer and every channel on: `linearModel` OLS and ridge, `adaptiveLasso`,
  `relaxedLasso`, `bayesianLogistic`, `deming`, `totalLeastSquares`, `gls`, `negativeBinomialRegression`, `quantileRegressor`. None of the
  17 has `.method` or `.session` (so no session viewer, no replay, no knob panel); `linearModel` with a smooth solver writes a tape
  through `tracer` but cannot be put in a session. Its `params` do carry `solver`, `reason` (why that solver), `iterations`,
  `converged`, `objective`, result-only.
- **What is missing.** For a closed-form fit the observables are not per-step: the solver chosen and why, the shapes, the rank,
  the condition number, the residuals. They have nowhere to go.
- **Fix.** A closed-form route into the existing machinery: an estimator base (or a one-step mode of `iterative`) whose algorithm
  runs the solve in one step and logs `run` (with `solver` and `reason` in the config), the O-F03 probes and an `end` with a
  status; then `linearModel` gets `.method` and `.session` for every solver. The alternative is to leave plain estimators plain and
  state that their observables are the result and the O-F03 probes (cheaper, no replay). Decision for the owner.
- **Searched.** `learn/bases/` holds `iterative`, `trainer`, `agent`, `sweep`; no closed-form base. `defineEstimator` and
  `defineExplainedEstimator` accept `tracer` and `policy` through `FitOptions` (so the iterative solvers inside `linearModel` do log).
- **Status (2026-12-16, branch `agent-o17b-gaps`).** Partly. A one-call fit given a tracer leaves a `<name>/fit` run with its end. A session for closed-form fits is the decision named above.

### O-F05. Path functions leave no tape (P1 to P5)

- **Value** medium to high. **Cost** M.
- **Evidence.** `glmPath` (`linear/glm-path.ts:133`) with a tracer and every channel on wrote 0 events and no run; it returns
  `alphas`, `coefs`, `intercepts`, `deviance`, `df` as arrays (p7). `larsPath` (`lars.ts:356`) returns `events` (enter, leave) in its own array.
  `cvGlmPath` (`glm-path.ts:283`) returns `path` and `curve`. The `lars` algorithm does emit the `event` message per step (`lars.ts:277`)
  and the records exist (`regularisationPath` at `linear/paths.ts:183` and `:236`; `crossValidationCurve` at `:435`).
- **What is missing.** For the GLM path: the penalty grid, the active set per grid point, the entering and leaving events, deviance
  and df per point as a tape; for the cross-validation sweep: fold and grid progress.
- **Fix.** Run the GLM path as a sweep over the penalty grid, one trial per step: `learn/bases/sweep.ts` already does "run an inner
  method over a grid of knobs, one trial per step" (`sweep` at :424). Per step: scalars `deviance`, `df`, `active`; tensor `coefficients`;
  the `event` message kinds LARS already uses; the `regularisationPath` record from the existing builder.
- **Searched.** The record builders `regularisationPath(` and `crossValidationCurve(` in `optim`, `linear` and `learn`; the bases in `learn/bases/`.
- **Status (2026-12-16, branch `agent-o17b-gaps`).** Fixed. `glmPath`, `cvGlmPath` and `larsPath` take `tracer`, `policy` and `parent` and record one step per point.

### O-F06. Declared and never emitted: 18 methods (C9)

- **Value** medium. **Cost** S.
- **Evidence.** Section 2.2, flag D. 13 derivative-free or splitting methods declare `gradNorm` and the tensor `grad` through `vectorSchema`
  (`_shared.ts:34-48`) while `observeVector` emits them only when there is a gradient (`_shared.ts:67`); `minimizer(sgd)` declares `params`
  and `grad` and emits `params.x` and `grad.x`; `simplex` never emitted three of its four declared metrics in three runs; `lpInteriorPoint`
  declares `phase`, `infeasibility` and the message `pivot`; `nsga2` `hypervolume`; `banditGradientDescent` `regret`.
- **What is missing.** Honest declarations: a viewer that builds its panels from the schema draws empty channels.
- **Fix.** `vectorSchema` takes whether the method has a gradient and declares `gradNorm` and `grad` only then (one edit, 13
  methods); the other five are a line each (emit it or stop declaring it). Rule R1 of the conformance test keeps it fixed.
- **Status (2026-12-16, branch `agent-o17b-gaps`).** Fixed. Nothing is declared that cannot be emitted (R1 has no exemption in `optim` or `linear`).

### O-F07. Counters are partial (C3, S5)

- **Value** medium. **Cost** S to M.
- **Evidence.** `nfev` is on 40 of 116 schemas, `evaluations` on 4; `ngev` and `nhev` are on `MinimizeResult` and on no tape; the only
  iteration counter is the step index; `epoch` is declared by 3 online methods; line-search evaluations appear only inside the
  `lineSearch` message payload.
- **Fix.** `ngev` and `nhev` into `vectorSchema` (the state already counts them); `epoch` for the stochastic methods that pass
  over data; tag all of them `quantity: 'evaluations'` (O-F02) so the names stop mattering.
- **Status (2026-12-16, branch `agent-o17b-gaps`).** Open. `ngev` and `nhev` are on `MinimizeResult`. Putting them on the tape would record two more series on every traced minimiser run, so it waits for the owner's word.

### O-F08. Failure leaves different traces per method (F1 to F4)

- **Status.** The non-finite loss of the learn, nn and linear loops is fixed in "nn, learn, linear: a non-finite loss ends the run diverged, and GPTQ and AWQ refuse non-finite input" (`sgdAlgorithm` of linear ends `diverged` on a loss that is not finite; `divergedIfNotFinite` in `trace/algorithm.ts`). The overflow threshold for a loss that leaves the finite range without being non-finite, and the rank in the `model/shape` probe, stay open.

- **Value** medium. **Cost** S to M per case.
- **Evidence.** Section 3. A fixed step of 1e300 on a linear objective ends `completed` with loss -4e301 (no divergence status);
  infeasible and unbounded programs both end `failed` on the tape (the LP result says which); `backtracking` on an ascent direction ends
  `failed` with an empty summary; `mixedAlgorithm` ends `failed` at step 8 with no reason; a duplicated column is silent in OLS and
  LARS. Already reported and not repeated: non-finite input to the programming solvers (`optim-losses.md` F5), the status that lies
  (F7), the stochastic `gradient` mode stopping on its minibatch (F2).
- **Fix.** O-F01 covers reasons for all of them. Two separate items: an overflow guard in the vector family's `done` for a loss that
  leaves the finite range (a decision: where the threshold sits), and the rank in the O-F03 `model/shape` probe.

### O-F09. Metadata is thin (C7)

- **Value** medium. **Cost** S per method, scriptable.
- **Evidence.** Section 1: 0 units in 470 metrics; direction on 145 (31%); shapes on 35 of 181 tensors (19%); a payload shape on 1 of
  38 messages; `fit/iteration/end` has no description in all 31 iterative estimators; 3 of 94 objectives have no direction.
- **Fix.** A ratchet in the conformance test: a method may not lose metadata; new methods must declare a direction for scalars
  with a quantity of `objective` or `stationarity` and a shape for tensors; the day-one list is generated and only shrinks. Describe
  `fit/iteration/end` once, in `learn/bases/iterative.ts` (31 estimators at once).
- **Status (2026-12-16, branch `agent-o17b-gaps`).** Fixed as far as the rules go: quantities, directions, shapes and descriptions, with no exemption left. No metric declares a unit; few have one.

### O-F10. Contract-based methods end with an empty summary (C5)

- **Value** medium. **Cost** S to M.
- **Evidence.** The 11 contract-based algorithms (`bracket`, `backtracking`, `hagerZhang`, the 7 `loggedSolver` modes, `bayesianOnlineAlgorithm`)
  end with `summary: {}`; the same through a session (p10: `{"type":"end","status":"converged","steps":3,"summary":{}}` for `loggedSolver`
  bfgs); the 116 schema-based methods end with the last observed metrics. A direct run of a contract method also lacks `channels` on
  its run event (a session fills it).
- **Fix.** When an algorithm has no `observe`, close the run with the last value of each logged scalar (the last logged value is on the tape), or build `schema` from the contract. A core change in `runAlgorithm`'s `close` (`trace/algorithm.ts:240`).
- **Status (2026-12-16, branch `agent-o17b-gaps`).** Open. The values are on the tape; the end event of a session is empty for every method, contract or not. Question for the owner: should it carry the last value of each logged number?

### O-F11. No record or view for a solver's convergence (C10)

- **Value** medium. **Cost** M.
- **Evidence.** The only record any of the 48 estimators returns is `coefficientTable` (21 of 48); no exposition kind describes a
  solver run (`curveSet`, `learningCurve`, `landscapeSlice`, `elboRun` and `modelRun` exist for other things). The viewers fall back to
  `metricSeries` by name (O-F02).
- **Fix.** A small `solverRun` record, read from a tape by `quantity` (O-F02), with the pattern of `modelRunFromTape`
  (`exposition/model-run-tape.ts:310`: reads documented paths under any prefix). Not before O-F02.
- **Status (2026-12-16, branch `agent-o17b-gaps`).** Fixed earlier in 0.1.18: `modelRunFromTape` admits any metric with a quantity and `modelRunConvergence` draws a panel per quantity. There is no separate solver-run record.

### O-F12. Emitted and undeclared, or logged twice (C9)

- **Value** low. **Cost** S.
- **Evidence.** `convolutionalDictionaryLearning` emits `cdl/objective`, `cdl/fit`, `cdl/nonzeros`, `cdl/change` beside the native
  `objective`, `fit`, `nonzeros`, `change` (`optim/convolutional-sparse.ts:669-672`), so every value is on the tape twice and the
  second set is undeclared; `maximiseEvidenceAlgorithm` emits `evidence/alpha`, `beta`, `gamma`, `logEvidence` (`linear/bayesian.ts:406-409`)
  beside the native `logEvidence`; `minimizer(sgd)` (O-F06).
- **Fix.** Drop the second set, or declare it. Rule R1.
- **Status (2026-12-17).** Fixed (decision 10): `cdl/*` and `evidence/logEvidence` are the only names. The mixed model’s `gradient` (infinity norm) and `gradNorm` (Euclidean) are different values and both stay.

### O-F13. Eager work in logging paths (C8)

- **Value** low. **Cost** S.
- **Evidence.** Section 4. `ctx.log(path, expression)` without `ctx.wants` in `solvers.ts:408-411` (a `dnrm2` every step),
  `bayesian.ts:406-409`, `convolutional-sparse.ts:669-672`; `observe` builds every channel whenever anything is recorded (AT-3,
  already reported). Measured effect at pilot sizes: none for `loggedSolver` at 100,000 parameters, at most 1.2 to 1.9 times for `observe` in
  the minimise family at 2,000 to 5,000 parameters.
- **Fix.** `if (ctx.wants('solver/gradNorm')) ctx.log('solver/gradNorm', dnrm2(r.grad))` on the 12 calls; AT-3's fix for `observe`.
- **Status (2026-12-16, branch `agent-o17b-gaps`).** Left: the audit measured no effect at 100,000 parameters, and a guard would ask every hand-built step context for `wants`.

### O-F14. The default tape of an online learner grows with the stream (O1 to O4)

- **Value** low to medium. **Cost** S.
- **Evidence.** A default `fit` of `passiveAggressive` keeps 2405 events, `perceptron` 1604, `kernelPerceptron` 605, `bayesianOnlineLinear` 242
  for 40 to 200 rows; with every path on, `bayesianOnlineLinear` is 1.6 MB for 40 steps. The tape is the whole run, so it grows
  linearly with rows. `bayesianOnlineLinear` is otherwise the model of the slice: every `ctx.log` guarded by `ctx.wants`, described
  paths with shapes and directions, dear probes, `logs` defaults.
- **Fix.** Default `logs` with a `Log({ budget })` or `every` for the per-sample paths (the `budget` option exists, `trace/contract.ts`);
  keep the full tape behind `logs: 'all'`.
- **Status (2026-12-16, branch `agent-o17b-gaps`).** Fixed by the typed channels: a default fit of `perceptron`, `passiveAggressive` or `kernelPerceptron` records its run and end events alone.

## 7. Conformance test sketch

Written on 2026-12-15 for `optim` and `linear` (status in section 7.4; how to run it and how to add a case are in `README.md`, section 5).
The sketch below is the design as it stood before it was written; where the two differ, 7.4 and the code are right. The point: the checklist's mechanical items (C7, C8, C9, S1 to S3 present, status and reason,
failure fixtures) become a test, so a new method cannot add a gap and an old gap, once fixed, stays fixed.

### 7.1 Enumerating the methods

There is no registry of methods. What exists: option tables (`smoothSolvers`, `glmSolvers`, `optimisers`, `schedules`,
`countSolvers`, `boundedSolvers`) that list modes of one family, and the agent index (`packages/engine/index/<domain>.md`, built from
`@index algorithm` and `@index estimator` tags: 131 entries in the slice, 1,078 in the library), which gives names and `path:line` but
cannot build a run. So the test needs a case table, one row per method, written next to the domain, with the index as the
completeness check: a method that is indexed and has neither a case nor an entry in `notCovered` with a reason fails the test.
The structure follows `checkPrimitive` (a helper in the core, called from a test file in each domain), so the helper lives in
`lib/trace` and the case tables in `optim` and `linear` (the core must not import the domains).

### 7.2 What it runs and checks

For each case, with a recorder and the all-channels policy (≤ 30 steps, fixed seed), and once with no tracer; rules:

| rule | check                                                                                                                                                   | checklist | pilot day-one failures                                                                 |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | -------------------------------------------------------------------------------------- |
| R1   | declared equals emitted on the root run id (`validateAgainstSchema` at `trace/schema.ts:117` plus the two set differences)                              | C9        | 18 never emitted, 3 undeclared                                                         |
| R2   | every path described; scalars of quantity `objective` or `stationarity` have a direction; tensors a shape; ratchet on the rest                          | C7        | 0 units; 3 objectives without a direction; 146 tensors without a shape (see section 1) |
| R3   | a solver declares a metric of quantity `objective` and one of `stationarity` or `change`, or the case says why not                                      | S1, S2    | 8 and 4, after O-F02                                                                   |
| R4   | the end status is in the vocabulary and, after O-F01, `reason` is non-empty unless converged                                                            | C5, S10   | 0 of 175 have a reason                                                                 |
| R5   | with no tracer `observe` is never called (wrap it and count)                                                                                            | C8        | 0 failures today                                                                       |
| R6   | with one path subscribed, no `dear` derived compute ran, and the guarded count of `ctx.log` evaluations equals the due count                            | C8        | the 12 unguarded calls                                                                 |
| R7   | the failure fixture of the case ends with the declared status and a reason (non-finite objective ends `diverged`; a budget of 2 ends `completed`)       | F1, F2    | most cases have no fixture yet                                                         |
| R8   | for an estimator: `.method` exists (or the case says plain), every contract path is described, every cheap probe answers, `fit/iteration/end` described | E1, C7    | 17 plain, 31 undescribed events                                                        |
| R9   | completeness against the index                                                                                                                          | all       | the 5 unrun exports and the results-only wrappers                                      |

Sketch (no numeric arrays by hand; the case's data comes from the tensor library in the domain's fixtures):

```ts
// lib/trace/observables.ts: a test helper in the style of checkPrimitive
export interface ObservableCase {
  readonly id: string
  readonly kind: 'solver' | 'estimator' | 'path' | 'online' | 'bayesian'
  readonly make: () => Algorithm<unknown>
  readonly failure?: { readonly make: () => Algorithm<unknown>; readonly status: RunStatus }
  readonly exempt?: Readonly<Partial<Record<RuleId, string>>>
}

export function checkObservables(c: ObservableCase): readonly string[] {
  const alg = c.make()
  const tape = recorder()
  const run = runAlgorithm(alg, { tracer: tape, policy: allChannels, maxSteps: 30, seed: 0 })
  const events = rootRunEvents(tape.run().events)
  return unexempt(c, [
    ...declaredAgainstSeen(alg, events), // R1
    ...metadataProblems(alg), // R2, R3
    ...endProblems(events, run.status), // R4
    ...observeCalledWithoutTracer(c.make), // R5
    ...(c.failure === undefined ? [] : failureProblems(c.failure)), // R7
  ])
}
```

### 7.3 Runtime and exemptions

The pilot harness ran the 127 algorithm cases in 0.47 s of run time and the 48 estimator cases in about 0.7 s (the slowest:
`convolutionalDictionaryLearning` 54 ms, `ransacRegressor` 24 ms); with module loading about 3 s for the slice, one worker. At the same
weight per case, the 1,078 indexed methods would take under 30 s (suspected: the cost is the case count, not the cases). That is
a normal unit test, not a gate-widening one.

Day-one exemptions are generated, not written by hand: the test itself, run with `OMAI_OBSERVABLES=day-one`, writes the exemptions file
(`testing/observables-<domain>-exemptions.ts`: rule and part, one-line reason, case ids), and fails when an exempt case now passes, so the list only shrinks. From the pilot:
R1 18 + 3 cases; R2 every case for units, 3 for direction; R3 12 cases; R4 all 175 until O-F01 lands; R8 the 17 plain
estimators and 31 undescribed events; R9 the 5 unrun exports.

### 7.4 Status: implemented (2026-12-15)

**What exists.** The helper `checkObservables` and the case builders are in `lib/trace/observables.ts` (core, no file reads; 21 tests in
`observables.test.ts`: a synthetic algorithm that fails each rule once and one that passes). The suite of a domain, with the completeness
check against `packages/engine/index/index.json` and the two exemption modes, is `src/testing/observables.ts`. The case tables are
`testing/observables-optim-cases.ts` and `testing/observables-linear-cases.ts`, the generated exemptions the `observables-<domain>-exemptions.ts` beside
them, the tests `observables.test.ts` in both folders.

**Cases.**

| domain | cases | by kind                                                                | with a failure fixture | with a skip | not covered (reason in the table)                                                                                                                                                                         |
| ------ | ----- | ---------------------------------------------------------------------- | ---------------------- | ----------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| optim  | 100   | 95 solver, 5 online (7 of the solvers are the modes of `loggedSolver`) | 15                     | 32          | 9: the results-only wrappers `linprog`, `linprogSimplex`, `linprogInteriorPoint`, `quadprog`, `conicProgram`, `milp`, `curveFit`, `minimize`, and `hutchinsonDiagonal` (a function of a gradient, no run) |
| linear | 79    | 28 algorithms, 48 estimators (31 iterative, 17 plain), 3 paths         | 1                      | 17          | 0 (the paths `glmPath`, `cvGlmPath` and `larsPath` are `pathCase`s)                                                                                                                                       |

The index has 80 algorithm and estimator entries in `optim` and 51 in `linear`; every one has a case or a reason (R9 passes), and
every case names a real export. The cases the pilot ran and the index does not list (`bfgsAlgorithm`, `lbfgsAlgorithm`, `newtonAlgorithm`
and others) are in the tables as extra rows. The failure fixtures are an objective that is NaN (the thirteen vector solvers), an
infeasible program (`simplexAlgorithm`, `lpInteriorPointAlgorithm`) and a step size of 1e9 (`sgdAlgorithm`).

**Rules.** R0 to R9 are implemented (R10, on the step labels, came after the pilot: README section 5.2), with two limits. R6 checks the session only (with one scalar path subscribed, no dear derived
path is computed); counting unguarded `ctx.log` evaluations is left, because a call count cannot tell a dear argument from a cheap one,
and R6 fails on nothing today. R2 holds units to a ratchet and not to a rule, since no method declares one.

**Skips (permanent judgements, in the rows with their reason).** The stop test (`R3.stop`) does not apply to the derivative-free and
global methods (`nelderMeadAlgorithm`, `powellAlgorithm`, `cobylaAlgorithm`, `hookeJeevesAlgorithm`, `compassSearchAlgorithm`,
`cmaesAlgorithm`, `differentialEvolutionAlgorithm`, `dualAnnealingAlgorithm`, `particleSwarmAlgorithm`, `simulatedAnnealingAlgorithm`,
`basinHoppingAlgorithm`), the scalar bracket and line searches, `hungarianAlgorithm` and the combinatorial matchers, and the resampling
robust regressions of `linear`; the objective (`R3.objective`) does not apply to the matchers, `milpAlgorithm`, the transport solvers
and the pursuits. Sequential Bayesian updates (`bayesianOnlineAlgorithm`, `bayesianLinearAlgorithm`, `bayesianOnlineLinear`) and the
Theil-Sen median of slopes skip R3. The online kinds are not applicable to R3 by the table, and not skipped row by row.

**Exemptions generated on day one.** Optim exempts 93 of its 100 cases and linear 61 of its 79; in cases per rule:

| rule             | optim | linear | what it is                                                                                                                                                                                                                                                                                           |
| ---------------- | ----- | ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R1.never-emitted | 17    | 0      | a schema declares `gradNorm` and `grad` that a derivative-free method never emits; `simplexAlgorithm` and `lpInteriorPointAlgorithm` declare residuals they do not log; `bracketAlgorithm` runs under the line-search contract and never logs its `ls/slope`, `ls/armijo` and `ls/curvature` (O-F06) |
| R1.undeclared    | 2     | 1      | `minimizer:sgd`, `convolutionalDictionaryLearningAlgorithm`, `maximiseEvidenceAlgorithm` (O-F12)                                                                                                                                                                                                     |
| R1.schema        | 0     | 2      | `bayesianOnlineAlgorithm` and `bayesianOnlineLinear` emit the covariance tensor flat (shape [4]) where the contract declares [weights, weights]                                                                                                                                                      |
| R2.description   | 0     | 31     | the `fit/iteration/end` event of every iterative estimator has no description (O-F09)                                                                                                                                                                                                                |
| R2.direction     | 53    | 4      | an objective or stationarity scalar with no direction (O-F09)                                                                                                                                                                                                                                        |
| R2.shape         | 83    | 8      | a tensor with no declared shape (O-F09)                                                                                                                                                                                                                                                              |
| R3.objective     | 6     | 26     | no metric of quantity objective (O-F02)                                                                                                                                                                                                                                                              |
| R3.stop          | 11    | 20     | no metric of quantity stationarity or change (O-F02)                                                                                                                                                                                                                                                 |
| R4.end           | 0     | 13     | the plain estimators that leave no tape, and `glmPath`, `cvGlmPath`, `larsPath` (O-F04, O-F05)                                                                                                                                                                                                       |
| R7.failure       | 0     | 1      | `sgdAlgorithm`: a step size of 1e9 ends `completed` with state NaN, because the algorithm leaves a non-finite loss off the tape and the runner's non-finite end never fires (O-F08)                                                                                                                  |

Since this section was written the R7.failure row has gone: `sgdAlgorithm` now ends `diverged` on a loss that is not finite (O-F08; "nn, learn, linear: a non-finite loss ends the run diverged, and GPTQ and AWQ refuse non-finite input"), and its row is no longer exempt (linear: 45 entries became 44 over 7 rules).

Three channels are conditional on an option: the regret of `banditGradientDescent` and of `onlineAlgorithm` needs a `comparator`, the hypervolume of `nsga2Algorithm` a `reference`; the rows set them, so they are exercised (without the option the method declares a metric it never emits).

R4.reason, R5, R6, R7.budget and R8 (`method`, `described`, `probe`) fail nothing: the reasons of O-F01 are on every end event of both
domains, and no algorithm calls `observe` with no tracer. The `solver/lr` path is declared only in the case of the stochastic mode of
`loggedSolver`, as the TSDoc of `gradientContract` says; the pilot spread both contracts over all seven modes, so six of its "never emitted" entries are not repeated here.

**Runtime.** One worker, niced, the warm transform cache: `optim` 0.8 s (0.3 s of it the cases), `linear` 2.1 s (0.6 s of it the
cases), the helper's own test 0.2 s. A cold first run of `linear` is about 6 s, nearly all transform of the sources. The slowest rows are
`convolutionalDictionaryLearningAlgorithm` (66 ms), `differentialEvolutionAlgorithm` (29 ms) and `ransacRegressor` (42 ms). At the same cost per row the 1,078 indexed methods would take under 30 s (suspected; the pilot made the same estimate).

**What a round for the next domain must do** is in `README.md`, section 5.6. **What the owner decides:** whether the case and
exemption files, which the build compiles into `dist` because it excludes only `*.test.ts`, `*.test-d.ts` and `src/testing`, should
move behind a pattern the build leaves out (a change to the build configuration, not made); and whether a skip should be allowed to
name a finding id when the reason is a gap that will be fixed rather than a property of the method (today a skip is only for
properties, and a gap goes to the exemptions).

## 8. Assessment

**What worked.** Declared against emitted, per method, by script: it found 20 methods with a mismatch that a reading of the declarations would not
show, and it is cheap to re-run. The canonical-class columns (objective, stop-test value, step, evaluations) are the right unit:
the findings about names and counts (O-F02, O-F07) are column counts. Running the failure inputs showed things the declarations do
not (the 1e300 step ending `completed`, the empty summary of a contract method, the dropped hook reason). The cost measurement put
O-F13 at low.

**What did not fit.**
- A single matrix does not hold estimators: they need their own columns (default tape, all-paths tape, probes, result fields),
  so there are two tables and a third for plain estimators.
- N/A decisions are judgements made per row, and the pilot made them as sets in the generator. For the full audit they have to
  be a table in the README (kind by item: required, optional, n/a with a reason) or each domain agent will argue them again.
- "Present" hides quality: `gradNorm` is present in 47 methods and means two norms. The matrix needs the description beside the
  name for at least the stop-test column (not done here; a count of distinct descriptions per name did it for `gradNorm`).
- Results-only functions (`linprog`, `quadprog`, `conicProgram`, `milp`, `glmPath`, `curveFit`) have no tape; the checklist has
  no row for "what the result carries". They were read, not inventoried.
- Contract-based methods (11 here, many more in dynamics, probprog, graph) need their rows built from emitted names, not from a
  schema; the comparison "declared against emitted" has to read the contract (`contractOf`) for them.
- Methods that run other methods (penalty, barrier, augmented Lagrangian, basin hopping, MILP: child runs) have their inner tape
  counted apart; the checklist says nothing about how a parent and its children should relate.
- The checklist covers solvers, estimators, paths, online and Bayesian; the rest of the library needs more kinds (samplers: R-hat,
  effective sample size, acceptance; agents and environments: return, episodes; neural trainers: loss per epoch, gradient norms).

**Size of the full audit.** The library has 1,078 `@index algorithm` and `@index estimator` entries across 48 domains, of which the
pilot covered 131 (optim 80, linear 51). The largest others: `learn` 135, `probprog` 92, `dynamics` 55, `graph` 46, `pgm` 44, `numerics`
34, `search` 33, `logic` 32, `decomposition` 30, `ensembles` 28, `vision` 26, `cluster` 25, `nn` 25, `stochastic` 25. 289
`defineContract` calls in 235 files (the brief's count); the domains with most contract files are `dynamics` (37 files), `probprog` (30),
`graph` (15), `learn` (13), `nn` (11) and `explain` (11), where the inventory reads contracts, not native schemas: a different
inventory from this one (easier to read, harder to run). The cost is the case table: here about 175
cases; the rest is about 950 more. As an estimate (not measured): after O-F01, O-F02 and the helper land, a domain of about 100 methods
is one agent's work, so about 9 or 10 such rounds, plus two for the shared work first.

**What to change before fanning out.**
1. Decide O-F01 (the reason on the end event) and O-F02 (tag against rename) first. Without them each domain agent rediscovers the
   same two gaps and the name table grows by hundreds of rows.
2. Write the N/A rules per kind into the README checklist.
3. Turn the pilot scripts into the helper of section 7 and the case tables, in the repository, so the inventory is regenerated and
   not rewritten per domain (today the scripts are in the session scratch folder and will not survive it).
4. Make the case table complete against the `@index` tags, so "methods in scope" is a number a script prints.
5. Add kinds to the checklist for the domains that are not solvers or estimators, before assigning them.
6. Cap the hand-written part: a generated matrix as an appendix per domain, at most about 15 findings per domain in prose.

**Decisions for the owner.**
- O-F01: is a new optional `reason` field on the end event acceptable (an additive change to the tape format; `run.version` is the library
  version, so there is no format version to bump; suspected, not checked further)?
- O-F02: tag (recommended) or rename? Decided: tag (done, see O-F02).
- O-F04: bring closed-form and plain estimators onto a base with a session (L), or state that their observables are the result and the
  O-F03 probes?
- O-F14: a default budget for online learners' per-sample paths?
- Whether the pilot's scripts move into the repository (as the helper and case tables) or stay a one-off.

## 9. Reproduce

All read-only, one process at a time, niced, from the repository root. The scripts and their raw output are in
`/private/tmp/claude-501/s/270216840478/scratchpad/obs-pilot/` (session scratch; not in the repository).

```
cd /Users/nialltwomey/workspace/whitebox-js && nice -n 15 mise exec -- pnpm exec tsx --conditions=source <script>
```

| script                                                                      | what it does                                                                                                                                                                                | raw output            |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- |
| `harness.ts`                                                                | the all-channels policy and `report(id, make, maxSteps)`: runs an algorithm, compares declared against emitted, counts `observe` calls with no tracer                                       | (imported)            |
| `p2-optim.ts`                                                               | 99 optim algorithm cases, including the 7 `loggedSolver` modes                                                                                                                              | `out-optim.json`      |
| `p3-linear.ts`                                                              | 28 linear algorithm cases                                                                                                                                                                   | `out-linear-alg.json` |
| `p4-estimators.ts`                                                          | 31 iterative estimators (contract, default fit, session with all paths, probes, off against all timing) and 17 plain fits                                                                   | `out-linear-est.json` |
| `p5-failure.ts`                                                             | the failure inputs of section 3                                                                                                                                                             | `out-failure.json`    |
| `p6-cost.ts`                                                                | the logging-cost cells of section 4                                                                                                                                                         | `out-cost.json`       |
| `p7-paths.ts`, `p8-config.ts`, `p9-reason.ts`, `p10-session-end.ts`         | path functions; what the run event records; the `reason` field of `linearModel`; the end event of a contract method in a session                                                            | stdout                |
| `gen-matrix.mjs` (run with `nice -n 15 node gen-matrix.mjs` in that folder) | reads the three `out-*.json` files and writes `matrix-algorithms.md`, `matrix-iterative.md`, `matrix-plain.md` (the rows of section 2) and `counts.json` (the counts of sections 1 and 2.1) | the four files        |

The rows of section 2 and the counts of sections 1 and 2.1 come from `gen-matrix.mjs` (it holds the canonical classes and the N/A sets named
in section 2.2). The name table of section 5 and the failure and cost tables were composed by hand from `counts.json` (`metricNameCounts`),
the harness outputs and `p5-failure.ts` and `p6-cost.ts`; a repeat should make the classifier part of the helper of section 7.
