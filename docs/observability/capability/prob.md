# Capability view: probabilistic and sequence methods

Written 2026-12-17 from a read of the joined worktree (`.claude/worktrees/agent-jn1-join`). Nothing was run and nothing
was changed. Every claim comes from reading source or searching it, so "missing" means I searched under several names and
found nothing. Paths are relative to `packages/engine/src/lib` unless they start with `docs/` or `ml-concepts`.

## How to read this

- **Present**: you can get it from the tape (the step-by-step record of a run) or a typed channel.
- **Weak**: it is there, but too thin or too unclear to answer the question you would ask.
- **Available, not exposed**: the code already computes it and then drops it, or keeps it only on the state or the result.
- **Missing**: the code does not compute it.
- Sizes: **small** is one module and values that already exist. **Medium** is several modules, or a new record, or a
  computation that has to be added inside a kernel. **Large** is a new algorithm.
- Nothing here proposes a required field, rule or check. Every addition is an opt-in channel or a probe on request.

## The short version

The samplers, the particle filter, the changepoint detector, nested sampling and the sequential testing and resampling
tools record their workings well. The weak spots are places where the library computes exactly the quantity that explains
a result and then keeps it to itself:

- The linear Kalman filter records the mean, the log-likelihood and NIS. It computes the covariance, predicted state,
  innovation, innovation covariance and gain every step and records none of them. The extended, unscented and ensemble
  filters record more than the linear one.
- NUTS and HMC count leapfrog steps for every draw. The method's tape does not carry the count, although the lower-level
  `samplerAlgorithm` does.
- Message passing knows which factor was improper, skipped or without an evidence rule. The tape carries counts.

## 1. Tables per family

### 1.1 MCMC (probprog and sampling)

| Status | What | Evidence |
| --- | --- | --- |
| Present | per draw: log density, acceptance rate, divergent flag, tree depth, energy, step size, position, stage, divergences, kept count, warm-up window end with mass matrix | `probprog/inference/_mcmc-driver.ts:554-581`, `mcmc-channels.ts` |
| Present | parallel tempering (temperatures, swap rates, round trips), Gibbs, ensemble, ChEES, hybrid, pseudo-marginal, adaptation (step size, window, mass matrix) | `pt/*`, `gibbs/*`, `chees/*`, `pmcmc/*`, `adapt/*` |
| Present | chain criticism from the tape or result: R-hat, ESS, MCSE, BFMI, divergence and tree-depth reports | `sampling/diagnostics`, `exposition/chain-diagnostics.ts:424` |
| Present | branch a run at step t with a new seed or config (`session.fork`), works for any session | `trace/session.ts:243` |
| Weak | `mcmc/position` is one flat vector (chains x dimensions, unconstrained). The tape does not say which column is which site; `chainsFromTape` names them `position[j]` unless the caller passes names. Ensemble walkers can be read as coordinates | `_mcmc-driver.ts:577-581`, `chain-diagnostics.ts:453`, decisions.md row 58 |
| Weak | warm-up runs in a silenced inner context; the mass matrix is seen only at a window end | `_mcmc-driver.ts` |
| Weak | R-hat and ESS during a run exist only inside the dear `mcmc/snapshot` JSON | `mcmc-channels.ts` |
| Available, not exposed | `numSteps` and `accepted` for every draw: stored in the kept rows and on `posterior.chains.stats`, not logged by `mcmcAlgorithm` or `nutsMethod` | `_mcmc-driver.ts:114-121, 352-362, 554-563`; `sampling/chains.ts:42-52` |
| Available, not exposed | NUTS: why the tree stopped (U-turn, divergence, depth limit), energy error per leaf, direction of each doubling, the point where it diverged, the trajectory | `sampling/hamiltonian/nuts.ts:100-230` |
| Missing | NUTS trajectory recording (HMC has `recordTrajectory`, `hmc.ts:71-72`; NUTS has not), reversible-jump moves (searched `reversibleJump`, `rjmcmc`), delayed rejection, running discrepancy against a reference | grep over probprog and sampling |

### 1.2 Variational inference and Laplace

| Status | What | Evidence |
| --- | --- | --- |
| Present | ELBO, loss, smoothed value, gradient norm, total gradient variance (when asked), guide parameters; SVGD particles; Pathfinder path, k-hat and ESS; boosting weights; DADVI standard errors and linear response; natural-gradient rate and norm | `probprog/inference/variational-method.ts:95-140, 440-520` and siblings |
| Present | an in-code list of open VI gaps | `probprog/variational/suite/vi-gaps-found.ts` |
| Weak | the number on the tape is not a bound for delta and Laplace guides (documented, not a tape fix) | `docs/probprog/vi-status.md:33-38` |
| Weak | gradient noise is one number for all parameters | `variational-method.ts` |
| Available, not exposed | per-parameter gradient mean, variance and signal-to-noise: `gradientMoments` returns them, only `totalVariance` is logged | `variational/estimators/elbo-diagnostics.ts` |
| Available, not exposed | per-site ELBO terms (log likelihood, and KL per latent) are computed in a loop over sites and summed | `variational/estimators/elbo.ts:228-246` |
| Available, not exposed | k-hat, importance ESS, importance-weighted evidence and gap for a fitted guide: on the posterior only | `variational/diagnostics/*`, `vi-gaps-found.ts` `khat-tape-path` |
| Missing | Laplace covariance or Hessian on the tape (only log density, gradient norm, mode, log evidence) | `laplace/*` channels |

### 1.3 Expectation propagation (grid, multistart), SMC, importance, evidence, criticism

| Status | What | Evidence |
| --- | --- | --- |
| Present | tempered SMC (temperature, ESS, log evidence, acceptance, particles), nested sampling (very full), evidence methods, ABC-SMC, SBC counter, Gaussian VMP/EP messages and marginals | `smc/*`, `ns/*`, `evidence/*`, `abc/*` |
| Present | WAIC, PSIS-LOO with pointwise k-hat, posterior predictive checks, stacking, pseudo-BMA+, DIC; agreement table between finished approximations | `probprog/criticism.ts`, `validation/agree.ts:187` |
| Weak | EP grid records node count, sweeps of the last node and running evidence. Each node's hyperparameter values, evidence and convergence stay in the state (the dear snapshot shows the mixed posterior) | `ep-grid.ts:646-651, 680-732` |
| Weak | tempered SMC has no resampled flag and no ancestors (the particle filter has both) | `smc/*` vs `pf/*` |
| Available, not exposed | importance sampling: k-hat and weights are on the posterior, not the tape (tape has draws, ESS, log evidence) | `importance-method.ts` |
| Available, not exposed | criticism is three functions the user calls by hand; no inference method or posterior calls them and none writes a tape | grep for `psisLoo`, `waic` |
| Missing | a tape for `gridPosterior` (decisions.md row 52) and for `abcRejection` | `validation/grid.ts:195` has no tracer |
| Missing | prior sensitivity (power scaling), Bayes factor helper, LOO-PIT, leave-future-out | `docs/completeness/probabilistic.md`; searched `priorsense`, `powerScaling` |

### 1.4 Message passing

| Status | What | Evidence |
| --- | --- | --- |
| Present | every message (factor, variable, operator, natural parameters), marginals, change, sweeps, evidence or bound, verdict; counts of improper, skipped, damped, reset, unresolved, restarts; AMP state evolution | `message-passing/engine/run.ts:60-140`, `algorithms/amp.ts:298-320` |
| Weak | problems are counts. The verdict says "N message updates could not be computed" and not which ones | `engine/verdict.ts` |
| Available, not exposed | which factor and variable was repaired or skipped | `engine/_update.ts:102-151` |
| Available, not exposed | evidence contribution of each factor (`factorEvidence`) and the factors with no defined evidence (`evidenceDefects`); the latter reaches posterior diagnostics only | `engine/evidence.ts:130`, `probprog/model/factor-graph/readback.ts:287` |
| Available, not exposed | damping in force and per-edge residuals | `engine/run.ts` (`state.damping`, `state.residuals`) |
| Available, not exposed | cavity and tilted moments inside each factor update | operator rules in `message-passing` |
| Missing | any measure of how badly the Gaussian (or other family) fits the tilted distribution at a factor | searched `tilted`, `cavity` |

### 1.5 Graphical models and sequence models (pgm)

| Status | What | Evidence |
| --- | --- | --- |
| Present | BP residual, Bethe energy, factor-to-variable messages and beliefs per iteration; variable elimination factor sizes and width; sampling weights; MPLP/AD3 dual and gap; structure learning moves, removed edges with separating sets; NOTEARS penalty | `pgm/inference/*`, `pgm/structure.ts` |
| Present | HSMM, GMM-HMM, factorial HMM: log likelihood, change, parameters | `pgm/learning/*` |
| Weak | parameter learning records log likelihood and change only; ratings record log loss and ratings only; IRT records items but not abilities; Gaussian BP records means without variances | `learning/parameters.ts`, `ratings.ts`, `irt.ts` |
| Weak | PC removes an edge without the test statistic or p-value | `structure.ts` |
| Available, not exposed | Baum-Welch state posteriors (gamma) and pair posteriors (xi), computed every iteration and dropped; same in GMM-HMM; HSMM occupancy | `learning/baum-welch.ts:301-344`, `gmm-hmm.ts:229-237`, `hsmm.ts:226` |
| Available, not exposed | Viterbi back-pointers | `inference/chain.ts:445-467` |
| Missing | forward-backward, forward filter and Viterbi as stepped algorithms (they are functions that write messages to a tracer) | `chain.ts:160-162, 368, 409`; searched `*Algorithm` |
| Missing | junction-tree build steps (fill-ins, cliques) on the tape; variational HMM | `inference/junction-tree.ts` |

### 1.6 Filters and changepoints (dynamics)

| Status | What | Evidence |
| --- | --- | --- |
| Present | particle filter: ESS, resampled, weights, particles, ancestors. BOCPD: run-length posterior and more. EKF/UKF/ensemble: mean, covariance, predicted mean, innovation, log-likelihood, sigma points or ensemble. PELT and binary segmentation step | `particle.ts:199-222`, `nonlinear.ts:126-208`, `changepoint.ts:439-466` |
| Weak | linear Kalman filter: `logLikelihood`, `nis`, `x` only; no typed channel table | `kalman.ts:229-235, 282-290` |
| Weak | nonlinear filters lack predicted covariance, innovation covariance, gain and NIS, so an innovation cannot be judged against its expected size | `nonlinear.ts:126-142` |
| Weak | EM for state space records log likelihood and change only; no F, Q, H, R or smoothed states per iteration | `dynamics/filtering/em.ts` |
| Available, not exposed | filtered and predicted covariances are kept on the Kalman state; innovation, S and gain are computed and dropped | `kalman.ts:250-279` (`kalmanUpdate` at 141) |
| Available, not exposed | RTS smoother and particle smoother are plain functions that return gains and means; no tape | `kalman.ts:368`, `particle.ts:609` |
| Missing | nonlinear (extended, unscented, ensemble) smoother; IMM or switching Kalman / Hamilton filter; Liu-West, SMC², iterated filtering; square-root or information form; non-Gaussian state space by Laplace | searched each name |

### 1.7 Time series

| Status | What | Evidence |
| --- | --- | --- |
| Present | ETS (level, trend, seasonal, fitted, residual), GARCH (variance, standardised residual), STL, matrix profile, FLOSS, CUSUM, Page-Hinkley, cointegration and VECM, order selection | `timeseries/smoothing.ts`, `volatility`, `stl` |
| Weak | ARIMA fit is the optimiser's tape: objective, no residuals per iteration | `timeseries/arima.ts` |
| Weak | `nonlinearFilter` and `particleFilter` estimators have fit channels but answer nothing about new rows | `timeseries/state-filters.ts` |
| Weak | the asymmetric volatility models declare no channels; conditional variance is on the result only | `asymmetric-volatility` |
| Available, not exposed | ARIMA residuals and forecasts (mean, se, intervals), VAR fit, impulse responses, variance decomposition, Granger tests, ARMA filter: all plain functions, no tape | `arima.ts:298`, `var.ts:290`, `state-space.ts:277` |
| Missing | a shared forecast record (there are four unrelated `*Forecast` interfaces and none in `exposition`); structural models (local level, trend, season) as such; auto order selection for ARIMA; dynamic factor model; rolling-origin backtest of a forecaster | searched `structuralModel`, `localLevel`, `autoArima`, `dynamicFactor` |

### 1.8 Control

| Status | What | Evidence |
| --- | --- | --- |
| Present | MPC cost, input, plan, predicted states, plant state; PID; MRAC loop and adaptation; H-infinity; shooting; pole placement; iLQR/DDP cost, regularisation, line search; recursive least squares gain and covariance trace; `lsim` | `dynamics/control/*`, `systems/responses.ts:223` |
| Weak | MPC does not record the QP's status, so an infeasible or unfinished plan looks like any other step | `control/predictive.ts:184-202, 316-323` |
| Available, not exposed | QP multipliers for constraints and bounds (which limits bind, and what each costs) and QP iterations: returned by `quadprog`, dropped by the planner | `optim/quadratic.ts:281-297`, `predictive.ts:184-202` |
| Available, not exposed | iLQR/DDP feedback gains and feedforward terms are on the state and result | `control/trajectory.ts:102-104, 364-423` |
| Missing | a tape for LQR, LQE, LQG and the Riccati recursion (plain functions); root locus and frequency response as stepped runs; identification (ARX, N4SID, DMD, SINDy) records | `control/optimal.ts:68, 99, 208, 251`, `identification.ts` |

### 1.9 Stochastic processes, systems, stats

| Status | What | Evidence |
| --- | --- | --- |
| Present | point processes, random walks, CTMC, queues, branching, random measures, DPP, diffusion samplers (noise level, x_t, predicted x_0), trainers | `stochastic/*` (audit ST-F01..F08 fixed) |
| Present | resampling and permutation p-values so far, bootstrap, SPRT, RANSAC consensus, adaptive design allocation, MLE fit | `stats/*` channels |
| Present | system norm searches | `systems/norms.ts` |
| Weak | Hawkes EM records log likelihood and change, not the parameters | `stochastic` |
| Available, not exposed | sequential monitoring beyond SPRT (alpha spending, mSPRT, confidence sequences, always-valid p-values) is plain functions | `stats/tests/sequential.ts:208-433` |
| Missing | tapes for experiment analyses (CUPED, post-stratification, switchback); probably fine as one-shot records | `stats/experiments.ts` |

## 2. Old plan items

| Item | Source | State | Note |
| --- | --- | --- | --- |
| Algorithms for EKF/UKF/EnKF, particle filter, BOCPD, PELT/binseg, PDE and BVP, elimination, sampling, permutation (DY1-DY8, PG1-PG5, SA1-SA3, ST1, TS1) | `docs/algorithm-gaps.md` | done (spot-checked by export and channel names) | PP1 not checked |
| `filter/covariance`, `filter/gain`, `filter/innovation`, `filter/nis`, smoother states for the linear filter | methods-catalog time-series and control-theory (`kalman-observer`, `structural-model`) | partly | only NIS and the mean |
| `fit/transition`, `fit/noise`, `smoother/state` for Kalman EM | methods-catalog time-series | not done | |
| Forward-backward as a stepped algorithm; model posteriors in Baum-Welch | methods-catalog probabilistic-inference | not done | values computed, dropped |
| Effective samples per gradient evaluation across kernels | methods-catalog `mcmc` | not done from the tape | `numSteps` not logged |
| `hmc-trajectory` | methods-catalog | partly | HMC records it on request; NUTS does not |
| `smc/resampled` events, `weights/kHat`, `weights/max` | methods-catalog | not done | |
| Laplace `approximation/covariance` | methods-catalog | not done | |
| `riccati/P`, `riccati/K` | methods-catalog control-theory; decisions.md row 57 | not done | |
| `plan/constraintActive`, `plan/iterations` | methods-catalog `mpc` | not done | multipliers already computed |
| `irf/response`, `fevd/shares`, `test/granger` | methods-catalog time-series | not done | |
| ELBO and diagnostics per site, addressed by model node id | `docs/probprog/PLAN.md:100` | partly | messages yes; per-site ELBO no |
| k-hat of a fitted guide on the tape (`svi/khat`) | `vi-gaps-found.ts` `khat-tape-path` | not done | small |
| Position with two axes (row 58), `gridPosterior` as an Algorithm (row 52) | `docs/observability/decisions.md` | not done | row 59 (snapshot marked as written sometimes) is done |
| `nonlinearFilter`/`particleFilter` paths written under other names (TS-F10) | `docs/observability/timeseries.md` | the audit says since fixed | not re-checked |
| HMC trajectory recording (ST-4) | ml-concepts `OMAI_ENGINE_GAPS.md:690-717` | done | HMC only |
| Clutter EP with cavity, tilted moments, per-step evidence; `exactPosterior` with range and points (ST-4) | ml-concepts | not done | `clutter.ts` has the graph and the exact posterior only |
| LQG loop algorithm with estimate and state, constant-velocity model (DY-3) | ml-concepts | not done | grep for both names empty |
| `bocpdForecast`, predictive density on a grid (DY-4) | ml-concepts | not done | grep empty |
| DIC and pseudo-BMA+ (SP-5) | ml-concepts | done | `probprog/criticism.ts` |
| IMM filter, structural time series, parallel tempering, reversible jump | `docs/completeness/` | tempering done; the other three not done | the survey is stale on tempering |

## 3. Ideas no plan has (none mandatory)

1. **Where the trajectory broke.** Today a divergent draw is flagged at the state the chain kept. Record the failing
   point, its energy error and the direction. You could plot where the geometry fails, not where the chain was afterwards.
   Medium.
2. **Which factor the approximation fits worst.** At each EP update, keep the third and fourth tilted moments (or the
   KL to the projection) when the rule integrates numerically. You could say which likelihood term makes EP overconfident.
   This bears on the open `loopy-overconfidence` and `multimodal` entries in `ep-gaps.ts`. Medium.
3. **Influence of each observation on the evidence and the posterior**, from per-factor evidence and site parameters. You
   could name the data points that drive a result. Small for evidence, medium for posterior influence.
4. **One "how surprising was this observation" number** across Kalman, particle, BOCPD and HMM filters (the one-step
   predictive log density, per observation). All four compute it or its parts. You could compare which model was
   surprised, and when. Offered as an optional channel, same name where present. Small.
5. **Which sensor or output carried the update**: gain and log-likelihood split by observation dimension. Small.
6. **What a constraint costs**: QP multipliers over time in MPC are shadow prices of the actuator and state limits.
   Small.
7. **Cost counter across inference methods** (density, gradient and tilted-integral evaluations), so NUTS, VI, SMC and EP
   can be set on one axis. The catalogue plans this for MCMC kernels only. Medium.
8. **Running distance to a reference** while an approximate method runs (the existing `agree` table compares finished
   results). You could see when more steps stop helping. Medium.
9. **Branch and compare.** `session.fork` already branches a run; a small record that lays two branches side by side
   (same filter with another Q, same sampler with another step size) would turn it into an experiment tool. Small.

## 4. Top five

| # | What | What you could find out | Size |
| --- | --- | --- | --- |
| 1 | Linear Kalman filter and smoother internals as channels (predicted and filtered covariance, innovation, S, gain; RTS on the tape); add S and NIS to the nonlinear filters | when the filter trusts data or model, whether its stated uncertainty is honest (innovations against their expected spread), what smoothing changes | small |
| 2 | MCMC cost and trajectory: `numSteps` and `accepted` on the method tape, position names, then stop reason, max energy error and divergence location | cost per effective sample; whether step size or depth limits a run; where in parameter space sampling fails | small, then medium |
| 3 | Factor-level attribution in message passing: which factor was improper, skipped or damped, per-factor evidence, largest residual; cavity and tilted moments on request | why EP stalls or the evidence is undefined; which factor or data point dominates | small for names and evidence, medium for moments |
| 4 | "Is this approximation any good" on the tape: k-hat and largest weight (importance, VI), per-site ELBO terms, per-parameter gradient signal-to-noise | when to stop; which site the guide fails on; whether noise or the guide family is the limit | small to medium |
| 5 | Latent states during learning: Baum-Welch gamma and xi, Kalman EM parameters and smoothed states per iteration; forward-backward and Viterbi as stepped algorithms | how the hidden-state story forms and switches during EM; where a fit goes wrong | small for EM channels, medium for stepped recursions |

Close behind: MPC status, active constraints and multipliers (small), since a failed QP is invisible on the tape today.

## Limits of this read

- Not run: a channel could be written through a path I did not follow. The five headline claims were checked at the lines
  cited.
- Not read in depth: `docs/probprog/ep-status.md`, `methods-catalog` chapters for statistics, causal inference, signal and
  sequence models, `LIB.md`, `PLAN.md`.
- Tensor events refuse NaN (`docs/observability/channels.md` 7.1), so innovation channels for steps with missing
  observations need to be left out, as NIS already is.
