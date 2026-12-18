# Observability audit of the engine's methods

An audit of what each main method of the engine lets a viewer, a test or a person read off a run, and whether the same thing is
called the same name everywhere. It is not a review of correctness or structure (`docs/code-review/` did that; this audit cites
it where a finding overlaps and does not repeat it). Started 2026-12-15 with a pilot on `optim` and `linear`.

| file                                     | what it holds                                                                                                                                                                                                        |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [README.md](README.md)                   | this file: what an observable is, the checklist by kind of method, how an inventory is made and re-run, the id scheme                                                                                                |
| [channels.md](channels.md)               | typed, opt-in channels: the rules, how to add one and convert a model, the tables of the converted models by domain, what is converted and what is not, and the open decisions                                       |
| [optim-linear.md](optim-linear.md)       | the pilot: the inventory matrix of `lib/optim` and `lib/linear`, the ranked gaps (O-F01 to O-F14), the name-variant table, the conformance test (design and status), and what the pilot says about auditing the rest |
| [learn.md](learn.md)                     | the `learn` round: the ranked gaps (L-F01 to L-F10), the bugs (L-B1 to L-B6), the quantities tagged and the status of its conformance test                                                                           |
| [nn.md](nn.md)                           | the `nn` round: the ranked gaps (N-F01 to N-F13), the bugs (N-B1 to N-B4), the per-layer observables of a training loop, the `trainer` kind of the helper and the status of its conformance test                     |
| [dynamics.md](dynamics.md)               | the `dynamics` round: the ranked gaps (D-F01 to D-F12), the bugs (D-B1, D-B2), what "converged" and a failure mean in each sub-folder, the `simulation` kind of the helper and the status of its conformance test    |
| [cluster.md](cluster.md)                 | the `cluster` round: the ranked gaps (C-F01 to C-F07), the bugs (C-B1 to C-B3), the quantities tagged, the shared schemas that one tag serves and the status of its conformance test                                 |
| [decomposition.md](decomposition.md)     | the `decomposition` round: the ranked gaps (P-F01 to P-F08), the bugs (P-B1 to P-B3), the closed-form methods that skip R3, the quantities tagged and the status of its conformance test                             |
| [sampling.md](sampling.md)               | the `sampling` round: the gaps (SA-F01 to SA-F08), the bug (SA-B1), the judgements and the open questions                                                                                                            |
| [rl.md](rl.md)                           | the `rl` round: the gaps (RL-F01 to RL-F06), the bug (RL-B1), the judgements and the open questions                                                                                                                  |
| [agents.md](agents.md)                   | the `agents` round: the gaps (AG-F01 to AG-F07), the judgements and the open questions                                                                                                                               |
| [games.md](games.md)                     | the `games` round: the gaps (GA-F01 to GA-F04), the judgements and the open questions                                                                                                                                |
| [timeseries.md](timeseries.md)           | the `timeseries` round: the gaps (TS-F01 to TS-F10), the judgements and the open questions                                                                                                                           |
| [pgm.md](pgm.md)                         | the `pgm` round: the gaps (PG-F01 to PG-F06), the bugs (PG-B1, PG-B2), the judgements and the open questions                                                                                                         |
| [graph.md](graph.md)                     | the `graph` round: the gaps (GR-F01 to GR-F06), the bug (GR-B1), the judgements and the open questions                                                                                                               |
| [search.md](search.md)                   | the `search` round: the gaps (SR-F01 to SR-F07), the bug (SR-B1), the judgements and the open questions                                                                                                              |
| [stochastic.md](stochastic.md)           | the `stochastic` round: the gaps (ST-F01 to ST-F08), the judgements and the open questions                                                                                                                           |
| [message-passing.md](message-passing.md) | the `message-passing` round: the gaps (MP-F01 to MP-F05), the judgements and the open questions                                                                                                                      |
| [explain.md](explain.md)                 | the `explain` round: the gaps (EX-F01 to EX-F07), the judgements and the open questions                                                                                                                              |
| [covariance.md](covariance.md)           | the `covariance` round: the gaps (CV-F01 to CV-F07), the judgements and the open questions                                                                                                                           |
| [vision.md](vision.md)                   | the `vision` round: the gaps (VS-F01 to VS-F07), the judgements and the open questions                                                                                                                               |
| [text.md](text.md)                       | the `text` round: the gaps (TX-F01 to TX-F05), the judgements and the open questions                                                                                                                                 |
| [trees.md](trees.md)                     | the `trees` round: the gaps (TR-F01 to TR-F06), the judgements and the open questions                                                                                                                                |
| [fairness.md](fairness.md)               | the `fairness` round: the gaps (FA-F01 to FA-F06), the judgements and the open questions                                                                                                                             |
| [fields.md](fields.md)                   | the `fields` round: the gaps (FD-F01 to FD-F03)                                                                                                                                                                      |
| [sketches.md](sketches.md)               | the `sketches` round: the gaps (SK-F01, SK-F02)                                                                                                                                                                      |
| [tune.md](tune.md)                       | the `tune` round: the gaps (TU-F01 to TU-F05) and the open questions                                                                                                                                                 |
| [information.md](information.md)         | the `information` round: the gaps (IN-F01 to IN-F06) and the open question                                                                                                                                           |
| [logic.md](logic.md)                     | the `logic` round: the gaps (LG-F01 to LG-F07) and the open questions                                                                                                                                                |
| [kernel-methods.md](kernel-methods.md)   | the `kernel-methods` round: the gaps, the judgements and the open questions                                                                                                                                          |
| [svm.md](svm.md)                         | the `svm` round: the gaps, the judgements and the open questions                                                                                                                                                     |
| [gp.md](gp.md)                           | the `gp` round: the gaps, the judgements and the open questions                                                                                                                                                      |
| [ensembles.md](ensembles.md)             | the `ensembles` round: the gaps, the judgements and the open questions                                                                                                                                               |
| [gam.md](gam.md)                         | the `gam` round: the gaps, the judgements and the open questions                                                                                                                                                     |
| [mixture.md](mixture.md)                 | the `mixture` round: the gaps, the judgements and the open questions                                                                                                                                                 |
| [data.md](data.md)                       | the `data` round: the gap (DA-F01)                                                                                                                                                                                   |
| [graphics.md](graphics.md)               | the `graphics` round: the gaps (GR-F01 to GR-F04) and the open questions                                                                                                                                             |
| [numerics.md](numerics.md)               | the `numerics` round: the gaps (NU-F01 to NU-F07) and the open questions                                                                                                                                             |
| [worlds.md](worlds.md)                   | the `worlds` round: the gap (WO-F01) and one open question                                                                                                                                                           |
| [probprog.md](probprog.md)               | the `probprog` round, first half (engines and inference): the gaps (PP-F01 to PP-F07) and the open questions                                                                                                         |

## 1. What an observable is here

An observable is a quantity a reader can get from a run by a stable path, without reading the method's source. It is one of:
- a **scalar** (`metric` event; contract kind `scalar`): a number per step, with a description, and ideally a unit and a direction
  (`lower` or `higher` is better);
- a **tensor** (`tensor` event; kind `tensor`): an array per step with a role (`param`, `grad`, ...) and a shape;
- a **message** (`message` event): a small structured payload per step (a line search with its trial points, a pivot, a feature
  entering the active set);
- a **derived probe** (kind `derived`, cost `cheap` or `dear`): computed from the state only when somebody asks, which is where
  anything that costs more than the step itself belongs;
- the **run** and **end** events: the method's name and configuration, then the status, the step count and a numeric summary.

Two more things count, because a viewer reads them: an **exposition record** returned beside the result (`coefficientTable`,
`regularisationPath`, `crossValidationCurve`, ...), and a field of the **result** (`converged`, `iterations`, `status`). A
result-only field is recorded as such in the matrix: it is observable, but not on the tape, so a replay, a session viewer and a
comparison across runs cannot see it.

Four properties make an observable usable, and the audit checks each one:
1. **Present.** The method exposes it, or the checklist says it does not apply (`n/a`, with the reason).
2. **Same name.** One quantity has one path name and one meaning across methods. The audit counts the variants.
3. **Declared and emitted.** What the contract or schema declares appears on the tape, and nothing appears that is not declared.
4. **Free when unwatched.** With no subscriber nothing is computed; with a sparse subscription only what is wanted is computed
   (`ctx.wants` guards in contract methods; `derived` probes with `cost: 'dear'` for the rest).

## 2. The checklist by kind of method

The checklist is what a reader would want from each kind. An item is present, absent, differently named, or not applicable. Items
marked (D) are expensive and belong in a derived probe, not in a per-step metric. The canonical name column is a proposal that the
pilot's name-variant table (in optim-linear.md, section 5) supports. Nothing is renamed to it: the names stay as the methods have them, and
a metric that is one of the quantities of section 2.8 carries that as a tag (`quantity`), which a viewer or a test reads instead of the name.

### 2.1 Every method

| id  | item                                                                                               | canonical name              | notes                                                                             |
| --- | -------------------------------------------------------------------------------------------------- | --------------------------- | --------------------------------------------------------------------------------- |
| C1  | run identity and the resolved configuration, including the tolerances actually in force            | run event `config`          | the vector family records the tolerances in force; others only the options passed |
| C2  | the quantity being optimised, with a direction                                                     | `objective` (a quantity)    | the metric is tagged `objective`, whatever its name                               |
| C3  | progress counters: step index, plus epochs or evaluations when they differ                         | step index, `epoch`, `nfev` |                                                                                   |
| C4  | the stop-test value, per step, in the same units as its tolerance                                  | per kind (see 2.2)          |                                                                                   |
| C5  | the end: status from the closed vocabulary, the reason in words, steps, a numeric summary          | end event                   | the `reason` is optional (O-F01); tapes recorded before it have none              |
| C6  | what the tape holds on failure: the steps up to it, a status of `failed` or `diverged`, the reason | end event                   | invalid input throws before any run, by the failure convention                    |
| C7  | metadata: description on every path; unit and direction on scalars; role and shape on tensors      | contract / schema           |                                                                                   |
| C8  | cost: nothing computed with no subscriber; only the subscribed paths computed otherwise            | `ctx.wants`, `derived`      |                                                                                   |
| C9  | declared equals emitted                                                                            |                             | per run, on the root run id                                                       |
| C10 | a record or view a reader can draw, or a statement that `metricSeries` is enough                   | exposition record           |                                                                                   |
| C11 | the same seed gives the same tape, timings aside                                                   | seed, key                   | randomness comes from the run's key, never from a counter of the process          |
| C12 | the state at a past step is exact: sought from the checkpoints, it is the state a fresh run had    | `stateAt`, `seek`           | the generic codec carries the state, or the algorithm gives `serialise`           |
| C13 | a fork continues exactly on the same options, and draws anew on another seed when its steps draw   | `fork`, `resume`            | the steps draw from the step's key, not from a key kept when the method was made  |

The two words for a good end (C5) are kept apart: `converged` means a stop test fired, `completed` means the run reached its own end
(its end time, its step count, its last observation) or ran out of the caller's budget (dynamics.md, D-F02).

### 2.2 Solvers (an algorithm minimising or maximising a function)

| id  | item                                                                                                                                         | canonical name                                         | cost                                    |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ | --------------------------------------- |
| S1  | objective value                                                                                                                              | quantity `objective`                                   | cheap                                   |
| S2  | size of the gradient, or the nearest stationarity measure (projected gradient, KKT residual, duality gap); the norm named in the description | `gradNorm` (inf-norm), `kkt`, `gap`                    | cheap if the gradient is held, else (D) |
| S3  | accepted step length (or trust radius, mesh, temperature, named for what it is)                                                              | quantity `step`, and a second name for the other thing | cheap                                   |
| S4  | line-search evaluations and trial points                                                                                                     | `lineSearch` message                                   | cheap                                   |
| S5  | evaluation counts: function, gradient, Hessian                                                                                               | quantity `evaluations` (`nfev`), `ngev`, `nhev`        | cheap                                   |
| S6  | change between iterates                                                                                                                      | quantity `change`                                      | cheap                                   |
| S7  | the iterate and, where held, the gradient                                                                                                    | tensors `x` (role `param`), `grad` (role `grad`)       | cheap, large                            |
| S8  | constraint violation, feasibility, the working or active set                                                                                 | `violation`, `active`, `workingSet`                    | cheap                                   |
| S9  | method state a reader needs: curvature pairs, trust ratio, penalty weight, population spread                                                 | per method                                             | cheap                                   |
| S10 | the stop test: which criterion fired, the value against its tolerance                                                                        | end reason                                             | cheap                                   |

### 2.3 Estimators (a fitted model)

| id  | item                                                                                                      | canonical name              | cost                     |
| --- | --------------------------------------------------------------------------------------------------------- | --------------------------- | ------------------------ |
| E1  | the inner solver's tape (S1 to S10) under a stable prefix                                                 | `solver/<name>`             | cheap                    |
| E2  | fit quality: deviance, log-likelihood or R squared, and the information criteria where the model has them | `fit/deviance`, ...         | cheap from the fit       |
| E3  | residuals, leverage, influence                                                                            | `model/residuals` and so on | (D)                      |
| E4  | effective degrees of freedom                                                                              | `fit/dof`                   | cheap or (D)             |
| E5  | the regularisation applied: penalty, its value as chosen, the path index                                  | `fit/penalty`               | cheap                    |
| E6  | data shapes: rows, columns, rank, condition number                                                        | `fit/shape`                 | cheap, (D) for condition |
| E7  | the parameter path: the coefficient tensor per iteration                                                  | `solver/coefficients`       | cheap, large             |
| E8  | which solver was chosen and why                                                                           | run config or a message     | cheap                    |
| E9  | the coefficient table (estimate, standard error, interval)                                                | `coefficientTable` record   |                          |

### 2.4 Path algorithms (a regularisation path, a cross-validation sweep)

| id  | item                                                         | notes                                                   |
| --- | ------------------------------------------------------------ | ------------------------------------------------------- |
| P1  | the grid of penalties                                        | a tensor or the run config                              |
| P2  | the active set per step                                      | scalar `active` and the set itself                      |
| P3  | entering and leaving events                                  | `event` message                                         |
| P4  | coefficients, deviance and degrees of freedom per grid point | tensor plus scalars, or the `regularisationPath` record |
| P5  | the cross-validation curve and the chosen point              | `crossValidationCurve` record                           |

### 2.5 Online and streaming methods

| id  | item                                                                                                | notes             |
| --- | --------------------------------------------------------------------------------------------------- | ----------------- |
| O1  | running loss, regret or mistakes                                                                    | scalar per sample |
| O2  | the per-sample update: prediction, error, step taken                                                | scalars           |
| O3  | the learner's state when small: weights, posterior mean and covariance                              | tensors           |
| O4  | the size of the default tape: a default policy that records every sample is a cost on a long stream | policy            |

### 2.6 Bayesian methods

| id  | item                                                        | canonical name                      |
| --- | ----------------------------------------------------------- | ----------------------------------- |
| B1  | log evidence (or the bound), per step                       | quantity `evidence` (`logEvidence`) |
| B2  | posterior mean and covariance (or the moments kept)         | tensors `mean`, `covariance`        |
| B3  | predictive mean and spread where there is a prediction step | `predictiveStd`                     |
| B4  | hyperparameters being learned (precisions, noise)           | scalars                             |

### 2.7 Failure

| id  | item                                                                                                                                                                                                                                                            |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| F1  | non-convergence ends with a status from the closed vocabulary and a reason                                                                                                                                                                                      |
| F2  | a non-finite objective ends `diverged` at once, with the last finite state still on the tape                                                                                                                                                                    |
| F3  | a singular or rank-deficient problem is visible (a rank, a condition number, a message), not silent                                                                                                                                                             |
| F4  | an unbounded or infeasible program says which                                                                                                                                                                                                                   |
| F5  | invalid input throws `OmaiError('value')` before the run (the failure convention), so there is no tape; the audit checks only that the throw is not swallowed                                                                                                   |
| F6  | an estimator fits at its default hyperparameters, and its session runs from the initial state with every path subscribed (found in cluster and decomposition: a default of `null` where the space has no null, a kind probe that inverts the empty first state) |

### 2.8 Quantities of a scalar metric

A scalar metric may carry one `quantity`, from the closed set below: an optional tag on its declaration (the `quantity` field of a
metric channel in a native schema, `scalar({ quantity })` in a contract). The metric keeps its name and its values; the tag is written
into the `run` event with the rest of the schema, so a tape carries it, and a tape recorded before it has none.
`metricsOfQuantity(schema | run event | run, quantity)` (`omai-engine/trace`) returns the names that carry a quantity, in declaration
order, so a viewer or a test asks for "the objective of this run" without knowing whether the method calls it `loss`, `objective`,
`cost` or `deviance`. An empty answer means the method does not tag it, or the tape is old: the reader falls back to the names it knows.

| quantity       | what the metric is                                                                                                                       | names tagged, for example                                                                                         |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `objective`    | the value of what the method minimises or maximises at its iterate: a loss, a penalised likelihood, a deviance, a cost                   | `loss`, `objective`, `cost`, `primal`, `deviance`, `incumbent`, `criterion`, `solver/objective`, `ls/phi`         |
| `stationarity` | how far the iterate is from a stationary point by the method's first-order stop test; not a constraint violation or a duality gap        | `gradNorm`, `gradient`, `projectedGradNorm`, `projectedGradient`, `kkt`, `optimality`, `violation` (SMO, dual CD) |
| `step`         | the size of the step the method takes: the length of the accepted step, or what the method calls its step size                           | `step`, `alpha`, `stepSize`, `solver/step`                                                                        |
| `change`       | how much the iterate, or the objective, changed since the previous step, as the stop test of a fixed-point or coordinate method reads it | `change`, `maxUpdate`, `maxChange`, `update`                                                                      |
| `evaluations`  | how many evaluations of the objective (or of its gradient) the run has used so far                                                       | `nfev`, `evaluations`                                                                                             |
| `evidence`     | the log evidence (the log marginal likelihood, or a bound on it) of the model given the data seen                                        | `logEvidence`, `evidence/logEvidence`, `blr/log-evidence`                                                         |
| `gap`          | a certificate of how far the iterate is from optimal or from equilibrium, zero at a solution                                             | `gap`, `eg/gap`, `nashConv`, `exploitability`                                                                     |
| `residual`     | how far the iterate is from solving the equations of the method: F(x) = 0, A x = b, A v = λ v, a boundary condition                      | `system/residual`, `residualNorm`, `shoot/miss`, `shot/miss`, `kepler/residual`, `poisson/residual`               |
| `invariant`    | what the system should conserve (an energy, a momentum, a total mass), or its drift from the start value                                 | `bodies/energyDrift`, `mass/jacobi`, `pde/mass`, `lattice/mass`                                                   |
| `progress`     | how far the run is along its own axis: simulated time, or the fold, round, stage or draw of a study, or the count worked through         | `pde/t`, `t`, `cv/fold`, `schedule/round`, `attack/step`, `stage`                                                 |

The rules for a tag:
- It is given only where the metric is exactly the quantity. Close is not enough: a smooth part of the objective (`smoothLoss`), the
  best value so far (`best`), the mean over a population, a bound on the objective (`dual`, `bound`), a constraint violation
  (`violation` of a penalty method, `maxcv`), a residual of a splitting method (`primalResidual`), a trust radius or a mesh
  that a method reports beside its own `step`, a learning rate (`lr`), the loss of one round of an online learner and its cumulative sum, and a count of anything but evaluations
  (`trials`, `innerSteps`) have no quantity, `progress` apart where the count is the run's own axis. The feasibility measures differ
  from method to method, so they have none. A `gap` is zero at a solution and bounds the distance to it; its scale is the method's
  (absolute or relative), and the description says which.
- A metric has at most one. A schema may have more than one name for a quantity when each is exactly it (a least-squares `cost`
  and the `loss` with the same value, `gradNorm` and `projectedGradNorm`, `step` and `alpha`). The names come in declaration order:
  in the vector family the shared ones (`loss`, `gradNorm`, `step`, `nfev`) first and the method's own after; for a model on the solver
  slot the model's own metrics first and the slot's `gradNorm` and `step` after. A reader that wants one name takes the first, and
  one that wants the stop test of a bounded method looks at the last `stationarity` name.
- `stationarity` is a family of measures, not one norm, and the description of the metric says which. `gradNorm` is the infinity norm in
  the vector family (`vectorSchema`) and the Euclidean norm on the solver slot (`slotAlgorithm`), in `loggedSolver` and in `minimizer`;
  the `gradient` of the likelihood models is the largest entry (infinity norm); the projected measures are infinity norms of the
  projected gradient; `kkt` and `optimality` are the largest violation of the optimality conditions; the `gradNorm` of a minibatch trainer
  (`fitAlgorithm`, the critic, the neural process, truncated BPTT) is the Euclidean norm of the minibatch gradient before clipping, so it is
  stochastic and noisier than a full-batch norm. Comparing two methods by
  `stationarity` compares their stop tests, not their norms.
- The tag does not give a direction. Rule R2 requires one on every `objective`, `stationarity`, `gap` and `residual` metric.

### 2.9 Neural trainers (a loop that fits the weights of a network by minibatches)

The kind `trainer` (section 5.2). It adds to 2.1 what a viewer of a training run wants beyond the loss; the first three are the ones the conformance test checks (R3 wants the loss and the gradient norm).

| id  | item                                                                                                      | canonical name                                                                        | cost                              |
| --- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | --------------------------------- |
| T1  | the loss of each minibatch step                                                                           | quantity `objective` (`loss`)                                                         | none                              |
| T2  | the mean loss of an epoch, and the validation loss at a fixed cadence                                     | `epochLoss`, `valLoss` (no quantity: a mean, a held-out loss)                         | an evaluation pass for the second |
| T3  | the global gradient norm before any clipping, and whether the step was clipped                            | quantity `stationarity` (`gradNorm`); `clipped`                                       | the norm is computed anyway       |
| T4  | the gradient norm of each layer or parameter                                                              | `gradNorm/<path>`                                                                     | one norm a parameter a step       |
| T5  | the weight norm of each layer, the update norm and their ratio                                            | `paramNorm/<path>`, `updateNorm/<path>`, `updateRatio/<path>`                         | one more norm a parameter a step  |
| T6  | the activations at each tapped point, with their mean, spread and the dead fraction                       | tensor `activations.<path>` (the summary has mean, std, zeros); `deadFraction/<path>` | a hook in the module; one summary |
| T7  | the learning rate in force and its scale from a schedule or a plateau rule                                | `lr`, `lrScale`                                                                       | none                              |
| T8  | every step and every per-layer series carries the same step label, and no path has two events at one step | the step of the event                                                                 | none                              |
| T9  | the end: a status and a reason ("epochs done", the early-stopping message, "diverged")                    | the end event                                                                         | none                              |

Status in nn (nn.md): T1, T2, T4 and T7 exist in `fitAlgorithm` (T4 one step off, T7 absent without a schedule: N-F01, N-F05); T3 lacks the clipped flag (N-F07); T5 lacks the update and the ratio (N-F07);
T6 exists in four files of attention and Mamba and in no other layer (N-F06); T8 fails (N-F01); T9 holds for divergence and fails for completion and for a stop by callback (N-F02, N-F03).
The learn trainer base (7 estimators) inherits all of it from `fitAlgorithm`.

### 2.10 Simulations (a system run forward to a time or a step count)

The kind `simulation` (section 5.2): an integrator, a time-stepping PDE solver, an automaton, an agent model, a control loop, a flow of bodies or oscillators. It has no objective and no stop test (R3 does not apply); what a viewer wants is the state, how well the scheme did, what the
system conserved, the events, and an end that says which of the four things happened.

| id  | item                                                                                                                                                                                               | canonical name                                                 | cost                            |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | ------------------------------- |
| M1  | the time (or the step count) and the state at each step                                                                                                                                            | a metric for the time, a tensor of role `state` with its shape | cheap; the state can be large   |
| M2  | the step size and, for an adaptive integrator, the local error estimate, the order and whether the step was rejected                                                                               | quantity `step` (`h`), `error`, `order`, `rejected`            | cheap                           |
| M3  | the evaluations of the right-hand side so far                                                                                                                                                      | quantity `evaluations` (`nfev`)                                | cheap                           |
| M4  | what the system conserves, and its drift from the start value (energy, momentum, mass, the Jacobi constant)                                                                                        | quantity `invariant`                                           | one evaluation of the invariant |
| M5  | what the system does that a reader waits for (a collision, a capture, an extinction, a settled board), each as an event with a description and a payload; a run that has reached such a state ends | a message path, and the end                                    | none                            |
| M6  | how close the scheme is to instability, where a number exists (a Courant or diffusion number, the step ratio)                                                                                      | per method                                                     | cheap                           |
| M7  | the end: `completed` when the end time or the step count was reached, `stopped` on a terminal event, `converged` only where a test fired, `diverged` when the state is not finite, with the reason | the end event                                                  | none                            |
| M8  | a failure fixture: a field or a start state that makes the state non-finite ends `diverged` at once, with the last finite state on the tape                                                        | the end event (F2)                                             | none                            |

Status in dynamics (dynamics.md): M1 exists for every method but the generic integrator (D-F04); M2 and M3 only in `solveIvp`; M4 in the celestial runs, the lattices and the conservation laws, tagged `invariant`; M5 in five methods, none of which ends the run (D-F06); M6 nowhere;
At the audit M7 failed for 18 runs that ended `converged` having tested nothing and for 11 with no reason (D-F02, D-F03), and M8 for 12 of the 19 fixtures (D-F01); all three are fixed since.

## 3. How an inventory is made

An inventory has two parts that must agree: what a method **declares** (its `schema` or its contract) and what it **emits** when
run. The pilot made both by script, then compared them.
1. **Enumerate** the methods by reading the source (static scan): every exported function returning an `Algorithm`, every
   estimator built with `iterative<...>(`, `defineEstimator` or `defineExplainedEstimator`, and the results-only wrappers. There
   is no registry of methods (see optim-linear.md, section 7.1), so the case table is written by hand, one row per method with a
   small dataset; `@index algorithm` and `@index estimator` tags give the completeness check.
2. **Run** each algorithm with a harness: all channels recorded (a policy with every metric, tensor and message, summary detail,
   no checkpoints), a recorder as tracer, a few dozen steps at most. The harness restricts events to the root run id (child runs
   of penalty and global methods are counted apart), counts events per channel, reads the declared channels from the schema, and
   compares: declared and never seen, seen and never declared, schema validation problems, status, steps, the end summary keys, the
   run event's configuration and channels. It also runs the algorithm once with no tracer and counts calls to `observe`.
3. **Run** each estimator through its own surface: `est.method(data)` for the contract (every path, its kind, cost, description,
   unit, direction, shape), the default `fit` tape, `est.session(data, { logs: 'all', mode: 'eager' })` for the full tape (declared
   paths against paths seen, cheap probes called, tape size, time with logs `off` and `all`), and the result's `params` and
   `exposition`. Plain estimators (`fit` only) run with a tracer and the all-channels policy to see whether anything is emitted.
4. **Classify** each metric name into a canonical class (objective, stationarity or stop-test value, step, change, evaluations)
   by a table in the generator, and count the names per class. The N/A judgements are sets in the generator (derivative-free
   methods have no gradient; matching has no objective) and are listed with the matrix.
5. **Probe** failure with a few inputs (non-finite objective, tiny iteration budget, zero-gradient start, infeasible and unbounded
   programs, duplicate columns, non-finite data, separable logistic data), and time the cost of logging with and without a
   subscription.

Re-running (all read-only; one process at a time; the scripts live in the session scratch folder, not in the repository, see
optim-linear.md sections 8 and 9 for what to move into the repository):

```
cd /Users/nialltwomey/workspace/whitebox-js && nice -n 15 mise exec -- pnpm exec tsx --conditions=source <script.ts>
```

with `p2-optim.ts` (99 optim algorithm cases), `p3-linear.ts` (28 linear algorithm cases), `p4-estimators.ts` (31 iterative and 17
plain estimator cases), `p5-failure.ts` (failure inputs), `p6-cost.ts` (logging cost), `p7-paths.ts` (path functions), `p8-config.ts`
(what the run event records), `p9-reason.ts` (the reason fields of `linearModel`) and `p10-session-end.ts` (the end event of a contract method in a session);
the harness is `harness.ts`, which most of them import. The case scripts write their raw output as JSON beside them
(`out-optim.json`, `out-linear-alg.json`, `out-linear-est.json`, `out-failure.json`, `out-cost.json`), and `gen-matrix.mjs` (plain
Node, no build) turns the three `out-*.json` inventory files into the matrix rows and counts of the document. Each script runs in
a few seconds.

## 4. The id scheme

Findings are numbered `O-F01`, `O-F02`, ... in one running sequence across the audit, ranked within the document that first
reports them (the pilot owns `O-F01` to `O-F14`). A later document continues the numbers; an id is never reused or renumbered, and a
finding that turns out wrong is marked withdrawn in place. Each finding states: where (file and line, or the script output),
what is missing, its value (high, medium or low: how much a reader or a test gains), its cost (the size of the change: S is under
an hour for one method, M a day for a family, L several days or a change in the core), and the proposed fix. Evidence is either
a line of source, a number from a script run, or the word "suspected".

Checklist items have their own ids (C1 to C10, S1 to S10, E1 to E9, P1 to P5, O1 to O4, B1 to B4, F1 to F5, T1 to T9, M1 to M8) so that a finding can
cite the item it fails.

## 5. The conformance test

The mechanical items of the checklist are a test, so that a new method cannot add a gap and a gap that has been fixed stays
fixed. The check is a helper in the core, `checkObservables`, in the style of `checkPrimitive`: it reads no file and knows no
domain. Each domain has a table of cases, one row per method, and a test file that runs the table through the helper.

| piece                                                                                       | where                                                                                   |
| ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| the helper, the case builders, the rules table `observableRules`, the completeness function | `packages/engine/src/lib/trace/observables.ts` (tests: `observables.test.ts` beside it) |
| the suite of a domain: a test per case, the completeness test, the exemption modes          | `packages/engine/src/testing/observables.ts` (Node only, not published)                 |
| the case table of a domain                                                                  | `testing/observables-<domain>-cases.ts`                                                 |
| the exemptions of a domain (generated)                                                      | `testing/observables-<domain>-exemptions.ts`                                            |
| the test of a domain                                                                        | `lib/<domain>/observables.test.ts`                                                      |

Done: `optim` (100 cases), `linear` (79), `learn` (133), `nn` (29), `dynamics` (65), `cluster` (29) and `decomposition` (30). The rest of the library is the next rounds (section 5.6).

### 5.1 Running it

One worker, niced, one file at a time (the whole file runs in about one to two seconds):

```
cd /Users/nialltwomey/workspace/whitebox-js
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/optim/observables.test.ts
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/linear/observables.test.ts
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/trace/observables.test.ts
```

The third is the helper's own test: a small synthetic algorithm that fails each rule once, and one that passes. A test of a case
has four parts; its failure names which: `unexpected` (a problem that is not exempt, each a string that begins with its rule key),
`now passes (remove the exemption)`, `metadata gained (raise the floor)` and `no floor`.

### 5.2 The rules, and the table of what does not apply

The table is `observableRules` in the helper (the test of the helper checks that every rule has a cell for every kind, and a
reason for every cell that does not apply). This copy was printed from it. A kind is chosen by the builder of the case:
`solverCase`, `onlineCase`, `bayesianCase`, `trainerCase` (a neural trainer, section 2.9), `simulationCase` (a system run forward, section 2.10), `estimatorCase` (with `kind:` for an estimator of the online, Bayesian or trainer kind),
`pathCase`; `methodCase` and `contractCase` run an algorithm that logs by a contract and has no schema of its own as a session of
a method. Required means every case of the kind is checked; optional means it is checked when the case has what the rule needs
(a failure fixture, a contract, an estimator) and nothing is wrong when it has not.

| rule | what it checks                                                                                                                                                                                | checklist          | solver   | estimator | path     | online   | bayesian | trainer  | simulation |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------ | -------- | --------- | -------- | -------- | -------- | -------- | ---------- |
| R1   | declared equals emitted, on the root run. Parts: `R1.never-emitted`, `R1.undeclared`, `R1.schema`.                                                                                            | C9                 | required | required  | optional | required | required | required | required   |
| R2   | metadata: every path described, a direction on objective and stop-value scalars, a shape on tensors, and the rest a ratchet. Parts: `R2.description`, `R2.direction`, `R2.shape`, `R2.floor`. | C7                 | required | required  | optional | required | required | required | required   |
| R3   | the method declares a metric of quantity objective and one of stationarity, gap, residual or change (a trainer: its gradient norm). Parts: `R3.objective`, `R3.stop`.                         | S1, S2, S6, T1, T3 | required | required  | n/a (1)  | n/a (2)  | required | required | n/a (6)    |
| R4   | the root run ends with a status of the vocabulary and, unless it converged, a reason. Parts: `R4.end`, `R4.status`, `R4.reason`.                                                              | C5, C6, S10, F1    | required | required  | required | required | required | required | required   |
| R5   | with no tracer, observe is never called.                                                                                                                                                      | C8                 | required | required  | n/a (3)  | required | required | required | required   |
| R6   | with one path subscribed, no dear derived path is computed.                                                                                                                                   | C8                 | optional | optional  | optional | optional | optional | optional | optional   |
| R7   | a budget of two steps ends with a status of the vocabulary and a reason; a failure fixture ends diverged or failed with a reason. Parts: `R7.budget`, `R7.failure`.                           | F1, F2             | required | required  | optional | required | required | required | required   |
| R8   | an estimator has a method, every derived and frame path of its contract is described, every cheap probe answers. Parts: `R8.method`, `R8.described`, `R8.probe`.                              | E1, C7             | n/a (4)  | required  | n/a (5)  | optional | optional | optional | optional   |
| R9   | completeness: every indexed algorithm and estimator of the domain has a case or a reason; every case names a real export. Parts: `R9.index`, `R9.export`, `R9.case`.                          | all                | required | required  | required | required | required | required | required   |
| R10  | no path has two events at one step in one run, and the series recorded once per step (per-layer beside global) share their step labels. Parts: `R10.duplicate`, `R10.labels`.                 | C3                 | required | required  | optional | required | required | required | required   |
| R11  | the same seed gives the same tape: a second run of the case records the same events, timings aside.                                                                                           | C11                | required | required  | required | required | required | required | required   |
| R12  | seek is exact: the state a session gives for a past step is the state of a fresh session advanced to it.                                                                                      | C12                | required | required  | n/a (7)  | required | required | required | required   |
| R13  | a fork with the same options continues exactly: it reaches the same step, status and state as the run.                                                                                        | C13                | required | required  | n/a (7)  | required | required | required | required   |
| R14  | a fork on another seed draws anew: for a case whose steps draw random numbers (`randomSteps`), it leaves the run.                                                                             | C13                | optional | optional  | n/a (7)  | optional | optional | optional | optional   |
1. R3, kind path: a path function returns a grid of fits; the solver under each fit is a case of its own
2. R3, kind online: an online learner has no iterate to be stationary at: its loss, regret and mistakes are per round (checklist O1)
3. R5, kind path: a path function has no observe of its own; the algorithms it runs are cases of their own
4. R8, kind solver: an algorithm is run directly; only an estimator has a method and a contract of its own
5. R8, kind path: a path function has no method or contract
6. R3, kind simulation: a simulation runs a system forward to a time or a step count: it has no objective and no stop test (what it conserves or measures is a state quantity, not an objective)
7. R12 to R14, kind path: a path function returns its grid of fits at once: there is no session to seek or fork

The kind `trainer` (a neural network fitted by minibatches: `fitAlgorithm`, the critic, the neural process, truncated BPTT, the games; section 2.9) reads R3 differently: the stop value it needs is a metric of
quantity `stationarity`, its global gradient norm, and a `change` does not satisfy it. R6 and R8 are optional for it.

The kind `simulation` (an integrator, a time-stepping PDE solver, an automaton, a control loop; section 2.10) has no R3. The rest apply, and R7.failure matters most: a run whose state has become non-finite must end `diverged` or `failed`, and a simulation
that ends `completed` with NaN on its tape fails it. R6 and R8 are optional for it.

R11 to R14 hold a run to what a session promises (design decision D8 of the December 2026 review). R11 runs the case a second
time on seed 0 and compares the tapes event by event, timing messages left out. R12 to R14 run the case for at most 8 steps
and look at the middle step k. A method or an estimator with a session is run as a session that keeps its past (one whose
state the generic codec cannot carry keeps none and replays instead): R12 compares `stateAt(k)` with a fresh session advanced
to k, R13 a `fork(k)` advanced to the end with the run, and R14 a `fork(k, { seed: 1 })` with the run. An algorithm on its own
is run with a checkpoint at every step: R12 compares `seek` at k with a fresh run stopped at k, R13 a `resume` from the
checkpoint at k on seed 0 with the run, R14 one on seed 1. States are compared as the JSON of their codec, keys sorted.
R14 applies only to a case marked `randomSteps: true`. The mark says that the steps draw random numbers (minibatches,
proposals, exploration, noise), not only the start: a k-means whose seeding is its only draw has no mark, and a fork on another
seed rightly continues as the run did. The marks were set from a probe that forks every case on seed 1: the cases whose
continuation changed are marked, and so are the known failures of D1 below. A case whose steps draw but whose short run
ends the same either way (a maze whose last steps are forced) has no mark. Over the 51 domains the four rules take about
11 seconds of the suite's 25 in one process (1869 cases).

R0 is not a rule of the checklist: it reports that the case itself did not run (building it or running it threw), so a broken
table row cannot pass by saying nothing.

Two judgements are kept apart. A **skip** on a case is a permanent judgement that a rule, or a part of it, does not apply to that
method, with the reason in words (`skip: { 'R3.stop': 'derivative-free: it has no gradient' }`): the stop test of Nelder-Mead,
the objective of a matching. An **exemption** is a gap that exists today and is to be fixed; it is generated, and the test
fails when it is fixed (section 5.5). A skip is read by a person and stays; an exemption only shrinks.

What is not done of the rules: R6 checks that with one scalar path subscribed no dear derived path is computed by the session;
the second half of the sketch (count the `ctx.log` evaluations that nobody subscribed) is left, because a count of calls cannot
tell a cheap argument from a dear one, and the session already computes derived paths only when they are subscribed or probed.
R6 does not fail on anything today. R2 checks units only as part of the ratchet (no method declares any unit yet, so a rule would
exempt every case).

### 5.3 The id scheme of the test

A case is named by the export it exercises: `bfgsAlgorithm`, `expectileRegressor`. A second configuration or mode of the same
export adds `:variant` (`linearModel:ridge`, `loggedSolver:lbfgs`, `expertsAlgorithm:hedge`); `exportOf(id)` is the text before
the first colon, and the completeness check reads it. A problem begins with the key of the rule and part that found it:
`R1.never-emitted: metric gradNorm is declared and never emitted`. Exemptions and skips use the rule (`R3`, all its parts) or the
key of one part (`R3.stop`). The keys:

| key                                                      | a problem of                                                                                                                                            |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `R0.case`                                                | the case did not run                                                                                                                                    |
| `R1.never-emitted`, `R1.undeclared`, `R1.schema`         | declared and not emitted; emitted and not declared; a tape that differs from the schema, or none                                                        |
| `R2.description`, `R2.direction`, `R2.shape`, `R2.floor` | a path without a description; an objective or stationarity scalar without a direction; a tensor without a shape; a fall below the metadata the case had |
| `R3.objective`, `R3.stop`                                | no metric of quantity objective (or evidence, for a Bayesian method); none of stationarity, gap, residual or change                                     |
| `R4.end`, `R4.status`, `R4.reason`                       | no end event; a status outside the vocabulary; no reason on a run that did not converge                                                                 |
| `R5`, `R6`                                               | observe called with no tracer; a dear derived path computed unasked                                                                                     |
| `R7.budget`, `R7.failure`                                | a budget of two steps that ends without a status and a reason; a failure fixture that does not end diverged or failed with a reason                     |
| `R8.method`, `R8.described`, `R8.probe`                  | an estimator with no method or session and no reason; an undescribed derived or frame path; a cheap probe that throws or answers nothing                |
| `R9.index`, `R9.export`, `R9.case`                       | an indexed method with no case or reason; a case or reason naming no export; a reason that is empty                                                     |
| `R10.duplicate`, `R10.labels`                            | a metric or tensor with two events at one step; a series with as many events as the objective whose steps are the objective's moved by a constant       |
| `R11`, `R12`, `R13`, `R14`                               | two runs on one seed that differ; a sought state unlike a fresh one; a fork on the same options that leaves the run; one on another seed that does not  |

The findings keep their ids (`O-F01` and on, section 4); the generated reason of an exemption names the finding it belongs to.

### 5.4 Adding a case

1. Add a row to the domain's `testing/observables-<domain>-cases.ts` with the builder of its kind. The problem is small (a run of a few
   milliseconds, at most about a hundred steps) and its data come from the tensor library (`arange`, `sin`, `stack`, `where`),
   never a hand-built array; a literal start point such as `tensor([3, -3])` is fine. Choose data on which the fit takes at least one
   step: a fit that starts at its optimum ends at step 0 and the events of its iterations are never emitted. A knob that adds paths (a penalty, an identity term) needs two rows,
   one with it off and one with it on, or its paths show as never emitted. A path emitted only when something happens (a collision, a capture, an extinction) needs a row that makes it happen (a start state that forces it); the
   other rows skip `R1.never-emitted` with the name of that row, and where no affordable row reaches the event the exemption stays. Give it a failure fixture
   (`failure: failureFixture(() => ...)`) where the method has a natural one: an objective that is NaN, an infeasible program,
   a step size that blows up. A fixture whose step throws is read from the `failed` tape the runner leaves (the runner ends a tape that stops short, section 6); a main row that throws is still `R0.case`. A method that logs by a contract and has no schema (a line search) goes through `contractCase`.
2. Run the test (section 5.1). A row that fails a rule is a real gap or a wrong row: fix the method or the row. If the gap is
   to stay for now, the owner agrees to it, and the exemptions are rewritten (section 5.5); the diff of the generated file
   must add only that case.
3. A case with no floor in the exemptions file is reported; `OMAI_OBSERVABLES=shrink` writes the floor of every case
   (it never adds an exemption).
4. A method that is indexed (`@index algorithm` or `@index estimator`) and cannot be run as a case (a function that returns a
   result and takes no tracer) goes into `notCovered` with a reason, and the reason says which case covers its work.
5. `make agent-index` last, as always after an edit to indexed source; the completeness test reads
   `packages/engine/index/index.json`.

### 5.5 How the exemptions work

The exemptions file is generated, grouped by rule and part with the case ids as a list, plus a floor per case: the number of
directions, units, shapes and payloads (a metric channel's description or an event field's payload) the case declares today. The
test fails when a case that is exempt now passes (remove the exemption), when a case fails a rule it is not exempt from, and
when the metadata of a case falls below its floor or rises above it (raise the floor, so the next fall is caught). Two modes,
set by an environment variable, write the file; they run the cases once and then check against what they wrote.

```
# the first time in a domain, or to rebuild the list from today's gaps (refuses while a case does not run)
nice -n 15 env OMAI_TEST_WORKERS=1 OMAI_OBSERVABLES=day-one mise exec -- pnpm exec vitest run packages/engine/src/lib/<domain>/observables.test.ts

# after a fix: drop what now passes and raise the floors (it never adds an exemption)
nice -n 15 env OMAI_TEST_WORKERS=1 OMAI_OBSERVABLES=shrink mise exec -- pnpm exec vitest run packages/engine/src/lib/<domain>/observables.test.ts
```

An exemption may name a base instead of its cases: `bases: [{ rule, base, why }]` covers every case of the table built on that
base (`base: 'observableTrainer'` on the case), when one cause in the base explains them all. `day-one` writes a base entry when
two or more cases of one base fail a rule, and `shrink` keeps it while one of them still fails; a test of the suite fails when
none does. The trainer cases of learn and gam are exempt this way from `R2.description`, `R2.direction` and `R2.shape` (the
base's `train/*` and `layer/*` paths) and from R14.

The exemptions whose reason begins "D1" are known failures of randomness that has more than one owner; stage 2 of the review
(D1, one owner of randomness) removes them, and the list is theirs to empty:
- R11 and R12, D1 (F8), a module built without a key takes its weights from the process-wide counter: fields
  `fitNerfAlgorithm`, `fitNerf` (R11 only); learn `domainAdaptationAlgorithm`, `dpSgdAlgorithm`, `gradientLeakageAlgorithm` (also
  R13); stochastic `diffusionTrainer`, `flowMatchingTrainer`, `consistencyTrainer`, `progressiveDistillation`, and
  `trainFlowMatching` and `distilProgressive` (R11 only).
- R14, D1 (F1), fitAlgorithm takes its minibatch order and dropout from the key the estimator was made with: the base
  `observableTrainer` in learn, gam and anomaly (20 cases), and anomaly `deepSvdd` and learn `progressiveKan`.
- R14, D1 (F2), steps drawing from a key closed over when the method was made: learn `metricEncoder`, `fewShotNetwork`,
  `dualEncoder`, `semiSupervisedClassifier`, `graphClassifier`, `graphRegressor`, `graphAutoencoder`,
  `variationalGraphAutoencoder`, `stabilitySelection`; timeseries `particleFilter`.

A tag or a description added in a shared base (the iterative base) changes the exemptions of every domain on that base, so run `shrink` for each. The file is written in the form biome prints, so the diff of a regeneration is the change and nothing else. Read the diff of
`shrink` before committing it: the lines that went are the gaps that were fixed.

### 5.6 What the next domain's round does

1. List what the domain indexes: `indexedMethods('<domain>')` in `src/testing/observables.ts`, or `packages/engine/index/<domain>.md`.
   There is no registry of methods in the library; the table is written by hand.
2. Write `testing/observables-<domain>-cases.ts`: `cases` (one row per method, section 5.4) and `notCovered` (indexed names with no row,
   each with its reason). Write `testing/observables-<domain>-exemptions.ts` as `{ rules: [], floors: [] }` and
   `lib/<domain>/observables.test.ts` as the three lines that call `observableSuite({ domain, exports, cases, notCovered, exemptions,
   exemptionsFile })` (copy the one in `lib/optim`).
3. Run the engine's tsc (`nice -n 15 mise exec -- pnpm --dir packages/engine exec tsc -p tsconfig.json --noEmit`, about 5 s) and fix
   the argument types of the rows; do not cast to `any`.
4. Run the test with `OMAI_OBSERVABLES=day-one`. A row that throws is reported as `R0.case` and nothing is written until it runs.
5. Read the exemption groups. A group that is a judgement about the method (derivative-free methods have no gradient; a matching
   has no objective) becomes a `skip` with its reason in the row; run `shrink` to drop it from the file. The rest stays: those are
   the gaps of the domain, and they go to the ranked list of the domain's audit document.
6. Run the test strictly (no variable), time it at one worker (about five seconds is the budget; if it is slower, cut the steps or
   the data of the slow rows, never the rows), then `make barrels-check layers lint`, `make api-surface` if the public surface
   changed, the examples of the touched files (`node scripts/examples.ts --only <file>`), and `make agent-index` as the last step.
7. Write the status of the domain in its audit document (what was run, the exemptions by rule, the runtime).

The case tables and exemptions live in `src/testing`, which the build leaves out, so they are not published.

## 6. Status

Pilot written 2026-12-15 (read-only: no source, test, fixture or configuration changed). The decisions
the pilot needs from the owner are listed in optim-linear.md, section 8. Since then O-F01 (the reason on the end event) and O-F02 (the
quantity tag of section 2.8, by tag and not by rename) are implemented for `optim` and `linear`; their status is under each finding in
optim-linear.md, section 6. The conformance test of section 5 is written for `optim` and `linear` (2026-12-15): its status, the exemptions by
rule and its runtime are in optim-linear.md, section 7.4.

The `learn` round (2026-12-15, branch `agent-o4a-learn`) wrote the case table for its 135 indexed methods (133 cases and 2 in `notCovered`, because their sessions throw), the
generated exemptions (98 cases, 156 entries over 12 rules) and the test (2 s at one worker). It tagged the quantities of the trainer base and of eleven algorithm files, described
`fit/iteration/end` once in the iterative base (which fixed R2.description for linear's 31 estimators and, with the tag the base now forwards, took linear's exemptions from 106 entries to 45),
and found ten gaps (L-F01 to L-F10) and five bugs (L-B1 to L-B5). The audit is [learn.md](learn.md).

The `nn` round (2026-12-15, branch `agent-o5a-nn`) wrote the case table for its 25 indexed methods (29 cases, with the training loop `fitAlgorithm` and `beamSearchAlgorithm` that the index leaves out, and 2 results-only functions in `notCovered`),
the generated exemptions (29 cases, 73 entries over 9 rules) and the test (1.1 s at one worker). It added the `trainer` kind and `trainerCase` to the helper (section 5.2, checklist 2.9), tagged 14 metrics in 10 methods, and found
thirteen gaps (N-F01 to N-F13) and four bugs (N-B1 to N-B4), among them a per-layer series of the training loop that is one step off with a tensor on the tape twice, and a gradient penalty whose gradient is NaN. The audit is [nn.md](nn.md).

**The fixes after the audits** (2026-12-15, branch `agent-o6a-fixes`, one commit each). A non-finite loss ends a run `diverged` in the loops of nn, learn and linear, with one helper, `divergedIfNotFinite` in `trace/algorithm.ts` (O-F08, L-F03, N-F03), and GPTQ and AWQ refuse non-finite input
at construction. `fit` labels all it records with the step after the update and writes `params.<path>` once (N-F01). `gradientPenalty` has a finite gradient where a critic's input gradient is zero (N-B1), `Identity` has a public
constructor (N-B4), and the three sessions that threw run (L-B1, L-B2, L-B3). The ratchet then dropped the R7.failure exemptions (nn 73 to 62 entries and 9 to 8 rules; learn 156 to 156 with the two new rows and the two gone,
12 to 11 rules; linear 45 to 44 and 8 to 7; optim unchanged at 172 over 6) and rule R10, on the step labels, was added (section 5.2): it flags one case, `attributeClassifier` (L-B6), and on the commit before the fit fix it flags
`fitAlgorithm` on both of its parts. After R10, learn has 157 entries over 12 rules and 99 cases exempt of 135. Open: L-B6; the rest of the ranked gaps of the three documents.

The `dynamics` round (2026-12-16, branch `agent-o8a-dynamics`) wrote the case table for its 55 indexed methods (65 cases: the five exported algorithms the index leaves out and five configurations that reach an event the base row does not), the generated exemptions (45 cases, 76 entries over 9 rule parts)
and the test (1.1 s at one worker). It added the `simulation` kind and `simulationCase` to the helper (section 5.2, checklist 2.10), tagged 14 declarations in 13 methods, and found twelve gaps (D-F01 to D-F12) and two bugs (D-B1, D-B2): a non-finite state that ends `completed` or `converged` in 12 methods,
18 runs that end `converged` having tested nothing, and a runner that leaves no end event when a step throws. The audit is [dynamics.md](dynamics.md).

**The fixes after the dynamics audit** (2026-12-16, branch `agent-o9a-dynfix`, one commit each). A non-finite state ends a run `diverged` with `divergedIfNotFinite` in 12 methods of `dynamics` (D-F01; PELT and binary segmentation also refuse a series with a NaN or an infinity at construction, by the failure convention), and
`runAlgorithm` and a session now end a tape `failed` with the error's message when a step, `init`, an observation or `done` throws, and rethrow the same error (D-F10, D-B2; the shared runner fix, with `failRun` in `trace/_end.ts`, which `instrument` and `traceCall` use too).
The reasons of the `completed`, `stopped` and `failed` ends of the flow base, n-body, RLS, the conservation law, the light ray and `solveIvp` are said (D-F03). The ratchet then took the dynamics exemptions from 76 entries over 9 rule parts to 49 over 6 (R4.reason, R7.budget and R7.failure gone);
optim, linear, learn and nn are unchanged (172 over 6, 44 over 7, 157 over 12, 62 over 8). D-F02 (the status word of the 18 runs that tested nothing) was left to the owner in that round, who has since decided it: those runs end `completed` (dynamics.md, D-F02).

The `cluster` and `decomposition` round (2026-12-16, branch `agent-o10a-cluster`, one agent, audit and conformance in one pass) wrote the case tables for the 25 and 30 indexed methods of the two domains (cluster: 29 cases, with four results-only
functions the index mostly leaves out; decomposition: 29 cases and 1 in `notCovered`, because the session of `probabilisticPca` throws at its initial state), the generated exemptions (cluster 24 cases, 31 entries over 6 rules; decomposition 27 cases, 48 entries over 8 rules)
and the tests (1.5 s and 2.4 s at one worker). The helper is unchanged. It tagged 11 declarations in 8 schemas of cluster and 13 declarations in 9 schemas of decomposition, and found seven gaps (C-F01 to C-F07) and eight (P-F01 to P-F08) and six bugs
(C-B1 to C-B3, P-B1 to P-B3): a non-finite state that ends `completed` or `converged` in 17 algorithms, three estimators that throw at their default hyperparameters and a session that throws at its initial state. What it taught: a closed-form method with a step per component
has no objective (R3 skipped with a reason, 11 rows) and its end is a count with no reason; an estimator row inherits its algorithm's schema through the iterative base, so a tag is counted once per schema; and the default hyperparameters and the first state of a session are worth one run each (checklist F6).
The audits are [cluster.md](cluster.md) and [decomposition.md](decomposition.md).

**The fixes after the cluster and decomposition audits** (2026-12-16, branch `agent-o11a-clusterfix`, one commit each). The three estimators that threw at their default hyperparameters fit (C-B1, C-B2, P-B2), as do the two explainable boosting estimators, which threw the same with no options; a probabilistic PCA session runs from its empty first state (P-B1) and has its row; a state that leaves the finite numbers ends a run `diverged` (C-F01, P-F01);
the ends by a method's own rule say why (C-F03, P-F02); and BOCPD is guarded as the other filters are. The ratchet took cluster from 31 entries over 6 rules (24 cases exempt) to 13 over 3 (11 cases), and decomposition from 48 over 8 (27 cases) to 15 over 5 (14 cases of 30); optim, linear, learn, nn and dynamics did not move.

**Every estimator at its default hyperparameters** (checklist F6). No registry or test fits every estimator at its defaults (the observability rows pass configurations and `lib/learn/examples.test.ts` runs the `@example`s), so a throwaway scan did: of the 319 indexed estimators outside probprog it fitted 241 on a small dataset; 46 are factories that need an argument, and 32 were never fitted, for want of a kind of data (bags, sequences, graphs, a domain column, several targets, a dictionary) or an argument (a base estimator) that the scan did not give.
None of those fitted throws for a default outside its space now. Open:
- defaults that the declared space does not contain, where the fit works all the same: `selectKBest` (`k` undefined), `selectPercentile` (`percentile`), `selectByPValue` (`alpha`), `targetEncoder` (`smooth: 'auto'`), `linearModel` (`solver: 'auto'`); and one the scan could not fit without a dictionary, `sparseCoder` (`transformAlpha` and `transformNonzeroCoefs` null);
- sessions that threw with every path subscribed (all fixed since): `kernelRidge`, `kanClassifier`, `kanRegressor`, `bayesianOnlineLinear` (`model/weights` is offered for two weights only), `covarianceSelectionEstimator`, `baggingClassifier`, `baggingRegressor`, `balancedBaggingClassifier` and `easyEnsembleClassifier`.

**The gaps round** (2026-12-16, branch `agent-o17b-gaps`, one commit for each of optim and linear, cluster and decomposition, dynamics, and nn). It went through the ranked findings of the six audits and fixed those that needed no decision: non-finite states end `diverged`, ends say why, one-call fits and paths leave a tape, the values stop tests read and the missing objectives are recorded, tensors have shapes and names are declared, and `nn` has layer activations and update sizes. What is left of the six domains in the exemption files: `R3.objective` for `consensusAdmmAlgorithm` (optim) and `metaLearnAlgorithm` (nn), `R1.never-emitted` for `langtonsAnt` and `R3.stop` for the two shooting methods, Kepler and Pontryagin (dynamics); linear, cluster and decomposition have none. The rest waits on the owner: see the status line of each finding.

**The areas not yet covered** (2026-12-16, branch `agent-o19-gaps`, one commit for each area, audit and fix in one pass). `sampling`: 27 cases and no exemption left; see [sampling.md](sampling.md). `rl`: 28 cases and no exemption left; see [rl.md](rl.md). `agents`: 30 cases and no exemption left; see [agents.md](agents.md). `games`: 28 cases and no exemption left; see [games.md](games.md). `timeseries`: 48 cases, with two rules left on the two state filters; see [timeseries.md](timeseries.md). `pgm`: 90 cases and no exemption left; see [pgm.md](pgm.md). `graph`: 81 cases and no exemption left; see [graph.md](graph.md). `search`: 82 cases and no exemption left; see [search.md](search.md). `stochastic`: 63 cases and no exemption left; see [stochastic.md](stochastic.md). `message-passing`: 26 cases, with one rule left on the ten method cases; see [message-passing.md](message-passing.md). `explain`: 35 cases and no exemption left; see [explain.md](explain.md). `covariance`: 39 cases and no exemption left; see [covariance.md](covariance.md). `vision`: 44 cases and no exemption left; see [vision.md](vision.md). `text`: 26 cases and no exemption left; see [text.md](text.md). `trees`: 28 cases and no exemption left; see [trees.md](trees.md).

**The areas nobody had audited** (2026-12-16, branch `agent-o20-gaps`, one commit for each area, audit and fix in one pass). `kernel-methods`: 31 cases and no exemption left; see [kernel-methods.md](kernel-methods.md). `svm`: 15 cases and no exemption left; see [svm.md](svm.md). `gp`: 11 cases and no exemption left; see [gp.md](gp.md). `ensembles`: 30 cases and no exemption left; see [ensembles.md](ensembles.md). `gam`: 18 cases, with three rule parts left on the three additive networks; see [gam.md](gam.md). `mixture`: 6 cases and no exemption left; see [mixture.md](mixture.md). `kernelRidge` and the four bagging estimators, listed above as sessions that throw with every path subscribed, now run.
The same round then did nine more areas, none with an exemption left: `manifold` 20 cases ([manifold.md](manifold.md)), `anomaly` 14 ([anomaly.md](anomaly.md)), `survival` 10 ([survival.md](survival.md)), `causal` 4 ([causal.md](causal.md)), `embedding` 7 ([embedding.md](embedding.md)), `signal` 13 ([signal.md](signal.md)), `stats` 9 ([stats.md](stats.md)), `rules` 14 ([rules.md](rules.md)) and `patterns` 7 ([patterns.md](patterns.md)).
