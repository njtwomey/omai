# Observability audit of the engine's methods

An audit of what each main method of the engine lets a viewer, a test or a person read off a run, and whether the same thing is
called the same name everywhere. It is not a review of correctness or structure (`docs/code-review/` did that; this audit cites
it where a finding overlaps and does not repeat it). Started 2026-12-15 with a pilot on `optim` and `linear`.

| file                               | what it holds                                                                                                                                                                                           |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [README.md](README.md)             | this file: what an observable is, the checklist by kind of method, how an inventory is made and re-run, the id scheme                                                                                   |
| [optim-linear.md](optim-linear.md) | the pilot: the inventory matrix of `lib/optim` and `lib/linear`, the ranked gaps (O-F01 to O-F14), the name-variant table, the conformance test sketch, and what the pilot says about auditing the rest |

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

| id  | item                                                                                                                                                          |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| F1  | non-convergence ends with a status from the closed vocabulary and a reason                                                                                    |
| F2  | a non-finite objective ends `diverged` at once, with the last finite state still on the tape                                                                  |
| F3  | a singular or rank-deficient problem is visible (a rank, a condition number, a message), not silent                                                           |
| F4  | an unbounded or infeasible program says which                                                                                                                 |
| F5  | invalid input throws `OmaiError('value')` before the run (the failure convention), so there is no tape; the audit checks only that the throw is not swallowed |

### 2.8 Quantities of a scalar metric

A scalar metric may carry one `quantity`, from the closed set below: an optional tag on its declaration (the `quantity` field of a
metric channel in a native schema, `scalar({ quantity })` in a contract). The metric keeps its name and its values; the tag is written
into the `run` event with the rest of the schema, so a tape carries it, and a tape recorded before it has none.
`metricsOfQuantity(schema | run event | run, quantity)` (`omai-engine/trace`) returns the names that carry a quantity, in declaration
order, so a viewer or a test asks for "the objective of this run" without knowing whether the method calls it `loss`, `objective`,
`cost` or `deviance`. An empty answer means the method does not tag it, or the tape is old: the reader falls back to the names it knows.

| quantity       | what the metric is                                                                                                                       | names tagged today in `optim` and `linear`                                                                        |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `objective`    | the value of what the method minimises or maximises at its iterate: a loss, a penalised likelihood, a deviance, a cost                   | `loss`, `objective`, `cost`, `primal`, `deviance`, `incumbent`, `criterion`, `solver/objective`, `ls/phi`         |
| `stationarity` | how far the iterate is from a stationary point by the method's first-order stop test; not a constraint violation or a duality gap        | `gradNorm`, `gradient`, `projectedGradNorm`, `projectedGradient`, `kkt`, `optimality`, `violation` (SMO, dual CD) |
| `step`         | the size of the step the method takes: the length of the accepted step, or what the method calls its step size                           | `step`, `alpha`, `stepSize`, `solver/step`                                                                        |
| `change`       | how much the iterate, or the objective, changed since the previous step, as the stop test of a fixed-point or coordinate method reads it | `change`, `maxUpdate`, `maxChange`, `update`                                                                      |
| `evaluations`  | how many evaluations of the objective (or of its gradient) the run has used so far                                                       | `nfev`, `evaluations`                                                                                             |
| `evidence`     | the log evidence (the log marginal likelihood, or a bound on it) of the model given the data seen                                        | `logEvidence`, `evidence/logEvidence`, `blr/log-evidence`                                                         |

The rules for a tag:
- It is given only where the metric is exactly the quantity. Close is not enough: a smooth part of the objective (`smoothLoss`), the
  best value so far (`best`), the mean over a population, a bound or a duality gap (`gap`, `dual`, `bound`), a constraint violation
  (`violation` of a penalty method, `maxcv`), a residual of a splitting method (`primalResidual`), a trust radius or a mesh
  that a method reports beside its own `step`, a learning rate (`lr`), the loss of one round of an online learner and its cumulative sum, and a count of anything but evaluations
  (`trials`, `innerSteps`) have none. The feasibility and duality measures differ from method to method, so they have no quantity.
- A metric has at most one. A schema may have more than one name for a quantity when each is exactly it (a least-squares `cost`
  and the `loss` with the same value, `gradNorm` and `projectedGradNorm`, `step` and `alpha`). The names come in declaration order:
  in the vector family the shared ones (`loss`, `gradNorm`, `step`, `nfev`) first and the method's own after; for a model on the solver
  slot the model's own metrics first and the slot's `gradNorm` and `step` after. A reader that wants one name takes the first, and
  one that wants the stop test of a bounded method looks at the last `stationarity` name.
- `stationarity` is a family of measures, not one norm, and the description of the metric says which. `gradNorm` is the infinity norm in
  the vector family (`vectorSchema`) and the Euclidean norm on the solver slot (`slotAlgorithm`), in `loggedSolver` and in `minimizer`;
  the `gradient` of the likelihood models is the largest entry (infinity norm); the projected measures are infinity norms of the
  projected gradient; `kkt` and `optimality` are the largest violation of the optimality conditions. Comparing two methods by
  `stationarity` compares their stop tests, not their norms.
- The tag does not give a direction. The conformance sketch (optim-linear.md, section 7, rule R2) will require one on every
  `objective` and `stationarity` metric; 19 of the tagged ones in `optim` and `linear` have none yet (listed in optim-linear.md, under
  O-F02).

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

Checklist items have their own ids (C1 to C10, S1 to S10, E1 to E9, P1 to P5, O1 to O4, B1 to B4, F1 to F5) so that a finding can
cite the item it fails.

## 5. Status

Pilot written 2026-12-15 (read-only: no source, test, fixture or configuration changed). The decisions
the pilot needs from the owner are listed in optim-linear.md, section 8. Since then O-F01 (the reason on the end event) and O-F02 (the
quantity tag of section 2.8, by tag and not by rename) are implemented for `optim` and `linear`; their status is under each finding in
optim-linear.md, section 6.
