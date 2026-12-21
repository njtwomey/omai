# Periodic code review of the engine, December 2026

Written 2026-12-18, after the 22 branches of 17 and 18 December were merged into `main` (`2cfa5b3ac`). A periodic review,
not a complete one: it spends the effort where a fault spreads furthest and where the most new code has the fewest
reference checks. Rendering (`packages/render`) is out of scope for now.

The structural review of November (this folder, [plan.md](plan.md)) looked at how the code is composed. This one looks
at whether it is right: the models and numerics, repeatability, and the repository's own philosophy, observability and
correctness of machine-learning models.

## What is reviewed for

- **Correctness of models and numerics.** The maths against scipy, scikit-learn or the paper; shapes and edge cases
  (empty input, one class, ties, NaN, degenerate data); convergence that is reported honestly.
- **Repeatability.** The same seed gives the same tape. A session sought to step $k$, a session advanced to $k$ and a
  fresh run stopped at $k$ agree. A fork with the same options continues exactly like the straight run; a fork with a
  different seed changes the trajectory wherever there is randomness. No hidden module state, no key used twice.
- **Observability.** Every iterative routine is an `Algorithm` with a typed channel table; what a method declares on its
  tape is what it emits; the observables describe the model, not only its loop.
- **The repository's rules** (`CLAUDE.md`). A model is an objective and the solver is a slot; randomness only through
  `Key`s and `Context`; no clocks, `Math.random` or `console` in published source; no hand-built arrays; no local copies
  of generic helpers; no second version of something that exists.
- **Design.** Single-purpose modules, dependencies that go one way, no reaching into another domain's private files.

## Size

About 1,010,000 lines of engine source in 69 domains; the join added about 140,000.

| Area                     | Lines  | Added in the join | Golden test files |
| ------------------------ | ------ | ----------------- | ----------------- |
| `learn`                  | 71,300 | 29,500            | 35                |
| `probprog`               | 95,500 | 6,900             | 14                |
| `timeseries`             | 21,400 | 10,000            | 27                |
| `agents`, `search`, `rl` | 55,300 | 15,000            | 23                |
| `trees`, `ensembles`     | 21,900 | 4,500             | 5                 |
| `anomaly`                | 6,800  | 4,300             | 6                 |
| `trace`                  | 9,500  | 2,400             | 1                 |

## The areas, in order

### Area 1: the shared core of observability (first)

`trace` (runs, sessions, seek, fork, channels, run card, inner runs), `learn/bases` (trainer, iterative, sweep and agent
sessions, `_observed.ts`, `_trainer.ts`), `random` and `context`, `exposition`. Small code that every estimator stands on.

Probes: same-seed tapes; seek against advance against a fresh run; fork with the same and with a different seed; declared
channels against emitted ones. A sample across the bases (an iterative GLM, a tree or ensemble, a neural trainer, a
clustering method, an agent), then, if cheap, every estimator in the observables conformance cases
(`packages/engine/src/testing/observables-*-cases.ts`).

Known points to confirm and explain: a different fork seed changes a trainer session's run id and seed but not its
trajectory; `queries()` writes named tensors as one value that cannot be read back; a stepped session rescores the
training data every step.

### Area 3: a sweep for the rules (with area 1)

Mostly greps across the whole engine, then reading the hits: estimators fused to one solver; iterative loops that are not
`Algorithm`s; clocks, `Math.random`, `console`; duplicated implementations; copied helpers; imports of another domain's
underscore files. The November scans are reused (`scripts/review/names.mjs`, `scan.mjs`, `types.mjs`; see
[README.md](README.md)).

Known duplicates: the Gittins index (`rl/gittins.*` and `agents/gittins.ts`), affine and RandAugment (two files in
`vision`), `withInputJitter` and `withJitter`, two dual encoders, two physics-informed networks.

### Area 2: models where the new code is (after areas 1 and 3)

In this order: `learn`'s new estimators (few-shot, contrastive and dual encoders, preference training, physics-informed
networks, graph classification and pooling, autoencoders, semi-supervised and metric learning); `trees` and `ensembles`
(monotone and interaction constraints, categorical boosting, the change to histogram boosting's bin edges, the files two
lanes both edited); `timeseries` (structural, Markov switching, automatic ARIMA and ETS, Theta, Croston, ROCKET,
Prophet-like); `agents`, `search`, `rl` (RRT, PRM, Theta*, D* Lite, PPO variants, Gittins, Bayesian optimisation, BOHB,
PBT); `anomaly` (deep SVDD, half-space trees, the series detectors). With them, the 142 estimators that still have no
reference fixture.

### Lighter, or later

`probprog`: the EP and VI digests already pin it, so only the new parts (simulation-based inference, LOO-PIT, power
scaling, the 43 new distributions). `tensor`, `autodiff`, `numerics`: unchanged and covered by `checkPrimitive`.

### Known issues folded in

HMC's default of 10 leapfrog steps resonates on a one-dimensional Gaussian (sd 1.24 against 0.70); three HDBSCAN
differences from scikit-learn (probabilities with sub-clusters, a 9-point labelling, `allowSingleCluster`); `betainc`
wrong for $b$ above about $10^{16}$; `svi-cubo` collapses on the normal-mean model; losses without shape checks
(`dpo`, `ipo`, `slic`, `bradleyTerry`, `orpo`, `simpo`, `multiLabelSoftMargin`, `hingeEmbedding`, `dice`,
`bernoulliLogLikelihood`); `gamlssAlgorithm` in `rs` mode with no predictors reports converged.

## Design and detail (added after pass 1)

Pass 1 found concrete defects with probes but did not look at the design. The owner wants both. So every pass now
answers two questions: what is wrong (defects with evidence), and which design decisions make those defects likely
(ownership of randomness, state, the tape and validation; the abstractions and where two do the same job; coupling and
how many places a new estimator touches; consistency across domains; whether observability and repeatability hold by
construction or by exception lists). Each design issue comes with options and a recommendation with a case for and
against. Pass 1b, a design review of the core and of the engine as a whole, is done ([findings/periodic-2026-12-design.md](findings/periodic-2026-12-design.md): nine design issues, decisions D1 to D9); the passes on area 2 follow
in the same form.

## How it runs

- **One stream.** One review agent at a time (the owner's choice). It works area by area and stops after each pass to
  report.
- **Read and probe, never fix.** The agent changes nothing in the repository. Probes are small scripts in the scratchpad,
  run niced with one worker; it runs only focused existing test files, one at a time; no gate, no digests, no fixture
  generation, no network.
- **Evidence for every finding.** A probe that was run (input and the wrong output) or a precise reading at
  `file:line`, and a reference for numerics. Each is marked CONFIRMED (run) or PLAUSIBLE (read only); anything without
  support is dropped.
- **One ranked list, then a fix lane.** The owner picks what is fixed. Fixes go in a separate lane, each with a test that
  fails before it and passes after.

## A finding

| Field    | What it holds                                             |
| -------- | --------------------------------------------------------- |
| id, area | `R1-03`, area 1                                           |
| where    | `file:line`                                               |
| summary  | one line                                                  |
| failure  | the inputs and the wrong or surprising output             |
| category | correctness, repeatability, observability, design or rule |
| severity | bug, risk or nit                                          |
| status   | CONFIRMED or PLAUSIBLE                                    |
| evidence | the probe and its output, or the reference                |
| fix      | one or two sentences, not applied                         |

Each pass ends with a section "looked at, nothing found", so the coverage is clear.

## Where things are

- The brief of the current pass and the agent's working notes and findings: in the session's scratchpad while it runs
  (`review/brief-area1-3.md`, `review/notes.md`, `review/findings.md`).
- Kept here once a pass is done: `findings/periodic-2026-12-<area>.md`, and the decisions in [decisions.md](decisions.md).

## Status

| Pass | Areas                                                | State                                                                                                                                                        |
| ---- | ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1    | area 1 (observability core) and area 3 (rules sweep) | done 2026-12-18 18:55 UTC: 17 findings (7 bugs, 8 risks, 2 nits), [findings/periodic-2026-12-pass1.md](findings/periodic-2026-12-pass1.md)                   |
| 2    | area 2, `learn`                                      | done 2026-12-19 02:00 UTC: 7 design issues, 18 defects, 9 decisions, [findings/periodic-2026-12-pass2.md](findings/periodic-2026-12-pass2.md); fixes running |
| 3    | area 2, `trees` and `ensembles`, `timeseries`        | later                                                                                                                                                        |
| 4    | area 2, `agents`, `search`, `rl`, `anomaly`          | later                                                                                                                                                        |
| 5    | the new parts of `probprog`                          | later                                                                                                                                                        |

## Decisions

**Make repeatability a standing check.**
Recommendation: after pass 1, add a conformance test that runs every estimator in the observables cases twice with the
same seed and compares tapes, and checks seek and fork against a straight run.
For: repeatability is a promise of the log contract and nothing checks it across the library; a test keeps it after the
review. Against: it adds test time (a few seconds per estimator on small data) and needs care for estimators whose tape
holds timings.

**Keep findings in the repository.**
Recommendation: copy each pass's findings into `findings/` here when it is done.
For: they outlive the session and sit beside the November review. Against: some will be fixed within days, so the files
go stale unless their status is kept.

**When to fix.**
Recommendation: fix after each pass, before the next, in one lane at a time.
For: later passes then read code that is already right, and the owner sees progress. Against: it slows the review; a
single fix wave at the end would batch the testing.

## Execution of the design decisions (from 2026-12-18 19:15 UTC)

The owner adopted the design review's decisions D1 to D9 ([findings/periodic-2026-12-design.md](findings/periodic-2026-12-design.md)) and the order recommended
with them. One agent at a time, each in its own worktree, local tests only; the main session merges each stage into
`main` after checking it (no push). While stages 1 to 4 run, no new estimators or algorithms are added (D9).

| Stage | Decisions  | What                                                                                                                                  | State                                    |
| ----- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| 1     | D2, D7, D8 | checkpoints by default; shape checks on the 49 losses; conformance rules for what a session promises, exemptions that can name a base | merged into main 21:28 UTC (`b6daa4ef4`) |
| 2     | D1         | one owner of randomness: steps draw from the step key, a missing key is resolved once at the public edge                              | merged into main 2026-12-19 02:20 UTC    |
| 3     | D3         | one recording system, in stages, `parent` first                                                                                       | merged into main 2026-12-19 02:20 UTC    |
| 4     | D4         | the channel table as the only declaration of what a model reports                                                                     | merged into main 2026-12-19 02:20 UTC    |
| 5     | D5         | the estimator protocol and bases out of `learn` into a small domain                                                                   | merged into main 2026-12-19 02:20 UTC    |
| 6     | D6         | one contract for every estimator: a session, one end-status rule, one label dtype, one way to construct                               | merged into main 2026-12-19 02:20 UTC    |

After stage 6 the review continues with area 2 (the models), in the same form: design and detail.

## After this round: the apps (owner, 2026-12-19)

The owner asked that once the design stages and review pass 2 are done, the apps (`apps/site` and `apps/pocs`) be reviewed and
updated: they are out of date with the library, and should be set up properly and improved. That covers the proof-of-concept pages
too, so their edits are by the owner's request. The first change is the `calibration-sbc` page, which still passes a key to
`sbcMethod` (removed by D1) and blocks the merge of stages 2 to 6; then the pages that use the deprecated `with` on the
estimators that stage 6 made factories. Order: a review of both apps (design and detail, as for the engine), then the updates.

## Review fixes and full gate (2026-12-19)

Passes 3 to 5 were each followed by a fix agent (fixes 3, 4 and 5), and fix 6 applied the end-status rule fix 3 added
to every domain it had not reached (logic, dynamics, gp, learn and the solver stalls inside model fits). The four
branches were joined with main and the full gate passed on the join at one worker: static, tsc of every package,
the examples, the readme examples, the EP digest, the four CI shards and the fixture check. The fixture check found
one fixture that changed on every regeneration (`ensembles/stacking.json`, scikit-learn's trees try features in a
random order); the case now fixes the order. The vendored-dataset step of the fixture check fetches from the network
and failed on a self-signed certificate on this machine; it is the only step not run. Merged into main the same day.

Left open, with reasons in the fix notes: the minimisers' own `stopped` on a stall (multi-start reads it), EP's
message-passing stall (for the EP check), `linearSvc` reporting converged on a stalled solver, and svi-cubo's open
gap on mass-covering fits.

Next: the apps (section above).

## The apps (from 2026-12-19 12:00 UTC)

The apps review (findings/apps-2026-12.md) was approved by the owner as recommended, the four rejected pocs deleted.
Three agents: quick fixes (D1, agent-ap2-quick), the pocs (D2, D3, D8 for pocs, D10; agent-ap3-pocs), the site and render
docs (D5, D6, D4, D7, D9; agent-ap4-site).

## Open after 0.1.18

- Sequential NPE (`probprog/sbi/sequential.ts`) was unreliable at small budgets: over seeds 1 to 5 with two rounds of
  1000 simulations the posterior mean was off by up to 0.27 (0.6 sd) and the sd by up to 72%; one seed in five kept
  almost the whole prior in its second round. Fixed (agent-df1-defects): each round trained a fresh network on that
  round's pairs alone, so the region did not narrow; TSNPE trains on the pairs of every round (Deistler et al. 2022,
  algorithm 1; sbi's `append_simulations`). Over ten seeds at four rounds of 500: mean error at most 0.11 (was 0.52),
  sd ratio 0.82 to 1.06 (was 0.81 to 1.62), last acceptance 0.03 to 0.05. The test is tightened to that.

## Defects fixed on agent-df1-defects (2026-12-20)

- The minimisers' stall ended `stopped`; it now ends `completed` with the reason (`stallStop`), and `stallCompletes`
  in the solver slot is gone. An ftol stop that leaves the gradient not yet down ends `completed` too.
- `linearSvc` reported converged on a stalled solver; it now says converged only when the solver did.
- A solver named by its kind alone (`solver: { kind: 'lbfgs' }`) threw "outside the method's space" in tobit, linearSvc
  and others: `complete` (space/operations) fills an option's missing knobs with its defaults, and the session's
  config goes through it, so every slot is covered; coxRegression's own completion is removed.
- coxRegression's `params.iterations` counted objective evaluations (5 against coxPh's 4 steps): the slot state now
  counts the solver's steps (`SlotState.steps`), and every slotted model reports those.
- A BART tape declared `solver/sigma`, `solver/leaves`, `solver/fitted`, `solver/splitShare` and wrote `bart/*`
  (splitShare declared state, written output): the `bart/` paths now read the sampler's observation and are declared,
  the `solver/` copies are left out, and the observable base keeps a particular's own `undeclared` list.
- EP and the other message-passing runs ended `stopped` on a stall; they now end `completed` with the `stalled:` reason.
  The EP digest of the 14 items with unresolved updates is unchanged to the bit.
- RRT ends `converged` at its first contact with the goal (paths 13 to 43% long). Decided 2026-12-20: this stays. The
  goal test is the search's own stop test, so depth-first, breadth-first, greedy, RRT and a roadmap stopped when connected
  all end `converged`, as the end-status rule says (`completed` is for a count, a budget or a stall). The reason says when
  the path is only the first one found, not the shortest.

## Engine loose ends on agent-lf1-engine (2026-12-20)

- svi-cubo off its defaults. Decided: a step size that scales with the weights, and a sandwich test for the runs that
  still run off. The three options of the gap were probed on normal-mean, 1000 steps, seeds 1 to 5:

  | setting            | plain gradient (before)                        | Laplace start  | step scaled by the weights (now)                      |
  | ------------------ | ---------------------------------------------- | -------------- | ----------------------------------------------------- |
  | defaults           | 5 of 5 fit                                     | 5 of 5         | 5 of 5 (seed 1 slower: mean 0.50, sd ratio 1.14)      |
  | learning rate 0.05 | 2 of 5 ran off (mean 16, 13)                   | 1 of 5 ran off | 5 of 5 fit (mean error at most 0.09)                  |
  | 4 particles        | 5 of 5 ran off, 2 of them reported `completed` | -              | 5 of 5 fit (seed 1: mean 0.81, sd ratio 1.46)         |
  | initScale 0.1      | 5 of 5 ran off, ended `diverged`               | 5 of 5 fit     | 4 of 5 `diverged` (sandwich), 1 `completed` and wrong |

  `cuboElbo` multiplies the gradient of its K-sample estimate by exp(m - c), m the batch's log mean weight and c a
  running average of it (`centreDecay`, default 0.9; 0 is the old gradient). That is the gradient of E[w^n] over a
  slowly moving constant, so its direction is the unbiased one; the batch's own normalisation is what made a guide
  narrowing onto one draw look better at every step. On five other models of the test set (schools, logistic,
  gammaPoisson, mvn, bounded; seeds 1 to 3) the plain gradient ran off on 11 runs of 15 and the scaled one on 1
  (schools seed 1, ended `diverged`). The runaway test adds a sandwich (`cuboRanOff`): the smoothed CUBO estimate, an
  upper bound, more than half a nat below the best smoothed ELBO estimate of the run, a lower bound, ends the run
  `diverged`; it never fired on a sound run of the probes (the smallest margin there was -0.23 nats, with 2
  particles). The scale floor stays.
  - For: it fixes the learning-rate and particle settings, which no start can fix (the Laplace start still ran off at
    0.05), it needs no second fit, and the sandwich is a guarantee (two bounds cannot cross), not a tuned threshold on
    a scale.
  - Against: a guide that starts narrower than the posterior is where the CUBO is infinite (for normal guide and
    posterior, below sd times sqrt((n - 1) / n)); no gradient helps there, and one narrow-start seed of five ends
    `completed` with a wrong fit (mean -0.94, sd ratio 0.10) that neither test sees. The default broad start and
    `init: 'laplace'` avoid it.
  - The refusal on the effective sample size was rejected on the evidence: the ESS of a guide narrowed onto a point is
    high (its weights are all alike), and sound default runs pass through an ESS of 1.2 of 16 early on.
  - The gap `mass-covering-fits-unstable` stays open for the other objectives (f-divergences, forward KL,
    tail-adaptive) and for the CUBO on the full suite, which was not rerun.
- Statuses `stopped` on the run's own end, now `completed` with the reason. Orthogonal matching pursuit blocked by a
  dependent atom with a residual left ends `completed` ("ended early: ..."); the least-squares fit on the atoms chosen
  so far is a usable answer, so not `failed`. A grid EP walk that reaches `maxNodes` with mass at an open edge ends
  `completed`, its reason and the posterior's `diagnostics.reason` say the budget was reached (`budgetReached` stays);
  a posterior taken before the plan is done is still `stopped`. The rule's table in `docs/structure.md` moves the
  dependent atom from `stopped` to `completed`. The scoped EP digest of the four grid atoms is unchanged to the bit.
- The timeseries forecasters (`etsForecaster`, `arimaForecaster`, `thetaForecaster`, `structuralForecaster`,
  `autoArima`, `autoEts`) no longer complete their solver option themselves. The session's configuration was already
  completed by `complete` (space/operations); what the local completion still did was show the completed solver in
  `estimator.hyper`, which a forecaster test reads. That moved to the bases: `observable` and `iterative` complete each
  knob of the hyperparameter space given in part (`completedHyper`), so `coxRegression({ solver: { kind: 'lbfgs' } })`
  and every other slotted model now show the completed solver too; knobs left out stay out. The timeseries, estimator
  base, cox, tobit, solver-slot, ensembles-options and construction tests pass; no fixture or run schema moved.
- Agent methods (the agent base, `defineAgentMethod`, and the table's `agentMethod`) have a channel table and
  `withObservables`, as the estimators do. `channels.fit` is the run's table (`agentRunChannels`: episode return and
  length, the greedy evaluation, the loss, the reward and return so far, the transition), cut to what this agent's run
  has (an evaluation only with a schedule, a loss only for an agent with one), with the agent's statistics as
  `agent/<name>` (epsilon, TD error, model size, queue size); `channels.learn` and `channels.act` are the agent's own
  typed channels (Q-values, visits, TD error, epsilon, the values and probabilities behind an action). A `fit` choice
  replaces what a session keeps by default, `learn` and `act` choices switch the agent's channels on; a name the run or
  the agent does not have is refused when the method is made. Every agent built on the base has them, the tabular agents
  and the deep ones alike; the run's contract and its defaults are unchanged, so no tape or run schema moved.
- The SVM, GP and tree models declare their own probes as typed probe tables (`trace/probes.ts`), as the kind probes
  are: `model/support-vectors` of the dual machines (svc, nuSvc, svr, nuSvr, one-class, SVDD, inv-cal) and
  `model/relevance-vectors` of the RVM are margin records; `model/posterior` of GP regression, the GP classifier, the
  sparse GP and SVGP is a posterior grid with `resolution` (2 to 400, default 100) checked against its range, and GP
  regression's `model/samples` and `solver/surface` take `samples`, `seed` and `resolution` the same way;
  `model/structure` (CART, the classic trees) is a tree record and `model/importances` (CART, Hoeffding) a list of
  numbers. `estimator.probes` lists them with their arguments, and `session.probe` returns their types, so the casts
  in the three examples and seven tests are gone (each test edit only drops a cast the new type makes a compile
  error). What a probe shares across calls (a classifier's pair layout, a GP's prepared data) is made once per data and
  hyperparameters by `cachedByData`, beside `cachedByParams`. Two decisions: a particular's `contract` is now
  `Partial` (a path a probe gives is not listed twice; this also removed three `as unknown as Contract` casts in svm),
  and the probes join the contract after it, so every tape header keeps its order and no example tape, figure or run
  schema moved. `solver/rho` stays a derived path of the contract: it is the fit channel of that name (in the SVM
  channel tables), not a probe; moving it would have replaced the channel's declared type.
- FixMatch's default strong view is noise of 0.3 column spreads (was 0.6, which on two moons moved a point onto the
  other moon). Measured against the paper's defaults (Sohn et al. 2020) on the few-labels data over 8 to 16 seeds: the
  weight, the ramp and the batch ratio are not the cause, the strong view is. Decision: change the view, keep the
  weight of 10. For: the view alone beats the baseline on 15 of 16 seeds, and the other methods need the weight (VAT
  falls from 0.998 to 0.948 at the paper's 1). Against: FixMatch keeps a weight ten times the paper's (weight 1 with
  the new view is as good, 0.920 against 0.906 on eight seeds), and a weight of its own per method would need the
  weight to move into the method slot. Details in `findings/new-models-in-use-2026-12.md`, section 2.
- Every base passes on every session option. The options of an estimator's (iterative, trainer, one-call) and an
  agent's session derive from trace's `SessionOptions` with an `Omit` of only `config` and `data`, the base spreads
  what the caller gave and fills in the rest, and `estimator/bases/session-options.test-d.ts` fails when trace gains an
  option a base neither takes nor lists as its own. The default interval is the session's, over the steps the session
  runs, no longer the estimator's budget. Decision: the way to keep no checkpoints is the existing `past: false`
  (now on agents too), not a new value of `checkpointEvery` (0 or `'off'`). For: one switch, with one meaning across
  trace and the bases, and its replay from the start is already tested. Against: two options to read for one
  question; `checkpointEvery` now refuses anything but a positive whole number and its message names `past: false`.
- BART samples several chains (`chains`, default 4) and reports `bart/rhat` and `bart/ess`, the library's
  rank-normalised R-hat and bulk ESS of the noise over the chains' kept draws. Decision: four chains of 50 draws by
  default (`draws` is now per chain). For: Vehtari et al. (2021) recommend four chains for R-hat; on Friedman's
  function the 90% intervals hold the truth on 0.96 to 0.97 of fresh rows against 0.78 to 0.81 for the old single
  chain of 200, with a lower error, and the same 200 draws for a prediction. Against: twice the time of the old default
  (each chain burns in on its own; 6.4 s against 3.3 s on 200 rows), and R-hat is of the noise only: the fitted
  function at each row is not tracked (it would put the fit of every draw in the state that checkpoints copy). The
  noise's R-hat was above 1.29 in every unmixed run, so it does flag them. `bartAlgorithm` keeps one chain by default.

- Dataset truth is typed per generator: `Truth<Latents, Extra>`, `DatasetGenerator<D, T>`, `generate` and
  `generatorEntry`/`loadDataset` carry the generator's truth type, and `TruthOf<G>` names it. Decision: type it on
  the generator and the entry made from it, not on the registry by name. For: no cast where a generator is used
  directly, which is how examples and tests use them, and a typed generator still fits every catalogue. Against: an
  entry looked up by name in `datasetRegistry` has the open record, and only `seasonalSeries` and `survivalData`
  are typed so far; the other generators are typed as they are touched. The survival generator already existed
  (`survivalData`); it was extended with late entry rather than duplicated.

- The recorder's dropped messages: the cause is the filter of `policies.minimal`, the policy of a run given none
  (`messages: false`). Decision: keep the default and make the drop loud. The run event lists the message kinds its
  policy keeps (`recordedMessages`, only when the algorithm declares messages and the policy does not keep them all),
  and `messages(run, kind)` throws when the run left `kind` out, instead of returning an empty list. For: message
  channels are opt-in by design, like the typed observables (`tpeAlgorithm`'s `params`, an agent's `rl/action`;
  three tests hold that contract), and keeping them by default was measured over the 208 algorithms of the
  observability tables that send any: tapes grew by half in total (2.35 MB to 3.52 MB), by a fifth at the median,
  and 30 to 50 times for belief propagation, variational message passing and EP, which send one message per edge per
  sweep; RRT* nearly doubled. Against: a raw run still has to ask for its messages, and a reader that throws can stop
  a page that reads a kind it never subscribed (none of the library's panels do: they read the kinds on the tape).
  Four tests that read an unrecorded kind as empty now expect the refusal; 31 example tapes gained the field and
  nothing else.

- The forests' probes are typed as the trees' are: `model/proximity` (dear) and `model/importances` of the random
  forests, the extra trees, the balanced forest and the quantile forest are a `ForestProbes` table (`forestFit` gives
  `probes` in place of `contract`), so `session.probe` returns `number[][]` and `number[]` and the casts in
  `forest.test.ts` are gone. No tape or run schema moved.

## Render and site on agent-lf3-site (2026-12-20)

- Axis titles stay inside the figure, and heatmaps fill their plotting box (render). `layout` in `charts/plot.ts` now
  measures the room an axis needs (its widest tick label, counting a non-ASCII character such as a superscript as one
  em, as zrender does without a canvas, and the gap ECharts leaves for the title) and grows the padding when the
  figure's is too small: the log axis of Guide page 9 had its title at x = -15 px, outside the SVG. The image of a
  heatmap is drawn at its pixel size and scaled by `scaleX`/`scaleY`, because zrender writes no
  `preserveAspectRatio`, so the default letterboxed a wide image into square cells.
- Nine Guide tour pages have an example each: `vision/canny`, `graph/communities`, `recommenders/implicit-als`,
  `pgm/likelihood-weighting`, `information/lz77`, `games/rock-paper-scissors`, `causal/forest`,
  `fairness/reduction` and `fields/image`. Decision on their controls: each comes from a table the library already
  has, the estimator's `hyperSpace` where there is one (implicit ALS), the method's `config` (`fitFieldMethod`), an
  algorithm slot's option table (`replicatorIntegrators`, `lz77Windows`), and otherwise the dataset generator's
  `knobs` (`treatmentEffects`, `biasedCredit`, `shapes`, `contextualSbm`, and `bayesNetSamples`' choice of
  textbook network). For: nothing is declared twice, `optionsOf` takes any dict space, and the batch needed no engine
  change. Against: a dataset's knobs change the problem rather than the method, so on four of the pages the reader moves
  the data, not the algorithm. An option table of their own for `cannyAlgorithm` (sigma, the two thresholds),
  `labelPropagationAlgorithm`, `causalForestAlgorithm` (trees, leaf size, honesty) and
  `exponentiatedGradientAlgorithm` (constraint, epsilon, bound) would let those controls be the method's; that is
  engine work, left open below.
- The panels of an example's figure no longer share clip paths. `chartToSvg` names every chart's clip paths and classes
  `zr0-...`, so on one page (the README figure, or the site's example page, which inlines each panel) every panel was
  clipped to the first panel's plotting box: the PSNR curve of `fields/image` stopped at step 315 of 400. `svgOf` in
  `examples/_shared/figure.tsx` now renames them by a hash of the chart's own text; eight figures changed where they
  had been cut (bijectors, BART, the Gaussian mixture, the two-moons network, the logistic model, motion planning, the
  one-class SVM, change points). A scene larger than its panel is shrunk to fit it.
- Every Guide page and every example was rendered headlessly in both colour modes and looked at (the Guide's `figure`
  or `scene` as `GuideView` draws it, page 7's clock at a late step; each example's `View` with its default run, as the
  site's example page draws it). Fixed: sixteen examples ignored the colour mode (`View` took no `mode`, so on the dark
  site they were white pages, and their charts were built in the dark default, so the README figures had pale text and
  black grid lines); they now take `mode` and pass it to the figure, the charts and their layers. Two Guide texts did not
  match their figures (page 24: friendships are the bright cells; page 32: the cells A* reached are the shaded ones in
  either mode). A log axis over ten decades or more is labelled every k-th decade (`logDecadeTicks`): ECharts' own log
  ticks jump from every decade to every tenth one, so page 9 and `optim/optimisers` showed two labels over twelve
  decades.

## Fixtures and open items on agent-lf4-dups (2026-12-21)

- Item 14 of the series (the three duplicate pairs and SVD++'s solver) was already done before this branch: RandAugment
  in `391941483`, the dual encoders in `29a0d3325`, the physics-informed networks in `e0cba8d73` (the copies removed,
  their options rebuilt on the kept files, the moves listed in the changelog), and `svdppRecommender`'s solver slot in
  `015ad5af0` (`svdppSolvers`: its own SGD beside every solver of `smoothSolvers`). Nothing was left to do.
- Reference fixtures. Counted as the estimators (`@index estimator`, 465) whose name no golden or reference test
  mentions: 196 before, 184 after. Thirteen gained one. New oracle cases: `linear/robust_m` (`robustLinearModel`
  against statsmodels' RLM, four norms: coefficients, scale and the weight of each row), `linear/negative_binomial`
  (`negativeBinomialRegression`, the dispersion estimated and fixed, against statsmodels), `linear/adaptive_lasso`
  (`adaptiveLasso` and `relaxedLasso` against scikit-learn's Lasso), `anomaly/density_detector`
  (`kernelDensityDetector` against scipy's `gaussian_kde`, with the leave-one-out training scores),
  `anomaly/matrix_profile_detector` (`matrixProfileDetector` against stumpy's `stump` and `aamp`) and a case of
  `learn/preprocessing/features` (`interactionFeatures` against scikit-learn's interaction-only polynomial). On
  fixtures that checked the function beneath: `coxRegression` (statsmodels' PHReg cases), `arimaForecaster` and
  `etsForecaster` (the ARIMA and ETSModel cases), `deming` (the total least squares cases, on the features divided
  by their error scales), `independentOutputs` and `makePipeline` (the scikit-learn cases of their wrappers).
  `goldenSuite` and `learnGolden` take `only`, the case functions a second suite over a fixture keeps. Every one
  matched at the first run except the statsmodels side of the dispersion (Newton gave NaN; BFGS is used), so no
  behaviour changed. Of the 184 left, most have no installed reference or none that can match: the probprog methods
  (about 60, pinned by the EP and VI digests and their validation suites), the neural networks and the randomised
  trees and ensembles (random initialisation or sampling; extra trees, quantile forests, BART, NGBoost), the rule
  learners, UMAP, TriMAP and PaCMAP, EBM, k-modes, ML-kNN, the label model and the other weak and semi-supervised
  learners (no package installed), and the robust high-breakdown fits (LTS, LMS, S and MM, random subsets).

- `leidenAlgorithm` on a clear block model (the open item of batch 3). Three causes, compared with the paper (Traag,
  Waltman and van Eck 2019) and with igraph's `leiden.c`, NetworkX's `leiden.py` and libleidenalg's `Optimiser.cpp`.
  (1) The 53 and 54 "communities" were not the partition: the state's `labels` held the refined parts (the nodes of
  the level graph) and the `communities` channel counted `level.n`; the partition was those parts mapped through
  `levelLabels`, which `leiden` (the function) did, so it always returned 3 communities with an adjusted Rand index of
  1 on keys 5 and 6. Now `labels` is the partition, as its doc says, the parts are a new field `nodes`, and the channel
  counts the communities. (2) The refinement drew its merges from exp(gain / theta) with the gain divided by the total
  weight m, so theta acted m times larger (900 on these graphs) and a singleton stayed alone about as often as it
  merged; igraph and NetworkX take the gain in edge weight (m times the change of modularity) and libleidenalg merges
  greedily. The gain is now in edge weight: the refined parts fall from 54 and 53 to 43 and 37. (3) A level after the
  first stopped when no node moved, before the refined parts had merged; the paper (and igraph, NetworkX) go on while
  the partition has fewer communities than the level graph has nodes. Without that stop, lambda 6 and degree 15 (key
  5) gives 3 communities and an adjusted Rand index of 0.88 against Louvain's 3 and 0.86, where it gave 5 and 0.78.
  Test: `graph/community.test.ts`. Decision: follow igraph and NetworkX on the scale of theta. For: the two references
  that sample agree, and theta then means the same on every graph. Against: the old scale explored more on small
  graphs; on the karate club the optimum (0.41979) is reached on 40 of 100 seeds against 45 before (NetworkX: 44), and
  seeds 0 to 9 all miss it, so the golden test's Leiden check now takes the best of 30 seeds instead of 10 (the
  evidence is NetworkX's own rate; ten seeds at 40% miss once in about 170 runs). The observability case of
  `leidenAlgorithm` runs on an eight-block model, since on the karate club the run now ends after two levels and the
  steps after its middle no longer depend on the seed. Not adopted: igraph's and leidenalg's repeated passes from the
  found partition (tried; no change on the karate club over 100 seeds).

- Option spaces for the four algorithms whose examples borrowed the dataset's knobs: `cannyKnobs` (vision/edges.ts:
  sigma, the two thresholds, quantiles, border), `labelPropagationKnobs` (graph/community.ts: weighted votes, the
  most sweeps), `causalForestKnobs` (causal/causal-forest.ts: trees, subsample, honesty, leaf size, depth, features per
  split, cross-fitting folds, clipping) and `exponentiatedGradientKnobs` (fairness/reduction-options.ts: the constraint
  as the `reductionConstraints` slot, epsilon, the violation allowed, rounds, step size). Each is a dict space with the
  function's defaults, in the form of `gibbsKnobs` and `streamKnobs`, and a test runs the algorithm on
  `defaults(space)` against no options. The examples' controls now come from them: canny (sigma, low and high
  threshold; a low threshold above the high one stops at it, as the detector refuses it), causal forest (fewest units in
  a leaf, honesty), the reduction (constraint, violation allowed). Their figures and tapes are unchanged at the
  defaults (`readme-examples-check`: 102 files match). Decision for `graph/communities`: its controls are the sweeps
  allowed (the method's) and the block model's `lambda`. For: asynchronous label propagation has no other parameter
  (NetworkX's takes the weight and the seed), and weighted votes do nothing on the unweighted block model, so the
  method's table alone gives one control. Against: one of the two controls still moves the data.

- Legends of exported figures ran their entries together (`games/rock-paper-scissors`: "population (replicator)"
  touched the next swatch). Cause, in render: with no canvas (Node, where `chartToSvg` draws every example figure),
  zrender measures text by the widths of a narrow sans-serif, 107 px for that name at 11 px against the 117 px it
  takes in Inter, and ECharts places each legend entry by that width with a gap of 10 px. `chartToSvg` now gives
  ECharts the measure the figure's own layout uses (`textWidth` in `charts/_header.ts`, which places the header and
  wraps the legend, and which the scene backend draws with), keeping an em for a CJK character because zrender reads
  the height of a line from one. In a browser the canvas still measures. Test: `svg/export.test.ts`, which fails
  without the change. The legend boxes of the ECharts reference pictures (`packages/render/fixtures/spec/*.echarts.svg`,
  15 files) are regenerated: their text widths now equal those of the scene pictures beside them, which did not
  change. 30 example figures move (legends and titles placed by the new widths); looked at in PNG: the simplex,
  optimisers, forecast, BART, ROC, cross-validation and Kalman figures. The label "equilibrium" beside the marker
  at the centre sat on the learners' path, which spirals round that point in every frame, so no place beside the marker
  stays clear; the example names the equilibrium in the panel's title instead. Seen in passing, not changed: the
  Kalman example's legend lists "estimate 0" to "estimate 6", one entry per faded segment of its trail.

## Notes and leftovers on agent-lf5-notes (2026-12-21)

- The full VI digest (item 16) had not run since its baseline of 2026-11-14. It ran once, niced, in twelve slices by
  difficulty: 2,697 cells in about 29 minutes, not the 3.8 hours expected. It moved in 3,725 places. Every family of
  moves was bisected on probe cells over the commits since the baseline (into merges where one was found): svgd and
  svi-graph threw on every target since the session refuses option names its method does not declare (`0a004acc7`),
  because the suite's default row offered every kind `learningRate` and `numParticles`; `runMethod` now passes a kind
  the names it declares, and both settings are back to the baseline but for last bits. The CUBO cells moved by its two
  deliberate fixes (`c0c087dad`, `58901fdff`); Pathfinder, the Laplace method, deterministic ADVI and the
  Laplace-started pairs by the initial-parameter search drawing from its step key (`f730a8168`, D1); Bayes by Backprop
  by the trainer's step keys (`cee4043e1`, D1); the rest by last-bit changes of the tensor kernels (pairwise sums, the
  softmax that divides by its sum, the tanh slope, fused softplus, EP running sums, the inverse from LU) carried through
  stochastic fits. With every move traced, the baseline was accepted. One verdict needed a gap: deterministic ADVI on
  the Cauchy location now fits a narrow hump (`deterministic-advi-one-hump`). On Node 24.24.0 the fast digest is
  bit-identical to the new baseline.
- The Node Maglev wrong numbers (item 17) are fixed upstream in Node 24.23.0; the probe and the counts are in
  `docs/observability/decisions.md`. Decision: pin Node 24.24.0 in `mise.toml` (CI reads it through mise) rather than
  pass `--no-maglev`. For: the probe gives the right numbers on 24.23.0 and 24.24.0 in every run where 24.22.1 failed
  in nearly all, a flag cannot reach the browser or a user's Node, and `NODE_OPTIONS` refuses it; the fast VI digest is
  bit-identical on 24.24.0. Against: everyone runs `mise install` once, and which of the three V8 backports fixed it is
  not known, so a later Node could bring a similar fault back (the probe in the decisions record is the check).

## The last engine items on agent-lo1-engine (2026-12-21)

- EP cache key (the recommendation of `docs/probprog/ep.md` section 6). `memoKey` in `message-passing/core/_messages.ts`
  writes an operator's inputs to 12 significant digits (`keyOf(value, digits)`), and every operator that cached under the
  exact `keyOf` uses it: the pair row, the triple, the GPLVM row, the multiclass site and row, the Gaussian chain and the
  precision tilt. The cavities of one factor's ports differ only in their last bits, so the exact key computed the same
  integral again: `student-t-full-learned` 1.56 s to 1.11 s, `ordinal-probit-cuts-learned` 0.121 s to 0.103 s
  (`ep-perf --only`). Scoped EP digest of the 31 items whose graphs use these operators: the evidence moved in the last
  digits in five (relative 4e-14 or less), and in `circular-data` and `circular-means` the count of updates skipped on an
  improper cavity moved with the posteriors identical to the bit; those lines of the baseline were replaced by the
  recomputed ones and the scoped check passes at `--bits`. Decision: one rule for every operator, in the shared key, not
  a precision per operator. For: one place, and the measured saving needs no tuning. Against: the two covariance groups
  keep their own rounding (`tiltKey`, relative to the largest entry of each argument, which also merges a zero that comes
  back as 1e-17); folding them in would move their digests for no measured gain.
- The flaky property "reports a feasible optimum on random near-tied games" (optim). A search of 50,000 cases (ten seeds)
  found 25 where `linprog` failed, most of them returning `infeasible` for a feasible program (every correlated
  equilibrium program is feasible): about 3% of the test's runs of 60 cases. Three causes in `lp-simplex.ts`: the ratio
  test broke ties of 0 on a degenerate vertex by the basis index, so it pivoted on entries of 1e-6 beside entries of 1 and
  reached bases whose clean tableau had reduced costs of 1e11; a basic value of -1e-17 (rounding) won the ratio test with
  its negative ratio and the pivot stepped backwards, pushing other basic values to -2e-5; and a row with a negative value
  and no negative entry was taken as a proof of infeasibility, though the system of either phase is feasible by
  construction. Fixed: ties go to the largest pivot under Dantzig's rule (Bland's rule keeps the smallest index, its
  guarantee against cycling), a value within the tolerance below zero counts as zero, and that row now ends the run with
  `numerical difficulties`. `linprog` tries Bland's rule with the pivot floor before Bland's rule without it, and takes
  `infeasible` when two of the three simplex runs agree. The same search now fails once in 50,000 (all four methods give
  up on that program and `linprog` says `numerical difficulties`, not a wrong verdict), so the test's runs fail about
  once in 800. The two found programs are pinned as a plain test. Tried and dropped: Harris's two-pass ratio test and
  passing over weak pivots (no change in the count). One test edit, with its evidence: the simplex's duals on the
  `mixed-bounds` fixture now differ from HiGHS's, and the fixture is already listed as degenerate (duals not unique), so
  the simplex is held to the same check as the interior point there (stationarity and strong duality, which they pass).
- svi-cubo from a narrow start (`initScale` 0.1, seed 3 on the normal-mean model completed with a mean of -0.94 against
  0.44 and a tenth of the posterior's spread). Why the earlier fix missed it: the step scaled by the weights cures the
  batch's own normalisation, not an infinite bound; a guide that starts narrower than the posterior gets no signal to widen
  (the K-sample estimate of an infinite bound is finite and biased low), it kept its scale (so the floor did not fire), and it
  drifted slowly, so its smoothed bound fell below the run's best ELBO by 0.37 nats in 1000 steps, inside the sandwich's
  margin of 0.5. Fixed in the method: `cuboRunaway` reads 256 fresh draws of the guide every 100 steps (the runaway hook
  of `VariationalSpec` now gets a `RunawayProbe` with the step and the draws) and ends the run `diverged` when the Pareto
  k-hat of the importance ratios is above the larger of 1/n and 0.7 and the smoothed weights spread some coordinate more
  than n/(n - 1) times as widely as the guide does; for a normal guide and posterior both say the bound is infinite. On the
  normal mean from a scale of 0.1 all five seeds end `diverged` at step 100 (k-hat 0.81 to 0.99, spread ratio 2.3 to 4.3);
  the defaults, a rate of 0.05, four particles and two particles complete on five seeds each, as before. The scoped VI
  digest of the 35 `svi-cubo` cells: the clutter problem (wrong) and the banana (differs as declared, its guide 0.3 to 0.6
  of the target's spread) now end diverged, three cells that already ended diverged end sooner, the rest are identical to
  the bit; their lines of `vi-digest.json` were replaced by the recomputed ones and `vi-status.md` regenerated (every
  diverged cell is claimed by a gap). Decision: two readings that must agree. For: k-hat alone also fired on four cells
  that agree with the reference (the beta-Bernoulli coin, the label mixture, the stick-breaking mixture, the Student-t
  density), whose ratios have a heavy tail under any Gaussian guide however wide, and the spread ratio is what separates a
  guide narrower than the posterior from one that is wide but light-tailed. Against: a check costs 256 more particles every
  100 steps (about a sixth of a 16-particle run), it waits for step 100, and a fit that is wide but wrong (two particles,
  seed 1: mean 1.6, spread 1.5 times) still completes; the existing sandwich test passes, its run now ended by this test.
- Typed truth for every generator. All 167 generators of `lib/datasets` (none is registered from another domain)
  now declare their truth type: 153 more (besides `seasonalSeries` and `survivalData`) name their latents and
  further facts in an exported `<Name>Truth` beside the generator (`Truth<Latents, Extra>`, the fields read off what each generator returns, with knob pass-throughs given
  their knob's type), `copyTask`, `reverseTask` and `sortTask` share `StringTaskTruth`, and the 9 that fill
  neither (four graph families, Friedman 1 to 3, XOR, Hastie 10.2) are `BareTruth`. `data` gained `NoTruthFields` (a side with no
  field to read) and `BareTruth`, and `generate` takes the generator as one type parameter and returns
  `Generated<DataOf<G>, TruthOf<G>>`, so a list of different generators (`for (const g of [swissRoll, torus])`) still
  type-checks, with the union of their truths. The shared helpers pass the type through instead of erasing it:
  `finish` and `clustered` (classification, clustering), `withLazyBayesError`, `curveData` and `manifoldData` are
  generic in what they add, and the local truths are `satisfies Truth` instead of `: Truth`. Decision: one exported
  alias per generator, not a registry by name. For: `generate(twoViews).truth.extra?.loadingsA` is a `Tensor` with no
  cast, a wrong field name is a compile error (it found none in the apps or examples), and every catalogue still holds
  them all, since a typed generator is a `DatasetGenerator` of the open truth. Against: 154 more exported types on
  `omai-engine/datasets`, and code that read the open record with `const extra = truth.extra ?? {}` now gets `{}`; ten
  test files and `testing/rules.ts` were changed for that (annotating such a record as `TruthRecord`, or reading the
  typed field), with no change to what they check. Engine, render, meta, site, pocs and root tsc pass; the 52 test files
  of the touched code pass (447 tests), and the 268 examples of the changed files.
- Node 26 and the Maglev fault. The probe was rebuilt from the decisions record (it had not been kept) and run three
  ways. Plain process with `--experimental-transform-types`: 24.22.1 wrong in 7 of 10. Vitest, the way the tests run:
  24.22.1 right in 10 of 10, so the fault cannot be observed there and Node 26.15.1's 10 of 10 right runs prove nothing.
  JavaScript emitted by `tsc`: 24.22.1 wrong in 1 of 20 (right with `--no-maglev`), 26.15.1 right in 28 of 28, too weak
  a control to call it safe. Node 26 also cannot run the repository's scripts (no `--experimental-transform-types`).
  Decision: keep the pin on Node 24.24.0. For: no path both reproduces the fault reliably and runs on Node 26, and the
  repository does not support 26 anyway. Against: Node 26 stays unjudged until either the engine source runs under its
  type stripping (no parameter properties) or a path that reproduces the fault on 24.22.1 runs on 26; the record in
  `docs/observability/decisions.md` says how to rebuild the probe.
- The site in a real browser. Nobody had opened the Guide, the Examples or the gallery in a browser, so
  `scripts/site-smoke.ts` (`make site-smoke`) now visits every one of their pages in headless Chrome (the launcher of
  `thumbs.ts`, moved to `scripts/headless.ts` and shared), and records errors, failed requests, the figures drawn and
  whether pressing Play or moving a control changes the figure. 353 pages: no uncaught error, console error or failed
  request, before the fixes or after. Its first run marked 11 example pages as failing; that was the script (a live
  example runs only once on screen), fixed there. What it and the screenshots found, all fixed: the controls of an
  example showed "(none)" and NaN until moved, and the first press only chose the default (`ExampleView` now gives
  the controls the full values, defaults filled in); a sized figure on the Guide (pages 23 and 24, the vision and graph
  pages) lost its x axis to the frame's default 640 by 400 box; a failed live example showed "Running the example…"
  forever (it now says that it did not run, and why); a strip's cell values ran into each other once they were small
  (0.00841 in a 47 pixel cell), and are now written in as many digits, three at most, as the cell holds; and a
  contingency table's rates in a narrow column ran into the next column (the value now wraps under its name).
  Decision: the Guide reads the size a chart option was built for through a new public `optionSize(option)` in
  `omai-render/figure` and gives it to its `FigureFrame`, rather than `FigureFrame` or `Chart` sizing themselves
  from the option. For: the size is already recorded by every builder that pins its boxes in pixels, the change is one
  line on the one page that receives options without their figure, and the frame's size stays what its caller says.
  Against: another page that receives bare options must remember to call it; making the frame read the option would
  cover them all, but it would change how every existing frame is sized, and nothing else was found clipped. Left as
  they are (judged not defects): the maze path on Guide page 32 is drawn in the walls' ink and is hard to see, scenes
  sit at the top left of the frame, and six gallery pages show a control that changes nothing visible, by design (the
  controls section draws no figure, the mask's window applies only to the window mask, the pipeline's table shows the
  last stage, the transcript is HTML).

Still open:
- The EP cache key rounded to 12 digits (1b86a422a) was reverted before 0.1.20. On a mixture of two Gaussians whose
  components have the same prior (`gates-precisions.test.ts`), the components separate only through last-digit
  differences between their messages; the rounded key returns one cached result for both, so EP stays at the symmetric
  fixed point (both means equal). The scoped digest before it covered no such mixture. Rounding comes back after EP breaks
  the symmetry of exchangeable components on purpose (a seeded start of the switches' messages), not by rounding noise.
- The near-tied game above that no method of `linprog` solves (base `[-2,2,0,3,0,0,2,0,-3,1,2,2,1,-2,1,2,-1,-3]`,
  jitter `[-4,-5,-5,-3,-4,0,5,-4,-3,-2,-2,-1,-2,2,4,-2,-1,3]` in the property's terms): the interior point calls it
  unbounded, which its feasible set (a simplex) cannot be; the interior point's verdict reads only the sign of b'y, as
  scipy's legacy method does, and has no check of the ray.
- `metrics/roc` draws its contingency table as HTML in a `foreignObject`, which rsvg (and so the headless check) does
  not draw; it shows in a browser.
- Some sampler tests depend on the last bits of the arithmetic, which differ between macOS (arm64) and the Linux CI
  runner (x64): a resonant HMC trajectory, the NUTS funnel's divergences after warmup, a stalled GP line search. Their
  assertions now hold on both.
- The apps fix pass was stopped by the owner. Its removal of the four rejected pocs went into 0.1.19, and the site plan
  (`docs/design/site-guide-and-examples.md`) replaced the rest; both branches are removed.

## Reference fixtures on agent-lo3-fixtures (2026-12-21)

Counted as before: the estimators (`@index estimator`, 464) whose name no golden or reference test mentions. 184 by the
earlier count at the start of this branch, 180 by this one; 19 gained a reference fixture, and the 161 left are in the table below, each with why it has none and what checks it
instead. Searched first, and reused: the oracle cases and golden tests of the algorithms beneath each estimator
(`covariance/student_t`, `anomaly/isolation`, `cluster/subspace`, `mixture/semi_supervised`,
`timeseries/bocpd_detector`, `timeseries/auto`, `text/word_alignment`, `learn/preprocessing/time_features`), so most
estimators gained a suite over an existing fixture (`learnGolden` and `goldenSuite` with `only`) rather than a new case.

Fixtured (commits `5d6a7c634` to `c9bf0373a`, one per domain group):
- `linear`: `sgdRegressor` (scikit-learn's SGDRegressor, five settings), `multiTaskRidge` (scikit-learn's Ridge on the
  stacked design), `bayesianLogistic` (scikit-learn's LogisticRegression on prior-scaled columns, with the Laplace
  covariance, evidence and probit predictive in numpy), `bayesianOnlineLinear` (over `linear/bayesian`), `sEstimator`
  and `mmEstimator` (statsmodels' M-scale, RLMDetS and RLM), `ransacRegressor` (scikit-learn's RANSACRegressor).
- `covariance`, `anomaly`, `cluster`, `mixture`: `multivariateStudentTEstimator`, `extendedIsolationForest`,
  `sparseSubspaceClustering`, `semiSupervisedMixture` on their algorithms' fixtures; `changePointDetector` on a new
  case of `timeseries/bocpd_detector` (the detector's robust centre and noise, then BOCPD).
- `pgm`, `timeseries`: `wordAligner` (IBM models 1 and 2), `autoArimaForecaster` and `autoEtsForecaster`,
  `lagForecaster` (statsmodels' AutoReg).
- `learn`: `neighbourhoodLinkPredictor` (NetworkX's five link scores), `cyclicalEncoder`.
- `ensembles`: `quantileForest` (scikit-learn's regression tree and numpy's inverted-CDF quantile, with nothing drawn).

What the references found:
- **SGD's 'optimal' schedule was off by one step** (fixed). The engine used `1 / (alpha (t0 + t))`; scikit-learn's
  `_sgd_fast.pyx` uses `1 / (alpha (t0 + t - 1))`, so the first step was smaller. `sgdLearningRate` follows scikit-learn
  now; the coefficient of the 'optimal' case moved from 1.5528 to 1.7298, the reference's. One assertion of
  `sgd.test.ts` was changed to the new value, with scikit-learn's source as the evidence.
- **SGD's averaging with an L1 penalty** (documented choice). The engine keeps the exact mean of the iterates;
  scikit-learn's lazy average is exact for the gradient step and the L2 scaling but not after its L1 step, which writes the
  weights directly, so with elasticnet or L1 and `average` the two differ by about 1% (1.0873 against 1.0770). The
  `average` option's TSDoc says so, and the fixture's averaged case uses the L2 penalty.
- **The automatic ARIMA's grid case chose d = 1**, correctly: statsmodels' KPSS gives p = 0.037 on that series. A level
  series (ARMA(1,1) plus 2, KPSS p above 0.05) was added for the forecaster.
- **statsmodels' RLMDetS stops short of the S estimate**: its M-scale at its answer is 0.603963 against 0.603948 at the
  minimum (its tuning table rounds b to 0.1996 and MScale stops at a relative 1e-6). The engine's fast-S search reaches the
  minimum, so the reference is the minimiser of statsmodels' own M-scale (b half the largest rho, solved to 1e-14), found by
  scipy's Nelder-Mead from RLMDetS's answer; the MM case is RLM from there with the scale fixed. Both match at 1e-6.
- Everything else matched at the first run.

No reference, and what checks each instead. Every one has its own test file; the check named is what that file holds
beyond running (known answers in closed form, exhaustive optima, planted data with truth, property tests). Uses counts
imports and calls across the packages, apps and examples; within each domain the most used comes first.

| Estimator                           | Domain        | Why no reference                                                                                                 | Checked by                                                                                                                                                                                            |
| ----------------------------------- | ------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dynamicsEnsemble`                  | agents        | Neural network: random initialisation and minibatches; torch draws differently                                   | members given the weights of a linear system reproduce it, and a linear network recovers it from transitions (`agents/learned-dynamics.test.ts`)                                                      |
| `forecastResidualDetector`          | anomaly       | Composed of forecasters that are fixtured (ARIMA, ETS, lag)                                                      | planted anomalies in seasonal series (`anomaly/forecast-detector.test.ts`)                                                                                                                            |
| `deepSvdd`                          | anomaly       | The estimator draws its weights and trains with Adam                                                             | the deep SVDD algorithm is fixtured (`anomaly/deep_svdd`); planted anomalies (`anomaly/deep-svdd.test.ts`)                                                                                            |
| `halfSpaceTrees`                    | anomaly       | Random splits, subsets or draws with no seeded equivalent (river not installed)                                  | masses of the last window, the stream loop and the tensor walk agreeing to the bit, planted anomalies (`anomaly/half-space-trees.test.ts`)                                                            |
| `autoencoderDetector`               | anomaly       | Neural, random initialisation                                                                                    | planted data with truth (sources recovered, anomalies scored) (`anomaly/autoencoder-detector.test.ts`)                                                                                                |
| `causalPolicyTree`                  | causal        | econml not installed                                                                                             | held-out value equal to its own evaluation, and AIPW scores whose mean is the AIPW estimate (`causal/policy-tree.test.ts`)                                                                            |
| `kPrototypes`                       | cluster       | kmodes not installed                                                                                             | planted clusters, falling cost, Lloyd when every column is numeric (`cluster/k-prototypes.test.ts`)                                                                                                   |
| `consensusClustering`               | cluster       | Random splits, subsets or draws with no seeded equivalent                                                        | keyed reproducibility and planted structure (`cluster/consensus.test.ts`)                                                                                                                             |
| `deepEmbeddedClustering`            | cluster       | Neural, random initialisation                                                                                    | the DEC targets and soft assignments are fixtured (`cluster/deep_clustering`); planted clusters (`cluster/deep.test.ts`)                                                                              |
| `kModes`                            | cluster       | kmodes not installed                                                                                             | planted clusters, falling cost, Lloyd when every column is numeric (`cluster/k-prototypes.test.ts`)                                                                                                   |
| `timeContrastiveLearning`           | decomposition | Neural, random initialisation                                                                                    | planted data with truth (sources recovered, anomalies scored) (`decomposition/nonlinear-ica.test.ts`)                                                                                                 |
| `generalisedContrastiveLearning`    | decomposition | Neural, random initialisation                                                                                    | planted data with truth (sources recovered, anomalies scored) (`decomposition/nonlinear-ica.test.ts`)                                                                                                 |
| `permutationContrastiveLearning`    | decomposition | Neural, random initialisation                                                                                    | planted data with truth (sources recovered, anomalies scored) (`decomposition/nonlinear-ica.test.ts`)                                                                                                 |
| `node2vec`                          | embedding     | Random walks and SGD from a random start                                                                         | the vectors of the embedding functions beneath, and the loss per step (`embedding/estimators.test.ts`)                                                                                                |
| `hyperbolicEmbedding`               | embedding     | Random walks and SGD from a random start                                                                         | the vectors of the embedding functions beneath, and the loss per step (`embedding/estimators.test.ts`)                                                                                                |
| `bart`                              | ensembles     | MCMC over trees; no installed BART                                                                               | tree visits in proportion to the exact posterior with one tree and known noise (`ensembles/bart.test.ts`)                                                                                             |
| `ngboost`                           | ensembles     | ngboost not installed                                                                                            | the log score, CRPS, their gradients and Fisher information written out, and a planted growing spread (`ensembles/ngboost.test.ts`)                                                                   |
| `gradientBoostingSurvival`          | ensembles     | scikit-survival not installed                                                                                    | the Cox maximum-likelihood coefficient of a binary covariate, and the Breslow baseline (`ensembles/survival-boosting.test.ts`)                                                                        |
| `extraTreesRegressor`               | ensembles     | Random splits, subsets or draws with no seeded equivalent                                                        | keyed reproducibility and planted structure (`ensembles/forest.test.ts`)                                                                                                                              |
| `trAdaBoostClassifier`              | ensembles     | No package implements TrAdaBoost                                                                                 | the weight update and transfer on planted shifted data (`ensembles/tradaboost.test.ts`)                                                                                                               |
| `adaBoostRegressor`                 | ensembles     | Random splits, subsets or draws with no seeded equivalent                                                        | keyed reproducibility and planted structure (`ensembles/fits.test.ts`, `ensembles/boosting.test.ts`)                                                                                                  |
| `explainableBoostingRegressor`      | ensembles     | interpret not installed                                                                                          | cyclic boosting on planted additive data (R^2 above 0.99) with a falling training loss (`ensembles/boosting.test.ts`)                                                                                 |
| `extraTreesClassifier`              | ensembles     | Random splits, subsets or draws with no seeded equivalent                                                        | keyed reproducibility and planted structure (`ensembles/forest.test.ts`)                                                                                                                              |
| `explainableBoostingClassifier`     | ensembles     | interpret not installed                                                                                          | cyclic boosting on planted additive data (R^2 above 0.99) with a falling training loss (`ensembles/boosting.test.ts`)                                                                                 |
| `randomTreesEmbedding`              | ensembles     | Random splits, subsets or draws with no seeded equivalent                                                        | keyed reproducibility and planted structure (`ensembles/forest.test.ts`)                                                                                                                              |
| `expectileGam`                      | gam           | pygam not installed                                                                                              | the Gaussian additive model at tau 0.5 and linear expectile regression for one unpenalised term (`gam/expectile.test.ts`)                                                                             |
| `svfm`                              | learn         | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`learn/svfm.test.ts`)                                                                                           |
| `mlKnn`                             | learn         | scikit-multilearn not installed                                                                                  | prior, likelihoods and posterior as the definition gives, and planted labels (`learn/ml-knn.test.ts`)                                                                                                 |
| `rakel`                             | learn         | Random label subsets or orders, no seeded equivalent (scikit-multilearn not installed)                           | the label powerset or the classifier chain when the subset or order is fixed, and keyed reproducibility (`learn/multilabel-ensembles.test.ts`)                                                        |
| `ensembleOfChains`                  | learn         | Random label subsets or orders, no seeded equivalent (scikit-multilearn not installed)                           | the label powerset or the classifier chain when the subset or order is fixed, and keyed reproducibility (`learn/multilabel-ensembles.test.ts`)                                                        |
| `s3vm`                              | learn         | No installed reference for these semi-supervised, noisy-label or NCE learners                                    | planted data with truth and the losses in closed form (`learn/semi-supervised.test.ts`, `learn/semi-supervised.marker.test.ts`)                                                                       |
| `selfPacedLearning`                 | learn         | No installed reference for these semi-supervised, noisy-label or NCE learners                                    | planted data with truth and the losses in closed form (`learn/self-paced.test.ts`)                                                                                                                    |
| `attributeClassifier`               | learn         | snorkel and the other weak-supervision packages not installed                                                    | planted sources, priors and bags with truth (`learn/zero-shot.test.ts`)                                                                                                                               |
| `coTraining`                        | learn         | No installed reference for these semi-supervised, noisy-label or NCE learners                                    | planted data with truth and the losses in closed form (`learn/semi-supervised.test.ts`, `learn/semi-supervised.marker.test.ts`)                                                                       |
| `coTeaching`                        | learn         | No installed reference for these semi-supervised, noisy-label or NCE learners                                    | planted data with truth and the losses in closed form (`learn/noisy-labels.test.ts`)                                                                                                                  |
| `stabilitySelection`                | learn         | Random splits, subsets or draws with no seeded equivalent                                                        | keyed reproducibility and planted structure (`learn/feature-selection.test.ts`)                                                                                                                       |
| `kanRegressor`                      | learn         | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`learn/kan.test.ts`, `learn/kan.planted.test.ts`)                                                               |
| `labelModel`                        | learn         | snorkel and the other weak-supervision packages not installed                                                    | planted sources, priors and bags with truth (`learn/weak-supervision.test.ts`)                                                                                                                        |
| `triTraining`                       | learn         | No installed reference for these semi-supervised, noisy-label or NCE learners                                    | planted data with truth and the losses in closed form (`learn/semi-supervised.test.ts`, `learn/semi-supervised.marker.test.ts`)                                                                       |
| `puClassifier`                      | learn         | snorkel and the other weak-supervision packages not installed                                                    | planted sources, priors and bags with truth (`learn/weak-supervision.test.ts`)                                                                                                                        |
| `multipleInstanceSvm`               | learn         | snorkel and the other weak-supervision packages not installed                                                    | planted sources, priors and bags with truth (`learn/weak-supervision.test.ts`)                                                                                                                        |
| `kMeansSmote`                       | learn         | Random synthetic samples; imbalanced-learn draws from its own generator                                          | the deterministic cleaning steps (Tomek links, ENN) are fixtured (`learn/preprocessing/resampling`) (`learn/preprocessing/oversampling.property.test.ts`)                                             |
| `labelProportionClassifier`         | learn         | snorkel and the other weak-supervision packages not installed                                                    | planted sources, priors and bags with truth (`learn/weak-supervision.test.ts`)                                                                                                                        |
| `kanClassifier`                     | learn         | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`learn/kan.test.ts`, `learn/kan.planted.test.ts`)                                                               |
| `largeMarginNearestNeighbour`       | learn         | metric-learn not installed                                                                                       | the hinge loss and gradient by finite differences, and planted metrics (`learn/metric-learning.test.ts`)                                                                                              |
| `smoteTomek`                        | learn         | Random synthetic samples; imbalanced-learn draws from its own generator                                          | the deterministic cleaning steps (Tomek links, ENN) are fixtured (`learn/preprocessing/resampling`) (`learn/preprocessing/imbalance.test.ts`)                                                         |
| `nceEstimator`                      | learn         | No installed reference for these semi-supervised, noisy-label or NCE learners                                    | planted data with truth and the losses in closed form (`learn/noise-contrastive.test.ts`)                                                                                                             |
| `rankingNceEstimator`               | learn         | No installed reference for these semi-supervised, noisy-label or NCE learners                                    | planted data with truth and the losses in closed form (`learn/noise-contrastive.test.ts`)                                                                                                             |
| `smoteEnn`                          | learn         | Random synthetic samples; imbalanced-learn draws from its own generator                                          | the deterministic cleaning steps (Tomek links, ENN) are fixtured (`learn/preprocessing/resampling`) (`learn/preprocessing/imbalance.test.ts`)                                                         |
| `leastMedianOfSquares`              | linear        | Random elemental starts; no installed implementation (robustbase is R)                                           | the exact optimum by trying every subset (LTS) or every pair (LMS) on small data (`linear/lms.test.ts`)                                                                                               |
| `leastTrimmedSquares`               | linear        | Random elemental starts; no installed implementation (robustbase is R)                                           | the exact optimum by trying every subset (LTS) or every pair (LMS) on small data (`linear/lts.test.ts`)                                                                                               |
| `forwardStagewise`                  | linear        | No prebuilt incremental forward stagewise                                                                        | the lasso path on an orthonormal design, and the end within a step of least squares (`linear/stagewise.test.ts`)                                                                                      |
| `umap`                              | manifold      | umap-learn, trimap and pacmap not installed; stochastic layout                                                   | the graph weights and losses against hand computation, and planted structure (`manifold/manifold.test.ts`, `manifold/trimap.test.ts`)                                                                 |
| `trimap`                            | manifold      | umap-learn, trimap and pacmap not installed; stochastic layout                                                   | the graph weights and losses against hand computation, and planted structure (`manifold/trimap.test.ts`)                                                                                              |
| `pacmap`                            | manifold      | umap-learn, trimap and pacmap not installed; stochastic layout                                                   | the graph weights and losses against hand computation, and planted structure (`manifold/pacmap.test.ts`)                                                                                              |
| `dirichletProcessMixture`           | mixture       | Collapsed Gibbs; scikit-learn has only the variational version                                                   | partitions visited in proportion to their exact posterior (`mixture/bayesian.test.ts`)                                                                                                                |
| `mlpClassifier`                     | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | with no hidden layer, logistic regression (penalty alpha / n) and ridge regression in closed form; the moons (`networks/mlp.test.ts`)                                                                 |
| `gcnClassifier`                     | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/node-classification.test.ts`)                                                                         |
| `semiSupervisedClassifier`          | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/semi-supervised-network.test.ts`)                                                                     |
| `conditionalVariationalAutoencoder` | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/conditional-vae.test.ts`)                                                                             |
| `byol`                              | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/self-supervised.test.ts`)                                                                             |
| `variationalAutoencoder`            | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/vae.test.ts`)                                                                                         |
| `neuralOdeClassifier`               | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/neural-ode.test.ts`)                                                                                  |
| `simclr`                            | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/self-supervised.test.ts`)                                                                             |
| `mlpRegressor`                      | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | with no hidden layer, logistic regression (penalty alpha / n) and ridge regression in closed form; the moons (`networks/mlp.test.ts`)                                                                 |
| `continualClassifier`               | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/continual.test.ts`)                                                                                   |
| `vectorQuantisedAutoencoder`        | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/vae.test.ts`)                                                                                         |
| `federatedClassifier`               | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/federated.test.ts`)                                                                                   |
| `fewShotNetwork`                    | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/few-shot-network.test.ts`)                                                                            |
| `sequenceModelTrainer`              | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/sequence-model.test.ts`)                                                                              |
| `imageClassifier`                   | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/image-classifier.test.ts`)                                                                            |
| `metricEncoder`                     | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/metric-encoder.test.ts`)                                                                              |
| `graphRegressor`                    | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/graph-classification.test.ts`)                                                                        |
| `bayesByBackpropRegressor`          | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/bayes-by-backprop.test.ts`)                                                                           |
| `physicsInformedNetwork`            | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/physics-informed-network.test.ts`)                                                                    |
| `bayesByBackpropClassifier`         | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/bayes-by-backprop.test.ts`)                                                                           |
| `lastLayerLaplaceEstimator`         | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`networks/laplace.test.ts`)                                                                                     |
| `progressiveKan`                    | networks      | Neural network: random initialisation and minibatches; torch draws differently                                   | learning planted or separable data; its layers and losses are fixtured against torch (`learn/kan.planted.test.ts`)                                                                                    |
| `graphCrfEstimator`                 | pgm           | pystruct not installed                                                                                           | the same fit as trainStructured on the same oracle and penalty, and planted labels (`pgm/structured/graph-crf-estimator.test.ts`)                                                                     |
| `epSpecMethod`                      | probprog      | Our message-passing engine; no installed library runs EP/VMP on these graphs                                     | the EP digest (ep-digest.json, every model against its reference posterior) and closed forms on conjugate graphs (`probprog/inference/mp.test.ts`)                                                    |
| `nutsMethod`                        | probprog      | Sampler; numpyro and pyro draw different streams, so no seeded equivalent                                        | posterior moments of conjugate and linear-Gaussian models within Monte Carlo error (`probprog/inference/nuts-method.test.ts`)                                                                         |
| `sviMethod`                         | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/inference/methods.test.ts`, `probprog/variational/methods/variational-loop.test.ts`) |
| `epGridMethod`                      | probprog      | Our message-passing engine; no installed library runs EP/VMP on these graphs                                     | the EP digest (ep-digest.json, every model against its reference posterior) and closed forms on conjugate graphs (`probprog/inference/ep-grid.test.ts`)                                               |
| `epMultiStartMethod`                | probprog      | Our message-passing engine; no installed library runs EP/VMP on these graphs                                     | the EP digest (ep-digest.json, every model against its reference posterior) and closed forms on conjugate graphs (`probprog/inference/ep-multistart.test.ts`)                                         |
| `laplaceMethod`                     | probprog      | A wrapper of fixtured optimisers on a program; no installed library runs our program format                      | the Gaussian or conjugate posterior in closed form (`probprog/variational/methods/laplace-method.test.ts`)                                                                                            |
| `vmpSpecMethod`                     | probprog      | Our message-passing engine; no installed library runs EP/VMP on these graphs                                     | the EP digest (ep-digest.json, every model against its reference posterior) and closed forms on conjugate graphs (`probprog/inference/mp.test.ts`)                                                    |
| `sbcMethod`                         | probprog      | A validation loop over other methods; its numbers are draws                                                      | ranks uniform on a calibrated model, and LFO against exact refits (`probprog/validation/sbc-method.test.ts`)                                                                                          |
| `hybridMethod`                      | probprog      | Our message-passing engine; no installed library runs EP/VMP on these graphs                                     | the EP digest (ep-digest.json, every model against its reference posterior) and closed forms on conjugate graphs (`probprog/inference/hybrid.test.ts`)                                                |
| `naturalGradientSviMethod`          | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-natural-method.test.ts`)                                     |
| `bayesianGamMethod`                 | probprog      | A composed model; its inference is the EP and NUTS methods above                                                 | its own tests and the EP digest (`probprog/models/bayesian-gam.test.ts`)                                                                                                                              |
| `gibbsMethod`                       | probprog      | Sampler; numpyro and pyro draw different streams, so no seeded equivalent                                        | posterior moments of conjugate and linear-Gaussian models within Monte Carlo error (`probprog/inference/methods.test.ts`, `probprog/inference/channels.test.ts`)                                      |
| `pathfinderMethod`                  | probprog      | A wrapper of fixtured optimisers on a program; no installed library runs our program format                      | the Gaussian or conjugate posterior in closed form (`probprog/variational/methods/pathfinder-method.test.ts`)                                                                                         |
| `relaxedSviMethod`                  | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-discrete-methods.test.ts`)                                   |
| `temperingMethod`                   | probprog      | Sampler; numpyro and pyro draw different streams, so no seeded equivalent                                        | posterior moments of conjugate and linear-Gaussian models within Monte Carlo error (`probprog/inference/tempering-method.test.ts`)                                                                    |
| `neuralPosteriorMethod`             | probprog      | Neural density estimator trained by SGD from a random start (sbi not installed)                                  | recovery of a conjugate posterior and calibration (`probprog/sbi/npe.test.ts`)                                                                                                                        |
| `cuboSviMethod`                     | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-divergence-methods.test.ts`)                                 |
| `discreteSviMethod`                 | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-discrete-methods.test.ts`)                                   |
| `graphSviMethod`                    | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-graph-method.test.ts`)                                       |
| `stickingTheLandingMethod`          | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-extra-methods.test.ts`)                                      |
| `gaussianMethod`                    | probprog      | Exact; wraps engines already fixtured (Kalman, conjugate updates, enumeration)                                   | closed forms and the engine it wraps, to the bit (`probprog/inference/methods.test.ts`, `probprog/inference/channels.test.ts`)                                                                        |
| `nestedMethod`                      | probprog      | Monte Carlo; no seeded equivalent                                                                                | posterior moments and evidence of conjugate models within Monte Carlo error (`probprog/inference/nested-method.test.ts`)                                                                              |
| `temperedSmcMethod`                 | probprog      | Monte Carlo; no seeded equivalent                                                                                | posterior moments and evidence of conjugate models within Monte Carlo error (`probprog/inference/methods.test.ts`, `probprog/inference/channels.test.ts`)                                             |
| `traceGraphSviMethod`               | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-extra-methods.test.ts`)                                      |
| `abcSmcMethod`                      | probprog      | Monte Carlo; no seeded equivalent                                                                                | posterior moments and evidence of conjugate models within Monte Carlo error (`probprog/inference/methods.test.ts`, `probprog/inference/channels.test.ts`)                                             |
| `emMethod`                          | probprog      | A wrapper of fixtured optimisers on a program; no installed library runs our program format                      | the Gaussian or conjugate posterior in closed form (`probprog/inference/methods.test.ts`, `probprog/inference/channels.test.ts`)                                                                      |
| `hmcMethod`                         | probprog      | Sampler; numpyro and pyro draw different streams, so no seeded equivalent                                        | posterior moments of conjugate and linear-Gaussian models within Monte Carlo error (`probprog/inference/mcmc-methods.test.ts`)                                                                        |
| `particleFilterMethod`              | probprog      | Monte Carlo; no seeded equivalent                                                                                | posterior moments and evidence of conjugate models within Monte Carlo error (`probprog/inference/methods.test.ts`, `probprog/inference/channels.test.ts`)                                             |
| `straightThroughSviMethod`          | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-discrete-methods.test.ts`)                                   |
| `ellipticalSliceMethod`             | probprog      | Sampler; numpyro and pyro draw different streams, so no seeded equivalent                                        | posterior moments of conjugate and linear-Gaussian models within Monte Carlo error (`probprog/inference/mcmc-methods.test.ts`)                                                                        |
| `importanceMethod`                  | probprog      | Monte Carlo; no seeded equivalent                                                                                | posterior moments and evidence of conjugate models within Monte Carlo error (`probprog/inference/methods.test.ts`, `probprog/inference/channels.test.ts`)                                             |
| `structuredSviMethod`               | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-guide-methods.test.ts`)                                      |
| `vimcoSviMethod`                    | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-discrete-methods.test.ts`)                                   |
| `conjugateMethod`                   | probprog      | Exact; wraps engines already fixtured (Kalman, conjugate updates, enumeration)                                   | closed forms and the engine it wraps, to the bit (`probprog/inference/methods.test.ts`, `probprog/inference/channels.test.ts`)                                                                        |
| `rwmMethod`                         | probprog      | Sampler; numpyro and pyro draw different streams, so no seeded equivalent                                        | posterior moments of conjugate and linear-Gaussian models within Monte Carlo error (`probprog/inference/mcmc-methods.test.ts`)                                                                        |
| `amortisedSviMethod`                | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-guide-methods.test.ts`)                                      |
| `deterministicSviMethod`            | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-deterministic-method.test.ts`)                               |
| `traceEnumSviMethod`                | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-extra-methods.test.ts`)                                      |
| `forwardKlSviMethod`                | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-divergence-methods.test.ts`)                                 |
| `mixtureSviMethod`                  | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-guide-methods.test.ts`)                                      |
| `svgdMethod`                        | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svgd-method.test.ts`)                                            |
| `bpSpecMethod`                      | probprog      | Our message-passing engine; no installed library runs EP/VMP on these graphs                                     | the EP digest (ep-digest.json, every model against its reference posterior) and closed forms on conjugate graphs (`probprog/inference/mp.test.ts`)                                                    |
| `enumerationMethod`                 | probprog      | Exact; wraps engines already fixtured (Kalman, conjugate updates, enumeration)                                   | closed forms and the engine it wraps, to the bit (`probprog/inference/methods.test.ts`, `probprog/inference/channels.test.ts`)                                                                        |
| `stateSpaceFilterMethod`            | probprog      | Exact; wraps engines already fixtured (Kalman, conjugate updates, enumeration)                                   | closed forms and the engine it wraps, to the bit (`probprog/inference/state-space-methods.test.ts`)                                                                                                   |
| `boostedSviMethod`                  | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-boosted-method.test.ts`)                                     |
| `conjugateNaturalSviMethod`         | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-natural-method.test.ts`)                                     |
| `fDivergenceSviMethod`              | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-divergence-methods.test.ts`)                                 |
| `cheesMethod`                       | probprog      | Sampler; numpyro and pyro draw different streams, so no seeded equivalent                                        | posterior moments of conjugate and linear-Gaussian models within Monte Carlo error (`probprog/inference/chees-method.test.ts`)                                                                        |
| `particleGibbsMethod`               | probprog      | Sampler; numpyro and pyro draw different streams, so no seeded equivalent                                        | posterior moments of conjugate and linear-Gaussian models within Monte Carlo error (`probprog/inference/pmcmc-methods.test.ts`)                                                                       |
| `sliceMethod`                       | probprog      | Sampler; numpyro and pyro draw different streams, so no seeded equivalent                                        | posterior moments of conjugate and linear-Gaussian models within Monte Carlo error (`probprog/inference/mcmc-methods.test.ts`)                                                                        |
| `tailAdaptiveSviMethod`             | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-divergence-methods.test.ts`)                                 |
| `bridgeSamplingMethod`              | probprog      | Monte Carlo evidence estimate; no seeded equivalent                                                              | the closed-form evidence of a conjugate model within Monte Carlo error (`probprog/inference/evidence-methods.test.ts`)                                                                                |
| `importanceEvidenceMethod`          | probprog      | Monte Carlo evidence estimate; no seeded equivalent                                                              | the closed-form evidence of a conjugate model within Monte Carlo error (`probprog/inference/evidence-methods.test.ts`)                                                                                |
| `pmmhMethod`                        | probprog      | Sampler; numpyro and pyro draw different streams, so no seeded equivalent                                        | posterior moments of conjugate and linear-Gaussian models within Monte Carlo error (`probprog/inference/pmcmc-methods.test.ts`)                                                                       |
| `leaveFutureOutMethod`              | probprog      | A validation loop over other methods; its numbers are draws                                                      | ranks uniform on a calibrated model, and LFO against exact refits (`probprog/validation/model-checks.test.ts`)                                                                                        |
| `collapsedSviMethod`                | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-collapsed-method.test.ts`)                                   |
| `renyiSviMethod`                    | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-extra-methods.test.ts`)                                      |
| `semiImplicitSviMethod`             | probprog      | Stochastic optimisation of a variational bound; pyro and numpyro draw different streams                          | the VI digest (vi-digest.json against reference posteriors) and recovery of exact Gaussian posteriors (`probprog/variational/methods/svi-semi-implicit-method.test.ts`)                               |
| `abcRejectionMethod`                | probprog      | Monte Carlo; no seeded equivalent                                                                                | posterior moments and evidence of conjugate models within Monte Carlo error (`probprog/inference/methods.test.ts`, `probprog/inference/channels.test.ts`)                                             |
| `steppingStoneMethod`               | probprog      | Monte Carlo evidence estimate; no seeded equivalent                                                              | the closed-form evidence of a conjugate model within Monte Carlo error (`probprog/inference/evidence-methods.test.ts`)                                                                                |
| `thermodynamicIntegrationMethod`    | probprog      | Monte Carlo evidence estimate; no seeded equivalent                                                              | the closed-form evidence of a conjugate model within Monte Carlo error (`probprog/inference/evidence-methods.test.ts`)                                                                                |
| `sequentialNeuralPosteriorMethod`   | probprog      | Neural density estimator trained by SGD from a random start (sbi not installed)                                  | recovery of a conjugate posterior and calibration (`probprog/sbi/sequential.test.ts`)                                                                                                                 |
| `svdppRecommender`                  | recommenders  | Random initial factors (implicit and surprise not installed); the SVD++ step is fixtured with a fixed start      | the objective never rising and held-out ranking against popularity (`recommenders/recommender-factors.test.ts`)                                                                                       |
| `implicitAlsRecommender`            | recommenders  | Random initial factors (implicit and surprise not installed); the SVD++ step is fixtured with a fixed start      | the objective never rising and held-out ranking against popularity (`recommenders/recommender.test.ts`)                                                                                               |
| `lightGcnRecommender`               | recommenders  | Random initial embeddings, trained by SGD                                                                        | its loss is fixtured; held-out ranking (`recommenders/recommender-graph.test.ts`)                                                                                                                     |
| `cn2Classifier`                     | rules         | No rule-learning package installed (wittgenstein, corels, imodels)                                               | planted rule lists recovered, the exhaustive optimum for CORELS, textbook datasets (`rules/estimators.test.ts`)                                                                                       |
| `ripperClassifier`                  | rules         | No rule-learning package installed (wittgenstein, corels, imodels)                                               | planted rule lists recovered, the exhaustive optimum for CORELS, textbook datasets (`rules/estimators.test.ts`)                                                                                       |
| `decisionTableClassifier`           | rules         | No rule-learning package installed (wittgenstein, corels, imodels)                                               | planted rule lists recovered, the exhaustive optimum for CORELS, textbook datasets (`rules/estimators.test.ts`)                                                                                       |
| `oneRClassifier`                    | rules         | No rule-learning package installed (wittgenstein, corels, imodels)                                               | planted rule lists recovered, the exhaustive optimum for CORELS, textbook datasets (`rules/estimators.test.ts`)                                                                                       |
| `bayesianRuleListClassifier`        | rules         | No rule-learning package installed (wittgenstein, corels, imodels)                                               | planted rule lists recovered, the exhaustive optimum for CORELS, textbook datasets (`rules/estimators.test.ts`)                                                                                       |
| `corelsClassifier`                  | rules         | No rule-learning package installed (wittgenstein, corels, imodels)                                               | planted rule lists recovered, the exhaustive optimum for CORELS, textbook datasets (`rules/estimators.test.ts`)                                                                                       |
| `prismClassifier`                   | rules         | No rule-learning package installed (wittgenstein, corels, imodels)                                               | planted rule lists recovered, the exhaustive optimum for CORELS, textbook datasets (`rules/estimators.test.ts`)                                                                                       |
| `dtwKMeans`                         | timeseries    | tslearn not installed; DBA beneath it is fixtured                                                                | planted series clusters (`timeseries/dtw.test.ts`, `timeseries/channels.test.ts`)                                                                                                                     |
| `obliqueTreeClassifier`             | trees         | No installed oblique or soft trees                                                                               | planted oblique boundaries, and the soft tree tending to the hard one (`trees/oblique.test.ts`)                                                                                                       |
| `softTreeClassifier`                | trees         | No installed oblique or soft trees                                                                               | planted oblique boundaries, and the soft tree tending to the hard one (`trees/soft-tree.test.ts`)                                                                                                     |
| `classicTreeClassifier`             | trees         | No installed ID3, C4.5 or CHAID (scikit-learn is binary CART)                                                    | the textbook play-tennis tree and pruning cases (`trees/classic.test.ts`)                                                                                                                             |
| `hoeffdingTreeClassifier`           | trees         | river not installed                                                                                              | a planted threshold learnt from a stream, split only when the Hoeffding bound allows (`trees/hoeffding.test.ts`)                                                                                      |
| `extraTreeRegressor`                | trees         | Random splits, subsets or draws with no seeded equivalent (scikit-learn draws thresholds from its own generator) | keyed reproducibility, and monotone constraints held on a grid (property test) (`trees/decision-tree.test.ts`, `trees/constraints.test.ts`)                                                           |
| `extraTreeClassifier`               | trees         | Random splits, subsets or draws with no seeded equivalent (scikit-learn draws thresholds from its own generator) | keyed reproducibility, and monotone constraints held on a grid (property test) (`trees/decision-tree.test.ts`, `trees/constraints.test.ts`)                                                           |
| `obliqueTreeRegressor`              | trees         | No installed oblique or soft trees                                                                               | planted oblique boundaries, and the soft tree tending to the hard one (`trees/oblique.test.ts`)                                                                                                       |
| `softTreeRegressor`                 | trees         | No installed oblique or soft trees                                                                               | planted oblique boundaries, and the soft tree tending to the hard one (`trees/soft-tree.test.ts`)                                                                                                     |
| `randomizedSearchCv`                | tune          | Random splits, subsets or draws with no seeded equivalent                                                        | keyed reproducibility and planted structure (`tune/wrappers.test.ts`)                                                                                                                                 |
