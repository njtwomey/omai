# Typed, opt-in channels

What a model can report while it fits and while it predicts, declared in one place with the type of every value, and
recorded only when somebody asks. The support is in `lib/trace/shapes.ts`, `lib/trace/channels.ts` and
`lib/learn/bases/observable.ts`. It sits on the log contract of the audit beside this file: a channel is a path of the
contract, so it is logged, recorded and replayed like any other. `lib/trace/observable-method.ts` adds channels to a
`Method` (the inference methods of `probprog`, section 1.3), `lib/learn/bases/observable.ts` wraps the iterative base,
`lib/learn/bases/observable-direct.ts` the estimators fitted in one call, `lib/learn/bases/observable-trainer.ts` the
networks on the trainer base, and `lib/learn/bases/_observed.ts` holds what they share.

## 1. Using it

```ts
const estimator = decisionTreeClassifier({ maxDepth: 3 }).withObservables({
  fit: { 'tree/search': true },
  predict: { 'query/path': true },
})
const model = estimator.fit(data)
// Typed as SplitSearchNode. A channel that was not switched on does not compile.
const search = model.observed['tree/search']
const query = model.query(x)
const predicted = query.predicted
const probabilities = query.proba
const path = query.observed['query/path']
// The query channels can be chosen again after the fit.
const quiet = model.withObservables({ predict: {} })
```

### 1.1 The keys

An estimator lists what it can report, by phase and by name.

```ts
const knn = kNeighboursClassifier()
const votes = knn.channels.predict['query/votes']
// name, phase, written ('once' or 'perStep'), description, type
const description = votes.description
```

`FitKey<typeof knn>` and `PredictKey<typeof knn>` (from `omai-engine/estimator`) are the names of a phase as a union of
literal strings, for a name held in a variable.

```ts
const key: PredictKey<typeof knn> = 'query/votes'
const query = knn.withObservables({ predict: 'all' }).fit(data).query(x)
// Typed as the value of query/votes
const value = query.observed[key]
```

| where                                        | an editor lists                            | a name it does not have                                      |
| -------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------ |
| `withObservables` on an estimator or a model | the names of the phase, quoted or not; all | does not compile, and neither does a name of the other phase |
| `observed['…']` on a fit and on a query      | the names switched on                      | does not compile, and neither does a name that is off        |
| `channels.fit['…']`, `channels.predict['…']` | every name of the phase                    | does not compile                                             |
| a `FitKey` or `PredictKey` variable          | every name of the phase                    | does not compile                                             |
| `logs` of `fit` and `session`                | the fit channels and the paths of the base | does not compile                                             |

`timing` is a name of both phases (section 1.2). `'all'` leaves it off, so under `'all'` a key variable is typed
`Exclude<PredictKey<typeof knn>, 'timing'>`.

`FitKey` and `PredictKey` are every declared name, on or off. A `const` given one name is that name to the compiler, so
`observed[key]` compiles when that channel is on. A parameter typed `PredictKey<typeof knn>` can be any of the names, so
`observed[name]` compiles only when all of them are on. For a partial choice type the parameter as
`keyof typeof query.observed`. A `string` never indexes `observed` or `channels`.

The lists an editor shows come from the language server, not from the type checker, and a changed signature can lose
them while every compile test still passes. `lib/learn/bases/observable.editor.test.ts` asks the server.

Three things take any string, so a wrong name is found only when the code runs or not at all: a pattern in `logs`
(`'tree/*'`), the `logs` of `method(data).session()` for a path under `solver/`, and a tape read by name
(`metricSeries(run, name)`). `readChannel` throws for a name its table does not have.

### 1.2 Timing

Every model has a `timing` channel on both phases, to see where a fit or a query spends its time. A record is a label, a
start in milliseconds and a duration in milliseconds. It is off by default, and then nothing is measured.

The library reads no clock, so the switch is the clock. `{ timing: true }` does not compile.

```ts
const clock = () => performance.timeOrigin + performance.now()
const timed = kNeighboursClassifier().withObservables({
  fit: { timing: { clock } },
  predict: { timing: { clock } },
})
const model = timed.fit(data)
// { kind: 'series', steps, values: [{ label: 'init', start, duration }, ...] }
const fitTimes = model.observed.timing
const queryTimes = model.query(x).observed.timing
```

A clock from `performance.timeOrigin + performance.now()` gives starts that two processes can compare. A test passes a
counter.

| phase   | recorded without the model doing anything                                            |
| ------- | ------------------------------------------------------------------------------------ |
| fit     | `init`, each `step` of the algorithm, `conclude`, and `fit` for the whole of it      |
| predict | each step of the query chain under its label, and `query` for the whole of the query |
- A model times a finer part with `ctx.span(label, f)` in an algorithm, `report.span(label, f)` in a one-call fit and
  `step.span(label, f)` in a query chain. With timing off each one only runs `f`.
- `timing: { clock, every: 10 }` thins the step records as a `Log` does. `init`, `conclude` and `fit` are always kept.
- A timed query computes every answer at once, asked for or not, so that `query` is the time of all of it.
- A session takes the same option: `session(method, { timing: { clock } })`.
- Timings differ between runs. They are on the tape and survive saving it to JSON, and nothing that compares tapes,
  golden files or example output reads them.

### 1.3 Methods

A `Method` has no model and no query: it has fit channels only, and they are read from a run.

```ts
const method = nutsMethod(model).withObservables({ fit: { 'mcmc/energy': true } })
const run = session(method, { steps: 400, mode: 'eager' }).run()
// { kind: 'series', steps, values }: the energies of the chains, a tensor at each step
const energy = method.observed(run)['mcmc/energy']
// The listing, as for an estimator.
const description = nutsMethod(model).channels.fit['mcmc/energy'].description
```

`observableMethod(method, table)` adds this to any method. A method keeps recording its default paths with nothing
switched on, so the tapes that pages and renderers read are unchanged, and `withObservables` records the chosen channels
beside them. A session given its own `logs` records what they say. A method made from a kind given by name
(`bayesianGamMethod`, and the methods of `methodKinds` once held as `AnyInferenceMethod`) has channels that the compiler
does not know.

### 1.4 Plain algorithms

An algorithm with no estimator or method keeps its code. A table beside it names what its run already writes, and
`observedRun` (`lib/trace/observed-run.ts`) runs it with the chosen channels.

```ts
const out = observedRun(pagerankAlgorithm(g), powerChannels, { x: true }, { maxSteps: 100 })
// Typed as TensorSteps<'float64'>. observed.error does not compile: it was not switched on.
const scores = out.observed.x.values
```

With nothing chosen this is `runAlgorithm`. With a `tracer` of the caller's, its tape holds what it held before, and
the chosen channels beside it. With a `policy` too, the policy says what is recorded, and reading a chosen channel it
leaves out throws. A chosen channel that the algorithm reports once, as its run ends (`conclude`: `tree/search`), is
written as a session writes it.

To give an algorithm a table:
1. Write the interface of its channels and the `ChannelTable` of it beside the algorithm.
2. Declare the names in the factory's return type: `Algorithm<State, keyof Channels>`.
3. Annotate `observe` with `ObservationOf<Channels>`, when it has one.
4. Add a row to the domain's test (`testing/algorithm-channels.ts`).

| mistake                                                    | found                                         |
| ---------------------------------------------------------- | --------------------------------------------- |
| a table with a name too many or too few for the algorithm  | by the compiler                               |
| a table whose kind or dtype differs from its interface     | by the compiler                               |
| `ctx.log` of a name the algorithm does not declare         | by the compiler                               |
| an annotated `observe` with an extra name, or a wrong kind | by the compiler                               |
| an unannotated `observe` with an extra name                | by the row's test: TypeScript lets it through |
| a declared name that is never written                      | by the row's test                             |
| `ctx.log` of a value of another kind than the table says   | when read, by `readChannel`, and by the test  |

A family of paths, whose names come from the parameters or the caller, is one name ending in `*` in the table
(`params.*`), read as a map from the rest of the path to its value; the algorithm declares it as that name or as the
template (`params.${string}`). Paths a caller adds to a wrapper (`averagingAlgorithm`, `loggedSolver`,
`alternatingAlgorithm`) are added to the table beside the wrapper's own. Section 6.1 lists the tables built from the arguments of an algorithm,
and 6.2 what has no table.

## 2. The rules

1. Nothing is observed by default. A converted model with nothing switched on writes no channel and computes nothing
   for one. `model.run` is empty, and so is a metric read from it. The one exception is a network trainer
   (`observableTrainer`): a fit with nothing switched on records its training curves (`train/loss`, and with validation
   rows `eval/loss` and the `eval/` metrics once an epoch), so the `curves` record is always in its exposition.
   `observed` is still empty, and a channel switched on is recorded beside the curves. `explain: false` records none.
   The other exception is a method (section 1.3), which records its default paths as it did before.
2. A channel is declared once, in the table of its model: its name, whether it is written once or at every step, a
   description and its value type. `estimator.channels` lists them by name (section 1.1).
3. Fit and predict have separate tables. A fit channel is on the fit tape (`model.run`), a predict channel on the tape
   of its query (`query.run`).
4. `withObservables` returns a new estimator. It replaces the whole choice. `.with(hyperparameters)` keeps it. A choice
   is not a hyperparameter and is never searched over.
5. A choice is `true`, `false` or a `Log` (to thin a channel written at every step). `'all'` switches on every channel of
   a phase. A choice made with a run-time boolean types the field as possibly absent.
6. Values are tensors: `int32` for indices and counts, `float64` for distances, probabilities and thresholds. A single
   number is a number. A channel written at every step is read as `{ steps, values }`.
7. A prediction is described once, as steps (search, neighbours, votes, label for kNN, walk, path, leaf, label for a
   tree). `query` and the plain verbs read the same steps, each computed at most once per query. No input is cached
   between calls.
8. A `logs` option given to `fit` or `session` still works and takes precedence over the fit choice.
9. A saved tape gives the same values back with their types. `readChannel(run, table, name)` validates every value it
   reads.
10. A channel that only some configurations write says which (`onlyWhen(when, channel)`, shown as `when` in
    `estimator.channels`). Switched on under another configuration, a series is empty.

What the compiler checks: the names, the phase, the type of what is read, that a model's table and its prediction steps
cover every declared channel with the declared dtype, and that a value written or returned by a step has the right dtype
and every field. What it does not check: the rank and dimensions of a tensor, and a record with an extra field. The
conformance test (`lib/learn/bases/observable.conformance.test.ts`) checks the shapes, and reading a channel rejects an
extra field.

### 2.1 Paths that depend on the solver

The solver is a hyperparameter chosen when the program runs, so the types cannot know which paths it writes. Three
choices were possible: types that depend on the solver, an error when a path the solver does not write is switched on,
and an empty series. The third is taken.
- For: one model type serves every solver, a search over solvers keeps its choice of channels, and a viewer draws an
  empty series as nothing.
- Against: asking for the learning rate of Newton's method is not an error. The channel's `when` says why it is empty.

## 3. Adding a channel

Add the type to the model's interface.

```ts
export interface TreePredictChannels {
  readonly 'query/path': TreePathTests
  readonly 'query/leaf': Tensor<'int32'>
  // The depth of the leaf each query reaches [queries].
  readonly 'query/depth': Tensor<'int32'>
}
```

Declare it in the table beside the interface. The table does not compile until it has the name with that type.

```ts
'query/depth': onceChannel('depth of the leaf of each query', valueTypes.int32(['queries']))
```

Then give it a value. A predict channel is a step of the model's chain, made with `step(label, compute)`, which keeps the
value and times it.

```ts
'query/depth': step('query/depth', () => depthsOf(walk()))
```

A fit channel is written by the algorithm. The function runs only when the channel is subscribed and due.

```ts
const write = channelWriter(ctx, TREE_GROW)
write('tree/depth', () => deepest(nodes))
```

A report made once, at the end of a run, goes in the algorithm's `conclude(state, ctx)` (`tree/search` is written
there).

Besides tensors, numbers, flags, text and records, a channel may hold a list (`valueTypes.list`), a value under each of
several names (`valueTypes.map`: the path ends in `*`, as in `svi/params/*`, and it is read back as one map a step) or
plain data whose fields differ from one value to the next (`valueTypes.json`).

For a method, the table is the fit table, the contract is made from it (`...channelSources(table)`, with the derived
paths beside it) and the method is returned through `observableMethod`. `testing/method-channels.ts` holds the checks.

## 4. Converting a model

1. Write the two interfaces (fit, predict) and their tables. A model with nothing to report while it fits has an empty
   fit table.
2. Replace the base: `iterative` with `observable`, `defineEstimator` with `observableEstimator`,
   `defineExplainedEstimator` with `observableExplained`, `defineTrainer` with `observableTrainer`. Remove the
   default `logs`.
3. Describe prediction as a chain, and build the verbs from it.
4. Write the fit channels with `channelWriter`, or with `report.at(step)` in a one-call fit.
5. Add a row to the conformance test of the domain (`testing/channels.ts` holds the checks). The checks hold every answer of a query to the verb that returns it (`predicted` to
   `predict`, `transformed` to `transform`, and so on).

```ts
return observable<Hyper, State, Params, Verbs, Path, ClassifierAnswers, FitChannels, PredictChannels>({
  name: 'my-model',
  kind: 'classifier',
  defaults,
  channels: { fit: FIT, predict: PREDICT },
  chain: (params) => (x, step) => {
    const score = step('query/score', () => scores(params, x))
    const predicted = step('predicted', () => labels(params, score()))
    const proba = step('proba', () => softmax(score()))
    return {
      answers: { predicted, proba },
      channels: { 'query/score': score },
    }
  },
  verbs: (params, _hyper, chain) => ({
    predict: (x) => chain(x).answers.predicted(),
    predictProba: (x) => chain(x).answers.proba(),
  }),
  // The algorithm, the hyperparameter space and the parameters stay as they were.
  algorithm,
  params,
})
```

A verb that takes more than the rows (an offset, the task of each row) is the last type argument of the base. The chain
receives it as its third argument, and `query(x, options)` takes it.

Type arguments are written out. The compiler does not infer a model's channel interfaces from its tables.

## 5. The channels of the converted models

Dimensions are named. `queries` is the number of rows asked about, `hits` the number of neighbours found within a
radius over all queries.

### Neighbour learners

| name               | phase   | written  | models                          | type                                                  | dimensions                    |
| ------------------ | ------- | -------- | ------------------------------- | ----------------------------------------------------- | ----------------------------- |
| `solver/rows`      | fit     | per step | all four                        | int32 number                                          | one per step                  |
| `query/neighbours` | predict | once     | k-nearest classifier, regressor | `Neighbours`: indices int32, distances float64        | [queries, k]                  |
| `query/neighbours` | predict | once     | radius classifier, regressor    | `RadiusNeighbours`: offsets int32, indices, distances | [queries + 1], [hits], [hits] |
| `query/votes`      | predict | once     | both classifiers                | float64                                               | [queries, classes]            |
| `query/weights`    | predict | once     | k-nearest regressor             | float64                                               | [queries, k]                  |
| `query/weights`    | predict | once     | radius regressor                | float64                                               | [hits]                        |

### Decision trees (CART and extra trees)

| name              | phase   | written  | type                                                                       | dimensions                     |
| ----------------- | ------- | -------- | -------------------------------------------------------------------------- | ------------------------------ |
| `tree/split`      | fit     | per step | `TreeSplit`: node, depth, samples, impurity, leaf, and the test when split | one record                     |
| `tree/candidates` | fit     | per step | float64: feature, threshold, left and right impurity, decrease             | [candidates, 5]                |
| `tree/leaves`     | fit     | per step | int32 number                                                               | one per step                   |
| `tree/depth`      | fit     | per step | int32 number                                                               | one per step                   |
| `tree/impurity`   | fit     | per step | float64 number                                                             | one per step                   |
| `eval/accuracy`   | fit     | per step | float64 number (classifiers)                                               | one per step                   |
| `eval/r2`         | fit     | per step | float64 number (regressors)                                                | one per step                   |
| `tree/search`     | fit     | once     | `SplitSearchNode`, below                                                   | per node [n] and [n, features] |
| `query/path`      | predict | once     | `TreePathTests`: offsets, node, feature, threshold, value, goesLeft        | [queries + 1], then [tests]    |
| `query/leaf`      | predict | once     | int32                                                                      | [queries]                      |

`query/path` has one entry per test passed (the internal nodes of the walk). `decisionPath(x)` returns the nodes of the
walk, the leaf included, as offsets and nodes. A test of category codes has a NaN threshold. A missing value is NaN,
and its side is the one the tree sends it.

`SplitSearchNode` follows the tree as it was grown, before cost-complexity pruning.

| field           | type                                             | dimensions      |
| --------------- | ------------------------------------------------ | --------------- |
| `rows`          | int32: the training rows that reached the node   | [n]             |
| `scores`        | float64 or null: impurity decrease of each cut   | [n, features]   |
| `rank`          | float64 or null: the splitter's ranking score    | [n, features]   |
| `subsets`       | cuts by category codes, or null                  | [cuts], [codes] |
| `chosen`        | feature, threshold, decrease, categories or null |                 |
| `left`, `right` | the same record, or null                         |                 |

The numbers are the ones the splitter ranked. `scores[i][j]` is the cut just above the value of feature `j` of row
`rows[i]`. It is NaN where there is no such cut: the leaf limits refuse it, the value is the largest or missing, the
feature was not drawn at this node, the random splitter drew its cut elsewhere, or the feature is split by category
codes (see `subsets`). Rows with equal values carry the same number. With missing values both sides are tried and the
better score is kept. `rank` is present only for `friedman_mse` and `gain_ratio`, which rank cuts by another number than
the decrease. `scores` is null for a node that was not searched (a limit stopped it). A leaf can have scores: no cut was
worth taking, or best-first growth reached its leaf limit. A run that was forked or resumed searches the earlier nodes
again with their stored keys, which gives the same numbers.

The record is large. One level of the tree holds up to rows x features numbers, so a whole tree holds up to
rows x features x depth, twice that with `rank`. Nothing is kept when the channel is off.

### Linear models

Every estimator of `lib/linear`. `query/contributions` is each feature times its coefficient, `[queries, features]`
(`[queries, features, outputs]` for several outputs or classes). With the intercept, and the offset when one is given,
the contributions of a row add up to its score. The exceptions are stated in the last rows of this list.
- `mixedModel`: they add up to `query/fixed`, and `query/score` adds `query/random`.
- `hurdle` and `zeroInflated`: `query/zero-contributions` adds up to `query/zero-score`.
- `kernelPerceptron`: `query/support`, what each example kept adds, takes the place of the contributions.
- `perceptron` (voted) and `ransacRegressor` (a base without coefficients): the contributions are `null`.

| estimators                                                                     | fit channels                                                                                                                               | predict channels                                                                                                                     |
| ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| adaptiveLasso, deming, gls, quantileRegressor, relaxedLasso, totalLeastSquares | none                                                                                                                                       | 'query/score', 'query/contributions'                                                                                                 |
| ardRegression                                                                  | 'solver/alpha', 'solver/change', 'solver/active', 'solver/logEvidence', 'solver/coefficients', 'solver/precisions'                         | 'query/score', 'query/contributions', 'query/std'                                                                                    |
| bayesianLogistic                                                               | none                                                                                                                                       | 'query/score', 'query/contributions', 'query/variance'                                                                               |
| bayesianOnlineLinear                                                           | 'blr/mean', 'blr/covariance', 'blr/log-evidence', 'blr/surprise', 'blr/predictive-std', 'blr/observation'                                  | 'query/score', 'query/contributions', 'query/std'                                                                                    |
| expectileRegressor, ordinal                                                    | 'solver/objective', 'solver/gradNorm', 'solver/step', 'solver/lr', 'solver/gradient', 'solver/parameters'                                  | 'query/score', 'query/contributions'                                                                                                 |
| glsar                                                                          | 'solver/change', 'solver/rho', 'solver/parameters'                                                                                         | 'query/score', 'query/contributions'                                                                                                 |
| groupLasso, multiTaskLasso                                                     | 'solver/objective', 'solver/kkt', 'solver/active', 'solver/coefficients'                                                                   | 'query/score', 'query/contributions'                                                                                                 |
| heteroscedasticRegressor                                                       | 'solver/objective', 'solver/gradient', 'solver/gradNorm', 'solver/step', 'solver/lr', 'solver/change', 'solver/parameters', 'solver/gamma' | 'query/score', 'query/contributions'                                                                                                 |
| huber                                                                          | 'solver/objective', 'solver/scale', 'solver/change', 'solver/coefficients'                                                                 | 'query/score', 'query/contributions'                                                                                                 |
| hurdle, zeroInflated                                                           | 'solver/objective', 'solver/gradNorm', 'solver/step', 'solver/lr', 'solver/gradient', 'solver/parameters', 'solver/structuralProbability'  | 'query/score', 'query/contributions', 'query/zero-score', 'query/zero-contributions', 'query/inflation', 'query/count', 'query/zero' |
| kernelPerceptron                                                               | 'solver/mistakes', 'solver/epoch', 'solver/support', 'solver/alpha'                                                                        | 'query/score', 'query/support'                                                                                                       |
| lars, lassoLarsIC                                                              | 'solver/alpha', 'solver/active', 'solver/coefficients', 'solver/event'                                                                     | 'query/score', 'query/contributions'                                                                                                 |
| leastMedianOfSquares                                                           | 'solver/objective', 'solver/tried', 'solver/coefficients', 'solver/subset'                                                                 | 'query/score', 'query/contributions'                                                                                                 |
| leastTrimmedSquares                                                            | 'solver/objective', 'solver/active', 'solver/coefficients', 'solver/subset'                                                                | 'query/score', 'query/contributions'                                                                                                 |
| linearModel, negativeBinomialRegression                                        | 'solver/objective'                                                                                                                         | 'query/score', 'query/contributions'                                                                                                 |
| mixedModel                                                                     | 'solver/gradNorm', 'solver/step', 'solver/lr', 'solver/deviance', 'solver/gradient', 'solver/sigma2', 'solver/theta'                       | 'query/score', 'query/contributions', 'query/fixed', 'query/random'                                                                  |
| mmEstimator                                                                    | 'solver/scale', 'solver/active', 'solver/coefficients', 'solver/weights', 'solver/change', 'solver/rejected'                               | 'query/score', 'query/contributions'                                                                                                 |
| multiTaskRidge                                                                 | 'solver/objective', 'solver/gradNorm', 'solver/step', 'solver/lr', 'solver/gradient'                                                       | 'query/score', 'query/contributions'                                                                                                 |
| multinomial                                                                    | 'solver/objective', 'solver/gradNorm', 'solver/step', 'solver/lr', 'solver/gradient', 'solver/coefficients'                                | 'query/score', 'query/contributions'                                                                                                 |
| passiveAggressive, passiveAggressiveRegressor                                  | 'solver/mistakes', 'solver/loss', 'solver/updates', 'solver/epoch', 'solver/weights'                                                       | 'query/score', 'query/contributions'                                                                                                 |
| perceptron                                                                     | 'solver/mistakes', 'solver/epoch', 'solver/votes', 'solver/pocketErrors', 'solver/weights'                                                 | 'query/score', 'query/contributions'                                                                                                 |
| ransacRegressor                                                                | 'solver/inliers', 'solver/required', 'solver/trialInliers', 'solver/sample', 'solver/consensus'                                            | 'query/score', 'query/contributions'                                                                                                 |
| robustLinearModel                                                              | 'solver/scale', 'solver/change', 'solver/rejected', 'solver/coefficients', 'solver/weights'                                                | 'query/score', 'query/contributions'                                                                                                 |
| sEstimator                                                                     | 'solver/scale', 'solver/active', 'solver/coefficients', 'solver/weights'                                                                   | 'query/score', 'query/contributions'                                                                                                 |
| sgdRegressor                                                                   | 'solver/loss', 'solver/nonzero', 'solver/coefficients'                                                                                     | 'query/score', 'query/contributions'                                                                                                 |
| subsetRegression                                                               | 'solver/criterion', 'solver/size', 'solver/support'                                                                                        | 'query/score', 'query/contributions'                                                                                                 |
| sur                                                                            | 'solver/change', 'solver/parameters', 'solver/sigma'                                                                                       | 'query/score', 'query/contributions'                                                                                                 |
| theilSen                                                                       | 'solver/change', 'solver/coefficients'                                                                                                     | 'query/score', 'query/contributions'                                                                                                 |
| tobit                                                                          | 'solver/objective', 'solver/gradNorm', 'solver/step', 'solver/lr', 'solver/gradient', 'solver/parameters'                                  | 'query/score', 'query/contributions', 'query/censored'                                                                               |

### Clustering

Every estimator of `lib/cluster`. The fit channels are the paths each algorithm already logged, under the same names.
The dimensions of a query channel are `[queries, clusters]` for the centre models, `[queries, rows]` for the kernel
values, and `[queries, points]` with `[queries]` for a model that labels a query by a reference point
(`query/nearest` is -1 when no point is near enough). The biclusterers label only the matrix they were fitted to, so
they have no answers and no query channels.

| estimators                          | fit channels                                                                                                             | predict channels                   |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ---------------------------------- |
| affinityPropagation                 | 'solver/exemplars', 'solver/labels'                                                                                      | 'query/distances', 'query/nearest' |
| agglomerativeClustering             | 'solver/height', 'solver/clusters', 'solver/labels', 'solver/merges'                                                     | 'query/distances'                  |
| birch                               | 'solver/subclusters', 'solver/centres'                                                                                   | 'query/distances', 'query/nearest' |
| bisectingKMeans                     | 'solver/inertia', 'solver/centres', 'solver/labels'                                                                      | 'query/distances'                  |
| copKMeans                           | 'solver/inertia', 'solver/relaxed', 'solver/centres', 'solver/labels'                                                    | 'query/distances'                  |
| dbscan                              | 'solver/clusters', 'solver/unlabelled', 'solver/labels'                                                                  | 'query/distances', 'query/nearest' |
| elkanKMeans                         | 'solver/inertia', 'solver/moved', 'solver/centres', 'solver/labels', 'solver/computed', 'solver/skipped', 'solver/upper' | 'query/distances'                  |
| fuzzyCMeans                         | 'solver/objective', 'solver/shift', 'solver/centres', 'solver/memberships'                                               | 'query/distances'                  |
| hdbscanClustering, hdbscanEstimator | 'solver/merges', 'solver/clusters', 'solver/selected', 'hdbscan/phase', `tree/*`, `condense/*`, `select/*`, `labels/*`   | 'query/distances', 'query/nearest' |
| kMeans, miniBatchKMeans             | 'solver/inertia', 'solver/moved', 'solver/centres', 'solver/labels'                                                      | 'query/distances'                  |
| kMedoids                            | 'solver/cost', 'solver/medoids', 'solver/labels'                                                                         | 'query/distances'                  |
| kernelKMeans                        | 'solver/inertia', 'solver/labels'                                                                                        | 'query/kernel', 'query/distances'  |
| meanShift                           | 'solver/moving', 'solver/seeds'                                                                                          | 'query/distances', 'query/nearest' |
| optics                              | 'solver/reachability', 'solver/ordering'                                                                                 | 'query/distances', 'query/nearest' |
| spectralBiclustering                | 'solver/rowInertia', 'solver/columnInertia', 'solver/stage', 'solver/rowLabels', 'solver/columnLabels'                   | none                               |
| spectralClustering                  | 'solver/inertia', 'solver/moved', 'solver/centres', 'solver/labels'                                                      | 'query/distances', 'query/nearest' |
| spectralCoclustering                | 'solver/inertia', 'solver/moved', 'solver/centres', 'solver/labels'                                                      | none                               |

### Decompositions

Every estimator of `lib/decomposition`. `query` answers `transformed`, and also `logDensity` (the latent variable
models), `lowRank` and `sparsePart` (robust PCA) or `predicted` (the regressors).

`query/contributions` is what each feature added to the main answer, `[queries, features]` with the components or the
targets last. It adds up, with the intercept, to `transformed` for a transformer and to `predicted` for a regressor,
whose scores are broken down by `query/scoreContributions`. The coders report `query/codes` (signed, before any split)
and `query/reconstruction`.

| estimators                  | fit channels                                                                                                                                         | predict channels                                                        |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| cca, plsCanonical           | 'solver/correlation', 'solver/xWeights'                                                                                                              | 'query/standardised', 'query/contributions'                             |
| dictionaryLearning          | 'solver/objective', 'solver/error', 'solver/sparsity', 'solver/coherence', 'solver/unused', 'solver/change', 'solver/dictionary', 'solver/codes'     | 'query/codes', 'query/reconstruction'                                   |
| factorAnalysis              | 'solver/logLikelihood', 'solver/components'                                                                                                          | 'query/centred', 'query/projections', 'query/mahalanobis'               |
| fastIca                     | 'solver/change', 'solver/unmixing'                                                                                                                   | 'query/centred', 'query/contributions'                                  |
| incrementalPca              | 'solver/seen', 'solver/explained', 'solver/components'                                                                                               | 'query/centred', 'query/contributions'                                  |
| latentDirichletAllocation   | 'solver/bound', 'solver/perplexity', 'solver/components', 'solver/docTopic'                                                                          | 'query/gamma'                                                           |
| miniBatchDictionaryLearning | 'solver/objective', 'solver/batchCost', 'solver/sparsity', 'solver/coherence', 'solver/change', 'solver/unused', 'solver/dictionary', 'solver/codes' | 'query/codes', 'query/reconstruction'                                   |
| miniBatchNmf                | 'solver/batchCost', 'solver/hChange', 'solver/noImprovement', 'solver/components', 'solver/weights'                                                  | 'query/reconstruction', 'query/iterations'                              |
| nmf                         | 'solver/error', 'solver/components', 'solver/weights'                                                                                                | 'query/reconstruction', 'query/iterations'                              |
| ojaPca                      | 'solver/captured', 'solver/rate', 'solver/seen', 'solver/components'                                                                                 | 'query/centred', 'query/contributions'                                  |
| pca                         | 'solver/explained', 'solver/found', 'solver/components'                                                                                              | 'query/centred', 'query/contributions'                                  |
| pcr                         | none                                                                                                                                                 | 'query/standardised', 'query/contributions', 'query/scoreContributions' |
| plsRegression               | 'solver/correlation', 'solver/xWeights'                                                                                                              | 'query/standardised', 'query/contributions', 'query/scoreContributions' |
| plsSvd                      | none                                                                                                                                                 | 'query/standardised', 'query/contributions'                             |
| probabilisticPca            | 'solver/explained', 'solver/found', 'solver/components'                                                                                              | 'query/centred', 'query/projections', 'query/mahalanobis'               |
| randomProjection            | none                                                                                                                                                 | 'query/contributions'                                                   |
| reducedRankRegression       | none                                                                                                                                                 | 'query/centred', 'query/contributions', 'query/scoreContributions'      |
| robustPca                   | 'solver/residual', 'solver/change', 'solver/rank', 'solver/nonzero', 'solver/objective', 'solver/mu', 'solver/low', 'solver/sparse'                  | 'query/contributions'                                                   |
| sparseCoder                 | none                                                                                                                                                 | 'query/codes', 'query/reconstruction'                                   |
| sparsePca                   | 'solver/explained', 'solver/found', 'solver/components'                                                                                              | 'query/centred', 'query/projections'                                    |
| truncatedSvd                | 'solver/explained', 'solver/components'                                                                                                              | 'query/contributions'                                                   |

### The other trees

The classic (ID3, C4.5, CHAID), Hoeffding, oblique and soft trees. `tree/split`, `tree/merge` and their like are
records.

| estimators                                  | fit channels                                                                                       | predict channels             |
| ------------------------------------------- | -------------------------------------------------------------------------------------------------- | ---------------------------- |
| classicTreeClassifier                       | 'tree/split', 'tree/leaves', 'tree/merge'                                                          | 'query/path', 'query/leaf'   |
| hoeffdingTreeClassifier                     | 'tree/split', 'tree/leaves', 'tree/depth', 'eval/accuracy'                                         | 'query/path', 'query/leaf'   |
| obliqueTreeClassifier, obliqueTreeRegressor | 'solver/leaves', 'solver/depth', 'solver/impurity', 'solver/decrease'                              | 'query/path', 'query/leaf'   |
| softTreeClassifier, softTreeRegressor       | 'solver/objective', 'solver/gradNorm', 'solver/step', 'solver/lr', 'solver/gates', 'solver/leaves' | 'query/gates', 'query/reach' |

### Ensembles

`query/members` is what each member says of each row. A wrapper reports over its members; it does not pass its channel
choice down to the models inside it.

| estimators                                                                                                                                     | fit channels                                                                                                                                                                | predict channels                     |
| ---------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| adaBoostClassifier, rusBoostClassifier                                                                                                         | 'boost/error', 'boost/alpha', 'boost/trainingError', 'boost/stumps', 'ensemble/trainScore', 'ensemble/target', 'boost/stopped'                                              | 'query/members', 'query/score'       |
| adaBoostRegressor                                                                                                                              | 'boost/error', 'boost/alpha', 'boost/trainingError', 'boost/stumps', 'ensemble/trainScore', 'ensemble/target', 'boost/stopped'                                              | 'query/members'                      |
| baggingClassifier, baggingRegressor, balancedBaggingClassifier, easyEnsembleClassifier                                                         | 'ensemble/member', 'ensemble/weight', 'ensemble/trainScore', 'ensemble/oobScore', 'ensemble/oobError', 'ensemble/memberError', 'ensemble/bootstrap'                         | 'query/members'                      |
| balancedRandomForestClassifier, extraTreesClassifier, extraTreesRegressor, randomForestClassifier, randomForestRegressor                       | 'ensemble/member', 'ensemble/weight', 'ensemble/trainScore', 'ensemble/oobScore', 'ensemble/oobError', 'ensemble/memberError', 'ensemble/bootstrap', 'ensemble/importances' | 'query/members', 'query/leaves'      |
| explainableBoostingClassifier, explainableBoostingRegressor                                                                                    | 'boost/round', 'boost/trainLoss', 'boost/feature', 'boost/shapeChange'                                                                                                      | 'query/contributions', 'query/score' |
| gradientBoostingClassifier, gradientBoostingRegressor, gradientBoostingSurvival, histGradientBoostingClassifier, histGradientBoostingRegressor | 'boost/round', 'ensemble/weight', 'boost/trainLoss', 'boost/validLoss', 'eval/loss', 'boost/residuals', 'boost/bins', 'boost/leafValues', 'boost/stopped'                   | 'query/score', 'query/stages'        |
| ngboost                                                                                                                                        | 'boost/round', 'boost/trainLoss', 'boost/scaling'                                                                                                                           | 'query/parameters', 'query/stages'   |
| quantileForest                                                                                                                                 | none                                                                                                                                                                        | 'query/weights'                      |
| randomTreesEmbedding                                                                                                                           | 'ensemble/member', 'ensemble/leaves'                                                                                                                                        | 'query/leaves'                       |
| stackingClassifier, stackingRegressor, votingClassifier, votingRegressor                                                                       | 'ensemble/baseScores', 'ensemble/weights', 'ensemble/diversity', 'ensemble/weight', 'ensemble/trainScore', 'eval/accuracy', 'eval/r2'                                       | 'query/meta', 'query/predictions'    |
| trAdaBoostClassifier                                                                                                                           | 'transfer/targetError', 'transfer/beta', 'transfer/sourceShare', 'transfer/weights'                                                                                         | 'query/members', 'query/score'       |

### Kernel methods

`query/kernel` holds the kernel values against the rows kept, whose indices are `query/support`.

| estimators                                          | fit channels                                                                                  | predict channels                                                |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| approximateKernelRidge                              | 'solver/objective', 'solver/gradNorm', 'solver/step', 'solver/lr', 'solver/gradient'          | 'query/contributions', 'query/score'                            |
| importVectorMachine                                 | 'solver/objective', 'solver/imports'                                                          | 'query/score', 'query/support', 'query/kernel'                  |
| kernelExpectileRegression, kernelLogisticRegression | 'solver/objective', 'solver/gradNorm', 'solver/step', 'solver/lr', 'solver/gradient'          | 'query/score', 'query/support', 'query/kernel'                  |
| kernelPassiveAggressive, kernelPerceptron           | 'solver/loss', 'solver/mistakes', 'solver/supportVectors', 'solver/residual', 'solver/coef'   | 'query/score', 'query/support', 'query/kernel'                  |
| kernelPlsRegression                                 | 'solver/residual', 'solver/iterations'                                                        | 'query/kernel', 'query/support', 'query/score', 'query/centred' |
| kernelRidge                                         | 'solver/objective', 'solver/looMse', 'solver/effectiveDf'                                     | 'query/kernel', 'query/support', 'query/score'                  |
| kernelRidgeClassifier, lssvm                        | 'solver/objective', 'solver/gradNorm', 'solver/step', 'solver/lr', 'solver/gradient'          | 'query/kernel', 'query/support', 'query/score'                  |
| klms, norma, qklms                                  | 'solver/loss', 'solver/meanLoss', 'solver/centres', 'solver/coef'                             | 'query/score', 'query/support', 'query/kernel'                  |
| krls                                                | 'solver/dictionarySize', 'solver/novelty', 'solver/loss', 'solver/runningMse', 'solver/alpha' | 'query/score', 'query/support', 'query/kernel'                  |

### Support vector machines

`solver/pair` and `query/pairwise` belong to more than two classes. `solver/objective` of a kernel machine is written by a smooth
solver only, which writes neither `solver/pair` nor `smo/alphaChanged`; a linear machine writes `solver/violation` under dual
coordinate descent and `solver/gradNorm` under every other solver.

| estimators        | fit channels                                                                                                                              | predict channels                                                                |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| linearSvc         | 'solver/objective', 'solver/violation', 'solver/gradNorm', 'solver/problem', 'solver/weights'                                             | 'query/contributions', 'query/score'                                            |
| linearSvr         | 'solver/objective', 'solver/violation', 'solver/gradNorm', 'solver/problem', 'solver/weights'                                             | 'query/score', 'query/contributions'                                            |
| nuSvc, svc        | 'solver/objective', 'solver/dual', 'solver/gap', 'solver/violation', 'solver/support', 'solver/alphas', 'smo/alphaChanged', 'solver/pair' | 'query/kernel', 'query/support', 'query/score', 'query/votes', 'query/pairwise' |
| nuSvr, svr        | 'solver/objective', 'solver/dual', 'solver/gap', 'solver/violation', 'solver/support', 'solver/alphas', 'smo/alphaChanged', 'solver/tube' | 'query/score', 'query/support', 'query/kernel'                                  |
| oneClassSvm, svdd | 'solver/objective', 'solver/dual', 'solver/gap', 'solver/violation', 'solver/support', 'solver/alphas', 'smo/alphaChanged'                | 'query/score', 'query/support', 'query/kernel', 'query/self'                    |

### Covariance

A query answers the squared Mahalanobis distance, `query/contributions` what each feature adds to it.

| estimators                                    | fit channels                                                                                                                                                                            | predict channels                       |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| covarianceEstimator, targetShrinkageEstimator | 'solver/shrinkage', 'solver/logdet', 'solver/covariance', 'solver/precision'                                                                                                            | 'query/centred', 'query/contributions' |
| covarianceSelectionEstimator                  | 'solver/score', 'solver/best', 'solver/covariance'                                                                                                                                      | 'query/centred', 'query/contributions' |
| ellipticEnvelope, minCovDet                   | 'solver/determinant', 'solver/logdet', 'solver/subset'                                                                                                                                  | 'query/centred', 'query/contributions' |
| graphicalLassoEstimator                       | 'solver/gap', 'solver/objective', 'solver/edges', 'solver/precision', 'solver/covariance'                                                                                               | 'query/centred', 'query/contributions' |
| graphicalLassoSelectionEstimator              | 'solver/alpha', 'solver/criterion', 'solver/edges', 'solver/gap', 'solver/precision'                                                                                                    | 'query/centred', 'query/contributions' |
| nonlinearShrinkageEstimator                   | 'solver/bandwidth', 'solver/logdet', 'solver/conditionBefore', 'solver/conditionAfter', 'solver/covariance', 'solver/precision', 'solver/sampleEigenvalues', 'solver/shrunkEigenvalues' | 'query/centred', 'query/contributions' |
| poetEstimator                                 | 'solver/factors', 'solver/threshold', 'solver/logdet', 'solver/covariance'                                                                                                              | 'query/centred', 'query/contributions' |
| spectralCleaningEstimator                     | 'solver/nSignal', 'solver/edge', 'solver/variance', 'solver/conditionBefore', 'solver/conditionAfter', 'solver/correlation', 'solver/eigenvalues'                                       | 'query/centred', 'query/contributions' |

### Outlier detectors

A query answers the score and the label of the detector.

| estimators                               | fit channels                                                                       | predict channels                                                                          |
| ---------------------------------------- | ---------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| connectivityOutlierFactor                | 'solver/stage', 'solver/maxFactor', 'solver/acDist', 'solver/cof'                  | 'query/neighbours', 'query/distances', 'query/chaining'                                   |
| copod, ecod                              | none                                                                               | 'query/left', 'query/right', 'query/skewed', 'query/contributions'                        |
| extendedIsolationForest, isolationForest | 'forest/trees', 'forest/scoreChange', 'solver/scores', 'solver/meanPaths'          | 'query/paths', 'query/meanPath'                                                           |
| hbos                                     | none                                                                               | 'query/contributions'                                                                     |
| knnDetector                              | 'solver/stage', 'solver/maxScore', 'solver/scores'                                 | 'query/neighbours', 'query/distances'                                                     |
| localOutlierFactor                       | 'solver/stage', 'solver/maxFactor', 'solver/kDistance', 'solver/lrd', 'solver/lof' | 'query/neighbours', 'query/distances', 'query/reach', 'query/lrd'                         |
| pcaDetector                              | none                                                                               | 'query/projections', 'query/reconstruction', 'query/contributions', 'query/q', 'query/t2' |

### Manifold learning

A query places new rows in the embedding from their neighbours among the fitted rows.

| estimators                                                      | fit channels                                                                           | predict channels                                       |
| --------------------------------------------------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| diffusionMap, isomap, locallyLinearEmbedding, spectralEmbedding | none                                                                                   | 'query/neighbours', 'query/distances', 'query/weights' |
| mds                                                             | 'solver/stress', 'solver/change', 'solver/embedding'                                   | 'query/neighbours', 'query/distances', 'query/weights' |
| pacmap                                                          | 'solver/loss', 'solver/gradNorm', 'solver/phase', 'solver/embedding'                   | 'query/neighbours', 'query/distances', 'query/weights' |
| selfOrganisingMap                                               | 'solver/quantisationError', 'solver/weights', 'solver/embedding'                       | 'query/distances'                                      |
| trimap                                                          | 'solver/loss', 'solver/violations', 'solver/gradNorm', 'solver/lr', 'solver/embedding' | 'query/neighbours', 'query/distances', 'query/weights' |
| tsne                                                            | 'solver/kl', 'solver/gradNorm', 'solver/embedding'                                     | 'query/neighbours', 'query/distances', 'query/weights' |
| umap                                                            | 'solver/crossEntropy', 'solver/embedding'                                              | 'query/neighbours', 'query/distances', 'query/weights' |

### Rule learners

`query/matches` says which rules cover a row, `query/rule` which one decides.

| estimators                     | fit channels                                                                                                                  | predict channels                              |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| bayesianRuleListClassifier     | 'chain/logPosterior', 'chain/accepted', 'solver/bestLogPosterior', 'solver/length', 'solver/move'                             | 'query/matches', 'query/rule', 'query/counts' |
| cn2Classifier, prismClassifier | 'rule/literal', 'rule/coverage', 'rule/precision', 'ruleset/rules', 'ruleset/accuracy', 'ruleset/covered', 'solver/remaining' | 'query/matches', 'query/rule', 'query/counts' |
| corelsClassifier               | 'search/bound', 'search/incumbent', 'search/nodes', 'solver/pruned', 'solver/queue', 'solver/length'                          | 'query/matches', 'query/rule', 'query/counts' |
| decisionTableClassifier        | 'ruleset/accuracy', 'solver/features', 'solver/cells', 'solver/add'                                                           | 'query/matches', 'query/rule', 'query/counts' |
| oneRClassifier                 | 'ruleset/errors', 'ruleset/bestErrors', 'solver/rules', 'solver/feature'                                                      | 'query/matches', 'query/rule', 'query/counts' |
| ripperClassifier               | 'rule/descriptionLength', 'pass/revision', 'ruleset/size', 'solver/minDescriptionLength', 'solver/inPlay'                     | 'query/matches', 'query/rule', 'query/counts' |

### Conditional random fields

| estimators        | fit channels                                                                                                                         | predict channels                                                                                 |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------ |
| crf               | 'solver/objective', 'solver/gradient', 'solver/loss', 'solver/sequenceError', 'solver/nonzeros', 'solver/mistakes', 'solver/weights' | 'query/offsets', 'query/stateScores', 'query/marginals', 'query/logPartition', 'query/pathScore' |
| graphCrfEstimator | none                                                                                                                                 | 'query/offsets', 'query/marginals', 'query/logPartition', 'query/exact'                          |

### Gaussian processes

| estimators             | fit channels                                                                                                                                                     | predict channels                                   |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| gpClassifier           | 'gp/logMarginalLikelihood', 'gp/hyper', 'gp/latent', 'solver/run', 'solver/gradNorm'                                                                             | 'query/kernel', 'query/score', 'query/variance'    |
| gpRegression           | 'gp/logMarginalLikelihood', 'gp/hyper', 'solver/run', 'solver/gradNorm'                                                                                          | 'query/kernel', 'query/contributions', 'query/std' |
| relevanceVectorMachine | 'solver/logEvidence', 'solver/relevant', 'solver/noise', 'solver/change', 'solver/precisions'                                                                    | 'query/kernel', 'query/contributions', 'query/std' |
| sparseGp               | 'gp/bound', 'gp/hyper', 'gp/inducing', 'solver/run', 'solver/gradNorm'                                                                                           | 'query/kernel', 'query/std'                        |
| svgp                   | 'svgp/elbo', 'svgp/expectedLogLik', 'svgp/kl', 'svgp/hyper', 'svgp/likelihood', 'svgp/inducing', 'solver/gradNorm', 'solver/lengthScale', 'solver/noiseVariance' | 'query/kernel', 'query/score', 'query/variance'    |

### Additive models

The additive networks are on the trainer base (`lib/learn/bases/observable-trainer.ts`). Their training curves
(`train/loss` and `eval/`) are recorded whether or not a channel is on (rule 1); `train/gradNorm` and `train/lr` only
when switched on.

| estimators           | fit channels                                                                                                                                                           | predict channels                                         |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| additiveClassifier   | 'train/loss', 'train/gradNorm', 'train/lr', 'eval/loss', 'eval/accuracy'                                                                                               | 'query/contributions', 'query/score'                     |
| additiveDistribution | 'train/loss', 'train/gradNorm', 'train/lr', 'eval/loss'                                                                                                                | 'query/contributions', 'query/score', 'query/parameters' |
| additiveRegressor    | 'train/loss', 'train/gradNorm', 'train/lr', 'eval/loss', 'eval/rmse'                                                                                                   | 'query/contributions', 'query/score'                     |
| gam, gamClassifier   | 'solver/deviance', 'solver/penalisedDeviance', 'solver/edf', 'solver/criterion', 'solver/scale', 'solver/gradNorm', 'solver/change', 'solver/coef', 'solver/logLambda' | 'query/contributions', 'query/score', 'query/std'        |

### Searches

`search/iter` and `search/resource` belong to the halving searches. `query/candidate` is the candidate that answers.

| estimators                                                                   | fit channels                                                                        | predict channels  |
| ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- | ----------------- |
| gridSearchCv, halvingGridSearchCv, halvingRandomSearchCv, randomizedSearchCv | 'search/score', 'search/std', 'search/foldScores', 'search/iter', 'search/resource' | 'query/candidate' |

### Detectors and filters

These are fitted to a series and answer no query. `filter/sigma-points` and `filter/ensemble` belong to the filters
that have them.

| estimators      | fit channels                                                                                                                                                                                                       | predict channels |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------- |
| bocpdDetector   | 'bocpd/change-probability', 'bocpd/map-run-length', 'bocpd/map-probability', 'bocpd/log-predictive', 'bocpd/log-evidence', 'bocpd/predictive-mean', 'bocpd/predictive-std', 'bocpd/hypotheses', 'bocpd/run-length' | none             |
| nonlinearFilter | 'filter/mean', 'filter/cov', 'filter/predicted-mean', 'filter/innovation', 'filter/log-likelihood', 'filter/sigma-points', 'filter/ensemble'                                                                       | none             |
| particleFilter  | 'pf/ess', 'pf/log-evidence', 'pf/resampled', 'pf/mean', 'pf/weights', 'pf/particles', 'pf/ancestors'                                                                                                               | none             |

### Gaussian mixtures

`query/logJoint` is the log of weight times density, `[queries, components]`.

| estimators              | fit channels                                                                                                               | predict channels |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| bayesianGaussianMixture | 'solver/lowerBound', 'solver/change', 'solver/responsibilities', 'solver/means', 'solver/weights', 'solver/covariances'    | 'query/logJoint' |
| gaussianMixture         | 'solver/logLikelihood', 'solver/change', 'solver/responsibilities', 'solver/means', 'solver/weights', 'solver/covariances' | 'query/logJoint' |

### Vision

`query/corners` is the corner of every patch, `[queries, patches, coordinates]`.

| estimators     | fit channels | predict channels |
| -------------- | ------------ | ---------------- |
| patchExtractor | none         | 'query/corners'  |

### Survival

`query/leaves` and `query/members` are the leaf each row reaches in each tree and the mortality each tree gives it.

| estimators           | fit channels                    | predict channels                |
| -------------------- | ------------------------------- | ------------------------------- |
| randomSurvivalForest | 'forest/trees', 'forest/leaves' | 'query/leaves', 'query/members' |

### Preprocessing

`query(x)` answers `transformed`, what `transform` returns. The transformers are fitted in one call, so only the
iterative imputer has a fit channel. A value that stays missing where the input was missing is a record holding one
tensor, `values` `[queries, features]`: a saved tape keeps its NaN (7.1).

| estimators                                   | fit channels | predict channels                                                      |
| -------------------------------------------- | ------------ | --------------------------------------------------------------------- |
| standardScaler, robustScaler                 | none         | 'query/centred' (record)                                              |
| minMaxScaler                                 | none         | 'query/unclipped' (record)                                            |
| quantileTransformer                          | none         | 'query/uniform' (record)                                              |
| powerTransformer                             | none         | 'query/power' (record)                                                |
| normalizer                                   | none         | 'query/norms' `[queries]`                                             |
| whitening                                    | none         | 'query/centred' `[queries, features]`                                 |
| oneHotEncoder, ordinalEncoder, targetEncoder | none         | 'query/codes' `[queries, features]`, -1 for an unseen category        |
| labelBinarizer                               | none         | 'query/codes' `[queries]`                                             |
| kBinsDiscretizer                             | none         | 'query/bins' `[queries, features]`                                    |
| splineFeatures                               | none         | 'query/inside' `[queries, features]`                                  |
| simpleImputer, missingIndicator              | none         | 'query/missing' `[queries, features]`                                 |
| knnImputer                                   | none         | 'query/missing', 'query/neighbours' `[queries, features, neighbours]` |
| iterativeImputer                             | 'change'     | 'query/missing', 'query/initial' `[queries, kept]`                    |

### Learning estimators

A wrapper that selects features answers `predicted`, `proba` and `transformed`; `query/selected` is the columns its
final model is asked about. A sequential selector's query only keeps columns, so it has an answer and no channel.

An estimator made of others (a pipeline, a calibrated or thresholded classifier) is built on `observableComposite` or
`observableEstimator` and reports what lies between its parts. Its parts are fitted with their own channels as they
were given, on their own runs.

| estimators                | fit channels                                                      | predict channels          |
| ------------------------- | ----------------------------------------------------------------- | ------------------------- |
| rfe                       | 'solver/nFeatures', 'rfe/remaining', 'rfe/dropped', 'rfe/ranking' | 'query/selected' (record) |
| rfecv                     | 'solver/nFeatures', 'rfecv/fold', 'rfecv/best', 'rfecv/remaining' | 'query/selected' (record) |
| sequentialFeatureSelector | 'score'                                                           | none                      |

| estimators                                           | fit channels              | predict channels                        |
| ---------------------------------------------------- | ------------------------- | --------------------------------------- |
| pipeline, makePipeline                               | 'step', 'output' (record) | 'query/outputs' (record)                |
| transformedTargetRegressor                           | none                      | 'query/score'                           |
| calibratedClassifierCV                               | none                      | 'query/score' (record), 'query/members' |
| fixedThresholdClassifier, tunedThresholdClassifierCV | none                      | 'query/score'                           |

A reduction solves one problem per step, so its fit channel is `solver/problems`. A query reports what each model
says (`query/problems`), before the votes, code words or products that make the answer of them.

| estimators                                        | predict channels                                         |
| ------------------------------------------------- | -------------------------------------------------------- |
| oneVsRest, nestedDichotomies                      | 'query/problems' (record)                                |
| oneVsOne                                          | 'query/problems', 'query/votes', 'query/score' (records) |
| outputCode                                        | 'query/problems', 'query/distances' (records)            |
| binaryRelevance, classifierChain, regressorChain, | 'query/problems' (record)                                |
| independentOutputs, multiOutputClassifier,        |                                                          |
| multiOutputRegressor                              |                                                          |
| labelPowerset                                     | 'query/combination', 'query/combinations'                |
| ensembleOfChains                                  | 'query/members'                                          |
| rakel                                             | 'query/members', 'query/votes'                           |
| mlKnn (fit: 'solver/rows')                        | 'query/neighbours', 'query/counts'                       |

The classifiers that are not reductions, and the metric learners, report what their answer is read from.

| estimators                      | fit channels                                 | predict channels                                        |
| ------------------------------- | -------------------------------------------- | ------------------------------------------------------- |
| discriminantAnalysis            | 'solver/rows'                                | 'query/score', 'query/distances', 'query/contributions' |
| kernelFisherDiscriminant        | 'solver/rows'                                | 'query/kernel', 'query/score'                           |
| naiveBayes                      | 'solver/rows', 'solver/accuracy', and more   | 'query/contributions', 'query/score'                    |
| treeAugmentedNaiveBayes         | 'solver/edges', 'solver/edge', and more      | 'query/contributions', 'query/score'                    |
| aode                            | those of naiveBayes                          | 'query/parents', 'query/terms', 'query/score'           |
| nearestCentroid                 | 'solver/rows'                                | 'query/distances', 'query/score'                        |
| prototypeClassifier             | none                                         | 'query/distances', 'query/score'                        |
| attributeClassifier             | none                                         | 'query/attributes', 'query/score'                       |
| largeMarginNearestNeighbour     | 'solver/objective', 'solver/impostors', more | 'query/contributions'                                   |
| neighbourhoodComponentsAnalysis | 'solver/objective', 'solver/gradNorm', more  | 'query/contributions'                                   |

The networks, and co-teaching. A fit of a network records its curves with nothing switched on: the loss and the
validation metrics, and for `progressiveKan` the loss, the size of the network and the stage, as before.
`coTeaching` records nothing until a channel is switched on.

| estimators           | fit channels, beside the trainer's           | predict channels                                  |
| -------------------- | -------------------------------------------- | ------------------------------------------------- |
| mlp                  | none                                         | 'query/score', 'query/activations'                |
| kan                  | 'kan/penalty', 'kan/l1', 'kan/entropy', more | 'query/score', 'query/activations', 'query/edges' |
| bayesByBackprop      | 'bnn/kl', 'bnn/nll', 'bnn/elbo', more        | 'query/score', 'query/predictive'                 |
| sequenceModelTrainer | none                                         | 'query/hidden'                                    |
| progressiveKan       | 'solver/parameters', 'solver/grid', and more | 'query/score', 'query/activations', 'query/edges' |
| coTeaching           | 'solver/agreement', 'solver/lossA', and more | 'query/peer'                                      |

The semi-supervised estimators. A fit reports its rounds; a fit with nothing switched on records nothing.

| estimators                                    | fit channels                                               | predict channels               |
| --------------------------------------------- | ---------------------------------------------------------- | ------------------------------ |
| selfTraining                                  | 'solver/labelled', 'solver/added', 'solver/meanConfidence' | 'query/confidence'             |
| coTraining                                    | 'solver/labelled', 'solver/added', 'solver/disagreement'   | 'query/views'                  |
| triTraining                                   | 'solver/updated', 'solver/errorA', and more                | 'query/members', 'query/score' |
| labelPropagation, labelSpreading              | 'solver/change', 'solver/clampedMass'                      | 'query/weights', 'query/score' |
| laplacianRlsClassifier, laplacianRlsRegressor | 'solver/labelledError', 'solver/smoothness'                | 'query/kernel', 'query/score'  |
| s3vm                                          | 'solver/unlabelledWeight', 'solver/switches', and more     | 'query/score'                  |

The models over weak labels. A fit reports its steps; a fit with nothing switched on records nothing.

| estimators                | fit channels                            | predict channels                     |
| ------------------------- | --------------------------------------- | ------------------------------------ |
| dawidSkene                | 'solver/logLikelihood', 'solver/change' | 'query/contributions', 'query/score' |
| labelModel                | 'solver/objective', 'solver/change'     | 'query/contributions', 'query/score' |
| puClassifier              | 'solver/loss', 'solver/gradNorm'        | 'query/score', 'query/contributions' |
| labelProportionClassifier | 'solver/loss', 'solver/gradNorm'        | 'query/score', 'query/contributions' |
| elkanNoto                 | 'solver/labelFrequency', 'solver/prior' | 'query/score'                        |
| multipleInstanceSvm       | 'solver/changes', 'solver/positives'    | 'query/score'                        |

### Inference methods

A method's channels are the paths it writes while it runs; the derived paths (`mp/posterior`, `svi/snapshot`) are
computed when a step is viewed and are not channels.

| methods                                                                                                       | fit channels                                                        |
| ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| the kernel methods (`rwmMethod`, `hmcMethod`, `sliceMethod`, `aiesMethod`, `temperingMethod`, and the others) | 'mcmc/position', 'mcmc/logDensity', 'mcmc/stepSize', and more       |
| nutsMethod                                                                                                    | 'mcmc/treeDepth', 'mcmc/divergent', 'mcmc/energy', and more         |
| gibbsMethod, emMethod, hybridMethod                                                                           | 'gibbs/value/_', 'em/estimate/_', and more                          |
| the importance, sequential Monte Carlo, particle MCMC, ABC, nested and evidence methods                       | the weights, populations and estimates of each step                 |
| the exact methods                                                                                             | the evidence                                                        |
| epSpecMethod, vmpSpecMethod, bpSpecMethod                                                                     | 'mp/marginals', 'mp/message', 'mp/evidence' or 'mp/elbo', and more  |
| epGridMethod, epMultiStartMethod                                                                              | the runs made so far and their evidence                             |
| the `svi` methods                                                                                             | 'svi/elbo', 'svi/gradNorm', 'svi/params/_', 'svi/diag/_', and more  |
| the other variational methods                                                                                 | the bound and the movement of each method, its particles or iterate |
| sbcMethod                                                                                                     | 'sbc/replications'                                                  |
| bayesianGamMethod                                                                                             | those of the kind it wraps                                          |

## 6. What is mandatory

Every estimator the agent index lists has channels, and the compiler holds it for the ones to come.
- `Estimator` requires `channels` and `withObservables`. A model without them is not an estimator, and is not accepted
  where a model is an argument (`pipeline`, `crossValidate`, the searches, `oneVsRest`, the ensembles).
- Every base that makes an estimator requires a table: `observable`, `observableEstimator`, `observableExplained`,
  `observableTrainer`, `observableComposite`, `observableMethod`, and `defineInferenceMethod` (its second argument, and
  its third type parameter). `defineEstimator` and `defineExplainedEstimator` take `channels: NOTHING_TO_OBSERVE`, which a
  table with a channel in it does not fit. `iterative` and `defineTrainer` are not public: what they make has no channels.
- A wrapper keeps the types of the model inside it: the models a pipeline, a search, cross-validation, a deep ensemble
  or active learning fitted read their channels with their types (`FittedOf`, `FittedByName` in `learn/estimator.ts`).

The type tests are `lib/learn/bases/mandate.test-d.ts`, `lib/probprog/inference/method.test-d.ts`,
`lib/tune/wrappers.test-d.ts` and `lib/trace/observed-run.test-d.ts`.

A wrapper's `hyper.estimator` (or `base`, `selector`, `regressor`, `estimators` and `final`) reads as the model given
to it, with its channels: the factory ends with `holding(wrapper, field, model)` (`learn/estimator.ts`), which checks
that the wrapper holds that model. Where the wrapper chose the model itself it reads as `Estimator`. The limits:
- `with` and `withObservables` give the wrapper's plain type, in which the model is any `Estimator`. A variable that
  holds a wrapper and is reassigned from its own `with` needs the plain type written on it.
- `cloneEstimator` returns the type it is given, so a change of the model made there is not seen by the compiler.
- `hyper.steps` and `hyper.transformers` of a pipeline, union or column transformer read as `Estimator`: their types
  are on the fitted models by name.

The members of the fairness reductions (`members`, `GridPoint.fitted`) read as `ReductionMember<F>`: the estimator's own
fitted model, or the `ConstantMember` that stands in when a relabelled target has one class. `member.observed?.[name]`
is typed, and undefined for the constant.

A wrapper infers the fitted type from `Estimator<Hyper, F>`, so a base whose fitted value is richer than its parent's
states `fitTransform` again beside `fit` and `revive` (the observable bases do). Without it the compiler takes the
plainer type, and `observed` is lost.

The example scaffold of `apps/pocs` passes an empty table to `defineInferenceMethod`: its paths differ per example and
are read by path.

### 6.1 Plain algorithms whose table depends on their arguments

| algorithms                 | table                  | the names come from                                                                                                               | not a channel                                                                                                                                                            |
| -------------------------- | ---------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `fitAlgorithm`             | `fitChannels(options)` | the type of `options.validation.metrics` (`val_<name>`) and the tables of `options.callbacks` (`Callback.channels`)               | a readout: whether it is a number or a tensor is known only by running it, so read `state.readouts`                                                                      |
| `slotAlgorithm`, `slotted` | `slotChannels(table)`  | the `channels` given in place of `schema`; the state type is written out, so the channel type is too (`slotted<State, Channels>`) |                                                                                                                                                                          |
| `sweep`                    | `sweepChannels(spec)`  | the names `dict` keeps (or the configuration's type for `configs`) and `metrics`, `final`                                         | a knob of arrays, records or mixed types (`state.trials`); `sweep/configurations` and `sweep/best`, which are computed, not written (`sweepConfigurations`, `sweepBest`) |

What a type cannot say is not named. Options typed only as `FitOptions`, and a callback without a table, add no name:
their paths are on the tape and are read by name. With `configs`, every knob of the configuration's type is listed,
and reading one that no configuration sets throws.

### 6.2 Plain algorithms without a table

| algorithms                                                                                                                                                               | why                                                |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------- |
| `boostingAlgorithm`, `restorable`, `smoCore`, `nuSmoCore`, the `gradientDescent` of `pgm`, `bestFirstEngine`, `smoothAlgorithm`, `likelihoodAlgorithm`, `likelihoodSlot` | not exported; what is built on them has the tables |
| `findSAlgorithm`                                                                                                                                                         | it declares `vs/general`, which it never writes    |

The progress counters of `rowsAlgorithm` and `stagedAlgorithm` (`rows`, `problems`) have tables beside them; neither
is exported, and the estimators built on them report the counters as `solver/rows` and `solver/problems`.

## 7. Open decisions

### 7.1 Non-finite numbers in tensor events

A tensor event holds its values as JSON numbers, and the tape's schema refuses the null that NaN becomes. Channels that
can hold NaN are records today, which are written as messages and keep NaN.

Recommendation: encode non-finite values in tensor events, as messages do.
- For: a plain tensor channel could then hold NaN, and the rule about which channels must be records goes away.
- Against: it changes the tape format, so every reader of tensor events must decode it.

### 7.2 Trainers and other bases

`observable` wraps the iterative base, `observableEstimator` the one-call fits and `observableTrainer` the trainer base.
The sweep, agent and online bases still need the same surface. The trainer base types its training curves; its per-layer
paths (`layer/3/weights`) depend on the network, so they are not channels and are asked for by `logs`.

Recommendation: leave the per-layer paths to `logs` until a viewer needs them typed.
- For: a table with one entry per layer would be built from the data, and the compiler could not know its names.
- Against: these are the values that would most gain from a type.

### 7.3 A live session

`session.fittedAt(t)` has `query` but neither `observed` nor `withObservables`. The session an estimator returns also has
no `stop` (true before this work), so `tree/search` of a stopped run is written only by a session of the method
(`session(estimator.method(data))`).

Recommendation: pass `stop` through now. Add `observed` to a session when a viewer needs it.
- For: `stop` is one line, and `readChannel(session.run(), table, name)` already reads a live tape.
- Against: a viewer has to carry the table until `observed` is there.

### 7.4 A model read back from JSON

A revived model has no fit tape, so reading a switched-on fit channel from its `observed` throws. Its queries work and
report the predict channels.

Recommendation: keep it so, and save the tape where the fit values are wanted.
- For: a saved model stays small, and the tape is the one record of a fit.
- Against: two files have to travel together.

### 7.5 Extra fields

A writer or a chain that returns a record with a field its type does not have still compiles.

Recommendation: leave it to the conformance test.
- For: the stricter form needs a wrapper around every value written.
- Against: the mistake shows only when the channel is read.

### 7.6 The size of the split search

Nothing limits what `tree/search` holds.

Recommendation: leave it unlimited while it is off by default, and add a byte budget when a viewer asks for large data.
- For: a truncated record would break the rule that the best score at a node is the one chosen.
- Against: switching it on for a large dataset can use gigabytes.

## 8. Agents

An agent has two sides: what a learning step reports (`learn/...`) and what lies behind an action (`act/...`). Both are
tables of channels with one value per step. `observableAgent` (`rl/observable-agent.ts`) is the one place this is done.
Of the 81 entries of kind `agent` in the agent index, 78 are converted:
- tabular, linear, hierarchical, two-level and off-policy Monte Carlo agents (`tabular.ts`, `approximation.ts`,
  `hierarchical.ts`, `two-level.ts`, `off-policy-monte-carlo.ts`);
- bandits and exploration (`bandits.ts`, `non-stationary-bandits.ts`, `episodic-exploration.ts`, `exploration.ts`);
- deep agents of values, distributions, policies and actor-critics, safe ones among them (`value-based.ts`,
  `distributional.ts`, `distributional-td.ts`, `policy-gradient.ts`, `actor-critic.ts`, `safe.ts`);
- model-based agents, planners and controllers (`model-based.ts`, `planning.ts`, `control.ts`);
- imitation, goal-conditioned, in-context and offline agents (`imitation.ts`, `goal-conditioned.ts`,
  `decision-transformer.ts`, `offline.ts`);
- agents of several players (`cooperative.ts`, `multi-agent.ts`).

The other three are not converted: `randomAgent` and `constantAgent` (`random.ts`) and `policyAgent` (`rl/agent.ts`)
learn nothing, and nothing lies behind their action that the caller did not give them.

Planners, controllers and `offlineAgent` learn nothing as they act, so they have act channels only. Two calls give a
plain `Agent`, without channels: `independentLearners` with a `learner` of your own (the learners inside may be
observable, but their channels are not carried out), and `offlineAgent` or `trainOffline` with an `OfflineLearner` of
your own that has no `channels` and `behind` (`ObservableOfflineLearner`). A wrapper of a plain agent has only the
channels it adds itself.

```ts
const agent = dqn(env).withObservables({ learn: { 'learn/loss': true }, act: { 'act/values': true } })
const trained = trainAgent(env, agent, { episodes: 50, seed: 0 })
trained.observed['learn/loss'].values // Tensor [steps]
trained.observed['act/values'].values // Tensor [actions] at every step
agent.query(trained.agent, observation, key(1)).observed['act/values'] // Tensor [actions], nothing learnt
agent.channels.act['act/values'].description
```

A loop takes its actions and learning steps through `actAndRecord` and `learnAndRecord` (`rl/agent.ts`), which are
`act` and `learn` for an agent with nothing switched on. `trainingAlgorithm` and `banditAlgorithm` do; `trainAgent` and
`runBandit` give the series back as `observed`. A run of your own is read with `agent.observed(run)`, under a policy that
records tensors. Keys and numbers are those of an agent without channels.

### 8.1 Converting an agent

1. Declare the two interfaces and their tables. A name starts with its side. A value is a number
   (`stepChannels.real`, `stepChannels.integer`) or a tensor (`stepChannels.float64`, `stepChannels.int32`, with named
   axes). A flag is an integer, 0 or 1: a series of booleans has no type yet. A family shares one learn table and one
   `report`, as `banditLearnChannels` and `banditReport` do in `agents/bandits.ts`.
2. Replace `act` by `decide(state, observation, key, step)`. It returns `{ action, channels }`, each a
   `step(label, compute)`, computed when first read and then kept. Move the body of `act` into the steps with the same
   keys folded in the same order. A value only a channel needs gets its own step, so that nothing computes it unasked.
3. Write `report(state, transition, previous)`: a thunk per learn channel, read off the state after the step. What the
   update computes and drops has to be kept in the state, as `stats` already requires.
4. Build the agent with `observableAgent({ ...rest, channels, decide, report })` and change the return type to
   `ObservableAgent<G, O, A, Learns, Behind>`.
5. Test as `agents/observable-agents.test.ts` does: the same actions and state with everything on as with nothing on,
   and what is reported agrees with what was done.

A wrapper that spreads the agent and changes `act` keeps the channels, and they then tell what lay behind the choice it
replaced. A wrapper that changes the state type must not spread the agent: `report` and `decide` read the inner state.
A wrapper that builds a new agent uses `wrappedAgent` (`rl/wrapped-agent.ts`): it keeps the channels of the agent inside,
with their types, and can add learn channels of its own, as `intrinsicReward`, `mbpo` and `gail` do. A choice made before
wrapping switches on none of the wrapper's own. `mbpo` reports the update from the real transition, not those from
model rollouts. A wrapper that builds a new agent without it drops the channels.

A loop that calls `agent.act` and `agent.learn` itself writes nothing. The self-play loops of `agents/multi-agent.ts`
go through the two hooks: `selfPlay` writes an observable learner's channels into its own run, at the learner's steps,
and returns them as `observed`; fictitious self-play, which makes its best responses itself, takes the channels in
`observe`, writes each player's under the player's name (`player_0/learn/loss`) and returns them by player. A session of
`defineAgentMethod` declares the paths of its agent. By default it records the channels switched on in the agent; a
`logs` of the session replaces the defaults, as for any path, and may name any channel. A value is at the step of the
session, so in episode units it is that of the episode's last environment step.

An agent with more on it than the contract (`twoLevelAgent` and its `rollout`) wraps `withObservables` so that the type
keeps it, as `two-level.ts` does.

### 8.2 Bandits and exploration

| Agent                                                | `learn/...`                                                                      | `act/...`                                    |
| ---------------------------------------------------- | -------------------------------------------------------------------------------- | -------------------------------------------- |
| every bandit                                         | `counts`, `means`                                                                |                                              |
| `ucb1`, `klUcb`, `slidingWindowUcb`, `discountedUcb` |                                                                                  | `values`, `bounds`                           |
| `epsilonGreedyBandit`                                | `estimates`                                                                      | `values`, `probabilities`, `explored`        |
| `thompsonBernoulli`                                  | `alpha`, `beta`                                                                  | `values`, `samples`                          |
| `thompsonGaussian`                                   | `posterior-means`, `posterior-precisions`, `posterior-shapes`, `posterior-rates` | `values`, `samples`, `precisions`            |
| `exp3`                                               | `log-weights`, `probabilities`, `estimate`                                       | `probabilities`                              |
| `gradientBandit`                                     | `preferences`, `probabilities`, `baseline`, `advantage`                          | `preferences`, `probabilities`               |
| `linUcb`                                             | `theta`                                                                          | `values`, `bounds`                           |
| `linearThompson`                                     | `theta`                                                                          | `values`, `theta`, `samples`                 |
| `rmaxAgent`, `psrlAgent`                             | `visits`, `values`, `policy`, `rewards`, `transitions`                           | `state`, `step`, `value`, `visits`, `values` |
| `ucbviAgent`                                         | as above                                                                         | `state`, `step`, `value`, `visits`           |
| `intrinsicReward`                                    | `intrinsic`, `intrinsic-scale`, `shaped-reward`, and the agent's                 | the agent's                                  |

With a known variance `thompsonGaussian` keeps no precision, shape or rate, and those channels hold empty tensors.
`ucbviAgent` has no `values`: its bonus is not kept in the state, so a value read back would not be the one acted on.

### 8.3 Agents of several players, goals, demonstrations and datasets

The names of a multi-agent series follow the environment's agents, which a table declared once cannot list. `minimaxQ`
and `independentLearners` therefore declare families: a name ending in `*` with the type `valueTypes.map(...)`.
`channelWriter` writes one path per agent (`learn/values/player_0`), and `observed` reads one map per step.

| Agent                                | `learn/...`                                                                           | `act/...`                                   |
| ------------------------------------ | ------------------------------------------------------------------------------------- | ------------------------------------------- |
| `minimaxQ`                           | `q/*`, `value/*`, `strategy/*`, `td-error/*`, `alpha/*`                               | `strategy/*`, `value/*`, `explored/*`       |
| `independentLearners`                | `values/*`, `td-error/*`                                                              | `values/*`, `explored/*`                    |
| `vdn`, `qmix`                        | `loss`, `epsilon`, `updates`                                                          | `values`, `joint-value`, `explored`         |
| `maddpg`                             | `critic-loss`, `actor-loss`                                                           | `mean`, `noise`, `values`                   |
| `goalConditionedQ`                   | `weights`, `td-error`, `weight-norm`, `success-rate`, `relabelled`, `epsilon`         | `values`, `probabilities`, `explored`       |
| `gail`                               | PPO's, `discriminator-loss`, `expert-accuracy`, `policy-accuracy`, `imitation-reward` | PPO's                                       |
| `decisionTransformerAgent`           | `return-to-go`, `context-length`                                                      | `outputs`, `return-to-go`, `context-length` |
| `offlineAgent` of `behaviourCloning` |                                                                                       | `probabilities`, `mean`, `std`              |
| of `cql`, `offlineDqn`               |                                                                                       | `values`                                    |
| of `bcq`                             |                                                                                       | `values`, `probabilities`, `allowed`        |
| of `iql`                             |                                                                                       | `probabilities`, `mean`, `std`, `value`     |
| of `td3bc`                           |                                                                                       | `mean`, `value`                             |
| of `decisionTransformer`             |                                                                                       | `outputs`                                   |

An offline learner declares its `channels` and `behind(state, observation, step)`, which draws nothing. Over box
actions `probabilities` is an empty tensor, and over discrete ones `mean` and `std` are.
