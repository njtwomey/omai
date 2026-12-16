# Typed, opt-in channels

What a model can report while it fits and while it predicts, declared in one place with the type of every value, and
recorded only when somebody asks. The support is in `lib/trace/shapes.ts`, `lib/trace/channels.ts` and
`lib/learn/bases/observable.ts`. It sits on the log contract of the audit beside this file: a channel is a path of the
contract, so it is logged, recorded and replayed like any other. `lib/learn/bases/observable.ts` wraps the iterative base,
`lib/learn/bases/observable-direct.ts` the estimators fitted in one call, and `lib/learn/bases/_observed.ts` holds what
they share.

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

`FitKey<typeof knn>` and `PredictKey<typeof knn>` (from `omai-engine/learn`) are the names of a phase as a union of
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

## 2. The rules

1. Nothing is observed by default. A converted model with nothing switched on writes no channel and computes nothing
   for one. `model.run` is empty, and so is a metric read from it.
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

## 4. Converting a model

1. Write the two interfaces (fit, predict) and their tables. A model with nothing to report while it fits has an empty
   fit table.
2. Replace the base: `iterative` with `observable`, `defineEstimator` with `observableEstimator`,
   `defineExplainedEstimator` with `observableExplained`. Remove the default `logs`.
3. Describe prediction as a chain, and build the verbs from it.
4. Write the fit channels with `channelWriter`, or with `report.at(step)` in a one-call fit.
5. Add a row to the conformance test of the domain (`testing/channels.ts` holds the checks), and take the name off
   `testing/untyped-estimators.ts`. The checks hold every answer of a query to the verb that returns it (`predicted` to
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

## 6. What is converted

The counts are of the estimators in the agent index.

| domain         | estimators | converted | converted names                                                                                            |
| -------------- | ---------- | --------- | ---------------------------------------------------------------------------------------------------------- |
| learn          | 100        | 4         | `kNeighboursClassifier`, `kNeighboursRegressor`, `radiusNeighboursClassifier`, `radiusNeighboursRegressor` |
| trees          | 10         | 4         | `decisionTreeClassifier`, `decisionTreeRegressor`, `extraTreeClassifier`, `extraTreeRegressor`             |
| probprog       | 79         | 0         |                                                                                                            |
| linear         | 40         | 40        | all of them                                                                                                |
| ensembles      | 27         | 0         |                                                                                                            |
| decomposition  | 23         | 22        | all but `convolutionalDictionaryMethod`                                                                    |
| cluster        | 19         | 19        | all of them                                                                                                |
| kernel-methods | 14         | 0         |                                                                                                            |
| covariance     | 12         | 0         |                                                                                                            |
| manifold       | 10         | 0         |                                                                                                            |
| anomaly        | 9          | 0         |                                                                                                            |
| svm            | 8          | 0         |                                                                                                            |
| pgm, rules     | 7 each     | 0         |                                                                                                            |
| gam, gp        | 5 each     | 0         |                                                                                                            |
| all others     | 23         | 0         | agents, embedding, fields, mixture, nn, optim, stats, survival, timeseries, tune, vision                   |

`convolutionalDictionaryMethod` is a method with a demonstration of its own, not an estimator: it takes no data, has no
fitted model and answers no query, so it has no channels to declare and stays on the ratchet.

Close relatives that are not converted are `nearestCentroid` and the classic, Hoeffding, oblique and soft trees. An
unconverted estimator behaves as before: a fit records its method's default paths. The class form `LinearModel` has no
surface of its own, and its `estimator` field does not show the channels in its type.

### 6.1 Making channels mandatory

`lib/learn/bases/channels.ratchet.test.ts` holds the ratchet. An estimator of the agent index either lists its
channels or is named in `testing/untyped-estimators.ts`. A new estimator without channels fails, and the length of the
list only falls.

When the list is empty:
1. Delete the list and its test.
2. Require `channels` in the particulars of `iterative`, `defineEstimator` and every other base, and give their estimators
   the observable surface, so that `observable` stops being a second function.
3. Require a model to have channels wherever one is taken as an argument (`oneVsRest`, pipelines, search).

The compiler then finds whatever was missed, which a test cannot: an estimator built outside the index, or a wrapper
that drops the channels of the model inside it.

## 7. Open decisions

### 7.1 Non-finite numbers in tensor events

A tensor event holds its values as JSON numbers, and the tape's schema refuses the null that NaN becomes. Channels that
can hold NaN are records today, which are written as messages and keep NaN.

Recommendation: encode non-finite values in tensor events, as messages do.
- For: a plain tensor channel could then hold NaN, and the rule about which channels must be records goes away.
- Against: it changes the tape format, so every reader of tensor events must decode it.

### 7.2 Trainers and other bases

`observable` wraps the iterative base and `observableEstimator` the one-call fits. Neural estimators on the trainer base,
the sweep, agent and online bases, and the estimators that wrap other estimators still need the same surface.

Recommendation: convert the other iterative and one-call models first (cluster, decomposition, ensembles), then the
wrappers, then the trainer base with its first model.
- For: most estimators are on the two bases that are done, and their conversion is declarations.
- Against: the per-layer channels of a network are the case that most needs types, and it waits.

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
