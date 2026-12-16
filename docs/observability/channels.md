# Typed, opt-in channels

What a model can report while it fits and while it predicts, declared in one place with the type of every value, and
recorded only when somebody asks. The support is in `lib/trace/shapes.ts`, `lib/trace/channels.ts` and
`lib/learn/bases/observable.ts`. It sits on the log contract of the audit beside this file: a channel is a path of the
contract, so it is logged, recorded and replayed like any other.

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

| where                                        | an editor lists                             | a name it does not have                                     |
| -------------------------------------------- | ------------------------------------------- | ----------------------------------------------------------- |
| `withObservables` on an estimator or a model | the names of the phase, quoted or not; all  | does not compile, and neither does a name of the other phase |
| `observed['…']` on a fit and on a query      | the names switched on                       | does not compile, and neither does a name that is off       |
| `channels.fit['…']`, `channels.predict['…']` | every name of the phase                     | does not compile                                            |
| a `FitKey` or `PredictKey` variable          | every name of the phase                     | does not compile                                            |
| `logs` of `fit` and `session`                | the fit channels and the paths of the base  | does not compile                                            |

`FitKey` and `PredictKey` are every declared name, on or off. A `const` given one name is that name to the compiler, so
`observed[key]` compiles when that channel is on. A parameter typed `PredictKey<typeof knn>` can be any of the names, so
`observed[name]` compiles only when all of them are on. For a partial choice type the parameter as
`keyof typeof query.observed`. A `string` never indexes `observed` or `channels`.

The lists an editor shows come from the language server, not from the type checker, and a changed signature can lose
them while every compile test still passes. `lib/learn/bases/observable.editor.test.ts` asks the server.

Three things take any string, so a wrong name is found only when the code runs or not at all: a pattern in `logs`
(`'tree/*'`), the `logs` of `method(data).session()` for a path under `solver/`, and a tape read by name
(`metricSeries(run, name)`). `readChannel` throws for a name its table does not have.

## 2. The rules

1. Nothing is observed by default. A converted model with nothing switched on writes no channel and computes nothing
   for one.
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

What the compiler checks: the names, the phase, the type of what is read, that a model's table and its prediction steps
cover every declared channel with the declared dtype, and that a value written or returned by a step has the right dtype
and every field. What it does not check: the rank and dimensions of a tensor, and a record with an extra field. The
conformance test (`lib/learn/bases/observable.conformance.test.ts`) checks the shapes, and reading a channel rejects an
extra field.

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

Then give it a value. A predict channel is a step of the model's chain.

```ts
'query/depth': once(() => depthsOf(walk()))
```

A fit channel is written by the algorithm. The function runs only when the channel is subscribed and due.

```ts
const write = channelWriter(ctx, TREE_GROW)
write('tree/depth', () => deepest(nodes))
```

A report made once, at the end of a run, goes in the algorithm's `conclude(state, ctx)` (`tree/search` is written
there).

## 4. Converting a model

This covers models on the iterative base.
1. Write the two interfaces (fit, predict) and their tables.
2. Replace `iterative(...)` with `observable(...)`. Remove the default `logs`.
3. Describe prediction as a chain, and build the verbs from it.
4. Write the fit channels with `channelWriter`.
5. Add a row to the conformance test. A converted estimator without a row fails it.

```ts
return observable<Hyper, State, Params, Verbs, Path, ClassifierAnswers, FitChannels, PredictChannels>({
  name: 'my-model',
  kind: 'classifier',
  defaults,
  channels: { fit: FIT, predict: PREDICT },
  chain: (params) => (x) => {
    const score = once(() => scores(params, x))
    const predicted = once(() => labels(params, score()))
    const proba = once(() => softmax(score()))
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

## 6. What is converted

The counts are of the estimators in the agent index.

| domain         | estimators | converted | converted names                                                                                            |
| -------------- | ---------- | --------- | ---------------------------------------------------------------------------------------------------------- |
| learn          | 100        | 4         | `kNeighboursClassifier`, `kNeighboursRegressor`, `radiusNeighboursClassifier`, `radiusNeighboursRegressor` |
| trees          | 10         | 4         | `decisionTreeClassifier`, `decisionTreeRegressor`, `extraTreeClassifier`, `extraTreeRegressor`             |
| probprog       | 79         | 0         |                                                                                                            |
| linear         | 40         | 0         |                                                                                                            |
| ensembles      | 27         | 0         |                                                                                                            |
| decomposition  | 23         | 0         |                                                                                                            |
| cluster        | 19         | 0         |                                                                                                            |
| kernel-methods | 14         | 0         |                                                                                                            |
| covariance     | 12         | 0         |                                                                                                            |
| manifold       | 10         | 0         |                                                                                                            |
| anomaly        | 9          | 0         |                                                                                                            |
| svm            | 8          | 0         |                                                                                                            |
| pgm, rules     | 7 each     | 0         |                                                                                                            |
| gam, gp        | 5 each     | 0         |                                                                                                            |
| all others     | 23         | 0         | agents, embedding, fields, mixture, nn, optim, stats, survival, timeseries, tune, vision                   |

Close relatives that are not converted are `nearestCentroid` and the classic, Hoeffding, oblique and soft trees. An
unconverted estimator behaves as before: a fit records its method's default paths.

## 7. Open decisions

### 7.1 Non-finite numbers in tensor events

A tensor event holds its values as JSON numbers, and the tape's schema refuses the null that NaN becomes. Channels that
can hold NaN are records today, which are written as messages and keep NaN.

Recommendation: encode non-finite values in tensor events, as messages do.
- For: a plain tensor channel could then hold NaN, and the rule about which channels must be records goes away.
- Against: it changes the tape format, so every reader of tensor events must decode it.

### 7.2 Trainers and other bases

`observable` wraps the iterative base. Neural estimators on the trainer base, and the sweep and agent bases, need the
same wrapping before they can be converted.

Recommendation: convert iterative-base models first (linear, cluster, decomposition), then the trainer base with its
first model.
- For: most estimators are on the iterative base, and their conversion is declarations.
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
