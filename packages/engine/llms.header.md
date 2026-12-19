# omai-engine

> A TypeScript library of numerics, probability, learning, neural networks, RL and datasets. Every iterative routine is
> an `Algorithm` that records a trace. This index lists the main things in `src/lib`: estimators,
> algorithms, datasets, distributions, the records that explain a fit, and the functions reached for by name. It is not
> every export. The source is the reference.

Rendering of its records, traces and sessions (figures, views, players, React bindings) lives in omai-render: see the
`llms.txt` of omai-render (`packages/render/llms.txt` in the repository, `node_modules/omai-render/llms.txt` once
installed).

## Where things are, by task

Import `omai-engine/<domain>`. A few names to start from; the domain's index file lists the rest.
- **Arrays and calculus:** `tensor` (`tensor`, `add`, `matmul`), `autodiff` (`grad`, `vmap`, `jacobian`, `hessian`),
  `numerics/linalg` (`solve`, `cholesky`, `svd`), `numerics/special` (`lgamma`, `erf`), `random` (`key`, `split`).
- **Data with a known answer:** `datasets` (`moons`, `blobs`), `data` (`generate`, `trainValTestSplit`, `withLabelNoise`).
- **Probability and statistics:** `dists` (`normal`, `multivariateNormal`), `stats` (`bootstrapAlgorithm`, `ttest1samp`),
  `information` (`jensenShannonDivergence`), `stochastic` (processes and SDEs).
- **Supervised learning:** `linear` (`linearModel`), `trees` (`decisionTreeClassifier`), `ensembles`, `svm` (`svc`),
  `kernel-methods` (`kernelRidge`), `kernels` (`rbfKernel`), `gp`, `gam`, `survival`, `learn` (pipelines,
  cross-validation, searches, calibration), `recommenders` (`easeRecommender`).
- **Unsupervised learning:** `cluster` (`kMeans`, `dbscan`), `decomposition` (`pca`), `manifold` (`tsne`), `mixture`,
  `covariance`, `anomaly`, `patterns`.
- **Neural networks:** `nn` (modules), `networks` (`mlpClassifier`, `autoencoder`), `losses` (`infoNce`), `optim` (`adam`, `lbfgs`), `embedding`, `fields`.
- **Bayesian inference:** `probprog` (`sample`, `observe`, `plate`, `mcmc`, `svi`, `laplaceApproximation`),
  `sampling` (kernels for Monte Carlo), `message-passing` (expectation and variational message passing), `pgm`.
- **Decisions:** `rl` and `environments` (contracts and tasks), `agents` (learners), `games`, `search`, `tune`.
- **Time and motion:** `timeseries` (`acf`, `fitArma`), `dynamics` (`odeint`, `lorenzField`, Kalman filters, control).
- **Explaining and judging models:** `explain` (`linearShap`, `limeFit`, `saliency`), `metrics` (`rocCurve`,
  `classificationReport`), `fairness`, `causal`.
- **Signals, images, text, graphs:** `signal` (`spectrogram`), `vision` (`detectSift`), `text` (`trainWordPiece`),
  `graph` (`pagerankAlgorithm`).
- **Symbols and logic:** `symbolic`, `logic`, `foundations` (school and undergraduate mathematics, worked step by step).
- **What explanations are made of:** `exposition` (the typed records), `trace` (runs and sessions), `scene` (drawings and
  structures as data).

## Showing how something works

Three things are there to be shown: the data's **truth** (from its generator), the **exposition records** a fit returns,
and the **tape** of a run. omai-render turns the last two into figures. This runs in Node with no browser:

```ts
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { isScene } from 'omai-engine/scene'
import { svc } from 'omai-engine/svm'
import { metricSeries } from 'omai-engine/trace'
import { decisionTreeClassifier } from 'omai-engine/trees'
import { chartToSvg, sceneToSvg } from 'omai-render/svg'
import { metricChart } from 'omai-render/trace'
import { stillOf } from 'omai-render/views'

const size = { width: 640, height: 400 }

// 1. Data from a generator that carries its truth.
const { data, truth } = generate(moons, { knobs: { n: 120, noise: 0.25 }, key: key(0) })

// 2. Fit, then draw each record that explains the fit (here the tree and its pruning path).
const tree = decisionTreeClassifier({ maxDepth: 3 }).fit(data)
const figures = tree.exposition.map((record) => {
  const still = stillOf(record)
  return isScene(still) ? sceneToSvg(still) : chartToSvg(still, size)
})

// 3. Or keep the run: step it, rewind it, read what each step logged.
const session = svc({ kernel: 'rbf', C: 1 }).session(data, { key: key(1) })
session.advance()
const gap = metricSeries(session.run(), 'solver/gap')
const curve = chartToSvg(metricChart(session.run(), ['solver/gap'], { log: true }), size)
```

`figures` and `curve` are SVG text; `gap` is `{ steps, values }`. `stillOf` picks the standard view for any record kind,
so it need not be chosen by hand. To compute a figure's numbers instead, read the record itself: it is plain data. In
React, `ExpositionView` draws any record and `SessionPlayer` plays a run (`omai-render/react`). Longer programs, each
with its figure and tape, are in `examples/` in the repository.

## How to use this index

Go from the domain list below to the domain's page, then to the file, then follow its imports. A small domain's page
has every entry. A large one's is a contents page: the names by folder and file, with import paths and a link to a page
per folder (`index/<domain>/`) that has the entries. Each entry is one line: kind, name,
what it is, `path:line` (relative to the package root) and the import path. Entries are not complete and carry no
signatures: open the source for those. A name can exist in several domains (`gradient`, `solve`, `normal`, `gamma`), so
the import path is part of an entry's identity. `index/index.json` has every entry for tools.

Kinds: `function` (also metrics, losses, tests, autodiff transforms), `estimator` (fit and predict objects),
`algorithm` (a stepped routine you drive or watch), `structure` (a type or contract you build or implement against),
`table` (named options filling a slot), `module` (a neural-network layer or network), `dataset` (a generator that
carries its truth), `distribution`, `kernel`, `agent`. A "(file)" entry is a hub: open the file first, then what it imports.

## Conventions you need

- Import from an entry point, not a file: `import { solve } from 'omai-engine/numerics/linalg'`. Every folder under
  `src/lib` is an import path (`omai-engine/<domain>`, and `omai-engine/<domain>/<subfolder>` for a namespace). Inside the
  library, relative imports carry the `.ts` extension. In the repository, resolving packages to TypeScript source needs
  the `source` condition and a TypeScript loader (`tsx --conditions=source file.ts`; Node's own type stripping does not
  take all of the source). An installed package resolves to its built `dist` with no flags.
- Randomness is explicit: an immutable `Key` from `omai-engine/random` (`key(seed)`, `split(k, n)`, `foldIn(k, i)`).
  There is no `Math.random`, no clock and no hidden state; the same key gives the same draw.
- Tensors are plain arrays outside a transform. Differentiation is opt-in per call, JAX style: `grad(f)(x)`,
  `vmap`, `jvp`, `hessian` from `omai-engine/autodiff`.
- Estimators are configured, not subclassed. `linearModel({ family: 'binomial', alpha: 0.01 }).fit({ x, y })` returns a
  fitted value with its verbs (`predict`, `score`), `params` and `exposition` records. Logistic, ridge and lasso
  regression are configurations of `linearModel`, not separate exports. Hyperparameters can be changed with
  `dbscan({ eps: 0.3 })`.
- A slot is a hyperparameter filled from a table of options (`smoothSolvers`, `optimisers`, `schedules`,
  `regressionLosses`, `fieldEncodings`): the estimator takes the option by name, with that option's own knobs, such as
  `solver: { kind: 'lbfgs', gradTol: 1e-9 }`. An estimator fitted by minimising a smooth objective takes its solver
  from `smoothSolvers`; it is never fused to one solver. The tables list their options (`table.names`).

## Algorithms, runs and the log contract

- An `Algorithm` (`omai-engine/trace`) is `{ name, config, init(key), step(state, ctx), done?, observe? }`.
  `runAlgorithm(algorithm, { seed, maxSteps, tracer })` runs it and records a trace; `iterate` and `runFor` step it
  lazily or in time slices. Step `t` gets the key `foldIn(stepsKey, t)`, so a run is the same however it was paused.
- A step reports through `ctx.log(path, value)` (metrics, tensors) and `ctx.emit(event)`. Paths such as
  `training/loss` form the log contract of the method. `defineContract({ 'solver/objective': scalar() })` declares it
  with literal path types; `defineMethod({ name, config, make, contract })` makes a `Method<S, C, Path>`, so `ctx.log`
  and `defaults` are checked against the paths.
- `session(method, { mode: 'eager' | 'live', steps, seed, logs })` runs a method and keeps the tape: `advance`,
  `stateAt(t)`, `fork(t)`, `probe`, and `metricSeries(session.run(), 'path')` to read a series. Estimators on the
  iterative, trainer, agent and sweep bases carry `.method` and `.session` for free; `fit` is a session run to completion.
- To see inside a model, ask: `decisionTreeClassifier().withObservables({ fit: { 'tree/search': true } }).fit(data)`, then
  `.observed['tree/search']` (typed). `estimator.channels` lists the names; `predict` ones are on `model.query(x).observed`.
- Explanations come back as typed exposition records (`omai-engine/exposition`) beside the result, never as logging.
- Errors are `OmaiError` with a machine-readable code. Test files sit next to code (`foo.test.ts`); fixtures are generated
  from a Python oracle and tests never run Python.

## Where to look

1. This index: find the domain, then the entry.
2. The file at `path:line`: its opening paragraph says what it is; each export has TSDoc with an `@example`.
3. Its imports, for the pieces it composes. A domain folder's `index.ts` opens with a summary of the folder.
