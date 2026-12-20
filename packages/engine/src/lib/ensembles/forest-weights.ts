/**
 * What a fitted forest knows about its training rows, beyond predicting: the weight every training row carries in the
 * prediction at a query point (the leaves it shares with the query, counted by how often the bootstrap drew it), the
 * proximity between training rows, the out-of-bag error after each of the first B trees, and the quantile regression
 * forest of Meinshausen that reads quantiles of the response from those weights instead of its mean.
 */

import { argsortOf, OmaiError } from '../base/index.ts'
import {
  type Chain,
  type NoChannels,
  type ObservableEstimator,
  observable,
  type PredictChain,
  type RegressorAnswers,
} from '../estimator/bases/observable.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { matrixView, targetVector } from '../estimator/validation.ts'
import { fromStorage, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { REGRESSION_CRITERIA } from '../trees/criteria.ts'
import { applyTree, type FittedTree, treeOutputs } from '../trees/tree.ts'
import { forestOptions } from './_forest-options.ts'
import type { AveragingState } from './averaging.ts'
import { type ForestFitChannels, QUANTILE_FOREST_PREDICT, type QuantileForestPredictChannels } from './channels.ts'
import {
  type ForestHyper,
  type ForestParams,
  type ForestPath,
  type ForestProbes,
  forestFit,
  type randomForestRegressor,
} from './forest.ts'

/** How the rows of a leaf share its weight: by the times the bootstrap drew them, or all rows in the leaf alike. */
export type ForestLeafWeights = 'bootstrap' | 'leaf'

/** The hyperparameters of {@link quantileForest}: those of the random forest regressor, and `weights`. */
export type QuantileForestHyper = NonNullable<Parameters<typeof randomForestRegressor>[0]> & {
  /** `'bootstrap'` (default) weights as the forest predicts; `'leaf'` is Meinshausen's rule over every training row. */
  readonly weights?: ForestLeafWeights
}

// The quantile forest's defaults: the random forest regressor's, with leaves of at least 5 rows as in the paper.
const QUANTILE_FOREST_DEFAULTS = {
  nEstimators: 100,
  criterion: 'squared_error',
  minSamplesSplit: 2,
  minSamplesLeaf: 5,
  maxFeatures: 'all',
  minImpurityDecrease: 0,
  bootstrap: true,
  splitter: 'best',
  categorical: [],
  weights: 'bootstrap',
} as const satisfies QuantileForestHyper

/** What the forest functions need of a fitted forest: its parameters. */
export interface FittedForestLike {
  readonly params: ForestParams
}

/** A single fitted tree (its `params`), which is a forest of one. */
export interface FittedTreeLike {
  readonly params: FittedTree
}

/** Options of {@link forestWeights}. */
export interface ForestWeightsOptions {
  /** Use only these trees (default all). */
  readonly trees?: readonly number[]
  /**
   * `'bootstrap'` (default) counts a training row in a leaf as often as the tree's sample drew it, so that the weighted
   * response is the forest's prediction; `'leaf'` counts every training row that falls in the leaf once (Meinshausen
   * 2006), whether the tree saw it or not.
   */
  readonly weights?: ForestLeafWeights
}

/** How often training row `j` was in tree `t`'s sample (1 when the forest kept no bags). */
function bagCount(p: Pick<ForestParams, 'bags'>, t: number, j: number): number {
  return p.bags[t]?.[j] ?? 1
}

/**
 * The weight each training row carries in the forest's prediction at each query row: in every tree, the rows in the
 * query's leaf share weight in proportion to how often the bootstrap drew them, and the trees are averaged. The rows of
 * the result sum to 1, and for a regression forest `weights . y` is exactly its prediction, so the same weights give
 * conditional quantiles (Meinshausen 2006), local averages and the forest's own idea of which training rows are near.
 *
 * @param forest - A fitted random forest or extra trees (its `params` hold the trees and the bootstrap counts), or a
 * single fitted tree, whose weights say which training rows share the query's leaf.
 * @param xTrain - The training features the forest was fitted on, `[n, d]`.
 * @param xNew - The query features, `[m, d]`.
 * @param options - `trees` to use only some of the trees, and `weights`.
 * @returns The weights, `[m, n]`.
 * @throws OmaiError `shape` when `xTrain` has a different number of rows than the bootstrap counts.
 * @reference N. Meinshausen, Quantile regression forests, JMLR 7 (2006); A. Lin and Y. Jeon, Random forests and
 * adaptive nearest neighbors, JASA 101 (2006).
 * @index function Training-row weights behind each forest or tree prediction.
 * @example
 * ```ts
 * import { forestWeights, randomForestRegressor } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * const x = [[0], [1], [2], [3], [4], [5]]
 * const f = randomForestRegressor({ nEstimators: 5 }).fit({ x, y: [0, 0, 0, 5, 5, 5] }, { key: key(0) })
 * const w = forestWeights(f, x, [[0]])
 * Math.round(w.data.reduce((a, v) => a + v, 0)) // => 1
 * ```
 */
export function forestWeights(
  forest: FittedForestLike | FittedTreeLike,
  xTrain: TensorLike,
  xNew: TensorLike,
  options: ForestWeightsOptions = {},
): Tensor {
  const p: Pick<ForestParams, 'trees' | 'bags' | 'nFeatures'> =
    'trees' in forest.params ? forest.params : { trees: [forest.params], bags: [], nFeatures: forest.params.nFeatures }
  const n = matrixView(xTrain, 'forestWeights', { allowNaN: true }).n
  const m = matrixView(xNew, 'forestWeights', { allowNaN: true, nFeatures: p.nFeatures }).n
  const used = options.trees ?? p.trees.map((_, t) => t)
  if (p.bags.length > 0 && (p.bags[0]?.length ?? n) !== n)
    throw new OmaiError('shape', `forestWeights: xTrain has ${n} rows, the forest was fitted on ${p.bags[0]?.length}`)
  const out = new Float64Array(m * n)
  const all = options.weights === 'leaf'
  for (const t of used) {
    const tree = p.trees[t]
    if (tree === undefined) throw new OmaiError('value', `forestWeights: no tree ${t}`)
    const train = applyTree(tree, xTrain)
    const query = applyTree(tree, xNew)
    // The bootstrap mass of every leaf, and its members.
    const mass = new Map<number, number>()
    const members = new Map<number, number[]>()
    for (let j = 0; j < n; j++) {
      const c = all ? 1 : bagCount(p, t, j)
      if (c <= 0) continue
      const leaf = train[j] ?? 0
      mass.set(leaf, (mass.get(leaf) ?? 0) + c)
      const list = members.get(leaf)
      if (list === undefined) members.set(leaf, [j])
      else list.push(j)
    }
    for (let i = 0; i < m; i++) {
      const leaf = query[i] ?? 0
      const total = mass.get(leaf) ?? 0
      if (total <= 0) continue
      for (const j of members.get(leaf) ?? [])
        out[i * n + j] = (out[i * n + j] ?? 0) + (all ? 1 : bagCount(p, t, j)) / total
    }
  }
  for (let k = 0; k < out.length; k++) out[k] = (out[k] ?? 0) / used.length
  return fromStorage(out, [m, n], 'float64')
}

/** Options of {@link forestProximity}. */
export interface ForestProximityOptions {
  /** Count only the trees in which both rows are out of bag (Breiman's out-of-bag proximity; default false). */
  readonly oobOnly?: boolean
}

/**
 * The proximity of every pair of training rows: the share of trees in which they land in the same leaf. With `oobOnly`
 * the share is taken over the trees that left both rows out of their sample, so a tree that has seen a row cannot make
 * it look close to its neighbours (a pair that no tree left out has proximity 0).
 *
 * @param forest - A fitted forest.
 * @param x - The training features, `[n, d]`.
 * @param options - `oobOnly`.
 * @returns The symmetric proximity matrix, `[n, n]`, with ones on the diagonal.
 * @reference L. Breiman, Random forests, Machine Learning 45 (2001), section on proximities.
 * @index function Random forest proximity between every pair of training rows.
 * @example
 * ```ts
 * import { forestProximity, randomForestRegressor } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * const x = [[0], [1], [2], [10], [11], [12]]
 * const f = randomForestRegressor({ nEstimators: 10 }).fit({ x, y: [0, 0, 0, 9, 9, 9] }, { key: key(0) })
 * const prox = forestProximity(f, x)
 * (prox.data[0] ?? 0) // => 1
 * ```
 */
export function forestProximity(forest: FittedForestLike, x: TensorLike, options: ForestProximityOptions = {}): Tensor {
  const p = forest.params
  const n = matrixView(x, 'forestProximity', { allowNaN: true }).n
  const oobOnly = options.oobOnly ?? false
  const hits = new Float64Array(n * n)
  const trials = new Float64Array(n * n)
  p.trees.forEach((tree, t) => {
    const leaf = applyTree(tree, x)
    const free = Array.from({ length: n }, (_, j) => !oobOnly || bagCount(p, t, j) === 0)
    for (let i = 0; i < n; i++) {
      if (!free[i]) continue
      for (let j = 0; j < n; j++) {
        if (!free[j]) continue
        trials[i * n + j] = (trials[i * n + j] ?? 0) + 1
        if (leaf[i] === leaf[j]) hits[i * n + j] = (hits[i * n + j] ?? 0) + 1
      }
    }
  })
  const out = Float64Array.from(hits, (h, k) => ((trials[k] ?? 0) > 0 ? h / (trials[k] ?? 1) : 0))
  for (let i = 0; i < n; i++) out[i * n + i] = 1
  return fromStorage(out, [n, n], 'float64')
}

/** Options of {@link oobCurve}. */
export interface OobCurveOptions {
  /**
   * What to report after each tree: `'error'` (default), the error rate for a classifier and the mean squared error for a
   * regressor, or `'score'`, the accuracy and the R-squared.
   */
  readonly scoring?: 'error' | 'score'
}

/**
 * The out-of-bag error (or score) of the forest after each of its first B trees: every training row is predicted by
 * the trees among the first B that did not draw it, and the rows that at least one of them left out are scored. The
 * last value is the forest's own `oobScore` (as an error, when asked for that).
 *
 * @param forest - A fitted forest (with bootstrap counts: random forests, not extra trees without bootstrap).
 * @param data - The training features and targets.
 * @param options - `scoring`.
 * @returns One value per tree; NaN while fewer than two rows have been left out by any tree.
 * @index function Out-of-bag error of a forest as trees are added.
 * @example
 * ```ts
 * import { oobCurve, randomForestRegressor } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 30 }, (_, i) => [i])
 * const y = x.map(([v = 0]) => (v < 15 ? 0 : 1))
 * const f = randomForestRegressor({ nEstimators: 20 }).fit({ x, y }, { key: key(0) })
 * oobCurve(f, { x, y }).length // => 20
 * ```
 */
export function oobCurve(forest: FittedForestLike, data: LearnData, options: OobCurveOptions = {}): number[] {
  const p = forest.params
  const x = matrixView(data.x, 'oobCurve', { allowNaN: true, nFeatures: p.nFeatures })
  const y = targetVector(data.y ?? [], 'oobCurve', x.n)
  const classifier = p.classes.length > 0
  const k = Math.max(p.classes.length, 1)
  const codes = classifier ? Array.from(y, (v) => p.classes.indexOf(v)) : []
  const sum = new Float64Array(x.n * k)
  const count = new Float64Array(x.n)
  const scoring = options.scoring ?? 'error'
  return p.trees.map((tree, t) => {
    const out = toFlat(treeOutputs(tree, data.x))
    for (let i = 0; i < x.n; i++) {
      if (bagCount(p, t, i) !== 0) continue
      count[i] = (count[i] ?? 0) + 1
      for (let c = 0; c < k; c++) sum[i * k + c] = (sum[i * k + c] ?? 0) + (out[i * k + c] ?? 0)
    }
    const rows = Array.from({ length: x.n }, (_, i) => i).filter((i) => (count[i] ?? 0) > 0)
    if (rows.length < 2) return Number.NaN
    if (classifier) {
      let right = 0
      for (const i of rows) {
        let best = 0
        for (let c = 1; c < k; c++) if ((sum[i * k + c] ?? 0) > (sum[i * k + best] ?? 0)) best = c
        if (best === codes[i]) right++
      }
      return scoring === 'error' ? 1 - right / rows.length : right / rows.length
    }
    let sse = 0
    let mean = 0
    for (const i of rows) mean += (y[i] ?? 0) / rows.length
    let total = 0
    for (const i of rows) {
      sse += ((y[i] ?? 0) - (sum[i] ?? 0) / (count[i] ?? 1)) ** 2
      total += ((y[i] ?? 0) - mean) ** 2
    }
    return scoring === 'error' ? sse / rows.length : total > 0 ? 1 - sse / total : Number.NaN
  })
}

/** The fitted parameters of {@link quantileForest}: the forest and the training data its weights refer to. */
export type QuantileForestParams = {
  readonly forest: ForestParams
  /** Training features, row-major, and their shape. */
  readonly x: number[]
  readonly n: number
  readonly d: number
  /** Training targets. */
  readonly y: number[]
  /** How the rows of a leaf share its weight. */
  readonly weights?: ForestLeafWeights
}

/** What a fitted quantile regression forest offers. */
export interface QuantileForestVerbs {
  readonly nFeaturesIn: number
  /** The forest's mean prediction, `[m]`. */
  readonly predict: (x: TensorLike) => Tensor
  /** The conditional quantiles at the given levels, `[m, levels]`. */
  readonly predictQuantiles: (x: TensorLike, levels: readonly number[]) => Tensor
  /** The weights on the training rows at each query row, `[m, n]`. */
  readonly predictWeights: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
}

/** The hyperparameters of a quantile forest in full: the forest's and `weights`. */
export type QuantileForestSettings = ForestHyper & { readonly weights: ForestLeafWeights }

/**
 * A quantile regression forest: the observable base over its forest, one tree a step, with the forest's fit channels
 * and the training rows its weights refer to.
 */
export type QuantileForestEstimator = ObservableEstimator<
  QuantileForestSettings,
  AveragingState<FittedTree>,
  QuantileForestParams,
  QuantileForestVerbs,
  ForestPath,
  RegressorAnswers,
  ForestFitChannels,
  QuantileForestPredictChannels,
  NoChannels,
  NoChannels,
  never,
  ForestProbes
>

/** Prediction of a fitted quantile forest: the weight of every training row at each query, and the mean under them. */
function quantileForestChain(p: QuantileForestParams): Chain<RegressorAnswers, QuantileForestPredictChannels> {
  const trainX = fromStorage(Float64Array.from(p.x), [p.n, p.d], 'float64')
  return (x, step) => {
    const weights = step(
      'weights',
      () => forestWeights({ params: p.forest }, trainX, x, { weights: p.weights ?? 'bootstrap' }) as Tensor<'float64'>,
    )
    const predicted = step('predicted', () => {
      const w = weights()
      const m = w.shape[0] ?? 0
      return fromStorage(
        Float64Array.from({ length: m }, (_, i) => {
          let s = 0
          for (let j = 0; j < p.n; j++) s += (w.data[i * p.n + j] ?? 0) * (p.y[j] ?? 0)
          return s
        }),
        [m],
        'float64',
      )
    })
    return { answers: { predicted }, channels: { 'query/weights': weights } }
  }
}

function quantileForestVerbs(
  p: QuantileForestParams,
  chain: (x: TensorLike) => PredictChain<RegressorAnswers, QuantileForestPredictChannels>,
): QuantileForestVerbs {
  const order = argsortOf(Float64Array.from(p.y))
  const weightsAt = (x: TensorLike): Tensor => chain(x).channels['query/weights']()
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  return {
    nFeaturesIn: p.d,
    predict,
    predictWeights: weightsAt,
    predictQuantiles: (x, levels) => {
      for (const q of levels)
        if (!(q >= 0 && q <= 1)) throw new OmaiError('value', `quantileForest: levels must lie in [0, 1], got ${q}`)
      const w = weightsAt(x)
      const m = w.shape[0] ?? 0
      const out = new Float64Array(m * levels.length)
      const last = order.length - 1
      for (let i = 0; i < m; i++) {
        // The smallest response whose cumulative weight reaches the level: Meinshausen's inverse of F(y | x).
        const row = w.data.subarray(i * p.n, (i + 1) * p.n)
        const levelOrder = argsortOf(Float64Array.from(levels))
        let r = 0
        let cumulative = row[order[0] ?? 0] ?? 0
        for (const l of levelOrder) {
          const q = levels[l] ?? 0
          while (r < last && (cumulative < q - 1e-12 || (row[order[r] ?? 0] ?? 0) <= 0)) {
            r++
            cumulative += row[order[r] ?? 0] ?? 0
          }
          out[i * levels.length + l] = p.y[order[r] ?? 0] ?? 0
        }
      }
      return fromStorage(out, [m, levels.length], 'float64')
    },
    score: (data) => {
      const pred = toFlat(predict(data.x))
      const y = targetVector(data.y ?? [], 'quantileForest', pred.length)
      let sse = 0
      let total = 0
      const mean = y.reduce((a, v) => a + v, 0) / y.length
      y.forEach((v, i) => {
        sse += (v - (pred[i] ?? 0)) ** 2
        total += (v - mean) ** 2
      })
      return 1 - sse / total
    },
  }
}

/**
 * The quantile regression forest (Meinshausen 2006): a random forest regressor whose leaves keep all their training
 * responses, so that the prediction at a point is the whole conditional distribution `sum_j w_j(x) 1{y_j <= y}` and not
 * only its mean. Quantiles come from it directly, with no new fit per level and no crossing. The defaults are the
 * forest's, with leaves of at least 5 rows as in the paper. The fit grows the forest one tree a step, with the forest's
 * channels (`session` steps through it, and `fittedAt(t)` reads quantiles from the first t trees).
 *
 * @param hyper - The forest's hyperparameters (`nEstimators`, `minSamplesLeaf`, `maxFeatures`, ...) and `weights`.
 * @returns The estimator; `fit(data, { key })` gives a fitted forest with `predictQuantiles(x, levels)`.
 * @throws OmaiError `value` for a level outside [0, 1].
 * @reference N. Meinshausen, Quantile regression forests, Journal of Machine Learning Research 7 (2006).
 * @index estimator Quantile regression forest: conditional quantiles from forest weights.
 * @example
 * ```ts
 * import { quantileForest } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 40 }, (_, i) => [i / 40])
 * const y = x.map(([v = 0], i) => v + (i % 2 === 0 ? 0.1 : -0.1))
 * const f = quantileForest({ nEstimators: 10 }).fit({ x, y }, { key: key(0) })
 * const q = f.predictQuantiles([[0.5]], [0.1, 0.9])
 * (q.data[0] ?? 0) < (q.data[1] ?? 0) // => true
 * ```
 */
export function quantileForest(hyper: QuantileForestHyper = {}): QuantileForestEstimator {
  checkOptions(
    'quantile-forest',
    hyper,
    forestOptions<ForestHyper & { readonly weights?: ForestLeafWeights }>(
      QUANTILE_FOREST_DEFAULTS,
      REGRESSION_CRITERIA,
      {
        weights: ['leaf', 'bootstrap'],
      },
    ),
  )
  const fit = forestFit('quantile-forest', false)
  // The rows the weights refer to: missing values are the forest's to place, and the weights need only the leaves.
  const rowsOf = (data: LearnData) => {
    const x = matrixView(data.x, 'quantileForest', { allowNaN: true })
    const y = targetVector(data.y ?? [], 'quantileForest', x.n)
    return { x: Array.from(x.data), n: x.n, d: x.d, y: Array.from(y) }
  }
  return observable<
    QuantileForestSettings,
    AveragingState<FittedTree>,
    QuantileForestParams,
    QuantileForestVerbs,
    ForestPath,
    RegressorAnswers,
    ForestFitChannels,
    QuantileForestPredictChannels,
    NoChannels,
    NoChannels,
    never,
    ForestProbes
  >(
    {
      name: 'quantile-forest',
      kind: 'regressor',
      defaults: QUANTILE_FOREST_DEFAULTS,
      channels: { fit: fit.channels, predict: QUANTILE_FOREST_PREDICT },
      // A tree record per step is large: the run's header declares it only when it is switched on.
      onRequest: ['ensemble/tree'],
      algorithm: (data, h) => fit.algorithm(data, h),
      params: (state, data, h) => ({ forest: fit.params(state, data), ...rowsOf(data), weights: h.weights }),
      maxSteps: (h) => h.nEstimators,
      probes: fit.probes,
      chain: (p) => quantileForestChain(p),
      verbs: (p, _h, chain) => quantileForestVerbs(p, chain),
    },
    { ...QUANTILE_FOREST_DEFAULTS, ...hyper },
  )
}
