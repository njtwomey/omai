/**
 * Half-space trees (Tan, Ting and Liu, 2011), an anomaly detector for streams. Each tree halves a box around the data
 * again and again along random features, before any data is seen. A window of the stream then counts how many of its
 * rows fall in each node (its mass), and the rows of the next window are scored against those counts: a row that lands
 * where the last window left little mass is unusual. Scoring and learning cost the height of the trees per row, the
 * memory does not grow with the stream, and a change of the distribution is forgotten after one window.
 * `halfSpaceTreesAlgorithm` consumes a stream a row per step; `halfSpaceTrees` is the detector.
 */

import { OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { type LearnData, matrixView } from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import { dict, int } from '../space/index.ts'
import {
  add,
  arange,
  asTensor,
  cast,
  concat,
  cumsum,
  div,
  equal,
  floor,
  greater,
  less,
  logicalNot,
  max,
  maximum,
  min,
  minimum,
  mul,
  oneHot,
  ones,
  pow,
  reshape,
  slice,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import { type Algorithm, channels, derived, type Steps } from '../trace/index.ts'
import { type DetectorFit, fittedDetector } from './_fitted-detector.ts'
import {
  HALF_SPACE_FIT,
  HALF_SPACE_PREDICT,
  type HalfSpaceFitChannels,
  type HalfSpacePredictChannels,
} from './channels.ts'
import { contaminationSpace, contaminationThreshold, type DetectorParams, type FittedDetector } from './combine.ts'

/** The splits of a forest, which are chosen before any data: per tree, the internal nodes in heap order. */
export type HalfSpaceForest = {
  readonly trees: number
  readonly height: number
  readonly features: number
  /** The feature an internal node splits `[trees * (2^height - 1)]`. */
  readonly split: number[]
  /** Where it splits it, in the unit box of the data. */
  readonly at: number[]
}

/**
 * Draw a forest. A tree's box along a feature is `s -+ 2 max(s, 1 - s)` for a uniform `s`, so that it covers the unit
 * box and a margin around it; a node picks a feature at random and halves its own box there. The children of node `i`
 * are `2i + 1` (below the split) and `2i + 2`.
 *
 * @param features - The number of features.
 * @param options - `trees` (default 25) and `height` (default 8).
 * @param key - The randomness.
 * @returns The splits.
 * @example
 * ```ts
 * import { halfSpaceForest } from 'omai-engine/anomaly'
 * import { key } from 'omai-engine/random'
 * halfSpaceForest(2, { trees: 3, height: 2 }, key(0)).split.length // => 9
 * ```
 */
export function halfSpaceForest(
  features: number,
  options: { readonly trees?: number; readonly height?: number },
  key: Key,
): HalfSpaceForest {
  const trees = options.trees ?? 25
  const height = options.height ?? 8
  const internal = 2 ** height - 1
  const starts = uniform(foldIn(key, 0), [trees, features])
  const picks = uniform(foldIn(key, 1), [trees, internal])
  const spread = mul(maximum(starts, sub(1, starts)), 2)
  // The box of every node of a level, per feature `[trees, nodes, features]`, from the root down: a node's two children
  // are its box cut in half at the middle of the feature it picks, and sit side by side in the next level.
  let low: Value = reshape(sub(starts, spread), [trees, 1, features])
  let high: Value = reshape(add(starts, spread), [trees, 1, features])
  const chosen: Value[] = []
  const middles: Value[] = []
  for (let depth = 0; depth < height; depth++) {
    const first = 2 ** depth - 1
    const width = 2 ** depth
    const pick = slice(picks, [undefined, first], [undefined, first + width])
    const feature = minimum(floor(mul(pick, features)), features - 1)
    const onFeature = oneHot(feature, features)
    const middle = div(add(sum(mul(low, onFeature), 2), sum(mul(high, onFeature), 2)), 2)
    const there = greater(onFeature, 0)
    const cutAt = reshape(middle, [trees, width, 1])
    const lowAbove = where(there, cutAt, low)
    const highBelow = where(there, cutAt, high)
    chosen.push(feature)
    middles.push(middle)
    low = reshape(stack([low, lowAbove], 2), [trees, 2 * width, features])
    high = reshape(stack([highBelow, high], 2), [trees, 2 * width, features])
  }
  return {
    trees,
    height,
    features,
    split: toFlat(concat(chosen, 1)),
    at: toFlat(concat(middles, 1)),
  }
}

/** The state of a stream through half-space trees. */
export type HalfSpaceState = {
  readonly forest: HalfSpaceForest
  /** The first window's smallest values and widths: a row enters the trees as `(row - lower) / range`. */
  readonly lower: number[]
  readonly range: number[]
  readonly window: number
  readonly sizeLimit: number
  /** Rows consumed. */
  readonly t: number
  /** Rows in the window being counted, and windows completed. */
  readonly count: number
  readonly windows: number
  /** The mass of each node in the last completed window, and so far in this one `[trees * (2^(height+1) - 1)]`. */
  readonly reference: Int32Array
  readonly latest: Int32Array
  /**
   * The score of each row consumed, against the window before it (the first window's against itself, so there are none
   * until the first window is complete).
   */
  readonly scores: number[]
}

/** The nodes of a tree of this height, internal and leaves. */
const nodesOf = (height: number): number => 2 ** (height + 1) - 1

/** Where a row (the numbers at `at` of `data`) ends in one tree, scored against a window: the node's mass and depth. */
function terminal(
  forest: HalfSpaceForest,
  mass: ArrayLike<number>,
  data: ArrayLike<number>,
  at: number,
  tree: number,
  sizeLimit: number,
): { readonly mass: number; readonly depth: number } {
  const internal = 2 ** forest.height - 1
  const nodes = nodesOf(forest.height)
  let node = 0
  let depth = 0
  while (depth < forest.height && (mass[tree * nodes + node] as number) > sizeLimit) {
    const s = tree * internal + node
    node = 2 * node + ((data[at + (forest.split[s] as number)] as number) < (forest.at[s] as number) ? 1 : 2)
    depth++
  }
  return { mass: mass[tree * nodes + node] as number, depth }
}

/** Add a row to the mass of every node it passes, root to leaf, in every tree. */
function count(forest: HalfSpaceForest, mass: Int32Array, data: ArrayLike<number>, at: number): void {
  const internal = 2 ** forest.height - 1
  const nodes = nodesOf(forest.height)
  for (let tree = 0; tree < forest.trees; tree++) {
    let node = 0
    for (let depth = 0; ; depth++) {
      mass[tree * nodes + node] = (mass[tree * nodes + node] as number) + 1
      if (depth === forest.height) break
      const s = tree * internal + node
      node = 2 * node + ((data[at + (forest.split[s] as number)] as number) < (forest.at[s] as number) ? 1 : 2)
    }
  }
}

/** The mean over the trees of the terminal mass times `2^depth`, over the window: 1 for rows spread evenly. */
function densityOf(
  forest: HalfSpaceForest,
  mass: ArrayLike<number>,
  data: ArrayLike<number>,
  at: number,
  window: number,
  sizeLimit: number,
): number {
  let total = 0
  for (let tree = 0; tree < forest.trees; tree++) {
    const end = terminal(forest, mass, data, at, tree, sizeLimit)
    total += end.mass * 2 ** end.depth
  }
  return total / (forest.trees * window)
}

/** The anomaly score of a density: 1 where the window left nothing, 0.5 where it was as dense as an even spread. */
const scoreOf = (density: number): number => 1 / (1 + density)

/** The rows of a matrix as a tensor, and its sizes. */
const rowsOf = (x: TensorLike, features?: number): { readonly rows: Value; readonly n: number; readonly d: number } => {
  const view = matrixView(x, 'halfSpaceTrees', features === undefined ? {} : { nFeatures: features })
  return { rows: reshape(asTensor(view.data, 'float64'), [view.n, view.d]), n: view.n, d: view.d }
}

/** Rows in the unit box: `(row - lower) / range`. */
const unitOf = (rows: Value, lower: readonly number[], range: readonly number[]): Value =>
  div(sub(rows, asTensor(lower, 'float64')), asTensor(range, 'float64'))

/** Take one row (the numbers at `at` of `data`) into a state: score it against the last window, count it, and turn the window over when it is full. */
function consume(s: HalfSpaceState, data: ArrayLike<number>, at: number): HalfSpaceState {
  const latest = s.latest.slice()
  count(s.forest, latest, data, at)
  const full = s.count + 1 === s.window
  const scores =
    s.windows === 0
      ? s.scores
      : s.scores.concat(scoreOf(densityOf(s.forest, s.reference, data, at, s.window, s.sizeLimit)))
  return {
    ...s,
    t: s.t + 1,
    count: full ? 0 : s.count + 1,
    windows: s.windows + (full ? 1 : 0),
    reference: full ? latest : s.reference,
    latest: full ? new Int32Array(latest.length) : latest,
    scores,
  }
}

/**
 * The node each row passes at each depth in each tree, root first, as ids over the whole forest (`tree * nodes + node`)
 * `[rows, trees, height + 1]`: the walk of a batch of independent rows, level by level for every row and tree together.
 */
function pathsOf(forest: HalfSpaceForest, unit: Value): Value {
  const { trees, height, features } = forest
  const internal = 2 ** height - 1
  const m = unit.shape[0] as number
  const split = asTensor(forest.split, 'int32')
  const cuts = asTensor(forest.at, 'float64')
  const cells = reshape(unit, [-1])
  const ofRow = reshape(mul(arange(m, undefined, 1, { dtype: 'int32' }), features), [m, 1])
  const ofTree = reshape(arange(trees, undefined, 1, { dtype: 'int32' }), [1, trees])
  let node: Value = zeros([m, trees], { dtype: 'int32' })
  const levels: Value[] = []
  for (let depth = 0; depth <= height; depth++) {
    levels.push(add(mul(ofTree, nodesOf(height)), node))
    if (depth === height) break
    const at = add(mul(ofTree, internal), node)
    const value = take(cells, add(ofRow, take(split, at)))
    node = add(mul(node, 2), where(less(value, take(cuts, at)), 1, 2))
  }
  return cast(stack(levels, 2), 'int32')
}

/** What {@link terminal} finds for a batch of rows, given their paths: the mass and the depth of each, `[rows, trees]`. */
function endsOf(
  forest: HalfSpaceForest,
  mass: Value,
  paths: Value,
  sizeLimit: number,
): { readonly mass: Value; readonly depth: Value } {
  const along = take(mass, paths)
  const inner = slice(along, [undefined, undefined, 0], [undefined, undefined, forest.height])
  const closed = logicalNot(greater(inner, sizeLimit))
  const depth = sum(equal(cumsum(closed, 2), 0), 2)
  return { mass: sum(mul(along, oneHot(depth, forest.height + 1)), 2), depth }
}

/** {@link densityOf} and {@link scoreOf} for a batch, from the ends of its rows `[rows]`. */
const batchDensity = (
  forest: HalfSpaceForest,
  end: { readonly mass: Value; readonly depth: Value },
  window: number,
): Value => div(sum(mul(end.mass, pow(2, end.depth)), 1), forest.trees * window)

const batchScore = (density: Value): Value => div(1, add(1, density))

/** The options of {@link halfSpaceTreesAlgorithm}. */
export interface HalfSpaceTreesOptions {
  /** Default 25. */
  readonly trees?: number
  /** The depth of the leaves (default 8). */
  readonly height?: number
  /** Rows of a window (default 250, at most the rows of the stream). */
  readonly window?: number
  /** A node with at most this mass ends the walk of a row (default a tenth of the window). */
  readonly sizeLimit?: number
  /** Draws the splits (default key(0)). */
  readonly key?: Key
}

/**
 * Half-space trees over a stream, one row per step. The first window sets the range of each feature and the first
 * masses (its rows are scored against them when it is complete); every later row is scored against the window before
 * it, then counted.
 *
 * @param x - The stream `[n, d]`, in order.
 * @param options - The forest and the window.
 * @returns The algorithm; `state.scores` are the scores in the order of the stream.
 * @throws OmaiError `value` for a window below 1.
 * @index algorithm Half-space trees: score a stream against its last window.
 * @example
 * ```ts
 * import { halfSpaceTreesAlgorithm } from 'omai-engine/anomaly'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const stream = [[0], [0.1], [0.2], [0.1], [0], [0.2], [0.1], [9]]
 * const { state } = runAlgorithm(halfSpaceTreesAlgorithm(stream, { window: 6 }), { maxSteps: 100 })
 * ;[state.scores.length, state.windows] // => [8, 1]
 * // The last row lands where the first window put nothing.
 * state.scores[7] // => 1
 * ```
 */
export function halfSpaceTreesAlgorithm(x: TensorLike, options: HalfSpaceTreesOptions = {}): Algorithm<HalfSpaceState> {
  const { rows, n, d: features } = rowsOf(x)
  const window = Math.min(options.window ?? 250, n)
  if (!(window >= 1)) throw new OmaiError('value', `halfSpaceTrees: window must be at least 1, got ${window}`)
  const sizeLimit = options.sizeLimit ?? 0.1 * window
  const trees = options.trees ?? 25
  const height = options.height ?? 8
  const head = slice(rows, [0], [window])
  const low = min(head, 0)
  const spread = sub(max(head, 0), low)
  const lower = toFlat(low)
  const range = toFlat(where(equal(spread, 0), 1, spread))
  const unit = unitOf(rows, lower, range)
  const data = toFlat(unit)
  return {
    name: 'halfSpaceTrees',
    config: { trees, height, window, sizeLimit },
    schema: channels({}),
    init: () => {
      const forest = halfSpaceForest(features, { trees, height }, resolveKey(options, 'halfSpaceTreesAlgorithm'))
      const nodes = trees * nodesOf(height)
      return {
        forest,
        lower,
        range,
        window,
        sizeLimit,
        t: 0,
        count: 0,
        windows: 0,
        reference: new Int32Array(nodes),
        latest: new Int32Array(nodes),
        scores: [],
      }
    },
    step: (s) => {
      const next = consume(s, data, s.t * features)
      if (s.windows > 0 || next.windows === 0) return next
      // The first window's rows can only be scored once it is complete: the rows are independent, so they go together.
      const ends = endsOf(s.forest, asTensor(next.reference), pathsOf(s.forest, slice(unit, [0], [window])), sizeLimit)
      return { ...next, scores: toFlat(batchScore(batchDensity(s.forest, ends, window))) }
    },
    done: (s) => (s.t >= n ? 'completed' : undefined),
    reason: () => 'the whole stream was consumed',
  }
}

/** The hyperparameters of {@link halfSpaceTrees}. */
export interface HalfSpaceTreesHyper {
  /** Default 25. */
  readonly trees: number
  /** Default 8. */
  readonly height: number
  /** Rows of a window (default 250, at most the rows fitted). */
  readonly window: number
  /** The fraction of rows flagged, which sets the threshold (default 0.1). */
  readonly contamination: number
}

/** The fitted forest: the splits, the window that scores, and the one being counted. */
export type HalfSpaceModel = {
  readonly forest: HalfSpaceForest
  readonly lower: number[]
  readonly range: number[]
  readonly window: number
  readonly sizeLimit: number
  readonly count: number
  readonly windows: number
  readonly reference: number[]
  readonly latest: number[]
  /** The scores of the rows fitted, in stream order. */
  readonly scores: number[]
}

const modelOf = (s: HalfSpaceState): HalfSpaceModel => ({
  forest: s.forest,
  lower: s.lower,
  range: s.range,
  window: s.window,
  sizeLimit: s.sizeLimit,
  count: s.count,
  windows: s.windows,
  reference: Array.from(s.reference),
  latest: Array.from(s.latest),
  scores: s.scores,
})

/** The state a fitted forest goes on from, with no scores of its own. */
const stateOf = (m: HalfSpaceModel): HalfSpaceState => ({
  forest: m.forest,
  lower: m.lower,
  range: m.range,
  window: m.window,
  sizeLimit: m.sizeLimit,
  t: 0,
  count: m.count,
  windows: m.windows,
  reference: Int32Array.from(m.reference),
  latest: Int32Array.from(m.latest),
  scores: [],
})

/** What rows that arrive later do to a fitted forest. */
export interface HalfSpaceUpdate {
  /** The score of each new row against the window before it. */
  readonly scores: Tensor<'float64'>
  /** The parameters after the rows: `revive` them for the detector that has seen them (the threshold is kept). */
  readonly params: DetectorParams<HalfSpaceModel, null>
}

/** The verbs half-space trees add to a detector. */
export interface HalfSpaceVerbs {
  /** Take more of the stream: score each row, then learn from it. */
  readonly update: (x: TensorLike) => HalfSpaceUpdate
}

/** The type of {@link halfSpaceTrees}. */
export type HalfSpaceTrees = FittedDetector<
  HalfSpaceTreesHyper,
  HalfSpaceState,
  HalfSpaceModel,
  null,
  HalfSpaceVerbs,
  HalfSpaceFitChannels,
  HalfSpacePredictChannels
>

function fitOf(data: LearnData, h: HalfSpaceTreesHyper): DetectorFit<HalfSpaceState, HalfSpaceModel> {
  return {
    algorithm: (key) => halfSpaceTreesAlgorithm(data.x, { trees: h.trees, height: h.height, window: h.window, key }),
    contract: () => ({
      'stream/score': derived<HalfSpaceState>({
        description: HALF_SPACE_FIT['stream/score'].description,
        compute: (s) => s.scores[s.t - 1] ?? 1,
      }),
      'stream/windows': derived<HalfSpaceState>({
        description: HALF_SPACE_FIT['stream/windows'].description,
        compute: (s) => s.windows,
      }),
    }),
    model: modelOf,
  }
}

/**
 * Half-space trees as an outlier detector. `fit` runs the rows through the forest in their order, one per step; the
 * threshold is the `1 - contamination` quantile of the scores they got as they passed. A query is scored against the
 * last complete window and is not learnt from: `update` does that. Scores are in (0, 1], 0.5 where the window was as
 * dense as an even spread and 1 where it left nothing.
 *
 * @param hyper - `trees`, `height`, `window`, `contamination`.
 * @returns The estimator, of kind `outlier`.
 * @index estimator Half-space trees anomaly detector for streams.
 * @example
 * ```ts
 * import { halfSpaceTrees } from 'omai-engine/anomaly'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0, 0], [1, 1], [0, 1], [1, 0], [0.5, 0.5], [0.4, 0.6], [0.6, 0.4], [0.5, 0.4]]
 * const fitted = halfSpaceTrees({ window: 8, contamination: 0.2 }).fit({ x })
 * toFlat(fitted.predict([[0.5, 0.5], [3, 3]])) // => [1, -1]
 * ```
 */
export function halfSpaceTrees(hyper: Partial<HalfSpaceTreesHyper> = {}): HalfSpaceTrees {
  checkOptions('half-space-trees', hyper, {
    trees: 'number',
    height: 'number',
    window: 'number',
    contamination: 'number',
  })
  const full: HalfSpaceTreesHyper = { trees: 25, height: 8, window: 250, contamination: 0.1, ...hyper }
  return fittedDetector<
    HalfSpaceTreesHyper,
    HalfSpaceState,
    HalfSpaceModel,
    null,
    HalfSpaceVerbs,
    HalfSpaceFitChannels,
    HalfSpacePredictChannels
  >(
    {
      name: 'half-space-trees',
      defaults: full,
      hyperSpace: (h) =>
        dict({
          trees: int(1, 100, { default: h.trees }),
          height: int(1, 12, { default: h.height }),
          window: int(2, 10000, { default: h.window }),
          contamination: contaminationSpace(h.contamination),
        }),
      channels: { fit: HALF_SPACE_FIT, predict: HALF_SPACE_PREDICT },
      fit: fitOf,
      maxSteps: (_h, data) => asTensor(data.x).shape[0] ?? 1,
      features: (data) => asTensor(data.x).shape[1] ?? 1,
      calibrate: () => null,
      // A row not yet scored has nothing to be unlike: 1, and it does not count towards the threshold.
      training: (model, _calibration, data) =>
        toFlat(
          concat([asTensor(model.scores, 'float64'), ones([(asTensor(data.x).shape[0] ?? 0) - model.scores.length])]),
        ),
      threshold: (model, _calibration, _scores, h) =>
        model.scores.length === 0 ? 1 : contaminationThreshold(model.scores, h.contamination),
      score: (model) => {
        const reference = asTensor(model.reference, 'int32')
        return (x: TensorLike, step: Steps) => {
          const unit = step('rows', () => unitOf(rowsOf(x, model.forest.features).rows, model.lower, model.range))
          const paths = step('paths', () => pathsOf(model.forest, unit()))
          const ends = step('ends', () => endsOf(model.forest, reference, paths(), model.sizeLimit))
          const density = step('density', () => batchDensity(model.forest, ends(), model.window))
          const scores = step('score', () => toFlat(batchScore(density())))
          const real = (v: Value): Tensor<'float64'> => cast(v, 'float64') as Tensor<'float64'>
          return {
            scores,
            channels: {
              'query/density': step('densities', () => real(density())),
              'query/mass': step('masses', () => real(ends().mass)),
              'query/depth': step('depths', () => real(ends().depth)),
            },
          }
        }
      },
      verbs: (params) => ({
        update: (x) => {
          const start = stateOf(params.model)
          const { rows, n, d } = rowsOf(x, params.model.forest.features)
          const data = toFlat(unitOf(rows, start.lower, start.range))
          // Each row is scored against the window as it stands, then counted: the rows go one after another.
          let state = start
          for (let i = 0; i < n; i++) state = consume(state, data, i * d)
          return {
            scores: asTensor(state.scores, 'float64') as Tensor<'float64'>,
            params: { ...params, model: modelOf({ ...state, scores: [] }) },
          }
        },
      }),
    },
    full,
  )
}
