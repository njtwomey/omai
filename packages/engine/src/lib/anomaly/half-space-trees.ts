/**
 * Half-space trees (Tan, Ting and Liu, 2011), an anomaly detector for streams. Each tree halves a box around the data
 * again and again along random features, before any data is seen. A window of the stream then counts how many of its
 * rows fall in each node (its mass), and the rows of the next window are scored against those counts: a row that lands
 * where the last window left little mass is unusual. Scoring and learning cost the height of the trees per row, the
 * memory does not grow with the stream, and a change of the distribution is forgotten after one window.
 * `halfSpaceTreesAlgorithm` consumes a stream a row per step; `halfSpaceTrees` is the detector.
 */

import { OmaiError } from '../base/index.ts'
import { type LearnData, matrixView } from '../learn/index.ts'
import { foldIn, type Key, key as makeKey, uniform } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import { asTensor, fromStorage, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { type Algorithm, channels, derived, type Steps } from '../trace/index.ts'
import { matrix, vector } from './_chains.ts'
import { type DetectorFit, fittedDetector } from './_fitted-detector.ts'
import {
  HALF_SPACE_FIT,
  HALF_SPACE_PREDICT,
  type HalfSpaceFitChannels,
  type HalfSpacePredictChannels,
} from './channels.ts'
import { contaminationThreshold, type DetectorParams, type FittedDetector } from './combine.ts'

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
  const starts = toFlat(uniform(foldIn(key, 0), [trees, features]))
  const picks = toFlat(uniform(foldIn(key, 1), [trees, internal]))
  const split: number[] = []
  const at: number[] = []
  for (let t = 0; t < trees; t++) {
    // The box of each node, per feature, filled from the root down.
    const lower: number[][] = [[]]
    const upper: number[][] = [[]]
    for (let q = 0; q < features; q++) {
      const s = starts[t * features + q] as number
      const spread = 2 * Math.max(s, 1 - s)
      lower[0]?.push(s - spread)
      upper[0]?.push(s + spread)
    }
    for (let node = 0; node < internal; node++) {
      const q = Math.min(features - 1, Math.floor((picks[t * internal + node] as number) * features))
      const low = lower[node] as number[]
      const high = upper[node] as number[]
      const middle = ((low[q] as number) + (high[q] as number)) / 2
      split.push(q)
      at.push(middle)
      if (2 * node + 2 < internal) {
        lower[2 * node + 1] = low
        upper[2 * node + 1] = high.map((v, j) => (j === q ? middle : v))
        lower[2 * node + 2] = low.map((v, j) => (j === q ? middle : v))
        upper[2 * node + 2] = high
      }
    }
  }
  return { trees, height, features, split, at }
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

/** Where a row ends in one tree, scored against a window: the node's mass and depth. */
function terminal(
  forest: HalfSpaceForest,
  mass: ArrayLike<number>,
  row: ArrayLike<number>,
  tree: number,
  sizeLimit: number,
): { readonly mass: number; readonly depth: number } {
  const internal = 2 ** forest.height - 1
  const nodes = 2 * internal + 1
  let node = 0
  let depth = 0
  while (depth < forest.height && (mass[tree * nodes + node] as number) > sizeLimit) {
    const s = tree * internal + node
    node = 2 * node + ((row[forest.split[s] as number] as number) < (forest.at[s] as number) ? 1 : 2)
    depth++
  }
  return { mass: mass[tree * nodes + node] as number, depth }
}

/** Add a row to the mass of every node it passes, root to leaf, in every tree. */
function count(forest: HalfSpaceForest, mass: Int32Array, row: ArrayLike<number>): void {
  const internal = 2 ** forest.height - 1
  const nodes = 2 * internal + 1
  for (let tree = 0; tree < forest.trees; tree++) {
    let node = 0
    for (let depth = 0; ; depth++) {
      mass[tree * nodes + node] = (mass[tree * nodes + node] as number) + 1
      if (depth === forest.height) break
      const s = tree * internal + node
      node = 2 * node + ((row[forest.split[s] as number] as number) < (forest.at[s] as number) ? 1 : 2)
    }
  }
}

/** The mean over the trees of the terminal mass times `2^depth`, over the window: 1 for rows spread evenly. */
function densityOf(
  forest: HalfSpaceForest,
  mass: ArrayLike<number>,
  row: ArrayLike<number>,
  window: number,
  sizeLimit: number,
): number {
  let total = 0
  for (let tree = 0; tree < forest.trees; tree++) {
    const end = terminal(forest, mass, row, tree, sizeLimit)
    total += end.mass * 2 ** end.depth
  }
  return total / (forest.trees * window)
}

/** The anomaly score of a density: 1 where the window left nothing, 0.5 where it was as dense as an even spread. */
const scoreOf = (density: number): number => 1 / (1 + density)

const rowsOf = (x: TensorLike, features?: number): number[][] => {
  const view = matrixView(x, 'halfSpaceTrees', features === undefined ? {} : { nFeatures: features })
  return Array.from({ length: view.n }, (_, i) => Array.from(view.data.subarray(i * view.d, (i + 1) * view.d)))
}

const unit = (row: ArrayLike<number>, lower: readonly number[], range: readonly number[]): number[] =>
  lower.map((low, j) => ((row[j] as number) - low) / (range[j] as number))

/** Take one row into a state: score it against the last window, count it, and turn the window over when it is full. */
function consume(s: HalfSpaceState, row: readonly number[]): HalfSpaceState {
  const x = unit(row, s.lower, s.range)
  const latest = s.latest.slice()
  count(s.forest, latest, x)
  const full = s.count + 1 === s.window
  const scores =
    s.windows === 0 ? s.scores : s.scores.concat(scoreOf(densityOf(s.forest, s.reference, x, s.window, s.sizeLimit)))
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
  const rows = rowsOf(x)
  const features = rows[0]?.length ?? 0
  const window = Math.min(options.window ?? 250, rows.length)
  if (!(window >= 1)) throw new OmaiError('value', `halfSpaceTrees: window must be at least 1, got ${window}`)
  const sizeLimit = options.sizeLimit ?? 0.1 * window
  const trees = options.trees ?? 25
  const height = options.height ?? 8
  const first = rows.slice(0, window)
  const lower = Array.from({ length: features }, (_, j) => Math.min(...first.map((r) => r[j] as number)))
  const range = lower.map((low, j) => Math.max(...first.map((r) => r[j] as number)) - low || 1)
  return {
    name: 'halfSpaceTrees',
    config: { trees, height, window, sizeLimit },
    schema: channels({}),
    init: () => {
      const forest = halfSpaceForest(features, { trees, height }, options.key ?? makeKey(0))
      const nodes = trees * (2 ** (height + 1) - 1)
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
      const next = consume(s, rows[s.t] as number[])
      // The first window's rows can only be scored once it is complete.
      if (s.windows > 0 || next.windows === 0) return next
      const scores = first.map((r) =>
        scoreOf(densityOf(s.forest, next.reference, unit(r, lower, range), window, sizeLimit)),
      )
      return { ...next, scores }
    },
    done: (s) => (s.t >= rows.length ? 'completed' : undefined),
    reason: () => 'the whole stream was consumed',
    serialise: (s) => ({ ...s, reference: Array.from(s.reference), latest: Array.from(s.latest) }),
    deserialise: (j) => {
      const saved = j as unknown as Omit<HalfSpaceState, 'reference' | 'latest'> & {
        readonly reference: number[]
        readonly latest: number[]
      }
      return { ...saved, reference: Int32Array.from(saved.reference), latest: Int32Array.from(saved.latest) }
    },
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
          contamination: real(0.01, 0.5, { default: h.contamination }),
        }),
      channels: { fit: HALF_SPACE_FIT, predict: HALF_SPACE_PREDICT },
      fit: fitOf,
      maxSteps: (_h, data) => asTensor(data.x).shape[0] ?? 1,
      features: (data) => asTensor(data.x).shape[1] ?? 1,
      calibrate: () => null,
      // A row not yet scored has nothing to be unlike: 1, and it does not count towards the threshold.
      training: (model, _calibration, data) =>
        model.scores.concat(Array.from({ length: (asTensor(data.x).shape[0] ?? 0) - model.scores.length }, () => 1)),
      threshold: (model, _calibration, _scores, h) =>
        model.scores.length === 0 ? 1 : contaminationThreshold(model.scores, h.contamination),
      score: (model) => (x: TensorLike, step: Steps) => {
        const rows = step('rows', () => rowsOf(x, model.forest.features).map((r) => unit(r, model.lower, model.range)))
        const ends = step('ends', () =>
          rows().map((r) =>
            Array.from({ length: model.forest.trees }, (_, t) =>
              terminal(model.forest, model.reference, r, t, model.sizeLimit),
            ),
          ),
        )
        const density = step('density', () =>
          ends().map((row) => row.reduce((a, e) => a + e.mass * 2 ** e.depth, 0) / (row.length * model.window)),
        )
        const scores = step('score', () => density().map(scoreOf))
        const perTree = (name: string, of: 'mass' | 'depth') =>
          step(name, () =>
            matrix(
              ends().flatMap((row) => row.map((e) => e[of])),
              ends().length,
              model.forest.trees,
            ),
          )
        return {
          scores,
          channels: {
            'query/density': step('densities', () => vector(density())),
            'query/mass': perTree('masses', 'mass'),
            'query/depth': perTree('depths', 'depth'),
          },
        }
      },
      verbs: (params) => ({
        update: (x) => {
          let state = stateOf(params.model)
          const scores: number[] = []
          for (const row of rowsOf(x, params.model.forest.features)) {
            state = consume(state, row)
            scores.push(state.scores[state.scores.length - 1] as number)
          }
          return {
            scores: fromStorage(Float64Array.from(scores), [scores.length], 'float64') as Tensor<'float64'>,
            params: { ...params, model: modelOf({ ...state, scores: [] }) },
          }
        },
      }),
    },
    full,
  )
}
