/**
 * TREPAN (Craven and Shavlik 1996): a decision tree that explains a black-box classifier by querying it. The tree grows
 * best first, the node that most improves it first (its reach times the share of its examples the node's class gets
 * wrong); a node with fewer than `sMin` examples is topped up with queries drawn from a model of the inputs under the
 * node's constraints (one Gaussian kernel density per feature, or the joint density), labelled by the black box; a node
 * becomes a leaf when, with confidence `1 - delta`, its examples are at most `epsilon` from pure, and growth stops at
 * `maxInternalNodes`. The tree is a {@link TreeModel} whose leaf values are classes, so `treePredict` applies it.
 * The m-of-n splits of the original are not built: every split is a binary threshold test.
 */

import { maxOf, minOf, OmaiError } from '../base/index.ts'
import { keyFor, runOptionsFor } from '../learn/_shared.ts'
import type { FitOptions } from '../learn/estimator.ts'
import { encodeLabels, type MatrixView, matrixView } from '../learn/validation.ts'
import { ndtri } from '../numerics/special/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import { type GaussianKde, gaussianKde } from '../stats/index.ts'
import {
  arange,
  asTensor,
  concat,
  fromStorage,
  item,
  ones,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  type CountSteps,
  channels,
  defineContract,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  withContract,
} from '../trace/index.ts'
import { searchSplits, splitProblem, treeData } from '../trees/index.ts'
import type { PredictFunction, TreeModel } from './shapley.ts'

/** How queries are drawn: independent per-feature marginals (TREPAN's) or the joint density of the rows. */
export type TrepanInputModel = 'marginals' | 'joint'

/** Options of {@link trepan} and {@link trepanAlgorithm}. */
export interface TrepanOptions extends FitOptions {
  /** The model of the inputs the queries are drawn from (default per-feature marginals). */
  readonly inputModel?: TrepanInputModel
  /** The fewest examples a node is grown from; queries top it up (default 100). */
  readonly sMin?: number
  /** The most internal (split) nodes (default 15). */
  readonly maxInternalNodes?: number
  /** A node is a leaf when its error is at most this with confidence `1 - delta` (default 0.05). */
  readonly epsilon?: number
  /** The confidence level of the purity test (default 0.05). */
  readonly delta?: number
}

/** A tree of TREPAN: the tree and, per node, what grew it. */
export interface TrepanTree extends TreeModel {
  /** The share of the training rows that reach each node. */
  readonly reach: readonly number[]
  /** The share of each node's examples (training rows and queries) that its class explains. */
  readonly fidelity: readonly number[]
  /** The queries drawn to grow each node. */
  readonly queries: readonly number[]
}

/** A node in growth: its box, its examples (the training rows that reach it and the queries) and what was decided. */
export type TrepanNode = {
  readonly lower: readonly number[]
  readonly upper: readonly number[]
  /** Examples `[m, d]`, their oracle labels `[m]` and 1 where the example is a training row `[m]`. */
  readonly x: Tensor
  readonly y: Tensor
  readonly train: Tensor
  /** The class of the node (the majority label of its examples) and the share of the examples it explains. */
  readonly label: number
  readonly fidelity: number
  readonly reach: number
  readonly queries: number
  /** Whether the purity test stopped the node, and the split once it is made. */
  readonly pure: boolean
  readonly feature: number
  readonly threshold: number
  readonly left: number
  readonly right: number
}

/** The state of a TREPAN run. */
export type TrepanState = {
  readonly nodes: readonly TrepanNode[]
  /** Ids of the nodes waiting to be split. */
  readonly open: readonly number[]
  readonly internal: number
  readonly queries: number
}

/** The paths of a TREPAN run. */
export type TrepanPath = 'trepan/internalNodes' | 'trepan/queries' | 'trepan/priority' | 'trepan/fidelity'

/** What a TREPAN run logs after each split. */
export const trepanContract: Contract<TrepanState, TrepanPath> = defineContract({
  'trepan/internalNodes': scalar({ description: 'split nodes so far' }),
  'trepan/queries': scalar({ description: 'queries put to the black box so far' }),
  'trepan/priority': scalar({
    description: 'the priority, reach times the error of its class, of the node just split',
  }),
  'trepan/fidelity': scalar({
    description: 'the share of the open and closed leaves’ examples the leaves’ classes explain',
    direction: 'higher',
  }),
})

/** The model of the inputs: kernel densities of the training rows and their ranges. */
type InputModel = {
  readonly kind: TrepanInputModel
  readonly marginals: readonly GaussianKde[]
  readonly joint?: GaussianKde
  readonly low: readonly number[]
  readonly high: readonly number[]
}

/** `m` draws of every feature from its density, restricted to the open-closed interval (lower, upper]. */
function marginalDraws(
  model: InputModel,
  lower: readonly number[],
  upper: readonly number[],
  m: number,
  key: Key,
): Float64Array {
  const d = model.low.length
  const out = new Float64Array(m * d)
  for (let j = 0; j < d; j++) {
    const lo = lower[j] ?? Number.NEGATIVE_INFINITY
    const hi = upper[j] ?? Number.POSITIVE_INFINITY
    let have = 0
    for (let tries = 0; tries < 8 && have < m; tries++) {
      const draw = toFlat(model.marginals[j]?.resample(foldIn(foldIn(key, j), tries), 4 * m) as Tensor)
      for (const v of draw) if (have < m && v > lo && v <= hi) out[have++ * d + j] = v
    }
    if (have < m) {
      // The density has almost no mass in the box: draw uniformly over it (over the data range where it is open).
      const span = (model.high[j] ?? 0) - (model.low[j] ?? 0) || 1
      const a = Number.isFinite(lo) ? lo : Math.min(model.low[j] ?? 0, hi) - 0.1 * span
      const b = Number.isFinite(hi) ? hi : Math.max(model.high[j] ?? 0, lo) + 0.1 * span
      const rest = toFlat(uniform(foldIn(foldIn(key, j), 99), [m - have], { low: a, high: b }))
      for (const v of rest) out[have++ * d + j] = v
    }
  }
  return out
}

/** `m` query rows from the model of the inputs that lie in the box; `anchors` are training rows in the box, to fall back on. */
function drawQueries(
  model: InputModel,
  lower: readonly number[],
  upper: readonly number[],
  m: number,
  key: Key,
  anchors: MatrixView,
): Tensor {
  const d = model.low.length
  if (m <= 0) return fromStorage(new Float64Array(0), [0, d], 'float64')
  if (model.kind === 'marginals' || model.joint === undefined)
    return fromStorage(marginalDraws(model, lower, upper, m, key), [m, d], 'float64')
  const inside = (row: ArrayLike<number>, at: number): boolean => {
    for (let j = 0; j < d; j++) {
      const v = row[at + j] ?? Number.NaN
      if (!(v > (lower[j] ?? Number.NEGATIVE_INFINITY) && v <= (upper[j] ?? Number.POSITIVE_INFINITY))) return false
    }
    return true
  }
  const out = new Float64Array(m * d)
  let have = 0
  for (let tries = 0; tries < 8 && have < m; tries++) {
    const draw = toFlat(model.joint.resample(foldIn(key, tries), 4 * m))
    for (let i = 0; i < 4 * m && have < m; i++) {
      if (inside(draw, i * d)) out.set(draw.slice(i * d, (i + 1) * d), have++ * d)
    }
  }
  if (have < m && anchors.n > 0) {
    // Resample the training rows that reach the node, which are inside by construction.
    const pick = toFlat(uniform(foldIn(key, 98), [m - have], { low: 0, high: anchors.n }))
    for (const u of pick) out.set(anchors.data.subarray(Math.floor(u) * d, (Math.floor(u) + 1) * d), have++ * d)
  }
  if (have < m) {
    const rest = marginalDraws(model, lower, upper, m - have, foldIn(key, 97))
    out.set(rest, have * d)
  }
  return fromStorage(out, [m, d], 'float64')
}

/** The classes a black box gives rows: a vector of labels, or the index of the largest column of a matrix. */
function oracleLabels(predict: PredictFunction, rows: Tensor): Tensor {
  const out = predict(rows)
  if (out.shape.length < 2) return asTensor(Float64Array.from(toFlat(out))) as Tensor
  const k = out.shape[1] ?? 1
  const flat = toFlat(out)
  const labels = new Float64Array(rows.shape[0] ?? 0)
  for (let i = 0; i < labels.length; i++) {
    let best = 0
    for (let c = 1; c < k; c++) if ((flat[i * k + c] ?? 0) > (flat[i * k + best] ?? 0)) best = c
    labels[i] = best
  }
  return fromStorage(labels, [labels.length], 'float64')
}

/** What {@link trepanAlgorithm} writes. */
export interface TrepanChannels {
  readonly internalNodes: RealSteps
  readonly queries: CountSteps
  readonly 'trepan/internalNodes': RealSteps
  readonly 'trepan/queries': CountSteps
  readonly 'trepan/priority': RealSteps
  readonly 'trepan/fidelity': RealSteps
}

/**
 * The channels of {@link trepanAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { trepanChannels } from 'omai-engine/explain'
 * Object.keys(trepanChannels).length // => 6
 * ```
 */
export const trepanChannels: ChannelTable<TrepanChannels> = {
  internalNodes: stepChannels.real('split nodes so far'),
  queries: stepChannels.integer('queries put to the black box so far'),
  'trepan/internalNodes': stepChannels.real(trepanContract['trepan/internalNodes'].description),
  'trepan/queries': stepChannels.integer(trepanContract['trepan/queries'].description),
  'trepan/priority': stepChannels.real(trepanContract['trepan/priority'].description),
  'trepan/fidelity': stepChannels.real(trepanContract['trepan/fidelity'].description, 'higher'),
}

/**
 * TREPAN as an algorithm: one step splits the open node of the highest priority (its reach times the error of its class),
 * after topping the node's examples up to `sMin` with queries; each child inherits the parent's examples that fall in it,
 * is topped up the same way, and is closed as a leaf when the purity test passes. Logs the split nodes, the queries put
 * to the black box, the priority of the node just split and the fidelity of the leaves on their examples.
 *
 * @param predict - The black box: rows `[m, d]` to class labels `[m]` (or scores `[m, k]`, whose largest column is the class).
 * @param training - Training rows `[n, d]`, at least two.
 * @param options - `inputModel`, `sMin`, `maxInternalNodes`, `epsilon`, `delta` and the key.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for fewer than two rows or an option out of range.
 * @concept rule-extraction
 * @index algorithm TREPAN as an algorithm.
 * @example
 * ```ts
 * import { trepanAlgorithm } from 'omai-engine/explain'
 * import { tensor } from 'omai-engine/tensor'
 * const box = (x) => tensor(Array.from({ length: x.shape[0] }, (_, i) => (x.data[i] > 0.5 ? 1 : 0)))
 * trepanAlgorithm(box, [[0.1], [0.4], [0.6], [0.9]], { sMin: 20 }).name // => 'trepan'
 * ```
 */
export function trepanAlgorithm(
  predict: PredictFunction,
  training: TensorLike,
  options: TrepanOptions = {},
): Algorithm<TrepanState, TrepanPath> {
  const who = 'trepan'
  const rows = matrixView(training, who)
  const { n, d } = rows
  if (n < 2) throw new OmaiError('value', `${who}: needs at least two training rows`)
  const sMin = options.sMin ?? 100
  const maxInternal = options.maxInternalNodes ?? 15
  const epsilon = options.epsilon ?? 0.05
  const delta = options.delta ?? 0.05
  if (!(sMin >= 2) || !(maxInternal >= 1) || !(epsilon >= 0 && epsilon < 1) || !(delta > 0 && delta < 1))
    throw new OmaiError(
      'value',
      `${who}: sMin must be at least 2, maxInternalNodes at least 1, epsilon in [0, 1) and delta in (0, 1)`,
    )
  const kind = options.inputModel ?? 'marginals'
  const x = fromStorage(rows.data, [n, d], 'float64')
  const columns = Array.from({ length: d }, (_, j) => take(x, [j], 1))
  const model: InputModel = {
    kind,
    marginals: columns.map((c) => gaussianKde(c)),
    ...(kind === 'joint' ? { joint: gaussianKde(x) } : {}),
    low: Array.from({ length: d }, (_, j) => minOf(toFlat(columns[j] as Tensor))),
    high: Array.from({ length: d }, (_, j) => maxOf(toFlat(columns[j] as Tensor))),
  }
  const z = item(ndtri(1 - delta))
  const key = keyFor(options, who)
  const problemOptions = {
    criterion: 'gain_ratio' as const,
    splitter: 'best' as const,
    minSamplesSplit: 2,
    minSamplesLeaf: 1,
    minWeightFractionLeaf: 0,
    maxFeatures: 'all' as const,
    minImpurityDecrease: 0,
  }

  /** A node of a box from the examples it inherits, topped up with queries (the training rows reaching it anchor them). */
  const grow = (
    id: number,
    lower: readonly number[],
    upper: readonly number[],
    inheritedX: Tensor,
    inheritedY: Tensor,
    inheritedTrain: Tensor,
  ): TrepanNode => {
    const m = inheritedX.shape[0] ?? 0
    const need = Math.max(0, sMin - m)
    const trainRows = take(
      inheritedX,
      Array.from(toFlat(inheritedTrain)).flatMap((t, i) => (t === 1 ? [i] : [])),
      0,
    )
    const anchors = matrixView(
      trainRows.shape[0] === 0 ? fromStorage(new Float64Array(0), [0, d], 'float64') : trainRows,
      who,
      {
        minSamples: 0,
      },
    )
    const queries = drawQueries(model, lower, upper, need, foldIn(key, id), anchors)
    const queryLabels = need > 0 ? oracleLabels(predict, queries) : fromStorage(new Float64Array(0), [0], 'float64')
    const allX = need > 0 ? concat([inheritedX, queries], 0) : inheritedX
    const allY = need > 0 ? concat([inheritedY, queryLabels], 0) : inheritedY
    const allTrain =
      need > 0 ? concat([inheritedTrain, fromStorage(new Float64Array(need), [need], 'float64')], 0) : inheritedTrain
    const labels = toFlat(allY)
    const { classes, codes } = encodeLabels(labels, who)
    const counts = new Float64Array(classes.length)
    for (const c of codes) counts[c] = (counts[c] ?? 0) + 1
    let top = 0
    for (let c = 1; c < counts.length; c++) if ((counts[c] ?? 0) > (counts[top] ?? 0)) top = c
    const total = labels.length
    const error = 1 - (counts[top] ?? 0) / total
    const upperBound = error + z * Math.sqrt((error * (1 - error)) / total)
    const nTrain = toFlat(allTrain).reduce((s, t) => s + t, 0)
    return {
      lower,
      upper,
      x: allX,
      y: allY,
      train: allTrain,
      label: classes[top] ?? 0,
      fidelity: 1 - error,
      reach: nTrain / n,
      queries: need,
      pure: upperBound <= epsilon,
      feature: -2,
      threshold: -2,
      left: -1,
      right: -1,
    }
  }

  return {
    name: who,
    config: { inputModel: kind, sMin, maxInternalNodes: maxInternal, epsilon, delta },
    init: () => {
      const labels = oracleLabels(predict, x)
      const infinite = Array.from({ length: d }, () => Number.POSITIVE_INFINITY)
      const root = grow(
        0,
        infinite.map((v) => -v),
        infinite,
        x,
        labels,
        ones([n]) as Tensor,
      )
      return { nodes: [root], open: root.pure ? [] : [0], internal: 0, queries: root.queries }
    },
    step: (s, ctx) => {
      // The open node whose split would help the tree most.
      const priority = (id: number): number => {
        const node = s.nodes[id] as TrepanNode
        return node.reach * (1 - node.fidelity)
      }
      const id = s.open.reduce((best, c) => (priority(c) > priority(best) ? c : best), s.open[0] ?? 0)
      const node = s.nodes[id] as TrepanNode
      const m = node.x.shape[0] ?? 0
      const problem = splitProblem(treeData({ x: node.x, y: node.y }, true, who), problemOptions)
      const found = searchSplits(
        problem,
        Int32Array.from(toFlat(arange(m))),
        Array.from({ length: d }, (_, j) => j),
        {
          splitter: 'best',
          record: 0,
        },
      )
      const open = s.open.filter((c) => c !== id)
      const nodes = [...s.nodes]
      if (found.best === undefined) {
        // No split separates the examples: the node stays a leaf.
        nodes[id] = { ...node, pure: true }
        return { ...s, nodes, open }
      }
      const { feature, threshold, leftRows, rightRows } = found.best
      const upperLeft = node.upper.map((v, j) => (j === feature ? Math.min(v, threshold) : v))
      const lowerRight = node.lower.map((v, j) => (j === feature ? Math.max(v, threshold) : v))
      const part = (rowsOf: Int32Array): readonly [Tensor, Tensor, Tensor] => [
        take(node.x, Array.from(rowsOf), 0),
        take(node.y, Array.from(rowsOf), 0),
        take(node.train, Array.from(rowsOf), 0),
      ]
      const leftId = nodes.length
      const rightId = leftId + 1
      const left = grow(leftId, node.lower, upperLeft, ...part(leftRows))
      const right = grow(rightId, lowerRight, node.upper, ...part(rightRows))
      nodes[id] = { ...node, feature, threshold, left: leftId, right: rightId }
      nodes.push(left, right)
      const next = [...open, ...(left.pure ? [] : [leftId]), ...(right.pure ? [] : [rightId])]
      const queries = s.queries + left.queries + right.queries
      const leaves = nodes.filter((nd) => nd.left < 0)
      const examples = leaves.reduce((sum, nd) => sum + (nd.x.shape[0] ?? 0), 0)
      const explained = leaves.reduce((sum, nd) => sum + nd.fidelity * (nd.x.shape[0] ?? 0), 0)
      ctx.log('trepan/internalNodes', s.internal + 1)
      ctx.log('trepan/queries', queries)
      ctx.log('trepan/priority', priority(id))
      ctx.log('trepan/fidelity', explained / Math.max(1, examples))
      return { nodes, open: next, internal: s.internal + 1, queries }
    },
    done: (s) => (s.open.length === 0 || s.internal >= maxInternal ? 'completed' : undefined),
    reason: (s) => (s.open.length === 0 ? 'no leaf is left to split' : 'the cap on internal nodes was reached'),
    schema: withContract(
      channels({
        metrics: {
          internalNodes: { description: trepanChannels.internalNodes.description },
          queries: { description: trepanChannels.queries.description },
        },
      }),
      trepanContract,
    ),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as TrepanState,
    observe: (s): ObservationOf<TrepanChannels> => ({ metrics: { internalNodes: s.internal, queries: s.queries } }),
  }
}

/** The tree of a state: nodes in creation order. */
function treeOfState(s: TrepanState): TrepanTree {
  return {
    childrenLeft: s.nodes.map((nd) => nd.left),
    childrenRight: s.nodes.map((nd) => nd.right),
    feature: s.nodes.map((nd) => nd.feature),
    threshold: s.nodes.map((nd) => nd.threshold),
    value: s.nodes.map((nd) => nd.label),
    cover: s.nodes.map((nd) => nd.x.shape[0] ?? 0),
    reach: s.nodes.map((nd) => nd.reach),
    fidelity: s.nodes.map((nd) => nd.fidelity),
    queries: s.nodes.map((nd) => nd.queries),
  }
}

/**
 * Explain a black-box classifier by a decision tree grown from queries (Craven and Shavlik 1996): best-first growth of
 * binary threshold splits, each node's examples topped up to `sMin` with queries drawn from a density model of the
 * inputs under the node's constraints and labelled by `predict`, leaves closed by an (`epsilon`, `delta`) purity test,
 * at most `maxInternalNodes` splits. This is {@link trepanAlgorithm} run to the end.
 *
 * @param predict - The black box: rows to class labels (or to class scores, whose largest column is the class).
 * @param training - Training rows `[n, d]`.
 * @param options - `inputModel` (marginals), `sMin` (100), `maxInternalNodes` (15), `epsilon`, `delta` and the key.
 * @returns The tree (leaf values are classes), with each node's reach, fidelity and the queries it needed.
 * @throws OmaiError with code `value` as {@link trepanAlgorithm}.
 * @concept rule-extraction
 * @index function TREPAN: a tree that explains a black box by querying it.
 * @example
 * ```ts
 * import { trepan } from 'omai-engine/explain'
 * import { treePredict } from 'omai-engine/trees'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * // The black box is a threshold on the first feature; the tree finds it from queries.
 * const box = (x) => tensor(Array.from({ length: x.shape[0] }, (_, i) => (x.data[2 * i] > 0.5 ? 1 : 0)))
 * const rows = [[0.1, 0.3], [0.2, 0.9], [0.4, 0.1], [0.45, 0.6], [0.55, 0.2], [0.7, 0.8], [0.9, 0.4], [0.95, 0.7]]
 * const tree = trepan(box, rows, { sMin: 60 })
 * tree.feature[0] // => 0
 * toFlat(treePredict(tree, [[0.2, 0.5], [0.8, 0.5]])) // => [0, 1]
 * ```
 */
export function trepan(predict: PredictFunction, training: TensorLike, options: TrepanOptions = {}): TrepanTree {
  const algorithm = trepanAlgorithm(predict, training, options)
  const maxSteps = options.maxInternalNodes ?? 15
  return treeOfState(runAlgorithm(algorithm, { ...runOptionsFor(options, 'trepan'), maxSteps }).state)
}
