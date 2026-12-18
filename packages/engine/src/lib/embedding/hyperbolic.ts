/**
 * Hyperbolic embeddings of trees and hierarchies: Sarkar's construction of a tree in the Poincare disc, the distortion
 * of an embedding against graph distances (Sala et al. 2018), Poincare embeddings of the pairs of a relation trained
 * by Riemannian SGD (Nickel and Kiela 2017, in the Poincare ball, on the Lorentz hyperboloid or, for contrast, in
 * Euclidean space), the transitive closure of a tree and the reconstruction scores (mean rank and mean average
 * precision) of an embedding. The geometry is the library's: `numerics/geometry/hyperbolic.ts` for distances and
 * `optim/riemannian.ts` for the metric rescaling and retraction.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { OmaiError } from '../base/index.ts'
import type { RootedTree } from '../graph/index.ts'
import { crossEntropy } from '../losses/index.ts'
import { averagePrecisionScore } from '../metrics/index.ts'
import { lorentzDistance, mobiusAdd, poincareDistance } from '../numerics/geometry/index.ts'
import { riemannianManifold } from '../optim/index.ts'
import { foldIn, type Key, permutation, uniform } from '../random/index.ts'
import {
  abs,
  concat,
  div,
  expandDims,
  fromStorage,
  greater,
  item,
  max,
  min,
  mul,
  neg,
  norm,
  ones,
  promoteFloat,
  reshape,
  sub,
  sum,
  type TensorLike,
  take,
  tensor,
  toFlat,
  triu,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  channels,
  nullTracer,
  type Span,
  startRun,
  stateFromJson,
  stateToJson,
  type TraceTarget,
  untimed,
} from '../trace/index.ts'
import { lorentzSgd } from './_lorentz-sgd.ts'
import { poincareSgd } from './_poincare-sgd.ts'

/** The geometry a distance is measured in. */
export type HyperbolicMetric = 'poincare' | 'lorentz' | 'euclidean'

/** Options of the distance functions. */
export interface MetricOptions {
  /** The curvature is -c on the ball and the hyperboloid (default 1). */
  readonly curvature?: number
}

/**
 * The distances between all pairs of points `z` (`[n, d]`; `[n, d + 1]` on the hyperboloid) in a geometry.
 *
 * @param z - The points.
 * @param metric - `'poincare'` (default), `'lorentz'` or `'euclidean'`.
 * @param options - The curvature.
 * @returns The distance matrix `[n, n]`, differentiable.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { pairwiseDistances } from 'omai-engine/embedding'
 * import { toArray } from 'omai-engine/tensor'
 * // From the origin to (0.6, 0) the Poincare distance is 2 artanh 0.6 = ln 4; the Euclidean one is 0.6.
 * (toArray(pairwiseDistances([[0, 0], [0.6, 0]], 'euclidean')) as number[][])[0]?.[1] // => 0.6
 * Math.round(((toArray(pairwiseDistances([[0, 0], [0.6, 0]])) as number[][])[0]?.[1] ?? 0) * 1e9) / 1e9 // => 1.386294361
 * ```
 */
export function pairwiseDistances(
  z: TensorLike,
  metric: HyperbolicMetric = 'poincare',
  options: MetricOptions = {},
): Value {
  const points = promoteFloat(z)[0] as Value
  return distanceBetween(expandDims(points, 1), expandDims(points, 0), metric, options)
}

function distanceBetween(a: Value, b: Value, metric: HyperbolicMetric, options: MetricOptions): Value {
  if (metric === 'poincare') return poincareDistance(a, b, options)
  if (metric === 'lorentz') return lorentzDistance(a, b, options)
  return norm(sub(a, b), 2, -1)
}

/**
 * Sarkar's construction of a tree in the Poincare disc (Sarkar 2011): the root sits at the origin and its children at
 * hyperbolic distance tau, evenly spread in angle. Each later node is moved to the origin by a Mobius isometry; there
 * its parent lies at distance tau in some direction, and its own children are placed at distance tau, evenly spread in
 * angle around the remaining directions; the isometry is then undone. Every edge has hyperbolic length exactly tau, and
 * the distortion of the tree's distances shrinks as tau grows.
 *
 * @param tree - A rooted tree ({@link rootTree}).
 * @param options - `tau`, the hyperbolic length of every edge (default 1).
 * @returns The points `[n, 2]`, nodes in index order.
 * @throws OmaiError with code `value` for a non-positive tau.
 * @concept hyperbolic-geometry
 * @index function Embed a rooted tree in the Poincare disc with edges of one hyperbolic length (Sarkar).
 * @example
 * ```ts
 * import { sarkarEmbedding } from 'omai-engine/embedding'
 * import { balancedTree, rootTree } from 'omai-engine/graph'
 * import { toArray } from 'omai-engine/tensor'
 * // The root's two children sit opposite each other at hyperbolic distance 1: tanh(1 / 2) from the origin.
 * const z = toArray(sarkarEmbedding(rootTree(balancedTree(2, 1), 0), { tau: 1 })) as number[][]
 * z.map((p) => p.map((v) => Math.round(v * 1e6) / 1e6)) // => [[0, 0], [0.462117, 0], [-0.462117, 0]]
 * ```
 */
export function sarkarEmbedding(tree: RootedTree, options: { readonly tau?: number } = {}): Value {
  const tau = options.tau ?? 1
  if (!(tau > 0 && Number.isFinite(tau))) throw new OmaiError('value', 'sarkarEmbedding: tau must be positive')
  const rho = Math.tanh(tau / 2)
  const points: [number, number][] = Array.from({ length: tree.n }, () => [0, 0])
  const add2 = (u: readonly number[], v: readonly number[]): [number, number] => {
    const p = toFlat(mobiusAdd(u, v))
    return [p[0] as number, p[1] as number]
  }
  for (const u of tree.order) {
    const kids = tree.children[u] ?? []
    if (kids.length === 0) continue
    const isRoot = (tree.parent[u] ?? -1) < 0
    const slots = kids.length + (isRoot ? 0 : 1)
    const here = points[u] as [number, number]
    let towardsParent = 0
    if (!isRoot) {
      const p = add2([-here[0], -here[1]], points[tree.parent[u] as number] as [number, number])
      towardsParent = Math.atan2(p[1], p[0])
    }
    for (const [k, c] of kids.entries()) {
      const angle = towardsParent + (2 * Math.PI * (k + (isRoot ? 0 : 1))) / slots
      points[c] = add2(here, [rho * Math.cos(angle), rho * Math.sin(angle)])
    }
  }
  return tensor(points)
}

/** How far an embedding's distances are from the graph's, over all pairs. */
export interface Distortion {
  /** Mean of |s d_E / d_G - 1| at the scale s that best fits the ratios d_E / d_G in least squares. */
  readonly average: number
  /** Worst-case distortion: the largest ratio d_E / d_G over the smallest (1 for an exact embedding up to scale). */
  readonly worst: number
}

/**
 * The distortion of an embedding against graph distances (Sala et al. 2018), over the pairs at positive graph distance:
 * the average `mean |s r - 1|` of the ratios `r = d_E / d_G` at the least-squares scale `s = sum r / sum r^2`, and the
 * worst case `max r / min r`.
 *
 * @param graphDistances - Graph distances `[n, n]`.
 * @param z - The points `[n, d]`.
 * @param metric - The geometry of the points (default `'poincare'`).
 * @param options - The curvature.
 * @returns The average and the worst-case distortion.
 * @concept hyperbolic-geometry
 * @index function Average and worst-case distortion of an embedding against graph distances.
 * @example
 * ```ts
 * import { embeddingDistortion } from 'omai-engine/embedding'
 * // Three collinear points at distances 1 and 2 are embedded exactly (up to scale) on a line.
 * embeddingDistortion([[0, 1, 2], [1, 0, 1], [2, 1, 0]], [[0], [3], [6]], 'euclidean') // => { average: 0, worst: 1 }
 * ```
 */
export function embeddingDistortion(
  graphDistances: TensorLike,
  z: TensorLike,
  metric: HyperbolicMetric = 'poincare',
  options: MetricOptions = {},
): Distortion {
  const g = promoteFloat(graphDistances)[0] as Value
  const n = (g.shape[0] as number) ?? 0
  const positive = greater(g, 0)
  const pairs = mul(triu(ones([n, n]), 1), where(positive, 1, 0))
  const mask = greater(pairs, 0)
  const ratio = div(pairwiseDistances(z, metric, options), where(positive, g, 1))
  const count = item(sum(pairs))
  if (count === 0) return { average: 0, worst: 1 }
  const s1 = item(sum(mul(ratio, pairs)))
  const s2 = item(sum(mul(mul(ratio, ratio), pairs)))
  const scale = s2 > 0 ? s1 / s2 : 1
  const average = item(sum(mul(abs(sub(mul(ratio, scale), 1)), pairs))) / count
  const hi = item(max(where(mask, ratio, Number.NEGATIVE_INFINITY)))
  const lo = item(min(where(mask, ratio, Number.POSITIVE_INFINITY)))
  return { average, worst: lo > 0 ? hi / lo : Number.POSITIVE_INFINITY }
}

/** The is-a pairs of a tree's transitive closure and who is related to whom. */
export interface TransitiveClosure {
  /** `[descendant, ancestor]` for every ancestor of every node. */
  readonly pairs: [number, number][]
  /** For each node, the nodes related to it by an ancestor or descendant link. */
  readonly related: Set<number>[]
}

/**
 * The transitive closure of a rooted tree's parent relation: a pair (descendant, ancestor) for every ancestor of every
 * node, the training set of a Poincare embedding of a taxonomy, and each node's related set (ancestors and descendants).
 *
 * @param tree - A rooted tree.
 * @returns The pairs and the related sets.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { transitiveClosure } from 'omai-engine/embedding'
 * import { pathGraph, rootTree } from 'omai-engine/graph'
 * transitiveClosure(rootTree(pathGraph(3), 0)).pairs // => [[1, 0], [2, 1], [2, 0]]
 * ```
 */
export function transitiveClosure(tree: RootedTree): TransitiveClosure {
  const pairs: [number, number][] = []
  const related: Set<number>[] = Array.from({ length: tree.n }, () => new Set<number>())
  for (const v of tree.order)
    for (let a = tree.parent[v] ?? -1; a >= 0; a = tree.parent[a] ?? -1) {
      pairs.push([v, a])
      related[v]?.add(a)
      related[a]?.add(v)
    }
  return { pairs, related }
}

// What a Poincare embedding records: the loss of each epoch.
const EPOCH_SCHEMA = channels({
  metrics: { loss: { description: 'the mean loss per pair of the epoch', direction: 'lower', quantity: 'objective' } },
})

/** Options of {@link poincareEmbedding}. */
export interface PoincareEmbeddingOptions extends TraceTarget {
  /** The geometry: the Poincare ball (default), the Lorentz hyperboloid or Euclidean space. */
  readonly geometry?: HyperbolicMetric
  /** The dimension of the space (the hyperboloid's points have one more coordinate). */
  readonly dimension: number
  /** Passes over the pairs. */
  readonly epochs: number
  /** The learning rate. */
  readonly rate: number
  /** Nodes sampled as negatives per positive pair (default 10), uniformly from those not related to the first node. */
  readonly negatives?: number
  /** Epochs at the start run at `burnInFactor` times the rate (default 0). */
  readonly burnIn?: number
  /** The factor of the burn-in rate (default 0.1). */
  readonly burnInFactor?: number
  /** Pairs per update (default 10; 1 is Nickel and Kiela's per-pair SGD). The batch's loss is summed. */
  readonly batchSize?: number
  /** The curvature of the ball and the hyperboloid (default 1). */
  readonly curvature?: number
}

/** The result of {@link poincareEmbedding}. */
export interface PoincareEmbedding {
  /** The points, `[n, dimension]` (`[n, dimension + 1]` on the hyperboloid). */
  readonly embedding: Value
  /** The mean loss per pair of each epoch. */
  readonly loss: number[]
}

const poincareConfig = (o: PoincareEmbeddingOptions) => ({
  geometry: o.geometry ?? 'poincare',
  dimension: o.dimension,
  epochs: o.epochs,
  rate: o.rate,
})

// How a training of these losses ended, and why.
function ending(losses: readonly number[]): {
  status: 'completed' | 'diverged'
  reason: string
  summary: Record<string, number>
} {
  const last = losses.at(-1) ?? 0
  return Number.isFinite(last)
    ? { status: 'completed', reason: `all ${losses.length} epochs done`, summary: { loss: last } }
    : { status: 'diverged', reason: 'the loss of the last epoch is not finite', summary: {} }
}

// The problem of an embedding set up: its start and one epoch of Riemannian SGD at a time.
function poincareSetup(
  pairs: readonly (readonly [number, number])[],
  n: number,
  options: PoincareEmbeddingOptions,
  key: Key,
): { readonly start: Value; readonly epoch: (points: Value, epoch: number) => { z: Value; loss: number } } {
  const geometry = options.geometry ?? 'poincare'
  const d = options.dimension
  const k = options.negatives ?? 10
  const batchSize = options.batchSize ?? 10
  const burnIn = options.burnIn ?? 0
  const burnInFactor = options.burnInFactor ?? 0.1
  const curvature = options.curvature ?? 1
  if (!(Number.isInteger(d) && d >= 1)) throw new OmaiError('value', 'poincareEmbedding: dimension must be at least 1')
  if (!(Number.isInteger(k) && k >= 1)) throw new OmaiError('value', 'poincareEmbedding: negatives must be at least 1')
  if (!(Number.isInteger(batchSize) && batchSize >= 1))
    throw new OmaiError('value', 'poincareEmbedding: batchSize must be at least 1')
  if (!(options.rate > 0)) throw new OmaiError('value', 'poincareEmbedding: rate must be positive')
  const related: Set<number>[] = Array.from({ length: n }, () => new Set<number>())
  for (const [u, v] of pairs) {
    if (!(Number.isInteger(u) && Number.isInteger(v) && u >= 0 && u < n && v >= 0 && v < n))
      throw new OmaiError('value', 'poincareEmbedding: a node of a pair is outside [0, n)')
    related[u]?.add(v)
    related[v]?.add(u)
  }
  const unrelated = related.map((r, u) => Array.from({ length: n }, (_, v) => v).filter((v) => v !== u && !r.has(v)))
  const usable = pairs.filter(([u]) => (unrelated[u]?.length ?? 0) > 0)
  const manifold = geometry === 'euclidean' ? undefined : riemannianManifold({ manifold: geometry, curvature })
  const metricOptions: MetricOptions = { curvature }
  const spatial = uniform(foldIn(key, 0), [n, d], { low: -0.001, high: 0.001 })
  const start: Value =
    geometry === 'lorentz' ? (manifold?.project(concat([zeros([n, 1]), spatial], 1)) as Value) : spatial
  const batches = Math.ceil(usable.length / batchSize)
  const epochOf = (points: Value, epoch: number): { z: Value; loss: number } => {
    let z = points
    // The ball and the hyperboloid run on plain buffers (the closed form of the same step); Euclidean goes through
    // autodiff.
    const fused =
      geometry === 'poincare'
        ? poincareSgd(toFlat(z), n, d, curvature, 1e-5)
        : geometry === 'lorentz'
          ? lorentzSgd(toFlat(z), n, d + 1, curvature)
          : undefined
    const rate = epoch <= burnIn ? options.rate * burnInFactor : options.rate
    const order = toFlat(permutation(foldIn(key, 2 * epoch), usable.length))
    const draws = toFlat(uniform(foldIn(key, 2 * epoch + 1), [usable.length * k]))
    let total = 0
    for (let b = 0; b < batches; b++) {
      const rows = order.slice(b * batchSize, (b + 1) * batchSize)
      const size = rows.length
      const first: number[] = []
      const candidates: number[] = []
      for (const [q, r] of rows.entries()) {
        const [u, v] = usable[r] as readonly [number, number]
        const pool = unrelated[u] as number[]
        first.push(u)
        candidates.push(v)
        for (let j = 0; j < k; j++)
          candidates.push(pool[Math.floor((draws[(b * batchSize + q) * k + j] as number) * pool.length)] as number)
      }
      if (fused !== undefined) {
        total += fused.step(first, candidates, k, rate)
        continue
      }
      const firstIndex = fromStorage(Int32Array.from(first), [size], 'int32')
      const candidateIndex = fromStorage(Int32Array.from(candidates), [size, 1 + k], 'int32')
      const lossOf = (table: Value): Value => {
        const a = expandDims(take(table, firstIndex, 0), 1)
        const c = reshape(take(table, reshape(candidateIndex, [size * (1 + k)]), 0), [size, 1 + k, -1])
        const logits = neg(distanceBetween(a, c, geometry, metricOptions))
        return mul(crossEntropy(logits, zeros([size], { dtype: 'int32' })), size)
      }
      const { value, grad: g } = valueAndGrad(lossOf)(z)
      total += item(value)
      z = manifold === undefined ? sub(z, mul(g, rate)) : manifold.retract(z, mul(manifold.gradient(z, g), -rate))
    }
    if (fused !== undefined) z = fromStorage(Float64Array.from(fused.table), [n, z.shape[1] ?? d], 'float64')
    return { z, loss: total / Math.max(usable.length, 1) }
  }
  return { start, epoch: epochOf }
}

/**
 * Poincare embeddings (Nickel and Kiela 2017) of the pairs `(u, v)` of a relation, such as the is-a pairs of a taxonomy:
 * minimise, over the pairs, the softmax loss `-log(e^(-d(u, v)) / sum over v' of e^(-d(u, v')))` over `v` and sampled
 * nodes `v'` not related to `u` (related in either direction), by Riemannian SGD: the Euclidean gradient (by automatic
 * differentiation of the distance) is rescaled by the inverse metric and the point retracted onto the manifold, in the
 * ball (`'poincare'`), on the hyperboloid (`'lorentz'`) or, for contrast, in flat space (`'euclidean'`). Points start
 * uniform in (-0.001, 0.001), and the first `burnIn` epochs run at a fraction of the rate.
 *
 * @param pairs - The related pairs `[u, v]`, pairs whose `u` has no unrelated node being dropped.
 * @param n - The number of nodes.
 * @param options - Geometry, dimension, epochs, rate, negatives, burn-in and batch size.
 * @param key - The key for the start, the order and the negatives.
 * @param onEpoch - Called after every epoch with the points and the loss (epoch 0 is the start, with loss NaN).
 * @param span - Times the set-up and each epoch, for a caller that records `timing` (default: nothing is timed).
 * @returns The points and the loss per epoch.
 * @throws OmaiError with code `value` for a bad option or a node outside [0, n).
 * @concept hyperbolic-geometry
 * @index function Poincare embeddings of a hierarchy by Riemannian SGD in the ball or on the hyperboloid.
 * @example
 * ```ts
 * import { poincareEmbedding, transitiveClosure } from 'omai-engine/embedding'
 * import { balancedTree, rootTree } from 'omai-engine/graph'
 * import { key } from 'omai-engine/random'
 * const { pairs } = transitiveClosure(rootTree(balancedTree(2, 2), 0))
 * const fit = poincareEmbedding(pairs, 7, { dimension: 2, epochs: 3, rate: 0.1, negatives: 3 }, key(0))
 * [fit.embedding.shape, fit.loss.length] // => [[7, 2], 3]
 * ```
 */
export function poincareEmbedding(
  pairs: readonly (readonly [number, number])[],
  n: number,
  options: PoincareEmbeddingOptions,
  key: Key,
  onEpoch?: (epoch: number, embedding: Value, loss: number) => void,
  span: Span = untimed,
): PoincareEmbedding {
  const setup = span('init', () => poincareSetup(pairs, n, options, key))
  const info = {
    name: 'poincare-embedding',
    seed: null,
    config: poincareConfig(options),
    schema: EPOCH_SCHEMA,
    ...(options.policy === undefined ? {} : { policy: options.policy }),
  }
  const run = options.parent?.child(info) ?? startRun(options.tracer ?? nullTracer, info)
  let z = setup.start
  onEpoch?.(0, z, Number.NaN)
  const losses: number[] = []
  for (let epoch = 1; epoch <= options.epochs; epoch++) {
    const next = span('step', () => setup.epoch(z, epoch))
    z = next.z
    losses.push(next.loss)
    run.metric(epoch, 'loss', next.loss)
    onEpoch?.(epoch, z, next.loss)
  }
  const { status, reason, summary } = ending(losses)
  run.end(status, losses.length, summary, reason)
  return { embedding: z, loss: losses }
}

/** The state of {@link poincareAlgorithm}. */
export interface PoincareState {
  /** The points after the last epoch, `[n, dimension]` (`[n, dimension + 1]` on the hyperboloid). */
  readonly embedding: Value
  /** The epochs done. */
  readonly epoch: number
  /** The mean loss per pair of each epoch done. */
  readonly loss: readonly number[]
}

/**
 * {@link poincareEmbedding} as an algorithm, one step an epoch: the same start, order and negatives, so a run of it ends
 * at the points the function returns.
 *
 * @param pairs - The related pairs `[u, v]`.
 * @param n - The number of nodes.
 * @param options - As for {@link poincareEmbedding}.
 * @param key - The key for the start, the order and the negatives.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a bad option or a node outside [0, n).
 * @concept hyperbolic-geometry
 * @index algorithm Poincare embeddings by Riemannian SGD, one epoch a step.
 * @example
 * ```ts
 * import { poincareAlgorithm } from 'omai-engine/embedding'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const isA = [[1, 0], [2, 0], [3, 1], [4, 1]]
 * const algorithm = poincareAlgorithm(isA, 5, { dimension: 2, epochs: 3, rate: 0.1 }, key(0))
 * const { state } = runAlgorithm(algorithm, { maxSteps: 3 })
 * ;[state.epoch, state.loss.length] // => [3, 3]
 * ```
 */
export function poincareAlgorithm(
  pairs: readonly (readonly [number, number])[],
  n: number,
  options: PoincareEmbeddingOptions,
  key: Key,
): Algorithm<PoincareState> {
  const setup = poincareSetup(pairs, n, options, key)
  return {
    name: 'poincare-embedding',
    config: poincareConfig(options),
    schema: EPOCH_SCHEMA,
    init: () => ({ embedding: setup.start, epoch: 0, loss: [] }),
    step: (s) => {
      const next = setup.epoch(s.embedding, s.epoch + 1)
      return { embedding: next.z, epoch: s.epoch + 1, loss: [...s.loss, next.loss] }
    },
    done: (s) => (s.epoch >= options.epochs ? ending(s.loss).status : undefined),
    reason: (s) => ending(s.loss).reason,
    observe: (s) => ({ metrics: s.epoch === 0 ? {} : { loss: s.loss[s.epoch - 1] as number } }),
    serialise: stateToJson,
    deserialise: (json) => stateFromJson(json) as PoincareState,
  }
}

/** How well an embedding reconstructs a relation. */
export interface ReconstructionScores {
  /** The mean over related pairs of the rank of the related node among the first node's unrelated ones by distance (1 is best). */
  readonly meanRank: number
  /** The mean over nodes of the average precision of ranking all other nodes by distance with the related ones as positives. */
  readonly map: number
}

/**
 * Nickel and Kiela's reconstruction scores of an embedding: for each node with some but not all other nodes related to it,
 * the rank of each related node among the node's unrelated ones by distance (the mean rank, 1 is best) and the average
 * precision of ranking all the other nodes by distance with the related ones as positives (averaged over nodes, the MAP).
 *
 * @param z - The points `[n, d]`.
 * @param related - For each node, the set of nodes related to it (see {@link transitiveClosure}).
 * @param metric - The geometry of the points (default `'poincare'`).
 * @param options - The curvature.
 * @returns The mean rank and the mean average precision.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { reconstructionScores } from 'omai-engine/embedding'
 * // Nodes 0 and 1 are related and close; node 2 is far: a perfect reconstruction.
 * const scores = reconstructionScores([[0], [1], [10]], [new Set([1]), new Set([0]), new Set<number>()], 'euclidean')
 * scores // => { meanRank: 1, map: 1 }
 * ```
 */
export function reconstructionScores(
  z: TensorLike,
  related: readonly ReadonlySet<number>[],
  metric: HyperbolicMetric = 'poincare',
  options: MetricOptions = {},
): ReconstructionScores {
  const n = related.length
  const flat = toFlat(pairwiseDistances(z, metric, options))
  let rankSum = 0
  let rankCount = 0
  let apSum = 0
  let apCount = 0
  for (let u = 0; u < n; u++) {
    const mine = related[u] as ReadonlySet<number>
    if (mine.size === 0 || mine.size === n - 1) continue
    const others = Array.from({ length: n }, (_, v) => v).filter((v) => v !== u)
    const distance = others.map((v) => flat[u * n + v] as number)
    const negatives = distance.filter((_, i) => !mine.has(others[i] as number))
    for (const [i, v] of others.entries()) {
      if (!mine.has(v)) continue
      rankSum += 1 + negatives.filter((x) => x < (distance[i] as number)).length
      rankCount++
    }
    const labels = others.map((v) => (mine.has(v) ? 1 : 0))
    apSum += averagePrecisionScore(
      labels,
      distance.map((x) => -x),
    ).estimate.value
    apCount++
  }
  return { meanRank: rankSum / Math.max(rankCount, 1), map: apSum / Math.max(apCount, 1) }
}
