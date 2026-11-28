/**
 * Spatial trees for exact neighbour queries, as scikit-learn's: KD trees with axis-aligned median splits, ball trees
 * for any true metric (haversine included), and vantage-point trees that split by distance alone. Trees expose their
 * nodes and queries log what they pruned, for figures and comparisons.
 */

import { OmaiError } from '../../base/index.ts'
import { concreteOrThrow, fromStorage, promoteFloat, type Tensor, type TensorLike, toFlat } from '../../tensor/index.ts'
import { assertFinite } from '../_vector.ts'
import {
  type DistanceMetric,
  type MetricOptions,
  metricFunction,
  type PointDistance,
  TRUE_METRICS,
} from '../geometry/index.ts'

/** What a query did: for figures of pruning and for comparing trees. */
export interface QueryLog {
  /** Node ids in the order they were entered. */
  readonly visited: readonly number[]
  /** Node ids skipped because their bound could not beat the current answer. */
  readonly pruned: readonly number[]
  readonly distanceEvaluations: number
}

/** A node of a spatial tree, for figures. */
export interface SpatialTreeNode {
  readonly id: number
  readonly depth: number
  /** Indices (into the data) of the points below this node. */
  readonly points: readonly number[]
  readonly children: readonly number[]
  /** KD trees: the bounding box; ball trees: centre and radius; VP trees: vantage point and median radius. */
  readonly bounds: {
    readonly lo?: readonly number[]
    readonly hi?: readonly number[]
    readonly centre?: readonly number[]
    readonly radius: number
    readonly vantage?: number
  }
}

/** A spatial index answering exact neighbour queries. */
export interface SpatialTree {
  readonly kind: 'kd' | 'ball' | 'vp'
  readonly size: number
  readonly dim: number
  readonly nodes: readonly SpatialTreeNode[]
  /**
   * The k nearest data points of each query (nearest first), optionally with query logs. A query with a NaN or infinite
   * coordinate throws `value`.
   */
  readonly query: (
    queries: TensorLike,
    k: number,
    options?: { readonly log?: boolean },
  ) => { readonly indices: Tensor; readonly distances: Tensor; readonly logs?: readonly QueryLog[] }
  /** All data points within r of each query (sorted by distance). */
  readonly queryRadius: (
    queries: TensorLike,
    r: number,
    options?: { readonly log?: boolean },
  ) => { readonly indices: number[][]; readonly distances: number[][]; readonly logs?: readonly QueryLog[] }
  /** The number of data points within r of each query. */
  readonly countNeighbours: (queries: TensorLike, r: number) => number[]
}

/** Options of the tree builders. */
export interface TreeOptions extends MetricOptions {
  readonly metric?: DistanceMetric
  /** Maximum points in a leaf (default 40, as sklearn). */
  readonly leafSize?: number
}

interface Internal {
  start: number
  end: number
  left: number
  right: number
  depth: number
  lo: Float64Array
  hi: Float64Array
  centre: Float64Array
  radius: number
  vantage: number
}

function flatPoints(x: TensorLike, name: string): { data: number[]; n: number; d: number } {
  const t = concreteOrThrow(promoteFloat(x)[0] as Tensor, name)
  if (t.shape.length !== 2) throw new OmaiError('shape', `${name}: points must be [n, d]`)
  const data = toFlat(t)
  assertFinite(name, data, 'points')
  return { data, n: t.shape[0] ?? 0, d: t.shape[1] ?? 0 }
}

/** Partition perm[start..end) around the median along dimension dim (quickselect). */
function medianSplit(perm: Int32Array, start: number, end: number, key: (i: number) => number): number {
  const mid = (start + end) >> 1
  let lo = start
  let hi = end - 1
  while (lo < hi) {
    const pivot = key(perm[(lo + hi) >> 1] ?? 0)
    let i = lo
    let j = hi
    while (i <= j) {
      while (key(perm[i] ?? 0) < pivot) i++
      while (key(perm[j] ?? 0) > pivot) j--
      if (i <= j) {
        const t = perm[i] ?? 0
        perm[i] = perm[j] ?? 0
        perm[j] = t
        i++
        j--
      }
    }
    if (mid <= j) hi = j
    else if (mid >= i) lo = i
    else break
  }
  return mid
}

function buildTree(kind: 'kd' | 'ball' | 'vp', x: TensorLike, options: TreeOptions): SpatialTree {
  const { data, n, d } = flatPoints(x, `${kind}Tree`)
  const metric = options.metric ?? 'euclidean'
  if (kind === 'kd' && !['euclidean', 'cityblock', 'chebyshev', 'minkowski'].includes(metric)) {
    throw new OmaiError('value', 'kdTree: only Minkowski-family metrics (euclidean, cityblock, chebyshev, minkowski)')
  }
  if (kind !== 'kd' && !TRUE_METRICS.has(metric))
    throw new OmaiError('value', `${kind}Tree: ${metric} is not a metric (no triangle inequality)`)
  const p =
    metric === 'cityblock'
      ? 1
      : metric === 'chebyshev'
        ? Number.POSITIVE_INFINITY
        : metric === 'euclidean'
          ? 2
          : (options.p ?? 2)
  const dist: PointDistance = metricFunction(metric, d, options)
  const leafSize = Math.max(1, options.leafSize ?? 40)
  const perm = Int32Array.from({ length: n }, (_, i) => i)
  const nodes: Internal[] = []
  const coord = (i: number, k: number): number => data[i * d + k] ?? 0
  const build = (start: number, end: number, depth: number): number => {
    const id = nodes.length
    const node: Internal = {
      start,
      end,
      left: -1,
      right: -1,
      depth,
      lo: new Float64Array(d),
      hi: new Float64Array(d),
      centre: new Float64Array(d),
      radius: 0,
      vantage: -1,
    }
    nodes.push(node)
    node.lo.fill(Number.POSITIVE_INFINITY)
    node.hi.fill(Number.NEGATIVE_INFINITY)
    for (let s = start; s < end; s++) {
      const i = perm[s] ?? 0
      for (let k = 0; k < d; k++) {
        const v = coord(i, k)
        if (v < (node.lo[k] ?? 0)) node.lo[k] = v
        if (v > (node.hi[k] ?? 0)) node.hi[k] = v
        node.centre[k] = (node.centre[k] ?? 0) + v / (end - start)
      }
    }
    if (kind === 'ball') {
      for (let s = start; s < end; s++)
        node.radius = Math.max(node.radius, dist(node.centre, 0, data, (perm[s] ?? 0) * d))
    }
    if (end - start <= leafSize) return id
    let mid: number
    if (kind === 'vp') {
      // Vantage point: the point farthest from the first one (a cheap spread heuristic); split at the median distance.
      const first = perm[start] ?? 0
      let far = start
      let best = -1
      for (let s = start; s < end; s++) {
        const dv = dist(data, first * d, data, (perm[s] ?? 0) * d)
        if (dv > best) {
          best = dv
          far = s
        }
      }
      const t = perm[start] ?? 0
      perm[start] = perm[far] ?? 0
      perm[far] = t
      const vp = perm[start] ?? 0
      node.vantage = vp
      const key = (i: number): number => dist(data, vp * d, data, i * d)
      mid = medianSplit(perm, start + 1, end, key)
      node.radius = key(perm[mid] ?? 0)
      // Points at the median radius go inside: [start + 1, mid] inside, (mid, end) outside.
      node.left = build(start + 1, mid + 1, depth + 1)
      node.right = mid + 1 < end ? build(mid + 1, end, depth + 1) : -1
      return id
    }
    // KD and ball trees split on the dimension of greatest spread at the median.
    let split = 0
    for (let k = 1; k < d; k++)
      if ((node.hi[k] ?? 0) - (node.lo[k] ?? 0) > (node.hi[split] ?? 0) - (node.lo[split] ?? 0)) split = k
    mid = medianSplit(perm, start, end, (i) => coord(i, split))
    node.left = build(start, mid, depth + 1)
    node.right = build(mid, end, depth + 1)
    return id
  }
  if (n > 0) build(0, n, 0)

  /** A lower bound on the distance from q (at offset iq of qs) to any point under the node. */
  const bound = (node: Internal, qs: ArrayLike<number>, iq: number, dq?: number): number => {
    if (kind === 'kd') {
      let s = 0
      for (let k = 0; k < d; k++) {
        const v = qs[iq + k] ?? 0
        const gap = v < (node.lo[k] ?? 0) ? (node.lo[k] ?? 0) - v : v > (node.hi[k] ?? 0) ? v - (node.hi[k] ?? 0) : 0
        s = p === Number.POSITIVE_INFINITY ? Math.max(s, gap) : s + gap ** p
      }
      return p === Number.POSITIVE_INFINITY ? s : s ** (1 / p)
    }
    if (kind === 'ball') {
      // The triangle inequality holds in the reals, but the centre is a rounded mean and both distances are rounded: shrink
      // the bound by the rounding, or a point exactly at the query radius (a lattice, a duplicate) is pruned and missed.
      const toCentre = dist(qs, iq, node.centre, 0)
      return Math.max(0, toCentre - node.radius - 8 * Number.EPSILON * (toCentre + node.radius))
    }
    return dq ?? 0
  }

  const search = (
    shouldPrune: (lower: number) => boolean,
    onPoint: (index: number, distance: number) => void,
    log: boolean,
  ): ((qs: ArrayLike<number>, iq: number) => QueryLog | undefined) => {
    return (qs, iq) => {
      const visited: number[] = []
      const pruned: number[] = []
      let evaluations = 0
      const recurse = (id: number, lower: number): void => {
        const node = nodes[id] as Internal
        if (shouldPrune(lower)) {
          if (log) pruned.push(id)
          return
        }
        if (log) visited.push(id)
        if (node.left < 0 && node.right < 0) {
          for (let s = node.start; s < node.end; s++) {
            const i = perm[s] ?? 0
            evaluations++
            onPoint(i, dist(qs, iq, data, i * d))
          }
          return
        }
        if (kind === 'vp') {
          // The vantage point itself, then the two shells, nearer first.
          const v = node.vantage
          evaluations++
          const dv = dist(qs, iq, data, v * d)
          onPoint(v, dv)
          const inside = Math.max(0, dv - node.radius)
          const outside = Math.max(0, node.radius - dv)
          const order: [number, number][] =
            dv <= node.radius
              ? [
                  [node.left, inside],
                  [node.right, outside],
                ]
              : [
                  [node.right, outside],
                  [node.left, inside],
                ]
          for (const [child, lb] of order) if (child >= 0) recurse(child, Math.max(lower, lb))
          return
        }
        // The nearer child first (by its bound; the left one on a tie), with no arrays built per node.
        const { left, right } = node
        if (left >= 0 && right >= 0) {
          const lbLeft = bound(nodes[left] as Internal, qs, iq)
          const lbRight = bound(nodes[right] as Internal, qs, iq)
          if (lbRight < lbLeft) {
            recurse(right, lbRight)
            recurse(left, lbLeft)
          } else {
            recurse(left, lbLeft)
            recurse(right, lbRight)
          }
        } else if (left >= 0) recurse(left, bound(nodes[left] as Internal, qs, iq))
        else if (right >= 0) recurse(right, bound(nodes[right] as Internal, qs, iq))
      }
      if (nodes.length > 0) recurse(0, kind === 'vp' ? 0 : bound(nodes[0] as Internal, qs, iq))
      return log ? { visited, pruned, distanceEvaluations: evaluations } : undefined
    }
  }

  const query: SpatialTree['query'] = (queries, k, options = {}) => {
    const qs = flatPoints(queries, 'query')
    if (qs.d !== d) throw new OmaiError('shape', 'query: dimension mismatch')
    if (k < 1 || k > n) throw new OmaiError('value', `query: k must be in [1, ${n}]`)
    const indices = new Int32Array(qs.n * k)
    const distances = new Float64Array(qs.n * k)
    const logs: QueryLog[] = []
    // The current best of a query, sorted by (distance, index): its rows of `distances` and `indices`, filled in place.
    let row = 0
    let count = 0
    // Whether the kept entry at `slot` comes after a candidate: farther, or as far with a larger index.
    const after = (slot: number, index: number, distance: number): boolean => {
      const kept = distances[row + slot] as number
      return kept > distance || (kept === distance && (indices[row + slot] as number) > index)
    }
    const consider = (index: number, distance: number): void => {
      // A candidate that would sort after the k kept ones changes nothing; otherwise it moves the later ones down a slot.
      let pos = count
      if (count === k) {
        if (!after(k - 1, index, distance)) return
        pos = k - 1
      } else count++
      while (pos > 0 && after(pos - 1, index, distance)) {
        distances[row + pos] = distances[row + pos - 1] as number
        indices[row + pos] = indices[row + pos - 1] as number
        pos--
      }
      distances[row + pos] = distance
      indices[row + pos] = index
    }
    const shouldPrune = (lower: number): boolean => count === k && lower > (distances[row + k - 1] as number)
    for (let r = 0; r < qs.n; r++) {
      row = r * k
      count = 0
      const visit = search(shouldPrune, consider, options.log === true)
      const l = visit(qs.data, r * d)
      if (l !== undefined) logs.push(l)
    }
    return {
      indices: fromStorage(indices, [qs.n, k], 'int32'),
      distances: fromStorage(distances, [qs.n, k], 'float64'),
      ...(options.log === true ? { logs } : {}),
    }
  }

  const queryRadius: SpatialTree['queryRadius'] = (queries, r, options = {}) => {
    const qs = flatPoints(queries, 'queryRadius')
    const indices: number[][] = []
    const distances: number[][] = []
    const logs: QueryLog[] = []
    for (let row = 0; row < qs.n; row++) {
      const hits: [number, number][] = []
      const visit = search(
        (lower) => lower > r,
        (i, dv) => {
          if (dv <= r) hits.push([dv, i])
        },
        options.log === true,
      )
      const l = visit(qs.data, row * d)
      if (l !== undefined) logs.push(l)
      hits.sort((a, b) => a[0] - b[0] || a[1] - b[1])
      indices.push(hits.map((h) => h[1]))
      distances.push(hits.map((h) => h[0]))
    }
    return { indices, distances, ...(options.log === true ? { logs } : {}) }
  }

  const exported: SpatialTreeNode[] = nodes.map((node, id) => ({
    id,
    depth: node.depth,
    points: Array.from(perm.subarray(node.start, node.end)),
    children: [node.left, node.right].filter((c) => c >= 0),
    bounds:
      kind === 'kd'
        ? { lo: Array.from(node.lo), hi: Array.from(node.hi), radius: 0 }
        : kind === 'ball'
          ? { centre: Array.from(node.centre), radius: node.radius }
          : { vantage: node.vantage, radius: node.radius },
  }))
  return {
    kind,
    size: n,
    dim: d,
    nodes: exported,
    query,
    queryRadius,
    countNeighbours: (queries, r) => queryRadius(queries, r).indices.map((h) => h.length),
  }
}

/**
 * A KD tree (sklearn.neighbors.KDTree): axis-aligned splits at the median of the widest dimension; nodes keep bounding
 * boxes, whose distance to a query bounds the points below. Exact queries; Minkowski metrics.
 *
 * @param data - Points `[n, d]`.
 * @param options - Metric (euclidean, cityblock, chebyshev or minkowski with p) and leaf size.
 * @returns The tree.
 * @throws OmaiError with code `value` when the points have a NaN or infinite coordinate (the queries are checked the same
 *   way).
 * @concept spatial-trees
 * @index structure KD tree for nearest-neighbour and radius queries.
 * @example
 * ```ts
 * import { kdTree } from 'omai-engine/numerics/spatial'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(kdTree([[0, 0], [1, 0], [5, 5]], { leafSize: 1 }).query([[0.9, 0.1]], 1).indices) // => [[1]]
 * ```
 */
export function kdTree(data: TensorLike, options: TreeOptions = {}): SpatialTree {
  return buildTree('kd', data, options)
}

/**
 * A ball tree (sklearn.neighbors.BallTree): nodes are balls around the centroid of their points; works for any metric
 * with the triangle inequality (including haversine on [latitude, longitude] in radians).
 *
 * @param data - Points `[n, d]`.
 * @param options - Metric, its parameters and leaf size.
 * @returns The tree.
 * @throws OmaiError with code `value` when the points have a NaN or infinite coordinate (the queries are checked the same
 *   way).
 * @example
 * ```ts
 * import { ballTree } from 'omai-engine/numerics/spatial'
 * ballTree([[0, 0], [1, 0], [5, 5]], { metric: 'cityblock', leafSize: 1 }).countNeighbours([[0, 0]], 1) // => [2]
 * ```
 */
export function ballTree(data: TensorLike, options: TreeOptions = {}): SpatialTree {
  return buildTree('ball', data, options)
}

/**
 * A vantage-point tree (Yianilos): each node splits its points by their distance to a vantage point at the median, so
 * only distances are used (any metric with the triangle inequality).
 *
 * @param data - Points `[n, d]`.
 * @param options - Metric, its parameters and leaf size.
 * @returns The tree.
 * @throws OmaiError with code `value` when the points have a NaN or infinite coordinate (the queries are checked the same
 *   way).
 * @example
 * ```ts
 * import { vpTree } from 'omai-engine/numerics/spatial'
 * vpTree([[0, 0], [1, 0], [5, 5], [6, 5]], { leafSize: 1 }).queryRadius([[5.5, 5]], 1).indices // => [[2, 3]]
 * ```
 */
export function vpTree(data: TensorLike, options: TreeOptions = {}): SpatialTree {
  return buildTree('vp', data, options)
}
