/**
 * What the clusterers of this folder share and nobody else needs: rows picked out of a flat matrix, labels renumbered by
 * first appearance, the prediction verb of a clusterer defined by labelled points (a new row takes the label of the
 * nearest labelled point within a radius, or -1), and a memo for the results that restarts and replays would otherwise
 * compute again.
 */

import { type DistanceAlias, type DistanceName, pairwiseDistances } from '../distances/index.ts'
import { type MatrixView, matrixView } from '../learn/index.ts'
import { nearestColumns } from '../numerics/spatial/index.ts'
import { type IntSpace, int } from '../space/index.ts'
import { asTensor, fromStorage, isTensor, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { divergedIfNotFinite } from '../trace/index.ts'
import type { Merge } from './hierarchical.ts'
import type { Rows } from './kmeans.ts'

/**
 * The verdict on a finished linkage tree: `'diverged'` when its last height is not finite. From coordinates that is an
 * overflow. A precomputed matrix may say with Infinity that rows are not joined, so there only NaN counts.
 */
export function divergedTree(merges: readonly Merge[], precomputed: boolean): 'diverged' | undefined {
  const height = merges.at(-1)?.[2] ?? 0
  return divergedIfNotFinite(precomputed && height === Number.POSITIVE_INFINITY ? 0 : height)
}

/** Rows `idx` of a flat row-major matrix with `d` columns. */
export function rowsAt(data: ArrayLike<number>, d: number, idx: readonly number[]): number[][] {
  return idx.map((i) => Array.from({ length: d }, (_, j) => data[i * d + j] ?? 0))
}

/** Labels renumbered 0, 1, ... in order of first appearance; negative labels (noise) become -1. */
export function canonicalLabels(labels: readonly number[]): number[] {
  const seen = new Map<number, number>()
  return labels.map((l) => {
    if (l < 0) return -1
    if (!seen.has(l)) seen.set(l, seen.size)
    return seen.get(l) ?? 0
  })
}

/**
 * The k-th smallest of a row of a flat `n x n` matrix (k from 1, clamped to 1..n), the row's own entry included. It is
 * found with the bounded heap of `nearestColumns` (O(n log k) a row, ties as a stable sort of the row breaks them), not by
 * sorting the whole row. A `k` that is not an integer has no entry in the sorted row: 0.
 */
export function kthInRow(dist: Float64Array, n: number, i: number, k: number): number {
  const rank = Math.min(Math.max(k, 1), n)
  if (!Number.isInteger(rank) || rank < 1) return 0
  const row = fromStorage(dist.subarray(i * n, (i + 1) * n), [1, n], 'float64')
  const columns = nearestColumns(row, rank).data
  return dist[i * n + (columns[rank - 1] ?? 0)] ?? 0
}

/**
 * The `predict` verb of a clusterer defined by labelled points: a new row takes the label of the nearest of the points
 * within `radius` (-1 when none is).
 */
export function labelledPredict(
  points: Rows,
  labels: readonly number[],
  radius: number,
  metric: DistanceName | DistanceAlias,
  d: number,
): (x: TensorLike) => Tensor {
  return (x) => {
    const m = matrixView(x, 'predict', points.length === 0 ? {} : { nFeatures: d })
    const out = new Int32Array(m.n).fill(-1)
    if (points.length > 0) {
      const dist = toFlat(pairwiseDistances(fromStorage(m.data, [m.n, d], 'float64'), points as number[][], metric))
      for (let i = 0; i < m.n; i++) {
        let best = radius
        for (let j = 0; j < points.length; j++) {
          const v = dist[i * points.length + j] ?? 0
          if (v <= best) {
            best = v
            out[i] = labels[j] ?? -1
          }
        }
      }
    }
    return fromStorage(out, [m.n], 'int32')
  }
}

/**
 * The values and shape of `x` when it is a concrete matrix `[n, d]`; `undefined` for anything else (it never throws: what
 * {@link matrixView} would refuse is just not memoised). A float64 tensor's own storage is returned, not a copy.
 */
export function concreteRows(x: TensorLike): MatrixView | undefined {
  const v = asTensor(x)
  if (!isTensor(v) || v.shape.length !== 2) return undefined
  const data = v.dtype === 'float64' ? (v.data as Float64Array) : Float64Array.from(toFlat(v))
  return { n: v.shape[0] ?? 0, d: v.shape[1] ?? 0, data }
}

/** A memo of the last few results of a function of a matrix and some settings: see {@link matrixMemo}. */
export interface MatrixMemo<T> {
  /** The result stored for these values and settings (a copy of it), or `undefined`. */
  readonly get: (values: ArrayLike<number>, settings: string) => T | undefined
  /** Store a result (a copy of it, and of the values) for these values and settings. */
  readonly set: (values: ArrayLike<number>, settings: string, result: T) => void
}

/**
 * A memo for the clusterers that solve the same eigenproblem for every restart of their k-means and again whenever a
 * session replays its steps: the restarts differ only in their key, and the eigenproblem is a function of the rows and the
 * settings. The memo keeps the last `capacity` results and finds one by comparing the rows' values bit for bit and the
 * settings' text, so rows edited in place, other settings or a different shape never get an old result. It keeps copies of
 * the values and of each result (`copy`), and hands out copies, so what a caller does with a result cannot reach the memo.
 *
 * @param capacity - How many results to keep; the least recently used goes first.
 * @param copy - A copy of a result.
 * @returns The memo.
 */
export function matrixMemo<T>(capacity: number, copy: (result: T) => T): MatrixMemo<T> {
  const entries: { values: Float64Array; settings: string; result: T }[] = []
  return {
    get: (values, settings) => {
      const at = entries.findIndex((e) => e.settings === settings && sameValues(e.values, values))
      if (at < 0) return undefined
      const [hit] = entries.splice(at, 1) as [(typeof entries)[number]]
      entries.push(hit)
      return copy(hit.result)
    },
    set: (values, settings, result) => {
      entries.push({ values: Float64Array.from(values), settings, result: copy(result) })
      if (entries.length > capacity) entries.shift()
    },
  }
}

/** Whether two lists hold the same numbers bit for bit (a -0 is not a 0, a NaN is a NaN). */
function sameValues(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) return false
  return true
}

/**
 * The hyperparameter space of a number of clusters, shared by the clusterers that take one: an integer from `low` to
 * 65536 on a log scale. The upper end is not a statement about sensible values (the ones that fit the data are decided
 * by the algorithm, which needs no more clusters than rows): acoustic units, codebooks of vector quantisation and
 * bag-of-words vocabularies use hundreds to thousands, and a configuration outside the space is refused by `.with`.
 */
export function clusterCount(initial: number, low = 1): IntSpace {
  return int(low, 65_536, { log: true, default: initial, label: 'clusters' })
}
