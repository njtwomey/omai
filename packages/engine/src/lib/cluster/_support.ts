/**
 * What the clusterers of this folder share and nobody else needs: rows picked out of a flat matrix, labels renumbered by
 * first appearance, and the prediction verb of a clusterer defined by labelled points (a new row takes the label of the
 * nearest labelled point within a radius, or -1).
 */

import { type DistanceAlias, type DistanceName, pairwiseDistances } from '../distances/index.ts'
import { matrixView } from '../learn/index.ts'
import { nearestColumns } from '../numerics/spatial/index.ts'
import { fromStorage, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import type { Rows } from './kmeans.ts'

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
