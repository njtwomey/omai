/**
 * The Lorentz (hyperboloid) embedding step on plain buffers: the softmax loss over a positive and its sampled negatives,
 * its gradient in the points (the closed form of the arccosh of the Lorentz product), the Minkowski flip and tangent
 * projection of the gradient, and the retraction by moving in the ambient space and recomputing the time coordinate, for
 * a batch at a time and only for the rows it touches. It is the arithmetic of `valueAndGrad` of the loss followed by
 * `riemannianManifold('lorentz')`, written out for the same reason as the Poincare step in `_poincare-sgd.ts`.
 */

import type { PoincareSgd } from './_poincare-sgd.ts'

/** The distance's floor: the argument of arccosh is kept at least 1 plus this (as `lorentzDistance`). */
const TINY = 1e-15

/**
 * Make the step for a table of points on the hyperboloid of curvature `-c`.
 *
 * @param start - The starting points, `n * width` numbers (copied), the time coordinate first.
 * @param n - The number of points.
 * @param width - The ambient dimension, one more than the dimension of the manifold.
 * @param c - The curvature (positive).
 * @returns The table and its step.
 */
export function lorentzSgd(start: ArrayLike<number>, n: number, width: number, c: number): PoincareSgd {
  const table = Float64Array.from(start)
  const grad = new Float64Array(n * width)
  const seen = new Uint8Array(n)
  const root = Math.sqrt(c)
  /** The Minkowski product -x_0 y_0 + sum x_i y_i of two rows. */
  const product = (a: number, b: number): number => {
    let s = -(table[a * width] as number) * (table[b * width] as number)
    for (let i = 1; i < width; i++) s += (table[a * width + i] as number) * (table[b * width + i] as number)
    return s
  }
  const step = (first: readonly number[], candidates: readonly number[], k: number, rate: number): number => {
    const m = 1 + k
    const touched: number[] = []
    const touch = (node: number): void => {
      if (seen[node] === 0) {
        seen[node] = 1
        touched.push(node)
      }
    }
    const dist = new Float64Array(m)
    const arg = new Float64Array(m)
    let total = 0
    for (let q = 0; q < first.length; q++) {
      const u = first[q] as number
      touch(u)
      for (let j = 0; j < m; j++) {
        const v = candidates[q * m + j] as number
        touch(v)
        arg[j] = -c * product(u, v)
        dist[j] = Math.acosh(Math.max(arg[j] as number, 1 + TINY)) / root
      }
      let top = Number.NEGATIVE_INFINITY
      for (let j = 0; j < m; j++) top = Math.max(top, -(dist[j] as number))
      let norm = 0
      for (let j = 0; j < m; j++) norm += Math.exp(-(dist[j] as number) - top)
      total += top + Math.log(norm) + (dist[0] as number)
      for (let j = 0; j < m; j++) {
        const v = candidates[q * m + j] as number
        const p = Math.exp(-(dist[j] as number) - top) / norm
        const a = arg[j] as number
        // dLoss/dDistance = -(p - 1[j = 0]); the floor of the argument stops the gradient where it is active.
        const slope = a > 1 + TINY ? -(p - (j === 0 ? 1 : 0)) / (root * Math.sqrt((a - 1) * (a + 1))) : 0
        // d(-c <x, y>_L) / dx = c (y_0, -y_1, ...), and the same with the roles swapped for y.
        for (let i = 0; i < width; i++) {
          const sign = i === 0 ? 1 : -1
          grad[u * width + i] = (grad[u * width + i] as number) + slope * c * sign * (table[v * width + i] as number)
          grad[v * width + i] = (grad[v * width + i] as number) + slope * c * sign * (table[u * width + i] as number)
        }
      }
    }
    for (const node of touched) {
      // The Riemannian gradient: the Minkowski flip of the gradient, projected onto the tangent space at the point.
      let along = (table[node * width] as number) * (grad[node * width] as number)
      for (let i = 1; i < width; i++) along += (table[node * width + i] as number) * (grad[node * width + i] as number)
      const factor = c * along
      let space = 0
      const moved = new Float64Array(width)
      for (let i = 0; i < width; i++) {
        const flipped = i === 0 ? -(grad[node * width] as number) : (grad[node * width + i] as number)
        const tangent = flipped + factor * (table[node * width + i] as number)
        moved[i] = (table[node * width + i] as number) + tangent * -rate
        if (i > 0) space += (moved[i] as number) ** 2
      }
      // The retraction keeps the space part and recomputes the time coordinate.
      table[node * width] = Math.sqrt(1 / c + space)
      for (let i = 1; i < width; i++) table[node * width + i] = moved[i] as number
      for (let i = 0; i < width; i++) grad[node * width + i] = 0
      seen[node] = 0
    }
    return total
  }
  return { table, step }
}
