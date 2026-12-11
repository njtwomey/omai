/**
 * The Poincare embedding step on plain buffers: the softmax loss over a positive and its sampled negatives, its gradient
 * in the points of the ball (the closed form of the distance's reverse rule), the rescaling of the gradient by the
 * inverse metric and the projection back into the ball, for a batch at a time. It is the same arithmetic as
 * `valueAndGrad` of the loss followed by `riemannianManifold('poincare')`'s gradient and retraction, written out for the
 * rows a batch touches, because at a batch of a few pairs the dozens of tensor operations and the dense update of the
 * whole table cost many times what the arithmetic does.
 */

/** The smallest norm the distance divides by (as `numerics/geometry`'s), and the smallest argument of its square root. */
const TINY = 1e-15
const FLOOR = 1e-300

/** The Poincare table of `n` points in `d` dimensions and the step that trains it in place. */
export interface PoincareSgd {
  /** The points, row by row; the step writes into it. */
  readonly table: Float64Array
  /**
   * One batch: `first[q]` is the node of pair `q` and `candidates[q * (1 + k) ... ]` its positive then its `k` negatives.
   * Returns the summed loss of the batch.
   */
  readonly step: (first: readonly number[], candidates: readonly number[], k: number, rate: number) => number
}

/**
 * Make the step for a table of points in the ball of curvature `c`.
 *
 * @param start - The starting points, `n * d` numbers (copied).
 * @param n - The number of points.
 * @param d - The dimension.
 * @param c - The curvature (positive).
 * @param eps - The margin the projection keeps from the boundary.
 * @returns The table and its step.
 */
export function poincareSgd(start: ArrayLike<number>, n: number, d: number, c: number, eps: number): PoincareSgd {
  const table = Float64Array.from(start)
  const grad = new Float64Array(n * d)
  const seen = new Uint8Array(n)
  const root = Math.sqrt(c)
  const radius = (1 - eps) / root
  /** 1 - c|x|^2 as (1 - r)(1 + r), kept above 1e-150 (the distance's own factor). */
  const factor = (row: number): number => {
    let s = 0
    for (let i = 0; i < d; i++) s += (table[row * d + i] as number) ** 2
    const r = Math.sqrt(Math.max(s, TINY * TINY)) * root
    return Math.max((1 - r) * (1 + r), 1e-150)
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
    const gap = new Float64Array(m)
    const beta = new Float64Array(m)
    const prod = new Float64Array(m)
    let total = 0
    for (let q = 0; q < first.length; q++) {
      const u = first[q] as number
      touch(u)
      const alpha = factor(u)
      for (let j = 0; j < m; j++) {
        const v = candidates[q * m + j] as number
        touch(v)
        let diff2 = 0
        for (let i = 0; i < d; i++) diff2 += ((table[u * d + i] as number) - (table[v * d + i] as number)) ** 2
        const b = factor(v)
        beta[j] = b
        prod[j] = alpha * b
        gap[j] = diff2 * c
        dist[j] = (Math.asinh(Math.sqrt(Math.max((gap[j] as number) / (prod[j] as number), FLOOR))) * 2) / root
      }
      // The softmax loss over the logits -distance, the positive being class 0.
      let top = Number.NEGATIVE_INFINITY
      for (let j = 0; j < m; j++) top = Math.max(top, -(dist[j] as number))
      let norm = 0
      for (let j = 0; j < m; j++) norm += Math.exp(-(dist[j] as number) - top)
      total += top + Math.log(norm) + (dist[0] as number)
      for (let j = 0; j < m; j++) {
        const v = candidates[q * m + j] as number
        const p = Math.exp(-(dist[j] as number) - top) / norm
        // dLoss/dDistance = -(p - 1[j = 0]); the reverse rule of the distance then spreads it over both points.
        const s = (gap[j] as number) / (prod[j] as number)
        const common =
          (-(p - (j === 0 ? 1 : 0)) * 2 * root) / ((prod[j] as number) * Math.sqrt(Math.max(s * (s + 1), FLOOR)))
        for (let i = 0; i < d; i++) {
          const a = table[u * d + i] as number
          const b = table[v * d + i] as number
          const diff = a - b
          grad[u * d + i] = (grad[u * d + i] as number) + common * (diff + ((gap[j] as number) / alpha) * a)
          grad[v * d + i] =
            (grad[v * d + i] as number) + common * (((gap[j] as number) / (beta[j] as number)) * b - diff)
        }
      }
    }
    // The Riemannian step of the touched points: the gradient over lambda^2, moved and projected into the ball.
    for (const node of touched) {
      let s = 0
      for (let i = 0; i < d; i++) s += (table[node * d + i] as number) ** 2
      const lambda = 2 / (1 - s * c)
      let moved = 0
      for (let i = 0; i < d; i++) {
        const x = (table[node * d + i] as number) + ((grad[node * d + i] as number) / (lambda * lambda)) * -rate
        table[node * d + i] = x
        moved += x * x
      }
      const length = Math.sqrt(Math.max(moved, TINY * TINY))
      if (length > radius)
        for (let i = 0; i < d; i++) table[node * d + i] = ((table[node * d + i] as number) / length) * radius
      for (let i = 0; i < d; i++) grad[node * d + i] = 0
      seen[node] = 0
    }
    return total
  }
  return { table, step }
}
