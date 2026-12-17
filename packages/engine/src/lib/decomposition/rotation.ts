/**
 * Orthogonal rotations of factor or component loadings, varimax and quartimax, and the criterion they maximise. A
 * rotation changes no fit: it chooses, among the loadings that explain the data equally well, the ones that are easiest to
 * read. The oblique rotations, whose factors may correlate, are in `oblique-rotation.ts`.
 */

import { linalg } from '../numerics/index.ts'
import {
  add,
  eye,
  item,
  mean,
  mul,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  tensor,
  toArray,
  toFlat,
  unstack,
} from '../tensor/index.ts'

/**
 * The criterion an orthogonal rotation of loadings maximises: for varimax the variance of the squared loadings within
 * each factor, summed over factors; for quartimax the variance within each feature, summed over features.
 *
 * @param loadings - Loadings `[d, k]` (features by factors).
 * @param method - 'varimax' or 'quartimax'.
 * @returns The criterion (larger is simpler structure).
 * @index function Criterion an orthogonal rotation of factor loadings maximises.
 * @example
 * ```ts
 * import { rotationCriterion } from 'omai-engine/decomposition'
 * rotationCriterion([[0.8, 0], [0.8, 0], [0, 0.8], [0, 0.8]]) // => 0.2048
 * ```
 */
export function rotationCriterion(
  loadings: readonly (readonly number[])[],
  method: 'varimax' | 'quartimax' = 'varimax',
): number {
  const squares = square(tensor(loadings.map((r) => [...r])))
  const axis = method === 'varimax' ? 0 : 1
  return item(sum(mean(square(sub(squares, mean(squares, axis, true))), axis)))
}

// Kaiser's sweeps: each pair of factors is turned by the angle that maximises the criterion, found in closed form, so
// the criterion never falls and a minimum is left at once.
function pairwiseRotation(
  loadings: readonly (readonly number[])[],
  method: 'varimax' | 'quartimax',
  tol: number,
  maxIter: number,
): RotationRun {
  const d = loadings.length
  const k = loadings[0]?.length ?? 0
  const columns = unstack(tensor(loadings.map((r) => [...r])), 1) as Tensor[]
  // The identity turned by the same angles is the rotation matrix.
  const turns = unstack(eye(k), 1) as Tensor[]
  const centre = method === 'varimax' ? 1 / d : 0
  let iterations = 0
  const turn = (set: Tensor[], j: number, l: number, angle: number): void => {
    const x = set[j] as Tensor
    const y = set[l] as Tensor
    set[j] = add(mul(Math.cos(angle), x), mul(Math.sin(angle), y)) as Tensor
    set[l] = sub(mul(Math.cos(angle), y), mul(Math.sin(angle), x)) as Tensor
  }
  for (let sweep = 0; sweep < maxIter; sweep++) {
    iterations++
    let widest = 0
    for (let j = 0; j < columns.length; j++)
      for (let l = j + 1; l < columns.length; l++) {
        const x = columns[j] as Tensor
        const y = columns[l] as Tensor
        const u = sub(square(x), square(y))
        const v = mul(2, mul(x, y))
        const a = item(sum(u))
        const b = item(sum(v))
        const top = 2 * item(sum(mul(u, v))) - 2 * a * b * centre
        const bottom = item(sum(sub(square(u), square(v)))) - (a * a - b * b) * centre
        const angle = Math.atan2(top, bottom) / 4
        widest = Math.max(widest, Math.abs(angle))
        turn(columns, j, l, angle)
        turn(turns, j, l, angle)
      }
    if (widest < tol) break
  }
  return {
    loadings: toArray(stack(columns, 1)) as number[][],
    rotation: toArray(stack(turns, 1)) as number[][],
    iterations,
  }
}

interface RotationRun {
  readonly loadings: number[][]
  readonly rotation: number[][]
  readonly iterations: number
}

/** How {@link rotateLoadings} rotates. */
export interface RotateOptions {
  /** `'svd'` (default, sklearn's) or `'pairwise'` (Kaiser's sweeps). */
  readonly algorithm?: 'svd' | 'pairwise'
  /** The stopping tolerance (1e-6, or 1e-10 radians for `'pairwise'`). */
  readonly tol?: number
  /** The iteration or sweep cap (default 100). */
  readonly maxIter?: number
  /**
   * Kaiser normalisation: rotate the rows scaled to unit length (their communalities removed), then scale them back,
   * as R's `varimax(normalize = TRUE)` (default false).
   */
  readonly normalise?: boolean
}

/** A rotation with what produced it. */
export interface RotationDetails {
  /** The rotated loadings `[d, k]`: the input times `rotation`. */
  readonly loadings: number[][]
  /** The orthogonal matrix `[k, k]`. */
  readonly rotation: number[][]
  /** {@link rotationCriterion} of the rotated loadings. */
  readonly criterion: number
  /** Iterations (`'svd'`) or sweeps (`'pairwise'`) run. */
  readonly iterations: number
}

/**
 * An orthogonal rotation of loadings: varimax (Kaiser 1958) maximises the variance of the squared loadings per factor,
 * quartimax per feature. `'svd'` (default) is sklearn's `_ortho_rotation` from the identity, which leaves loadings at
 * a stationary point of the criterion (a two-block structure turned by exactly 45°) unchanged; `'pairwise'` is Kaiser's
 * sweeps over pairs of factors, which does not.
 *
 * @param loadings - Loadings `[d, k]` (features by factors).
 * @param method - 'varimax' or 'quartimax'.
 * @param options - The algorithm, tolerance, iteration cap, Kaiser normalisation, and `returnDetails` for the
 *   rotation matrix, criterion and iteration count as well.
 * @returns The rotated loadings `[d, k]`, or {@link RotationDetails} with `returnDetails: true`.
 * @example
 * ```ts
 * import { rotateLoadings, rotationCriterion } from 'omai-engine/decomposition'
 * const turned = [[0.6, -0.6], [0.6, -0.6], [0.6, 0.6], [0.6, 0.6]]
 * rotationCriterion(rotateLoadings(turned, 'varimax', { algorithm: 'pairwise' })) // => 0.2592
 * rotateLoadings(turned, 'varimax', { algorithm: 'pairwise', returnDetails: true }).rotation.length // => 2
 * ```
 */
export function rotateLoadings(
  loadings: readonly (readonly number[])[],
  method: 'varimax' | 'quartimax' | undefined,
  options: RotateOptions & { readonly returnDetails: true },
): RotationDetails
export function rotateLoadings(
  loadings: readonly (readonly number[])[],
  method?: 'varimax' | 'quartimax',
  options?: RotateOptions & { readonly returnDetails?: false },
): number[][]
export function rotateLoadings(
  loadings: readonly (readonly number[])[],
  method: 'varimax' | 'quartimax' = 'varimax',
  options: RotateOptions & { readonly returnDetails?: boolean } = {},
): number[][] | RotationDetails {
  const lengths = loadings.map((r) => (options.normalise === true ? Math.hypot(...r) || 1 : 1))
  const scaled = loadings.map((r, i) => r.map((v) => v / (lengths[i] ?? 1)))
  const run =
    options.algorithm === 'pairwise'
      ? pairwiseRotation(scaled, method, options.tol ?? 1e-10, options.maxIter ?? 100)
      : svdRotation(scaled, method, options.tol ?? 1e-6, options.maxIter ?? 100)
  const rotated = run.loadings.map((r, i) => r.map((v) => v * (lengths[i] ?? 1)))
  if (options.returnDetails !== true) return rotated
  const { rotation, iterations } = run
  return { loadings: rotated, rotation, criterion: rotationCriterion(rotated, method), iterations }
}

// sklearn's `_ortho_rotation`: the rotation is the orthogonal factor of the criterion's gradient, from the identity.
function svdRotation(
  loadings: readonly (readonly number[])[],
  method: 'varimax' | 'quartimax',
  tol: number,
  maxIter: number,
): RotationRun {
  const d = loadings.length
  const k = loadings[0]?.length ?? 0
  const a = loadings.map((r) => [...r])
  let r: number[][] = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => (i === j ? 1 : 0)))
  const mul = (x: number[][], y: number[][]): number[][] =>
    x.map((row) => (y[0] ?? []).map((_, j) => row.reduce((s, v, l) => s + v * (y[l]?.[j] ?? 0), 0)))
  let variance = 0
  let iterations = 0
  for (let it = 0; it < maxIter; it++) {
    iterations++
    const rot = mul(a, r)
    const colSq = Array.from({ length: k }, (_, j) => rot.reduce((s, row) => s + (row[j] ?? 0) ** 2, 0) / d)
    const target = rot.map((row) => row.map((v, j) => v ** 3 - (method === 'varimax' ? v * (colSq[j] ?? 0) : 0)))
    const g = Array.from({ length: k }, (_, i) =>
      Array.from({ length: k }, (_, j) => a.reduce((s, row, l) => s + (row[i] ?? 0) * (target[l]?.[j] ?? 0), 0)),
    )
    const svd = linalg.svd(g)
    const u = toFlat(svd.u)
    const vh = toFlat(svd.vh)
    r = Array.from({ length: k }, (_, i) =>
      Array.from({ length: k }, (_, j) => {
        let s = 0
        for (let l = 0; l < k; l++) s += (u[i * k + l] ?? 0) * (vh[l * k + j] ?? 0)
        return s
      }),
    )
    const next = toFlat(svd.s).reduce((s, v) => s + v, 0)
    if (variance !== 0 && next < variance * (1 + tol)) break
    variance = next
  }
  return { loadings: mul(a, r), rotation: r, iterations }
}
