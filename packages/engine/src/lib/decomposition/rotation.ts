/**
 * Orthogonal rotations of factor or component loadings, varimax and quartimax, and the criterion they maximise. A
 * rotation changes no fit: it chooses, among the loadings that explain the data equally well, the ones that are easiest to
 * read. The oblique rotations, whose factors may correlate, are in `oblique-rotation.ts`.
 */

import { linalg } from '../numerics/index.ts'
import {
  add,
  asTensor,
  div,
  eye,
  greater,
  item,
  matmul,
  mean,
  mul,
  pow,
  sqrt,
  square,
  stack,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  toArray,
  unstack,
  where,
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
export function rotationCriterion(loadings: TensorLike, method: 'varimax' | 'quartimax' = 'varimax'): number {
  const squares = square(asTensor(loadings, 'float64'))
  const axis = method === 'varimax' ? 0 : 1
  return item(sum(mean(square(sub(squares, mean(squares, axis, true))), axis)))
}

// Kaiser's sweeps: each pair of factors is turned by the angle that maximises the criterion, found in closed form, so
// the criterion never falls and a minimum is left at once.
function pairwiseRotation(
  loadings: Tensor,
  method: 'varimax' | 'quartimax',
  tol: number,
  maxIterations: number,
): RotationRun {
  const [d, k] = loadings.shape as readonly [number, number]
  const columns = unstack(loadings, 1) as Tensor[]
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
  for (let sweep = 0; sweep < maxIterations; sweep++) {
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
  return { loadings: stack(columns, 1) as Tensor, rotation: stack(turns, 1) as Tensor, iterations }
}

interface RotationRun {
  readonly loadings: Tensor
  readonly rotation: Tensor
  readonly iterations: number
}

/** How {@link rotateLoadings} rotates. */
export interface RotateOptions {
  /** `'svd'` (default, sklearn's) or `'pairwise'` (Kaiser's sweeps). */
  readonly algorithm?: 'svd' | 'pairwise'
  /** The stopping tolerance (1e-6, or 1e-10 radians for `'pairwise'`). */
  readonly tol?: number
  /** The iteration or sweep cap (default 100). */
  readonly maxIterations?: number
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
  loadings: TensorLike,
  method: 'varimax' | 'quartimax' | undefined,
  options: RotateOptions & { readonly returnDetails: true },
): RotationDetails
export function rotateLoadings(
  loadings: TensorLike,
  method?: 'varimax' | 'quartimax',
  options?: RotateOptions & { readonly returnDetails?: false },
): number[][]
export function rotateLoadings(
  loadings: TensorLike,
  method: 'varimax' | 'quartimax' = 'varimax',
  options: RotateOptions & { readonly returnDetails?: boolean } = {},
): number[][] | RotationDetails {
  const given = asTensor(loadings, 'float64') as Tensor
  // Kaiser's normalisation divides every row by its length, and the rotated rows are multiplied back.
  const norms = sqrt(sum(square(given), 1, true))
  const lengths = options.normalise === true ? where(greater(norms, 0), norms, 1) : 1
  const scaled = div(given, lengths) as Tensor
  const run =
    options.algorithm === 'pairwise'
      ? pairwiseRotation(scaled, method, options.tol ?? 1e-10, options.maxIterations ?? 100)
      : svdRotation(scaled, method, options.tol ?? 1e-6, options.maxIterations ?? 100)
  const rotated = toArray(mul(run.loadings, lengths)) as number[][]
  if (options.returnDetails !== true) return rotated
  const { rotation, iterations } = run
  return {
    loadings: rotated,
    rotation: toArray(rotation) as number[][],
    criterion: rotationCriterion(rotated, method),
    iterations,
  }
}

// sklearn's `_ortho_rotation`: the rotation is the orthogonal factor of the criterion's gradient, from the identity.
function svdRotation(
  loadings: Tensor,
  method: 'varimax' | 'quartimax',
  tol: number,
  maxIterations: number,
): RotationRun {
  const k = loadings.shape[1] as number
  const across = swapaxes(loadings, 0, 1)
  let rotation = eye(k) as Tensor
  let variance = 0
  let iterations = 0
  for (let it = 0; it < maxIterations; it++) {
    iterations++
    const rotated = matmul(loadings, rotation)
    const cubes = pow(rotated, 3)
    const target = method === 'varimax' ? sub(cubes, mul(rotated, mean(square(rotated), 0))) : cubes
    const { u, s, vh } = linalg.svd(matmul(across, target))
    rotation = matmul(u, vh) as Tensor
    const next = item(sum(s))
    if (variance !== 0 && next < variance * (1 + tol)) break
    variance = next
  }
  return { loadings: matmul(loadings, rotation) as Tensor, rotation, iterations }
}
