/**
 * Closed-form alignment of a source domain's features to a target domain's: `coralTransform` whitens the source with its
 * own covariance and re-colours it with the target's (CORrelation ALignment, Sun, Feng and Saenko, 2016), so that the
 * transformed source has the target's second-order statistics, and the classifier trained on it is applied to the target
 * as it is. The differentiable penalty that does the same inside a network is `coral` in `losses`.
 */

import { OmaiError } from '../base/index.ts'
import { matrixView } from '../estimator/validation.ts'
import { eigh } from '../numerics/linalg/index.ts'
import {
  add,
  div,
  eye,
  fromStorage,
  matmul,
  mean,
  mul,
  reshape,
  sqrt,
  sub,
  type Tensor,
  type TensorLike,
  transpose,
  type Value,
} from '../tensor/index.ts'

/** What {@link coralTransform} returns. */
export interface CoralTransform {
  /** The source rows aligned to the target, `[n, d]`. */
  readonly transformed: Tensor
  /** The matrix `C_S^(-1/2) C_T^(1/2)`, `[d, d]`, that the rows are multiplied by. */
  readonly matrix: Tensor
  /** Aligns other rows of the source domain the same way (the same matrix, and the same means if `matchMean`). */
  readonly apply: (x: TensorLike) => Tensor
}

const rowsOf = (x: TensorLike, who: string, minSamples = 2): Tensor => {
  const m = matrixView(x, who, { minSamples })
  return fromStorage(m.data, [m.n, m.d], 'float64')
}

const covariance = (x: Value): Value => {
  const centred = sub(x, mean(x, 0, true))
  return div(matmul(transpose(centred), centred), (x.shape[0] ?? 1) - 1)
}

/** `C^power` for `power` 1/2 or -1/2 of a symmetric positive definite matrix, by its eigendecomposition. */
const matrixPowerOf = (c: Value, power: 0.5 | -0.5): Value => {
  const { eigenvalues, eigenvectors } = eigh(c, { symmetrise: true })
  const roots = sqrt(eigenvalues)
  const scale = power === 0.5 ? roots : div(1, roots)
  return matmul(mul(eigenvectors, reshape(scale, [1, -1])), transpose(eigenvectors))
}

/**
 * Correlation alignment of the source features to the target: `X_S C_S^(-1/2) C_T^(1/2)`, with `C` the covariance of the
 * rows plus `eps` times the identity (Sun et al., 2016). With a small `eps` the aligned rows have the target's covariance
 * exactly; the default, 1 as in the paper, keeps the whitening stable for few rows or collinear features. The means
 * are left alone unless `matchMean` centres the source and moves it to the target's mean.
 *
 * @param source - Source rows `[n, d]`.
 * @param target - Target rows `[m, d]`, the same `d` (labels are not needed).
 * @param options - `eps` (default 1) and `matchMean` (default false).
 * @returns The aligned source rows, the matrix, and a function aligning other source rows.
 * @throws OmaiError with code `value` for a negative `eps`, `shape` for rows of different width.
 * @concept domain-adaptation
 * @index function CORAL: whiten the source with its covariance and re-colour with the target's.
 * @example
 * ```ts
 * import { coralTransform } from 'omai-engine/learn'
 * import { toArray } from 'omai-engine/tensor'
 * // A source with variance 1 aligned to a target with variance 4 is stretched by 2 (eps 0).
 * const aligned = coralTransform([[1], [-1], [3], [-3]], [[2], [-2], [6], [-6]], { eps: 0 }).transformed
 * toArray(aligned).map(([v]) => Math.round((v ?? 0) * 1e6) / 1e6) // => [2, -2, 6, -6]
 * ```
 */
export function coralTransform(
  source: TensorLike,
  target: TensorLike,
  options: { readonly eps?: number; readonly matchMean?: boolean } = {},
): CoralTransform {
  const who = 'coralTransform'
  const eps = options.eps ?? 1
  if (!(eps >= 0)) throw new OmaiError('value', `${who}: eps must be non-negative`)
  const s = rowsOf(source, who)
  const t = rowsOf(target, who)
  const d = s.shape[1] ?? 0
  if (t.shape[1] !== d) throw new OmaiError('shape', `${who}: source has ${d} features, target ${t.shape[1]}`)
  const ridge = mul(eye(d), eps)
  const matrix = matmul(
    matrixPowerOf(add(covariance(s), ridge), -0.5),
    matrixPowerOf(add(covariance(t), ridge), 0.5),
  ) as Tensor
  const sourceMean = mean(s, 0, true)
  const targetMean = mean(t, 0, true)
  const apply = (x: TensorLike): Tensor => {
    // Mapping rows needs no statistics of theirs, so one row is enough.
    const rows = rowsOf(x, who, 1)
    if (rows.shape[1] !== d) throw new OmaiError('shape', `${who}: the map takes ${d} features, got ${rows.shape[1]}`)
    return (
      options.matchMean === true ? add(matmul(sub(rows, sourceMean), matrix), targetMean) : matmul(rows, matrix)
    ) as Tensor
  }
  return { transformed: apply(s), matrix, apply }
}
