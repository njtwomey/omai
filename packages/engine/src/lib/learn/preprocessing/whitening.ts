/**
 * Whitening as a transformer: centre the features and map them by a matrix `W` with `W^T Sigma W = I` for the
 * sample covariance `Sigma` (n - 1 denominator), so the outputs are uncorrelated with unit variance. PCA whitening
 * rotates onto the principal axes (and may keep fewer of them), ZCA (Mahalanobis) whitening rotates back so the
 * outputs stay as close as possible to the inputs, and Cholesky whitening uses the inverse of the covariance's Cholesky
 * factor. An `epsilon` added to the eigenvalues (or the diagonal) keeps near-flat directions from blowing up.
 */

import { OmaiError } from '../../base/index.ts'
import { NO_CHANNELS, type NoChannels, type TransformerAnswers } from '../../estimator/bases/observable.ts'
import { observableEstimator } from '../../estimator/bases/observable-direct.ts'
import { checkOptions } from '../../estimator/options.ts'
import { fromView, matrixView } from '../../estimator/validation.ts'
import { cholesky, eigh, inv } from '../../numerics/linalg/index.ts'
import { choice, dict, real, type Space } from '../../space/index.ts'
import {
  add,
  div,
  eye,
  flip,
  matmul,
  mean,
  mul,
  reshape,
  sliceAxis,
  sqrt,
  sub,
  type Tensor,
  type TensorLike,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../../tensor/index.ts'
import { inputNames } from '../_shared.ts'
import { WHITENING_PREDICT, type WhiteningPredictChannels } from './channels.ts'
import type { ScalerEstimator, ScalerVerbs } from './scalers.ts'

/** Hyperparameters of {@link whitening}. */
export interface WhiteningHyper {
  /** `zca` (default), `pca` or `cholesky`. */
  readonly method: 'zca' | 'pca' | 'cholesky'
  /** Added to the eigenvalues (or to the covariance's diagonal for `cholesky`), default 0. */
  readonly epsilon: number
  /** For `pca`: the leading components to keep (default all). */
  readonly nComponents?: number
}

/** Parameters of a fitted whitening: the mean, the whitening matrix `[d, k]` and its inverse map `[k, d]`. */
export type WhiteningParams = {
  readonly mean: number[]
  readonly matrix: number[][]
  readonly inverse: number[][]
  /** The covariance's eigenvalues in decreasing order (empty for `cholesky`). */
  readonly eigenvalues: number[]
}

/**
 * Whiten features (Kessy, Lewin and Strimmer 2018): `z = (x - mean) W` with `W^T Sigma W = I`, by `zca`
 * (`W = Sigma^{-1/2}`, symmetric), `pca` (`W = V Lambda^{-1/2}` on the leading eigenvectors, as
 * `decomposition.pca({ whiten: true })` projects) or `cholesky` (`W = L^{-T}` with `Sigma = L L^T`), with `epsilon`
 * added to the eigenvalues (or the diagonal). `inverseTransform` maps back (exactly unless PCA dropped components).
 *
 * @param hyper - `method`, `epsilon` and, for PCA, `nComponents`.
 * @returns The estimator.
 * @throws OmaiError with code `value` for fewer than two rows, a bad component count, or a singular covariance.
 * @index estimator Whitening transformer: ZCA, PCA or Cholesky, with an epsilon.
 * @example
 * ```ts
 * import { whitening } from 'omai-engine/learn/preprocessing'
 * import { toArray } from 'omai-engine/tensor'
 * const w = whitening({ method: 'zca' }).fit({ x: [[0, 0], [2, 0], [0, 4], [2, 4]] })
 * w.params.matrix // => [[0.8660254037844386, 0], [0, 0.4330127018922193]]
 * toArray(w.transform([[1, 2]])) // => [[0, 0]]
 * ```
 */
export function whitening(
  hyper: Partial<WhiteningHyper> = {},
): ScalerEstimator<WhiteningHyper, WhiteningParams, WhiteningPredictChannels> {
  checkOptions('whitening', hyper, { method: ['zca', 'pca', 'cholesky'], epsilon: 'number', nComponents: 'number' })
  const chosen = {
    method: hyper.method ?? 'zca',
    epsilon: hyper.epsilon ?? 0,
    ...(hyper.nComponents === undefined ? {} : { nComponents: hyper.nComponents }),
  } as WhiteningHyper & Readonly<Record<string, unknown>>
  return observableEstimator<
    WhiteningHyper & Readonly<Record<string, unknown>>,
    WhiteningParams,
    ScalerVerbs,
    TransformerAnswers,
    NoChannels,
    WhiteningPredictChannels
  >(
    {
      name: 'whitening',
      kind: 'transformer',
      defaults: chosen,
      channels: { fit: NO_CHANNELS, predict: WHITENING_PREDICT },
      hyperSpace: (): Space =>
        dict({
          method: choice(['zca', 'pca', 'cholesky']),
          epsilon: real(0, 1, { label: 'added to the eigenvalues' }),
        }),
      fit: (data, h) => {
        const x = fromView(matrixView(data.x, 'whitening', { minSamples: 2 }))
        const n = x.shape[0] ?? 0
        const d = x.shape[1] ?? 0
        const mu = mean(x, 0)
        const xc = sub(x, mu)
        const cov = div(matmul(transpose(xc), xc), n - 1)
        if (h.method === 'cholesky') {
          const l = cholesky(add(cov, mul(eye(d), h.epsilon)))
          const lt = transpose(l)
          return {
            mean: toFlat(mu),
            matrix: toArray(inv(lt)) as number[][],
            inverse: toArray(lt) as number[][],
            eigenvalues: [],
          }
        }
        const { eigenvalues, eigenvectors } = eigh(cov)
        // Decreasing order, as the principal axes are listed.
        const values = flip(eigenvalues, 0)
        const vectors = flip(eigenvectors, 1)
        const shifted = add(values, h.epsilon)
        if (toFlat(shifted).some((v) => !(v > 0)))
          throw new OmaiError('value', 'whitening: the covariance is singular; add an epsilon')
        const k = h.method === 'pca' ? (h.nComponents ?? d) : d
        if (!(Number.isInteger(k) && k >= 1 && k <= d))
          throw new OmaiError('value', `whitening: nComponents must be in 1..${d}`)
        const v = sliceAxis(vectors, 1, 0, k)
        const root = sqrt(sliceAxis(shifted, 0, 0, k))
        let matrix: Value = mul(v, reshape(div(1, root), [1, k]))
        let inverse: Value = mul(reshape(root, [k, 1]), transpose(v))
        if (h.method === 'zca') {
          matrix = matmul(matrix, transpose(v))
          inverse = matmul(v, inverse)
        }
        return {
          mean: toFlat(mu),
          matrix: toArray(matrix) as number[][],
          inverse: toArray(inverse) as number[][],
          eigenvalues: toFlat(values),
        }
      },
      chain: (p) => {
        const d = p.mean.length
        const mu = tensor(p.mean)
        const w = tensor(p.matrix)
        return (x, step) => {
          const centred = step('centred', () => sub(fromView(matrixView(x, 'whitening', { nFeatures: d })), mu))
          return {
            answers: { transformed: step('transformed', () => matmul(centred(), w) as Tensor) },
            channels: { 'query/centred': step('query/centred', () => centred() as Tensor<'float64'>) },
          }
        }
      },
      verbs: (p, _h, chain) => {
        const d = p.mean.length
        const k = p.matrix[0]?.length ?? d
        const mu = tensor(p.mean)
        const back = tensor(p.inverse)
        return {
          transform: (x: TensorLike): Tensor => chain(x).answers.transformed(),
          inverseTransform: (z: TensorLike): Tensor =>
            add(matmul(fromView(matrixView(z, 'whitening', { nFeatures: k })), back), mu) as Tensor,
          nFeaturesIn: d,
          featureNamesOut: (input?: readonly string[]) =>
            p.eigenvalues.length > 0 && k < d
              ? Array.from({ length: k }, (_, j) => `whitening${j}`)
              : inputNames(d, input, 'whitening'),
        }
      },
    },
    chosen,
  )
}
