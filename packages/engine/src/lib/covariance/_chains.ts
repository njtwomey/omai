// Private: the squared Mahalanobis distance of a query under a fitted location and precision, as the steps of a chain.

import { type Chain, matrixView } from '../estimator/index.ts'
import { fromStorage, type Tensor, type TensorLike } from '../tensor/index.ts'
import type { Step, Steps } from '../trace/index.ts'
import { squaredDistances } from './_matrix.ts'
import type { MahalanobisAnswers, MahalanobisPredictChannels } from './channels.ts'

/** The steps of a Mahalanobis query. */
export interface MahalanobisSteps {
  /** The squared distance of each query, the values `mahalanobis` returns. */
  readonly values: () => number[]
  /** The same as a tensor, the query's answer. */
  readonly distance: Step<Tensor>
  readonly channels: { readonly [N in keyof MahalanobisPredictChannels]: Step<MahalanobisPredictChannels[N]> }
}

export function mahalanobisSteps(
  x: TensorLike,
  step: Steps,
  location: readonly number[],
  precision: readonly (readonly number[])[],
): MahalanobisSteps {
  const d = location.length
  const rows = step('rows', () => matrixView(x, 'mahalanobis', { nFeatures: d }))
  const centred = step('query/centred', () => {
    const m = rows()
    const out = Float64Array.from({ length: m.n * d }, (_, at) => (m.data[at] ?? 0) - (location[at % d] ?? 0))
    return fromStorage(out, [m.n, d], 'float64') as Tensor<'float64'>
  })
  const values = step('distance', () => squaredDistances(x, location, precision))
  return {
    values,
    distance: step('mahalanobis', () => {
      const v = values()
      return fromStorage(Float64Array.from(v), [v.length], 'float64')
    }),
    channels: {
      'query/centred': centred,
      // Feature `a` adds `c_a (P c)_a`; the parts add up to the squared distance.
      'query/contributions': step('query/contributions', () => {
        const c = centred().data
        const n = rows().n
        const out = new Float64Array(n * d)
        for (let i = 0; i < n; i++)
          for (let a = 0; a < d; a++) {
            let s = 0
            for (let b = 0; b < d; b++) s += (precision[a]?.[b] ?? 0) * (c[i * d + b] ?? 0)
            out[i * d + a] = (c[i * d + a] ?? 0) * s
          }
        return fromStorage(out, [n, d], 'float64') as Tensor<'float64'>
      }),
    },
  }
}

/** The query chain of a fitted covariance: the distance and what lies behind it. */
export function covarianceChain(p: {
  readonly location: readonly number[]
  readonly precision: readonly (readonly number[])[]
}): Chain<MahalanobisAnswers, MahalanobisPredictChannels> {
  return (x, step) => {
    const m = mahalanobisSteps(x, step, p.location, p.precision)
    return { answers: { mahalanobis: m.distance }, channels: m.channels }
  }
}
