// Private: what the queries of the outlier detectors share: the answers that follow from the scores, a tensor of values
// per query, and the verbs that read the answers.

import { fromStorage, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { type Step, type Steps, steps } from '../trace/index.ts'
import { type OutlierVerbs, outlierVerbs } from './combine.ts'

/** The answers of an outlier detector as steps over its scores. */
export interface OutlierSteps {
  readonly predicted: Step<Tensor>
  readonly scores: Step<Tensor>
}

export function outlierAnswers(step: Steps, scores: () => readonly number[], threshold: number): OutlierSteps {
  return {
    predicted: step('predicted', () => {
      const s = scores()
      return fromStorage(
        Int32Array.from(s, (v) => (v > threshold ? -1 : 1)),
        [s.length],
        'int32',
      )
    }),
    scores: step('scores', () => vector(scores())),
  }
}

export const vector = (values: ArrayLike<number>): Tensor<'float64'> =>
  fromStorage(Float64Array.from(values), [values.length], 'float64') as Tensor<'float64'>

export const matrix = (values: ArrayLike<number>, rows: number, columns: number): Tensor<'float64'> =>
  fromStorage(Float64Array.from(values), [rows, columns], 'float64') as Tensor<'float64'>

/** The untimed, unobserved answers of a chain, as the plain verbs read them. */
export function plain<A, Q>(
  chain: (x: TensorLike, step: Steps) => { answers: A; channels: Q },
): (x: TensorLike) => { answers: A; channels: Q } {
  return (x) => chain(x, steps())
}

/** The standard outlier verbs over the scores a query answers. */
export function chainVerbs(
  query: (x: TensorLike) => { readonly answers: { readonly scores: () => Tensor } },
  threshold: number,
  d: number,
): OutlierVerbs {
  return outlierVerbs((x) => Array.from(toFlat(query(x).answers.scores())), threshold, d)
}
