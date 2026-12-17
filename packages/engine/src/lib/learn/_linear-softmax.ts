// The parts shared by the softmax-linear classifiers of learn that are fitted by their own objectives (label
// proportions, the mean map, entropy minimisation): the design with a column of ones and the query chain. Not exported
// from the barrel.

import {
  asTensor,
  fromStorage,
  matmul,
  mul,
  reshape,
  softmax,
  type Tensor,
  type TensorLike,
  toFlat,
} from '../tensor/index.ts'
import type { Chain, ClassifierAnswers } from './bases/observable.ts'
import type { ProportionPredictChannels } from './channels.ts'
import { fromView as fromStorageView, matrixView } from './validation.ts'

/** A softmax-linear model: the weights `[d + 1][k]` row-major, the last row the bias. */
export interface SoftmaxLinear {
  readonly classes: readonly number[]
  readonly weights: readonly number[]
  readonly d: number
}

/** The offset of the largest of the `k` entries from `from`, the first of equals. */
export const argmaxIndex = (a: ArrayLike<number>, from: number, k: number): number => {
  let best = 0
  for (let c = 1; c < k; c++) if ((a[from + c] ?? 0) > (a[from + best] ?? 0)) best = c
  return best
}

/** The rows with a column of ones at the end, for a linear model with an intercept. */
export function augmented(
  x: TensorLike,
  who: string,
  nFeatures?: number,
): { readonly aug: Tensor; readonly n: number; readonly d: number } {
  const m = matrixView(x, who, nFeatures === undefined ? {} : { nFeatures })
  const data = new Float64Array(m.n * (m.d + 1))
  for (let i = 0; i < m.n; i++) {
    data.set(m.data.subarray(i * m.d, (i + 1) * m.d), i * (m.d + 1))
    data[i * (m.d + 1) + m.d] = 1
  }
  return { aug: fromStorage(data, [m.n, m.d + 1], 'float64'), n: m.n, d: m.d }
}

/**
 * A query of a softmax-linear classifier: the linear score of each class, what each feature adds to it, the softmax and
 * the most probable class.
 */
export function softmaxLinearChain(p: SoftmaxLinear, who: string): Chain<ClassifierAnswers, ProportionPredictChannels> {
  const k = p.classes.length
  const w = fromStorage(Float64Array.from(p.weights), [p.d + 1, k], 'float64')
  return (x, step) => {
    const design = step('design', () => augmented(x, who, p.d))
    const scores = step('score', () => matmul(design().aug, w) as Tensor<'float64'>)
    const proba = step('proba', () => asTensor(softmax(scores(), -1)) as Tensor)
    return {
      answers: {
        predicted: step('predicted', () => {
          const pr = toFlat(proba())
          return fromStorage(
            Float64Array.from({ length: pr.length / k }, (_, i) => p.classes[argmaxIndex(pr, i * k, k)] ?? 0),
            [pr.length / k],
            'float64',
          )
        }),
        proba,
      },
      channels: {
        'query/score': step('query/score', () => scores()),
        'query/contributions': step('query/contributions', () => {
          const m = matrixView(x, who, { nFeatures: p.d })
          // The last row of the weights is the bias, which no feature multiplies.
          const slopes = fromStorage(Float64Array.from(p.weights.slice(0, p.d * k)), [p.d, k], 'float64')
          return mul(reshape(fromStorageView(m), [m.n, p.d, 1]), slopes) as Tensor<'float64'>
        }),
      },
    }
  }
}
