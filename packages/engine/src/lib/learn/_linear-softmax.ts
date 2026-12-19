// The parts shared by the softmax-linear classifiers of learn that are fitted by their own objectives (label
// proportions, the mean map, entropy minimisation): the design with a column of ones and the query chain. Not exported
// from the barrel.

import type { Chain, ClassifierAnswers } from '../estimator/bases/observable.ts'
import { fromView, matrixView } from '../estimator/validation.ts'
import {
  argmax,
  asTensor,
  concat,
  matmul,
  mul,
  ones,
  reshape,
  slice,
  softmax,
  type Tensor,
  type TensorLike,
  take,
} from '../tensor/index.ts'
import type { ProportionPredictChannels } from './channels.ts'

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
  return { aug: concat([fromView(m), ones([m.n, 1])], 1) as Tensor, n: m.n, d: m.d }
}

/**
 * A query of a softmax-linear classifier: the linear score of each class, what each feature adds to it, the softmax and
 * the most probable class.
 */
export function softmaxLinearChain(p: SoftmaxLinear, who: string): Chain<ClassifierAnswers, ProportionPredictChannels> {
  const k = p.classes.length
  const w = reshape(asTensor(p.weights), [p.d + 1, k])
  const classes = asTensor(p.classes, 'float64')
  // The last row of the weights is the bias, which no feature multiplies.
  const slopes = slice(w, [0, 0], [p.d, k])
  return (x, step) => {
    const design = step('design', () => augmented(x, who, p.d))
    const scores = step('score', () => matmul(design().aug, w) as Tensor<'float64'>)
    const proba = step('proba', () => asTensor(softmax(scores(), -1)) as Tensor)
    return {
      answers: {
        predicted: step('predicted', () => take(classes, argmax(proba(), 1)) as Tensor<'float64'>),
        proba,
      },
      channels: {
        'query/score': step('query/score', () => scores()),
        'query/contributions': step('query/contributions', () => {
          const m = matrixView(x, who, { nFeatures: p.d })
          return mul(reshape(fromView(m), [m.n, p.d, 1]), slopes) as Tensor<'float64'>
        }),
      },
    }
  }
}
