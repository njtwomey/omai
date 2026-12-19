/**
 * The plain multilayer perceptron the small classifiers and encoders of `networks` start from: given widths, ReLU or
 * tanh between the layers, and an optional key for the initial weights.
 */

import { mlp, ReLU, Tanh } from '../nn/index.ts'
import type { Key } from '../random/index.ts'

const activations = { relu: ReLU, tanh: Tanh }

/** A multilayer perceptron of the given widths with ReLU or tanh between its layers. */
export const networkOf = (
  widths: readonly number[],
  activation: 'relu' | 'tanh',
  key?: Key,
): ReturnType<typeof mlp> => {
  const Activation = activations[activation]
  return mlp(widths, { activation: () => new Activation(), ...(key === undefined ? {} : { key }) })
}
