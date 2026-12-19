/**
 * A random forest as a surrogate for Bayesian optimisation (SMAC, Hutter, Hoos and Leyton-Brown 2011): many regression
 * trees fitted to what has been evaluated, their average the prediction and their disagreement, with the spread inside
 * the leaves, the uncertainty. It copes with options, conditional jumps and many columns, where a Gaussian process does
 * poorly, and gives no gradient: its predictions are constant between splits.
 */

import { OmaiError } from '../base/index.ts'
import { randomForestRegressor } from '../ensembles/index.ts'
import type { Key } from '../random/index.ts'
import {
  add,
  asTensor,
  maximum,
  mean,
  sqrt,
  stack,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  toMatrix,
  toVector,
  variance,
} from '../tensor/index.ts'
import { applyTree, type FittedTree, treeOutputs } from '../trees/index.ts'

/** Options of {@link fitForestSurrogate}. */
export interface ForestSurrogateOptions {
  /** The number of trees (default 30). */
  readonly trees?: number
  /** The fewest points in a leaf (default 1). */
  readonly minSamplesLeaf?: number
  /** Draw a bootstrap sample for each tree (default false). */
  readonly bootstrap?: boolean
  /**
   * `'random'` (default) draws one threshold for each column at every split, so the trees differ and their average
   * varies gradually between the points; `'best'` takes the best threshold, and then only a bootstrap tells the trees
   * apart.
   */
  readonly splitter?: 'best' | 'random'
  /** The columns that are options. */
  readonly categorical?: readonly number[]
}

/** A fitted forest surrogate. */
export interface ForestSurrogate {
  readonly trees: readonly FittedTree[]
  /** The mean and standard deviation at new rows `[m, d]`. */
  readonly predict: (x: TensorLike) => { readonly mean: number[]; readonly std: number[] }
}

/**
 * What every tree of a forest says at every row.
 *
 * @param trees - Regression trees.
 * @param x - Rows `[m, d]`.
 * @returns The predictions, `[trees, m]`.
 * @throws OmaiError `value` with no trees.
 * @concept bayesian-optimisation
 * @example
 * ```ts
 * import { fitForestSurrogate, treePredictions } from 'omai-engine/tune'
 * import { key } from 'omai-engine/random'
 * const forest = fitForestSurrogate([[0], [1]], [2, 4], key(0), { trees: 3 })
 * treePredictions(forest.trees, [[0], [1], [1]]).shape // => [3, 3]
 * ```
 */
export function treePredictions(trees: readonly FittedTree[], x: TensorLike): Tensor {
  if (trees.length === 0) throw new OmaiError('value', 'treePredictions: there are no trees')
  return stack(
    trees.map((t) => treeOutputs(t, x)),
    0,
  ) as Tensor
}

/**
 * Fit a forest surrogate to observations. The prediction is the average of the trees; its variance is that of the
 * trees' predictions plus the average variance of the values in the leaves reached (the law of total variance, as
 * SMAC and scikit-optimize compute it), and at least a millionth of the spread of the observations, so that an
 * acquisition never divides by zero.
 *
 * @param x - Rows of observed points.
 * @param y - Their values.
 * @param key - The key of the trees.
 * @param options - Trees, leaf size, bootstrap and splitter.
 * @returns The surrogate.
 * @throws OmaiError `shape` when x and y differ in length or x is empty.
 * @concept bayesian-optimisation
 * @reference Hutter, Hoos and Leyton-Brown (2011), Sequential model-based optimization for general algorithm
 *   configuration.
 * @index function Random-forest surrogate with a mean and spread, for Bayesian optimisation.
 * @example
 * ```ts
 * import { fitForestSurrogate } from 'omai-engine/tune'
 * import { key } from 'omai-engine/random'
 * const forest = fitForestSurrogate([[0], [0.5], [1]], [1, 1, 5], key(0))
 * const { mean, std } = forest.predict([[0], [1]])
 * mean // => [1, 5]
 * (std[0] ?? 1) < 0.01 // => true
 * ```
 */
export function fitForestSurrogate(
  x: TensorLike,
  y: TensorLike,
  key: Key,
  options: ForestSurrogateOptions = {},
): ForestSurrogate {
  const yFlat = toVector(y, 'fitForestSurrogate')
  const xRows = toMatrix(x, 'fitForestSurrogate')
  if (xRows.length === 0 || yFlat.length !== xRows.length)
    throw new OmaiError('shape', 'fitForestSurrogate: need rows with one value each')
  const forest = randomForestRegressor({
    nEstimators: options.trees ?? 30,
    minSamplesLeaf: options.minSamplesLeaf ?? 1,
    bootstrap: options.bootstrap ?? false,
    splitter: options.splitter ?? 'random',
    ...(options.categorical === undefined ? {} : { categorical: options.categorical }),
  }).fit({ x: xRows as number[][], y: yFlat as number[] }, { key })
  const trees = forest.params.trees
  const spread = toFlat(variance(asTensor(yFlat as number[])))[0] ?? 0
  const floor = 1e-12 * (spread > 0 ? spread : 1)
  return {
    trees,
    predict: (points) => {
      const each = treePredictions(trees, points)
      const inLeaves = stack(
        trees.map((t) => take(asTensor(t.impurity), applyTree(t, points), 0)),
        0,
      )
      const total = add(variance(each, 0), mean(inLeaves, 0))
      return { mean: toFlat(mean(each, 0)), std: toFlat(sqrt(maximum(total, floor))) }
    },
  }
}
