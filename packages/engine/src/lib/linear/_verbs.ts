/**
 * The verbs of a fitted regression that is a plain affine map (`x . coef + intercept`): prediction, the feature count,
 * the absolute coefficients as importances and the default R-squared score. The robust, expectile, censored and
 * generalised least-squares estimators of this folder share it. Prediction reads the model's query chain.
 */

import { type LearnData, withDefaultScore } from '../estimator/index.ts'
import type { Tensor, TensorLike } from '../tensor/index.ts'

/** What a fitted affine regressor offers. */
export interface AffineVerbs {
  readonly nFeaturesIn: number
  readonly predict: (x: TensorLike) => Tensor
  readonly featureImportances: number[]
  readonly score: (data: LearnData) => number
}

/**
 * The verbs of an affine regression.
 *
 * @param coef - The slopes.
 * @param chain - The model's query chain, which its prediction reads.
 * @returns The verbs.
 */
export function affineVerbs(
  coef: readonly number[],
  chain: (x: TensorLike) => { readonly answers: { readonly predicted: () => Tensor } },
): AffineVerbs {
  const base = {
    nFeaturesIn: coef.length,
    predict: (x: TensorLike): Tensor => chain(x).answers.predicted(),
    featureImportances: coef.map(Math.abs),
  }
  return { ...base, score: withDefaultScore('regressor', base).score ?? ((): number => Number.NaN) }
}
