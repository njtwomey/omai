/**
 * The query chains of the linear estimators: the linear predictor of each query, what each feature contributed to it and
 * the answers, each computed once and only when asked for. The verbs of a fitted model read the same steps as `query`.
 */

import { type Chain, type MatrixView, matrixView, type RegressorAnswers } from '../estimator/index.ts'
import { expandDims, fromStorage, mul, type Tensor, type TensorLike } from '../tensor/index.ts'
import type { Step, Steps } from '../trace/index.ts'
import type { LinearPredictChannels, OutputsPredictChannels, StdPredictChannels } from './channels.ts'
import { rowScores, vectorTensor } from './design.ts'

/** The rows of a matrix view as a tensor `[n, d]`. */
export function rowsTensor(m: MatrixView): Tensor<'float64'> {
  return fromStorage(m.data as Float64Array<ArrayBuffer>, [m.n, m.d], 'float64') as Tensor<'float64'>
}

/** What each feature adds to the score of each row `[n, d]`: the row times the coefficients. */
export function contributionsOf(m: MatrixView, coef: readonly number[]): Tensor<'float64'> {
  return mul(rowsTensor(m), vectorTensor(coef)) as Tensor<'float64'>
}

/** The steps of a model linear in its features: the rows read, the score and the contributions. */
export interface AffineSteps {
  readonly rows: Step<MatrixView>
  readonly score: Step<Tensor<'float64'>>
  readonly contributions: Step<Tensor<'float64'>>
}

/** `label` names the score in the timing of a query (the answer it is, or the channel). */
export function affineSteps(
  x: TensorLike,
  step: Steps,
  coef: readonly number[],
  intercept: number,
  who: string,
  label = 'query/score',
): AffineSteps {
  const rows = step('design', () => matrixView(x, who, { nFeatures: coef.length }))
  return {
    rows,
    score: step(label, () => vectorTensor(rowScores(rows(), coef, intercept)) as Tensor<'float64'>),
    contributions: step('query/contributions', () => contributionsOf(rows(), coef)),
  }
}

/** The chain of a linear regressor: its prediction is the score. */
export function affineChain(
  coef: readonly number[],
  intercept: number,
  who: string,
): Chain<RegressorAnswers, LinearPredictChannels> {
  return (x, step) => {
    const { score, contributions } = affineSteps(x, step, coef, intercept, who, 'predicted')
    return { answers: { predicted: score }, channels: { 'query/score': score, 'query/contributions': contributions } }
  }
}

/** The chain of a linear regressor that also gives the standard deviation of a new target, computed by `std`. */
export function stdChain(
  coef: readonly number[],
  intercept: number,
  who: string,
  std: (rows: MatrixView) => Float64Array,
): Chain<RegressorAnswers, StdPredictChannels> {
  return (x, step) => {
    const { rows, score, contributions } = affineSteps(x, step, coef, intercept, who, 'predicted')
    return {
      answers: { predicted: score },
      channels: {
        'query/score': score,
        'query/contributions': contributions,
        'query/std': step('query/std', () => vectorTensor(std(rows())) as Tensor<'float64'>),
      },
    }
  }
}

/**
 * The chain of a linear model with several outputs, `coef[outputs][features]`. The score is `[queries, outputs]` and the
 * contributions `[queries, features, outputs]`; the prediction is the score, or its one column as `[queries]` when
 * `flat` is set and there is one output. `label` names the score in the timing of a query.
 */
export function outputsChain(
  coef: readonly (readonly number[])[],
  intercept: readonly number[],
  who: string,
  flat = false,
  label?: string,
): Chain<RegressorAnswers, OutputsPredictChannels> {
  const named = label ?? (flat && coef.length === 1 ? 'query/score' : 'predicted')
  const k = coef.length
  const d = coef[0]?.length ?? 0
  const byFeature = new Float64Array(d * k)
  coef.forEach((row, t) => {
    row.forEach((v, j) => {
      byFeature[j * k + t] = v
    })
  })
  const weights = fromStorage(byFeature, [d, k], 'float64')
  return (x, step) => {
    const rows = step('design', () => matrixView(x, who, { nFeatures: d }))
    const score = step(named, () => {
      const m = rows()
      const out = new Float64Array(m.n * k)
      coef.forEach((row, t) => {
        rowScores(m, row, intercept[t] ?? 0).forEach((v, i) => {
          out[i * k + t] = v
        })
      })
      return fromStorage(out, [m.n, k], 'float64') as Tensor<'float64'>
    })
    const predicted =
      flat && k === 1 ? step('predicted', () => vectorTensor(score().data as Float64Array) as Tensor<'float64'>) : score
    return {
      answers: { predicted },
      channels: {
        'query/score': score,
        'query/contributions': step('query/contributions', () => {
          return mul(expandDims(rowsTensor(rows()), 2), weights) as Tensor<'float64'>
        }),
      },
    }
  }
}
