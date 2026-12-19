/**
 * The query chains the decompositions share: rows projected on a set of directions, with what each feature added, and
 * sparse codes with what they rebuild. Each step of a chain is computed once and only when asked for; the verbs of a
 * fitted model read the same steps as `query`.
 */

import { type Chain, type MatrixView, matrixView, type TransformerAnswers } from '../estimator/index.ts'
import { div, expandDims, fromStorage, mul, swapaxes, type Tensor, type TensorLike, tensor } from '../tensor/index.ts'
import type { Step, Steps } from '../trace/index.ts'
import { centred, mm, projectCentred } from './_linear.ts'
import type {
  CodingPredictChannels,
  ContributionPredictChannels,
  NmfPredictChannels,
  ProjectionPredictChannels,
} from './channels.ts'

/** The rows of a matrix view as a tensor `[n, d]`. */
export function rowsTensor(m: MatrixView): Tensor<'float64'> {
  return fromStorage(m.data as Float64Array<ArrayBuffer>, [m.n, m.d], 'float64') as Tensor<'float64'>
}

/** Row arrays of width `d` as a tensor `[n, d]`, `[0, d]` when there is none. */
export function matrixTensor(rows: readonly (readonly number[])[], d: number): Tensor<'float64'> {
  return fromStorage(Float64Array.from(rows.flat()), [rows.length, d], 'float64') as Tensor<'float64'>
}

/**
 * What each feature adds to each score `[n, d, k]`: the rows `[n, d]` times the weights `[k, d]`, over the scale of each
 * score when it has one.
 */
export function contributionsOf(
  inputs: TensorLike,
  weights: readonly (readonly number[])[],
  d: number,
  scale?: readonly number[],
): Tensor<'float64'> {
  const terms = mul(expandDims(inputs, 2), swapaxes(matrixTensor(weights, d), 0, 1))
  return (scale === undefined ? terms : div(terms, tensor([...scale]))) as Tensor<'float64'>
}

/** The steps of rows projected on a set of directions. */
export interface ProjectionSteps {
  /** The rows less the mean (the rows themselves without one). */
  readonly centred: Step<Tensor<'float64'>>
  /** The scores `[n, k]`. */
  readonly transformed: Step<Tensor>
  /** What each feature added to each score `[n, d, k]`. */
  readonly contributions: Step<Tensor<'float64'>>
}

/** What the scores of a projection are: the directions `[k, d]`, the mean taken off first and the scale divided by. */
export interface Projection {
  readonly weights: readonly (readonly number[])[]
  readonly d: number
  readonly mean?: readonly number[]
  readonly scale?: readonly number[]
}

/** The steps of a projection; `label` names the step of the scores, for a model that goes on from them. */
export function projectionSteps(x: TensorLike, step: Steps, p: Projection, label = 'transformed'): ProjectionSteps {
  const { weights, d, mean, scale } = p
  const read = step('design', () => matrixView(x, 'transform', { nFeatures: d }))
  const inputs = step('query/centred', () => {
    const m = read()
    return mean === undefined
      ? rowsTensor(m)
      : (fromStorage(centred(m, mean), [m.n, d], 'float64') as Tensor<'float64'>)
  })
  return {
    centred: inputs,
    transformed: step(label, () =>
      projectCentred(inputs().data as Float64Array, inputs().shape[0] as number, d, weights, scale),
    ),
    contributions: step('query/contributions', () => contributionsOf(inputs(), weights, d, scale)),
  }
}

/** The chain of a projection of centred rows. */
export function projectionChain(p: Projection): Chain<TransformerAnswers, ProjectionPredictChannels> {
  return (x, step) => {
    const { centred: inputs, transformed, contributions } = projectionSteps(x, step, p)
    return {
      answers: { transformed },
      channels: { 'query/centred': inputs, 'query/contributions': contributions },
    }
  }
}

/** The chain of a linear map of the rows as they are. */
export function linearMapChain(p: Projection): Chain<TransformerAnswers, ContributionPredictChannels> {
  return (x, step) => {
    const { transformed, contributions } = projectionSteps(x, step, p)
    return { answers: { transformed }, channels: { 'query/contributions': contributions } }
  }
}

/**
 * The chain of a factorisation whose scores come from an iterative solve: the weights `[n, k]`, what they rebuild from
 * the components `[k, d]` and how many updates the solve took.
 */
export function solveChain(
  solve: (x: TensorLike) => { readonly weights: number[][]; readonly iterations: number },
  components: number[][],
): Chain<TransformerAnswers, NmfPredictChannels> {
  const k = components.length
  const d = components[0]?.length ?? 0
  return (x, step) => {
    const solved = step('solve', () => solve(x))
    return {
      answers: { transformed: step('transformed', () => matrixTensor(solved().weights, k)) },
      channels: {
        'query/reconstruction': step('query/reconstruction', () => matrixTensor(mm(solved().weights, components), d)),
        'query/iterations': step('query/iterations', () => solved().iterations),
      },
    }
  }
}

/** The parts of a sparse coder: the signed codes, what `transform` makes of them and what they rebuild. */
export interface Coding {
  code(x: TensorLike): Tensor
  transformed(codes: Tensor): Tensor
  reconstruct(codes: Tensor): Tensor
}

/** The chain of a sparse coder. */
export function codingChain(parts: Coding): Chain<TransformerAnswers, CodingPredictChannels> {
  return (x, step) => {
    const codes = step('query/codes', () => parts.code(x) as Tensor<'float64'>)
    return {
      answers: { transformed: step('transformed', () => parts.transformed(codes())) },
      channels: {
        'query/codes': codes,
        'query/reconstruction': step('query/reconstruction', () => parts.reconstruct(codes()) as Tensor<'float64'>),
      },
    }
  }
}
