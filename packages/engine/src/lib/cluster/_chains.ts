/**
 * The query chains the clusterers share: a label from the nearest centre, and a label from the nearest reference point
 * within a radius. Each step of a chain is computed once and only when asked for; the verbs of a fitted model read the
 * same steps as `query`.
 */

import { type DistanceAlias, type DistanceName, pairwiseDistances } from '../distances/index.ts'
import { type Chain, type ClustererAnswers, labelTensor, matrixView, type PredictChain } from '../estimator/index.ts'
import {
  asTensor,
  cast,
  concat,
  fromStorage,
  less,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  where,
  zeros,
} from '../tensor/index.ts'
import type { Step, Steps } from '../trace/index.ts'
import { rowsTensor, smallestOfRows, squaredRows } from './_support.ts'
import type { CentrePredictChannels, NearestPredictChannels } from './channels.ts'
import type { Rows } from './kmeans.ts'

/** The verbs of a clusterer that only predicts. */
export function predictVerbs<Q>(chain: (x: TensorLike) => PredictChain<ClustererAnswers, Q>): {
  readonly predict: (x: TensorLike) => Tensor
} {
  return { predict: (x) => chain(x).answers.predicted() }
}

/** The steps of a label taken from the nearest centre. */
export interface CentreSteps {
  /** The Euclidean distance to every centre `[queries, clusters]`. */
  readonly distances: Step<Tensor<'float64'>>
  /** The nearest centre of each query, as `predict` returns it. */
  readonly predicted: Step<Tensor>
}

/** `label` names the distances in the timing of a query (the answer they are, or the channel). */
export function centreSteps(x: TensorLike, step: Steps, centres: Rows, label = 'query/distances'): CentreSteps {
  const k = centres.length
  const squared = step('squared-distances', () => squaredRows(x, centres))
  const rows = (): number => squared().length / Math.max(k, 1)
  return {
    distances: step(
      label,
      () => fromStorage(Float64Array.from(squared(), Math.sqrt), [rows(), k], 'float64') as Tensor<'float64'>,
    ),
    predicted: step('predicted', () => tensor(smallestOfRows(squared(), rows(), k))),
  }
}

/** The chain of a clusterer that labels a row with its nearest centre. */
export function centreChain(centres: Rows): Chain<ClustererAnswers, CentrePredictChannels> {
  return (x, step) => {
    const { distances, predicted } = centreSteps(x, step, centres)
    return { answers: { predicted }, channels: { 'query/distances': distances } }
  }
}

/**
 * The chain of a clusterer defined by labelled points: a new row takes the label of the nearest of the points within
 * `radius` (-1 when none is). Of points at the same distance the last one wins.
 */
export function nearestChain(
  points: Rows,
  labels: readonly number[],
  radius: number,
  metric: DistanceName | DistanceAlias,
  d: number,
): Chain<ClustererAnswers, NearestPredictChannels> {
  const p = points.length
  return (x, step) => {
    const rows = step('design', () => matrixView(x, 'predict', p === 0 ? {} : { nFeatures: d }))
    const distances = step('query/distances', () => {
      const m = rows()
      if (p === 0) return zeros([m.n, 0]) as Tensor<'float64'>
      return pairwiseDistances(rowsTensor(m), points as number[][], metric) as Tensor<'float64'>
    })
    const nearest = step('query/nearest', () => {
      const n = rows().n
      const dist = p === 0 ? [] : toFlat(distances())
      const out = new Int32Array(n).fill(-1)
      for (let i = 0; i < n; i++) {
        let best = radius
        for (let j = 0; j < p; j++) {
          const v = dist[i * p + j] ?? 0
          if (v <= best) {
            best = v
            out[i] = j
          }
        }
      }
      return fromStorage(out, [n], 'int32') as Tensor<'int32'>
    })
    const predicted = step('predicted', () => {
      // The label of the nearest point, or -1 where none is near enough (gathered from the labels with a -1 at the end).
      const at = asTensor(nearest())
      const known = labelTensor(concat([asTensor([...labels]), tensor([-1])]))
      return take(known, cast(where(less(at, 0), labels.length, at), 'int32')) as Tensor
    })
    return { answers: { predicted }, channels: { 'query/distances': distances, 'query/nearest': nearest } }
  }
}
