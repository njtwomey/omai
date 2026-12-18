/**
 * Relevant component analysis (Bar-Hillel, Hertz, Shental and Weinshall): a linear map learnt from chunklets, groups of
 * rows known to share a class, whose class is not given. The map whitens the covariance of the rows about the mean of
 * their own chunklet, so that Euclidean distance after it counts a direction by how much the chunklets differ along it
 * rather than by how much the data varies there: directions where rows of one chunklet scatter widely (noise that
 * does not change the class) are shrunk. It is the closed-form sibling of the iterative metric learners of
 * {@link neighbourhoodComponentsAnalysis}, a transformer on the same linear-map verbs.
 */

import { OmaiError } from '../base/index.ts'
import { eigh } from '../numerics/linalg/index.ts'
import { dict, real } from '../space/index.ts'
import {
  add,
  cast,
  div,
  flip,
  matmul,
  mean,
  mul,
  oneHot,
  reshape,
  sliceAxis,
  sqrt,
  sub,
  sum,
  type Tensor,
  take,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../tensor/index.ts'
import { type ChannelTable, onceChannel, traceFit, valueTypes } from '../trace/index.ts'
import type { TransformerAnswers } from './bases/observable.ts'
import { type DirectValue, type ObservableDirectEstimator, observableEstimator } from './bases/observable-direct.ts'
import { LINEAR_MAP_PREDICT, type LinearMapPredictChannels } from './channels.ts'
import { requireTargets } from './estimator.ts'
import { type LinearMapVerbs, mapReading } from './metric-learning.ts'
import { fromView, matrixView, targetVector } from './validation.ts'

const WHO = 'relevantComponentAnalysis'

/** The smallest variance, against the largest, that still counts as a direction the chunklets spread along. */
const RANK_TOLERANCE = 1e-10

/** The hyperparameters of {@link relevantComponentAnalysis}. */
export interface RcaHyper {
  /**
   * The output dimension (default the number of features). Fewer keeps the directions along which the chunklets are
   * tightest against the whole of the chunked rows (the metric-learn route: a Fisher discriminant step first).
   */
  readonly nComponents?: number
  /** Added to the variance within chunklets along each direction before it is inverted (default 0). */
  readonly epsilon: number
}

/** The fitted parameters of {@link relevantComponentAnalysis}. */
export type RcaParams = {
  /** The map `[nComponents][nFeatures]`. */
  readonly components: number[][]
  /** The covariance of the rows about the mean of their chunklet `[nFeatures][nFeatures]`. */
  readonly withinCovariance: number[][]
  /** Its eigenvalues, largest first: the variance within chunklets along each principal axis of it. */
  readonly eigenvalues: number[]
  /** How many chunklets (labels of 0 or more) the rows fell in. */
  readonly chunklets: number
  /** How many rows were in a chunklet. */
  readonly points: number
}

/** What a fit of {@link relevantComponentAnalysis} can report. */
export interface RcaFitChannels {
  /** The number of rows in each chunklet `[chunklets]`, in the order of their labels. */
  readonly 'solver/chunkletSizes': Tensor<'int32'>
  /** The covariance of the rows about the mean of their chunklet `[features, features]`. */
  readonly 'solver/withinCovariance': Tensor<'float64'>
  /** Its eigenvalues, largest first `[features]`. */
  readonly 'solver/eigenvalues': Tensor<'float64'>
  /** The map `[components, features]`. */
  readonly 'solver/transform': Tensor<'float64'>
}

const RCA_FIT: ChannelTable<RcaFitChannels> = {
  'solver/chunkletSizes': onceChannel('the number of rows in each chunklet', valueTypes.int32(['chunklets'])),
  'solver/withinCovariance': onceChannel(
    'the covariance of the rows about the mean of their chunklet',
    valueTypes.float64(['features', 'features']),
  ),
  'solver/eigenvalues': onceChannel(
    'the variance within chunklets along each principal axis, largest first',
    valueTypes.float64(['features']),
  ),
  'solver/transform': onceChannel('the linear map', valueTypes.float64(['components', 'features'])),
}

/** A relevant component analysis with typed observables: a query reports what each feature added to each component. */
export type RcaEstimator = ObservableDirectEstimator<
  RcaHyper & Readonly<Record<string, unknown>>,
  DirectValue<RcaParams, LinearMapVerbs>,
  TransformerAnswers,
  RcaFitChannels,
  LinearMapPredictChannels
>

/** Refuse variances that are not positive against the largest one, which would blow the inverse root up. */
function requirePositive(variances: readonly number[], message: (bad: number) => string): void {
  const top = Math.max(...variances.map((v) => Math.abs(v)))
  const bad = variances.filter((v) => !(v > RANK_TOLERANCE * top)).length
  if (bad > 0) throw new OmaiError('value', message(bad))
}

/** The symmetric inverse square root of a symmetric matrix from its eigendecomposition. */
function inverseRoot(values: Value, vectors: Value): Value {
  const n = toFlat(values).length
  return matmul(mul(vectors, reshape(div(1, sqrt(values)), [1, n])), transpose(vectors))
}

/**
 * Relevant component analysis (`metric_learn.RCA`): the covariance of the rows about the mean of their own chunklet,
 * `C`, and the map `C^(-1/2)`, so that after it the within-chunklet covariance is the identity. The labels `y` are
 * the chunklets: rows with the same label of 0 or more are one chunklet, and rows with a label below 0 are in none
 * and take no part (class labels make each class a chunklet). A chunklet of one row adds nothing but its count. With
 * `nComponents` below the number of features, a Fisher step first picks the directions along which the chunklets are
 * tightest against the covariance of all the chunked rows (the smallest generalised eigenvalues of `C` against it),
 * and the map whitens within those. `transform` embeds points in the learnt metric (no centring, as the reference);
 * the fit reports the chunklet sizes, the within-chunklet covariance, its eigenvalues and the map.
 *
 * @param hyper - `nComponents` and `epsilon`.
 * @returns The estimator.
 * @throws OmaiError with code `value` without labels, with sample weights, without a chunklet of two rows, or when the
 * within-chunklet covariance is singular (add an `epsilon` or ask for fewer components).
 * @reference N. Shental, T. Hertz, D. Weinshall and M. Pavel, Adjustment learning and relevant component analysis,
 * ECCV (2002); A. Bar-Hillel, T. Hertz, N. Shental and D. Weinshall, Learning a Mahalanobis metric from equivalence
 * constraints, JMLR 6 (2005).
 * @concept metric-learning
 * @index estimator Metric learning from chunklets: whitens by the within-chunklet covariance.
 * @example
 * ```ts
 * import { relevantComponentAnalysis } from 'omai-engine/learn'
 * // Two chunklets, each spread by 1 along the first feature and by 0.5 along the second.
 * const x = [[0, 0], [2, 0], [0, 1], [2, 1], [10, 5], [12, 5], [10, 6], [12, 6]]
 * const f = relevantComponentAnalysis().fit({ x, y: [0, 0, 0, 0, 1, 1, 1, 1] })
 * f.params.eigenvalues // => [1, 0.25]
 * f.params.chunklets // => 2
 * ```
 */
export function relevantComponentAnalysis(hyper: Partial<RcaHyper> = {}): RcaEstimator {
  const chosen = {
    epsilon: hyper.epsilon ?? 0,
    ...(hyper.nComponents === undefined ? {} : { nComponents: hyper.nComponents }),
  }
  return observableEstimator<
    RcaHyper & Readonly<Record<string, unknown>>,
    RcaParams,
    LinearMapVerbs,
    TransformerAnswers,
    RcaFitChannels,
    LinearMapPredictChannels
  >(
    {
      name: 'relevant-component-analysis',
      kind: 'transformer',
      defaults: chosen,
      channels: { fit: RCA_FIT, predict: LINEAR_MAP_PREDICT },
      hyperSpace: () => dict({ epsilon: real(0, 1, { label: 'added to the variance within chunklets' }) }),
      fit: (data, h, options, report) =>
        traceFit(WHO, options, () => {
          const m = matrixView(data.x, WHO, { minSamples: 2 })
          const labels = targetVector(requireTargets(data, WHO), WHO, m.n)
          if (data.weights !== undefined) throw new OmaiError('value', `${WHO}: sample weights are not used`)
          const d = m.d
          const dim = h.nComponents ?? d
          if (!(Number.isInteger(dim) && dim >= 1 && dim <= d))
            throw new OmaiError('value', `${WHO}: nComponents must be in 1..${d}`)
          if (!(Number.isFinite(h.epsilon) && h.epsilon >= 0))
            throw new OmaiError('value', `${WHO}: epsilon must be 0 or more`)
          // The rows that are in a chunklet, and the index of the chunklet of each.
          const rows: number[] = []
          const codes: number[] = []
          const codeOf = new Map<number, number>()
          labels.forEach((label, i) => {
            if (label < 0) return
            let code = codeOf.get(label)
            if (code === undefined) {
              code = codeOf.size
              codeOf.set(label, code)
            }
            rows.push(i)
            codes.push(code)
          })
          const k = codeOf.size
          const p = rows.length
          const member = oneHot(codes, k)
          const sizes = sum(member, 0)
          if (!(Math.max(...toFlat(sizes)) >= 2))
            throw new OmaiError('value', `${WHO}: needs a chunklet of at least two rows (labels of 0 or more)`)
          const chunked = take(fromView(m), rows, 0)
          const means = div(matmul(transpose(member), chunked), reshape(sizes, [k, 1]))
          const within = div(
            matmul(transpose(sub(chunked, matmul(member, means))), sub(chunked, matmul(member, means))),
            p,
          )
          const spread = eigh(within)
          let components: Value
          if (dim === d) {
            const shifted = add(spread.eigenvalues, h.epsilon)
            requirePositive(
              toFlat(shifted),
              (bad) =>
                WHO +
                ': the within-chunklet covariance has rank ' +
                (d - bad) +
                ' of ' +
                d +
                ': add an epsilon or ask for fewer components',
            )
            components = inverseRoot(shifted, spread.eigenvectors)
          } else {
            const around = sub(chunked, mean(chunked, 0))
            const whole = div(matmul(transpose(around), around), p - 1)
            const total = eigh(whole)
            requirePositive(
              toFlat(total.eigenvalues),
              () =>
                `${WHO}: the covariance of the chunked rows is singular: fewer features or more rows are needed for nComponents`,
            )
            const root = inverseRoot(total.eigenvalues, total.eigenvectors)
            const relative = matmul(matmul(root, within), root)
            const axes = eigh(div(add(relative, transpose(relative)), 2))
            const variances = add(sliceAxis(axes.eigenvalues, 0, 0, dim), h.epsilon)
            requirePositive(
              toFlat(variances),
              (bad) => `${WHO}: the variance within chunklets vanishes along ${bad} of the ${dim} directions kept`,
            )
            const directions = matmul(root, sliceAxis(axes.eigenvectors, 1, 0, dim))
            components = mul(reshape(div(1, sqrt(variances)), [dim, 1]), transpose(directions))
          }
          const eigenvalues = flip(spread.eigenvalues, 0)
          const at = report.at(0)
          at('solver/chunkletSizes', () => cast(sizes, 'int32') as Tensor<'int32'>)
          at('solver/withinCovariance', () => within as Tensor<'float64'>)
          at('solver/eigenvalues', () => eigenvalues as Tensor<'float64'>)
          at('solver/transform', () => components as Tensor<'float64'>)
          return {
            components: toArray(components) as number[][],
            withinCovariance: toArray(within) as number[][],
            eigenvalues: toFlat(eigenvalues),
            chunklets: k,
            points: p,
          }
        }),
      chain: (p) => mapReading(p).chain,
      verbs: (p) => mapReading(p).verbs,
    },
    chosen,
  )
}
