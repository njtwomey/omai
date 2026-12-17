/**
 * Fuzzy c-means (Bezdek 1981): clustering with soft memberships, where every row belongs to each cluster to a degree
 * set by its relative distances and a fuzzifier `m`. The alternating membership and centre updates are one traced
 * algorithm, started from k-means++ centres.
 */

import { maxOf, OmaiError, toRows } from '../base/index.ts'
import { type Chain, type ClassifierAnswers, matrixView, observable } from '../learn/index.ts'
import { dict, real } from '../space/index.ts'
import { fromStorage, type Tensor, type TensorLike, tensor } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  toleranceStop,
} from '../trace/index.ts'
import { clusterCount } from './_support.ts'
import {
  CENTRE_PREDICT,
  type CentrePredictChannels,
  FUZZY_FIT,
  type FuzzyFitChannels,
  type ObservableClusterer,
} from './channels.ts'
import { initialCentres, type Rows, squaredDistancesToCentres } from './kmeans.ts'

/** The state of fuzzy c-means: the centres, the memberships `[n, c]` (flat), the objective and the last centre shift. */
export interface FuzzyState {
  readonly centres: number[][]
  readonly memberships: number[]
  readonly objective: number
  /** The largest distance a centre moved in the last step (a large number before the first). */
  readonly shift: number
}

/**
 * Fuzzy memberships u_ik = 1 / sum_j (d_ik / d_jk)^(2 / (m - 1)), with a point on a centre wholly in it.
 *
 * @param x - Points `[n, d]`.
 * @param centres - Centres `[c, d]`.
 * @param m - The fuzzifier (> 1).
 * @returns Memberships `[n, c]` flat, and the objective sum u^m d^2.
 * @example
 * ```ts
 * import { fuzzyMemberships } from 'omai-engine/cluster'
 * fuzzyMemberships([[0], [1]], [[0], [1]], 2).memberships // => [1, 0, 0, 1]
 * ```
 */
export function fuzzyMemberships(
  x: TensorLike,
  centres: Rows,
  m: number,
): { readonly memberships: number[]; readonly objective: number } {
  return membershipsOf(squaredDistancesToCentres(x, centres), centres.length, m)
}

/** {@link fuzzyMemberships} from the squared distances `[n, c]` flat. */
function membershipsOf(sq: readonly number[], c: number, m: number): { memberships: number[]; objective: number } {
  const n = sq.length / Math.max(c, 1)
  const memberships = new Array<number>(n * c).fill(0)
  let objective = 0
  const power = 1 / (m - 1)
  for (let i = 0; i < n; i++) {
    let zero = -1
    for (let k = 0; k < c; k++) if ((sq[i * c + k] ?? 0) === 0) zero = k
    for (let k = 0; k < c; k++) {
      const dk = sq[i * c + k] ?? 0
      let sum = 0
      if (zero < 0) for (let j = 0; j < c; j++) sum += (dk / (sq[i * c + j] ?? 1)) ** power
      const u = zero >= 0 ? (k === zero ? 1 : 0) : 1 / sum
      memberships[i * c + k] = u
      objective += u ** m * dk
    }
  }
  return { memberships, objective }
}

/** The index of the largest membership of each row of `[n, c]`. */
const hardLabels = (u: readonly number[], c: number): number[] =>
  Array.from({ length: u.length / Math.max(c, 1) }, (_, i) => {
    let best = 0
    for (let k = 1; k < c; k++) if ((u[i * c + k] ?? 0) > (u[i * c + best] ?? 0)) best = k
    return best
  })

/** What {@link fuzzyCMeansAlgorithm} writes. */
export interface FuzzyCMeansChannels {
  readonly objective: RealSteps
  readonly shift: RealSteps
  readonly centres: TensorSteps<'float64'>
  readonly memberships: TensorSteps<'float64'>
}

/**
 * The channels of {@link fuzzyCMeansAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { fuzzyCMeansChannels } from 'omai-engine/cluster'
 * Object.keys(fuzzyCMeansChannels) // => ['objective', 'shift', 'centres', 'memberships']
 * ```
 */
export const fuzzyCMeansChannels: ChannelTable<FuzzyCMeansChannels> = {
  objective: stepChannels.real('sum of u^m d^2', 'lower'),
  shift: stepChannels.real('the largest distance a centre moved (none before the first step)'),
  centres: stepChannels.float64('the cluster centres', 'c', 'd'),
  memberships: stepChannels.float64('the degree of membership of each row in each cluster', 'n', 'c'),
}

/**
 * Fuzzy c-means as a traced {@link Algorithm}: each step updates the centres to the u^m-weighted means and then the
 * memberships, until the centres move less than `tol`. It observes the objective and the shift, the centres and the
 * memberships.
 *
 * @param x - Points `[n, d]`.
 * @param init - Initial centres `[c, d]`.
 * @param m - The fuzzifier (default 2).
 * @param tol - Centre-shift tolerance (default 1e-5).
 * @returns The algorithm.
 * @example
 * ```ts
 * import { fuzzyCMeansAlgorithm } from 'omai-engine/cluster'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const out = runAlgorithm(fuzzyCMeansAlgorithm([[0], [1], [9], [10]], [[0], [10]]), { maxSteps: 100 })
 * out.state.centres.map((c) => Math.round((c[0] ?? 0) / 10)) // => [0, 1]
 * ```
 */
export function fuzzyCMeansAlgorithm(
  x: TensorLike,
  init: Rows,
  m = 2,
  tol = 1e-5,
): Algorithm<FuzzyState, keyof FuzzyCMeansChannels> {
  if (!(m > 1)) throw new OmaiError('value', 'fuzzyCMeansAlgorithm: the fuzzifier must exceed 1')
  const v = matrixView(x, 'fuzzyCMeansAlgorithm')
  const c = init.length
  return {
    name: 'fuzzy-c-means',
    config: { m, tol, c },
    schema: channels({
      metrics: {
        objective: {
          description: fuzzyCMeansChannels.objective.description,
          direction: 'lower',
          quantity: 'objective',
        },
        shift: { description: fuzzyCMeansChannels.shift.description, quantity: 'change' },
      },
      tensors: {
        centres: { role: 'state', description: fuzzyCMeansChannels.centres.description, shape: ['c', 'd'] },
        memberships: {
          role: 'state',
          description: fuzzyCMeansChannels.memberships.description,
          shape: ['n', 'c'],
        },
      },
    }),
    init: () => {
      const centres = init.map((r) => [...r])
      return { centres, ...fuzzyMemberships(x, centres, m), shift: Number.MAX_VALUE }
    },
    step: (s) => {
      const centres = s.centres.map((_, k) => {
        let w = 0
        const mean = new Array<number>(v.d).fill(0)
        for (let i = 0; i < v.n; i++) {
          const wi = (s.memberships[i * c + k] ?? 0) ** m
          w += wi
          for (let q = 0; q < v.d; q++) mean[q] = (mean[q] ?? 0) + wi * (v.data[i * v.d + q] ?? 0)
        }
        return mean.map((t) => t / (w || 1))
      })
      const shift = maxOf(centres.map((cent, k) => Math.hypot(...cent.map((t, q) => t - (s.centres[k]?.[q] ?? 0)))))
      return { centres, ...fuzzyMemberships(x, centres, m), shift }
    },
    done: (s) => divergedIfNotFinite(s.objective) ?? (s.shift < tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('the largest move of a centre was within tolerance', s.shift, tol)
        : undefined,
    observe: (s): ObservationOf<FuzzyCMeansChannels> => ({
      metrics: { objective: s.objective, ...(s.shift === Number.MAX_VALUE ? {} : { shift: s.shift }) },
      tensors: {
        centres: { role: 'state', value: s.centres.flat(), shape: [c, v.d] },
        memberships: { role: 'state', value: s.memberships, shape: [v.n, c] },
      },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as FuzzyState,
  }
}

/** Hyperparameters of {@link fuzzyCMeans}. */
export interface FuzzyCMeansHyper {
  readonly nClusters: number
  /** The fuzzifier (> 1; larger is softer). */
  readonly m: number
  readonly maxIter: number
  readonly tol: number
}

/** The fitted parameters of {@link fuzzyCMeans}. */
export type FuzzyCMeansParams = {
  readonly centres: number[][]
  /** Memberships of the training rows, `[n][c]`. */
  readonly memberships: number[][]
  readonly labels: number[]
  readonly m: number
}

/** The verbs of fitted fuzzy c-means: hard labels and memberships. */
export interface FuzzyVerbs {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba: (x: TensorLike) => Tensor
}

/** One query of a fuzzy c-means model: the distances, then the memberships they give. */
const fuzzyChain =
  (p: FuzzyCMeansParams): Chain<ClassifierAnswers, CentrePredictChannels> =>
  (x, step) => {
    const c = p.centres.length
    const squared = step('squared-distances', () => {
      matrixView(x, 'fuzzyCMeans', { nFeatures: p.centres[0]?.length ?? 0 })
      return squaredDistancesToCentres(x, p.centres)
    })
    const u = step('memberships', () => membershipsOf(squared(), c, p.m).memberships)
    const rows = (): number => u().length / Math.max(c, 1)
    const distances = step(
      'query/distances',
      () => fromStorage(Float64Array.from(squared(), Math.sqrt), [rows(), c], 'float64') as Tensor<'float64'>,
    )
    return {
      answers: {
        predicted: step('predicted', () => tensor(hardLabels(u(), c))),
        proba: step('proba', () => fromStorage(Float64Array.from(u()), [rows(), c], 'float64')),
      },
      channels: { 'query/distances': distances },
    }
  }

/**
 * Fuzzy c-means on the iterative base, from k-means++ centres.
 *
 * @index estimator Fuzzy c-means: soft memberships in each cluster.
 * @example
 * ```ts
 * import { fuzzyCMeans } from 'omai-engine/cluster'
 * fuzzyCMeans.with({ nClusters: 2 }).fit({ x: [[0], [0.5], [10], [10.5]] }).params.labels.length // => 4
 * ```
 */
export const fuzzyCMeans: ObservableClusterer<
  FuzzyCMeansHyper,
  FuzzyState,
  FuzzyCMeansParams,
  FuzzyVerbs,
  FuzzyFitChannels,
  CentrePredictChannels,
  ClassifierAnswers
> = observable<
  FuzzyCMeansHyper,
  FuzzyState,
  FuzzyCMeansParams,
  FuzzyVerbs,
  never,
  ClassifierAnswers,
  FuzzyFitChannels,
  CentrePredictChannels
>({
  name: 'cluster/fuzzy-c-means',
  kind: 'clusterer',
  defaults: { nClusters: 3, m: 2, maxIter: 300, tol: 1e-5 },
  hyperSpace: (h) =>
    dict({
      nClusters: clusterCount(h.nClusters),
      m: real(1.1, 5, { default: h.m, label: 'fuzzifier' }),
    }),
  algorithm: (data, h, key) =>
    fuzzyCMeansAlgorithm(data.x, initialCentres(data.x, h.nClusters, 'k-means++', key), h.m, h.tol),
  maxSteps: (h) => h.maxIter,
  params: (s, _data, h) => {
    const c = s.centres.length
    const n = s.memberships.length / Math.max(c, 1)
    return {
      centres: s.centres,
      memberships: toRows(s.memberships, n, c),
      labels: hardLabels(s.memberships, c),
      m: h.m,
    }
  },
  channels: { fit: FUZZY_FIT, predict: CENTRE_PREDICT },
  chain: fuzzyChain,
  verbs: (_p, _h, chain) => ({
    predict: (x) => chain(x).answers.predicted(),
    predictProba: (x) => chain(x).answers.proba(),
  }),
})
