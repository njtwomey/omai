/**
 * The Gaussian mixture model fitted by expectation-maximisation (as in scikit-learn's `GaussianMixture`): each step
 * computes every row's responsibilities under the components (E), then re-estimates weights, means and full, tied,
 * diagonal or spherical covariances (M), from a k-means start. The state keeps no past (the tape records it); `observe`
 * exposes the log likelihood, how far it moved, and the responsibilities, means and weights.
 */

import { maxOf, OmaiError } from '../base/index.ts'
import { initialCentres, lloydAlgorithm } from '../cluster/index.ts'
import { multivariateNormal } from '../dists/index.ts'
import { type MatrixView, matrixView } from '../learn/index.ts'
import { type Key, uniform } from '../random/index.ts'
import {
  add,
  asTensor,
  broadcastTo,
  div,
  equal,
  eye,
  fromStorage,
  log,
  matmul,
  mul,
  reshape,
  sqrt,
  stack,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  take,
  toArray,
  toFlat,
  unstack,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'

/** How component covariances are shared and shaped (sklearn's `covariance_type`). */
export type CovarianceType = 'full' | 'tied' | 'diag' | 'spherical'

/** A Gaussian mixture's parameters: weights, means and covariance matrices (full, whatever the type). */
export interface MixtureParameters {
  readonly weights: number[]
  readonly means: number[][]
  /** covariances[k]: component k's covariance `[d, d]` (shared for tied, diagonal for diag and spherical). */
  readonly covariances: number[][][]
}

/**
 * Per-row, per-component log joint densities log w_k + log N(x_i | mu_k, Sigma_k), `[n][k]`, through the
 * multivariate normal of `dists`.
 *
 * @param x - Points `[n, d]`.
 * @param weights - Mixing weights `[k]`.
 * @param means - Component means `[k, d]`.
 * @param covariances - Component covariances `[k, d, d]`.
 * @returns The log joint densities.
 * @example
 * ```ts
 * import { componentLogDensities } from 'omai-engine/mixture'
 * componentLogDensities([[0]], [1], [[0]], [[[1]]])[0][0].toFixed(4) // => '-0.9189'
 * ```
 */
export function componentLogDensities(
  x: TensorLike,
  weights: TensorLike,
  means: TensorLike,
  covariances: TensorLike,
): number[][] {
  const spreads = unstack(covariances, 0)
  const columns = unstack(means, 0).map((mean, k) =>
    multivariateNormal(mean as Tensor, { covariance: spreads[k] as Tensor }).logProb(x),
  )
  return toArray(add(stack(columns, 1), log(weights))) as number[][]
}

/**
 * Normalise log joint densities into responsibilities and the per-row log normalisers (each row's log density).
 *
 * @param logJoint - Log joint densities `[n][k]`, as from {@link componentLogDensities}.
 * @returns Responsibilities `[n][k]` and the log density of each row.
 * @example
 * ```ts
 * import { normaliseLogDensities } from 'omai-engine/mixture'
 * normaliseLogDensities([[0, 0]]).resp // => [[0.5, 0.5]]
 * ```
 */
export function normaliseLogDensities(logJoint: readonly (readonly number[])[]): {
  readonly resp: number[][]
  readonly logNorm: number[]
} {
  const logNorm = logJoint.map((row) => {
    const m = maxOf(row)
    return m + Math.log(row.reduce((a, v) => a + Math.exp(v - m), 0))
  })
  return { resp: logJoint.map((row, i) => row.map((v) => Math.exp(v - (logNorm[i] ?? 0)))), logNorm }
}

/**
 * The responsibilities and log density of rows under a mixture.
 *
 * @param x - Points `[m, d]`.
 * @param params - Weights, means and covariances.
 * @returns Responsibilities `[m][k]` and the log density of each row.
 * @example
 * ```ts
 * import { mixturePosterior } from 'omai-engine/mixture'
 * const p = { weights: [0.5, 0.5], means: [[0], [10]], covariances: [[[1]], [[1]]] }
 * mixturePosterior([[0.1]], p).resp[0][0].toFixed(3) // => '1.000'
 * ```
 */
export function mixturePosterior(
  x: TensorLike,
  params: MixtureParameters,
): { readonly resp: number[][]; readonly logNorm: number[] } {
  return normaliseLogDensities(componentLogDensities(x, params.weights, params.means, params.covariances))
}

/**
 * The most responsible component of each row.
 *
 * @param resp - Responsibilities `[n][k]`.
 * @returns The component index per row.
 * @example
 * ```ts
 * import { componentLabels } from 'omai-engine/mixture'
 * componentLabels([[0.2, 0.8], [0.9, 0.1]]) // => [1, 0]
 * ```
 */
export function componentLabels(resp: readonly (readonly number[])[]): number[] {
  return resp.map((r) => r.indexOf(maxOf(r)))
}

/**
 * The M-step of a Gaussian mixture (sklearn's `_estimate_gaussian_parameters`): weights, means and covariances of the
 * given type from responsibilities, with `reg` added to every diagonal.
 *
 * @param m - Points.
 * @param resp - Responsibilities `[n, k]`.
 * @param type - The covariance type.
 * @param reg - Diagonal regularisation.
 * @returns Weights, means and full covariance matrices.
 */
export function gaussianMStep(m: MatrixView, resp: TensorLike, type: CovarianceType, reg: number): MixtureParameters {
  const { n, d } = m
  const x = fromStorage(m.data as Float64Array<ArrayBuffer>, [n, d], 'float64')
  const r = asTensor(resp, 'float64') as Tensor
  const k = r.shape[1] ?? 0
  const nk = add(sum(r, 0), 10 * Number.EPSILON)
  const means = div(matmul(swapaxes(r, 0, 1), x), reshape(nk, [k, 1]))
  // The weighted scatter of each component about its mean [k, d, d], each a matrix times its own transpose.
  const roots = sqrt(r)
  const scatter = stack(
    unstack(means, 0).map((mean, j) => {
      const weighted = mul(sub(x, mean), take(roots, [j], 1))
      return matmul(swapaxes(weighted, 0, 1), weighted)
    }),
  )
  const identity = eye(d)
  const ridge = mul(identity, reg)
  let covariances: Value
  if (type === 'tied') covariances = broadcastTo(add(div(sum(scatter, 0), sum(nk)), ridge), [k, d, d])
  else {
    covariances = add(div(scatter, reshape(nk, [k, 1, 1])), ridge)
    if (type !== 'full') {
      const diagonals = where(equal(identity, 1), covariances, 0)
      covariances = type === 'diag' ? diagonals : mul(identity, reshape(div(sum(diagonals, [1, 2]), d), [k, 1, 1]))
    }
  }
  return {
    weights: toFlat(div(nk, n)),
    means: toArray(means) as number[][],
    covariances: toArray(covariances) as number[][][],
  }
}

/**
 * The state of EM for a Gaussian mixture: the parameters, the mean log likelihood of the step before them and how far
 * it moved, and the responsibilities that gave them. Before the first step the likelihood is `-Number.MAX_VALUE` and
 * the change `Number.MAX_VALUE` (finite, so the state is plain JSON).
 */
export interface GaussianEmState extends MixtureParameters {
  readonly logLikelihood: number
  readonly change: number
  readonly resp: number[][]
}

/** What {@link gaussianEmAlgorithm} writes. */
export interface GaussianEmChannels {
  readonly logLikelihood: RealSteps
  readonly change: RealSteps
  readonly responsibilities: TensorSteps<'float64'>
  readonly means: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
  readonly covariances: TensorSteps<'float64'>
}

/**
 * The channels of {@link gaussianEmAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { gaussianEmChannels } from 'omai-engine/mixture'
 * Object.keys(gaussianEmChannels).length // => 6
 * ```
 */
export const gaussianEmChannels: ChannelTable<GaussianEmChannels> = {
  logLikelihood: stepChannels.real('mean log likelihood per row under the parameters before this step', 'higher'),
  change: stepChannels.real('how much the mean log likelihood moved this step', 'lower'),
  responsibilities: stepChannels.float64('the posterior of each component for each row', 'n', 'k'),
  means: stepChannels.float64('the component means', 'k', 'd'),
  weights: stepChannels.float64('the mixing weights', 'k'),
  covariances: stepChannels.float64('the component covariances, row-major', 'k', 'd', 'd'),
}

const emSchema = channels({
  metrics: {
    logLikelihood: {
      description: gaussianEmChannels.logLikelihood.description,
      direction: 'higher',
      quantity: 'objective',
    },
    change: { description: gaussianEmChannels.change.description, direction: 'lower', quantity: 'change' },
  },
  tensors: {
    responsibilities: {
      role: 'state',
      description: gaussianEmChannels.responsibilities.description,
      shape: ['n', 'k'],
    },
    means: { role: 'param', description: gaussianEmChannels.means.description, shape: ['k', 'd'] },
    weights: { role: 'param', description: gaussianEmChannels.weights.description, shape: ['k'] },
    covariances: { role: 'param', description: gaussianEmChannels.covariances.description, shape: ['k', 'd', 'd'] },
  },
})

/**
 * EM for a Gaussian mixture as a traced algorithm (sklearn's loop): each step computes responsibilities and the mean
 * log likelihood under the current parameters (E), then re-estimates the parameters (M). Converged when the mean log
 * likelihood changes by less than tol. The state keeps no past: the tape records the log likelihood, change,
 * responsibilities, means and weights.
 *
 * @param x - Points `[n, d]`.
 * @param start - Initial weights, means and covariances.
 * @param options - Covariance type, regularisation (1e-6) and tolerance (1e-3).
 * @returns The algorithm.
 * @index algorithm Gaussian mixture by EM, stepwise; no estimator wraps it.
 * @example
 * ```ts
 * import { gaussianEmAlgorithm } from 'omai-engine/mixture'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [0.2], [10], [10.2]]
 * const start = { weights: [0.5, 0.5], means: [[0], [10]], covariances: [[[1]], [[1]]] }
 * runAlgorithm(gaussianEmAlgorithm(x, start), { maxSteps: 20 }).state.means[1][0].toFixed(1) // => '10.1'
 * ```
 */
export function gaussianEmAlgorithm(
  x: TensorLike,
  start: MixtureParameters,
  options: { readonly covarianceType?: CovarianceType; readonly regCovar?: number; readonly tol?: number } = {},
): Algorithm<GaussianEmState, keyof GaussianEmChannels> {
  const m = matrixView(x, 'gaussianEm')
  const type = options.covarianceType ?? 'full'
  const reg = options.regCovar ?? 1e-6
  const tol = options.tol ?? 1e-3
  const k = start.weights.length
  return {
    name: 'gaussian-mixture-em',
    schema: emSchema,
    config: { covarianceType: type, regCovar: reg, tol, k },
    init: () => ({
      ...start,
      logLikelihood: -Number.MAX_VALUE,
      change: Number.MAX_VALUE,
      resp: mixturePosterior(x, start).resp,
    }),
    step: (s) => {
      const { resp, logNorm } = mixturePosterior(x, s)
      const ll = logNorm.reduce((a, v) => a + v, 0) / m.n
      const next = gaussianMStep(m, resp, type, reg)
      return {
        ...next,
        logLikelihood: ll,
        change: s.logLikelihood === -Number.MAX_VALUE ? Number.MAX_VALUE : Math.abs(ll - s.logLikelihood),
        resp,
      }
    },
    done: (s) => divergedIfNotFinite(s.logLikelihood) ?? (s.change < tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'diverged'
        ? 'the log likelihood is not finite'
        : `the mean log likelihood moved ${s.change}, below tol ${tol}`,
    observe: (s): ObservationOf<GaussianEmChannels> => ({
      metrics:
        s.logLikelihood === -Number.MAX_VALUE
          ? {}
          : { logLikelihood: s.logLikelihood, ...(s.change === Number.MAX_VALUE ? {} : { change: s.change }) },
      tensors: {
        responsibilities: { role: 'state', value: s.resp.flat(), shape: [m.n, k] },
        means: { role: 'param', value: s.means.flat(), shape: [k, m.d] },
        weights: { role: 'param', value: s.weights, shape: [k] },
        covariances: { role: 'param', value: s.covariances.flat(2), shape: [k, m.d, m.d] },
      },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as GaussianEmState,
  }
}

/** The initial parameters of EM: from k-means (default), random responsibilities, or given parameters. */
export type MixtureInit =
  | 'kmeans'
  | 'random'
  | {
      readonly weights: readonly number[]
      readonly means: readonly (readonly number[])[]
      readonly covariances: readonly (readonly (readonly number[])[])[]
    }

/** What {@link initialMixture} reads: components, covariance type, regularisation and the initialisation. */
export interface MixtureInitOptions {
  /** Components (default 2). */
  readonly nComponents?: number
  readonly covarianceType?: CovarianceType
  /** Added to every covariance diagonal (default 1e-6). */
  readonly regCovar?: number
  readonly init?: MixtureInit
}

/**
 * Initial responsibilities for a mixture: one-hot labels of a converged k-means (k-means++ start, scikit-learn's
 * default), or uniform random weights normalised over the components.
 *
 * @param x - Points `[n, d]`.
 * @param k - The number of components (at most the number of points).
 * @param init - `kmeans` or `random`.
 * @param key - Randomness.
 * @returns Responsibilities `[n][k]`, each row summing to one.
 * @throws OmaiError with code `value` unless `k` is an integer in `1..n`.
 * @example
 * ```ts
 * import { initialResponsibilities } from 'omai-engine/mixture'
 * import { key } from 'omai-engine/random'
 * initialResponsibilities([[0], [0.1], [9], [9.1]], 2, 'kmeans', key(0)).map((r) => r[0] + r[1]) // => [1, 1, 1, 1]
 * ```
 */
export function initialResponsibilities(x: TensorLike, k: number, init: 'kmeans' | 'random', key: Key): number[][] {
  const m = matrixView(x, 'gaussianMixture')
  if (!(Number.isInteger(k) && k >= 1 && k <= m.n))
    throw new OmaiError('value', `gaussianMixture: nComponents must be in 1..${m.n}`)
  if (init === 'kmeans') {
    const lloyd = lloydAlgorithm(x, initialCentres(x, k, 'k-means++', key))
    const labels = runAlgorithm(lloyd, { maxSteps: 300 }).state.labels
    return labels.map((l) => Array.from({ length: k }, (_, j) => (j === l ? 1 : 0)))
  }
  const r = toFlat(uniform(key, [m.n, k]))
  return Array.from({ length: m.n }, (_, i) => {
    const row = r.slice(i * k, (i + 1) * k)
    const s = row.reduce((a, v) => a + v, 0)
    return row.map((v) => v / s)
  })
}

/**
 * Initial parameters: the M-step on one-hot k-means labels (sklearn's default) or on random responsibilities, or the
 * given parameters.
 *
 * @param x - Points `[n, d]`.
 * @param options - Components, covariance type, regularisation and the initialisation.
 * @param key - Randomness.
 * @returns Initial weights, means and covariances.
 * @example
 * ```ts
 * import { initialMixture } from 'omai-engine/mixture'
 * import { key } from 'omai-engine/random'
 * initialMixture([[0], [0.1], [9], [9.1]], { nComponents: 2 }, key(0)).weights // => [0.5, 0.5]
 * ```
 */
export function initialMixture(x: TensorLike, options: MixtureInitOptions, key: Key): MixtureParameters {
  const m = matrixView(x, 'gaussianMixture')
  const k = options.nComponents ?? 2
  if (!(Number.isInteger(k) && k >= 1 && k <= m.n))
    throw new OmaiError('value', `gaussianMixture: nComponents must be in 1..${m.n}`)
  const init = options.init ?? 'kmeans'
  if (typeof init !== 'string')
    return {
      weights: [...init.weights],
      means: init.means.map((r) => [...r]),
      covariances: init.covariances.map((c) => c.map((r) => [...r])),
    }
  const resp = initialResponsibilities(x, k, init, key)
  return gaussianMStep(m, resp, options.covarianceType ?? 'full', options.regCovar ?? 1e-6)
}

/**
 * The number of free parameters of a Gaussian mixture (sklearn's `_n_parameters`).
 *
 * @param k - Components.
 * @param d - Features.
 * @param type - The covariance type.
 * @returns The parameter count.
 * @example
 * ```ts
 * import { mixtureParameterCount } from 'omai-engine/mixture'
 * mixtureParameterCount(2, 2, 'full') // => 11
 * ```
 */
export function mixtureParameterCount(k: number, d: number, type: CovarianceType): number {
  const cov =
    type === 'full' ? (k * d * (d + 1)) / 2 : type === 'tied' ? (d * (d + 1)) / 2 : type === 'diag' ? k * d : k
  return cov + k * d + k - 1
}
