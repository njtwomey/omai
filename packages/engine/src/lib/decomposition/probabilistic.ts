/**
 * Linear-Gaussian latent variable models: probabilistic PCA (Tipping and Bishop 1999) in closed form from PCA, and
 * factor analysis (as in scikit-learn), where each feature has its own noise variance, fitted by an SVD-based
 * maximum-likelihood iteration (one per step) and optionally rotated by varimax or quartimax. Both give posterior factor
 * means and log likelihoods.
 */

import { OmaiError } from '../base/index.ts'
import { type Chain, type LearnData, matrixView, observable, type PredictChain } from '../learn/index.ts'
import { linalg } from '../numerics/index.ts'
import { choice, dict, int } from '../space/index.ts'
import { fromStorage, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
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
  steps,
  type TensorSteps,
  toleranceStop,
} from '../trace/index.ts'
import { centred, columnMeans, namingData, projectCentred, thinSvd } from './_linear.ts'
import {
  FACTOR_ANALYSIS_FIT,
  type FactorAnalysisFitChannels,
  LATENT_PREDICT,
  type LatentAnswers,
  type LatentPredictChannels,
  type ObservableTransformer,
  PCA_FIT,
  type PcaFitChannels,
} from './channels.ts'
import { type ObliqueMethod, obliqueRotation } from './oblique-rotation.ts'
import { type PcaState, pcaSvdAlgorithm } from './pca.ts'
import { rotateLoadings } from './rotation.ts'

/** A linear-Gaussian latent model x = W^T z + mean + noise, z ~ N(0, I), noise ~ N(0, diag(psi)). */
export type LatentGaussianParams = {
  readonly mean: number[]
  /** components[k][f]: the loadings W. */
  readonly components: number[][]
  /** Per-feature noise variances psi. */
  readonly noiseVariance: number[]
  /** The correlations between the factors, after an oblique rotation (absent: uncorrelated, z ~ N(0, I)). */
  readonly factorCorrelation?: number[][]
}

/** The verbs of a latent-Gaussian model: posterior means of the factors and the mean log likelihood. */
export interface LatentVerbs {
  readonly transform: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
  readonly scoreSamples: (x: TensorLike) => Tensor
  readonly nFeaturesIn: number
}

/**
 * The model covariance W^T W + diag(psi), or W^T Phi W + diag(psi) with correlated factors.
 *
 * @param p - The parameters.
 * @returns The covariance `[d, d]`.
 * @example
 * ```ts
 * import { latentCovariance } from 'omai-engine/decomposition'
 * latentCovariance({ mean: [0, 0], components: [[1, 1]], noiseVariance: [0.5, 0.5] }) // => [[1.5, 1], [1, 1.5]]
 * ```
 */
export function latentCovariance(p: LatentGaussianParams): number[][] {
  const d = p.mean.length
  // With correlated factors, the loadings Phi W on one side.
  const phi = p.factorCorrelation
  const other =
    phi === undefined
      ? p.components
      : phi.map((row) =>
          Array.from({ length: d }, (_, j) => p.components.reduce((s, w, c) => s + (row[c] ?? 0) * (w[j] ?? 0), 0)),
        )
  return Array.from({ length: d }, (_, a) =>
    Array.from({ length: d }, (_, b) => {
      let v = a === b ? (p.noiseVariance[a] ?? 0) : 0
      for (const [c, w] of p.components.entries()) v += (w[a] ?? 0) * (other[c]?.[b] ?? 0)
      return v
    }),
  )
}

/** The steps behind a latent variable model's posterior mean and log density. */
function latentChain(p: LatentGaussianParams): Chain<LatentAnswers, LatentPredictChannels> {
  const d = p.mean.length
  const k = p.components.length
  const wpsi = p.components.map((w) => w.map((v, j) => v / (p.noiseVariance[j] ?? 1)))
  // The prior precision of the factors: the identity, or the inverse of their correlations.
  const prior = p.factorCorrelation === undefined || k === 0 ? undefined : toFlat(linalg.inv(p.factorCorrelation))
  const inner = Array.from({ length: k }, (_, a) =>
    Array.from({ length: k }, (_, b) => {
      let v = prior === undefined ? (a === b ? 1 : 0) : (prior[a * k + b] ?? 0)
      for (let j = 0; j < d; j++) v += (wpsi[a]?.[j] ?? 0) * (p.components[b]?.[j] ?? 0)
      return v
    }),
  )
  const invert = (m: number[][]): number[] => namingData('latent linear model', () => toFlat(linalg.inv(m)))
  const covZ = k === 0 ? [] : invert(inner)
  const density = (): { precision: number[]; logdet: number } => {
    const cov = latentCovariance(p)
    return { precision: invert(cov), logdet: toFlat(linalg.slogdet(cov).logabsdet)[0] ?? 0 }
  }
  // A model with no components, such as the empty first state of a session, may have no noise either and so no density:
  // its covariance is inverted only when a score is asked for, and its transform is the empty [n, 0].
  const known = k === 0 ? undefined : density()
  return (x, step) => {
    // Each answer refuses bad rows under the name of its verb; the centred rows are computed once for both.
    const read = step('design', () => matrixView(x, 'transform', { nFeatures: d }))
    const scored = step('design/score', () => matrixView(x, 'latent score', { nFeatures: d }))
    const inputs = step('query/centred', () => {
      const m = read()
      return fromStorage(centred(m, p.mean), [m.n, d], 'float64') as Tensor<'float64'>
    })
    const projections = step('query/projections', () => {
      const rows = inputs()
      return projectCentred(rows.data as Float64Array, rows.shape[0] as number, d, wpsi) as Tensor<'float64'>
    })
    const dens = step('density', () => known ?? density())
    const mahalanobis = step('query/mahalanobis', () => {
      scored()
      const { precision } = dens()
      const rows = inputs()
      const c = rows.data as Float64Array
      const out = new Float64Array(rows.shape[0] as number)
      for (let i = 0; i < out.length; i++) {
        let q = 0
        for (let a = 0; a < d; a++)
          for (let b = 0; b < d; b++) q += (c[i * d + a] ?? 0) * (precision[a * d + b] ?? 0) * (c[i * d + b] ?? 0)
        out[i] = q
      }
      return fromStorage(out, [out.length], 'float64') as Tensor<'float64'>
    })
    return {
      answers: {
        transformed: step('transformed', () => {
          const proj = projections()
          const n = proj.shape[0] as number
          const flat = proj.data as Float64Array
          const out = new Float64Array(n * k)
          for (let i = 0; i < n; i++)
            for (let a = 0; a < k; a++) {
              let s = 0
              for (let b = 0; b < k; b++) s += (flat[i * k + b] ?? 0) * (covZ[b * k + a] ?? 0)
              out[i * k + a] = s
            }
          return fromStorage(out, [n, k], 'float64')
        }),
        logDensity: step('logDensity', () => {
          const q = mahalanobis()
          const { logdet } = dens()
          const out = Float64Array.from(q.data as Float64Array, (v) => -0.5 * (v + d * Math.log(2 * Math.PI) + logdet))
          return fromStorage(out, [out.length], 'float64')
        }),
      },
      channels: { 'query/centred': inputs, 'query/projections': projections, 'query/mahalanobis': mahalanobis },
    }
  }
}

/**
 * The verbs of a latent-Gaussian model: E[z | x] = (I + W Psi^-1 W^T)^-1 W Psi^-1 (x - mean) and Gaussian log
 * densities under the model covariance.
 *
 * @param p - The parameters.
 * @returns The verbs.
 * @example
 * ```ts
 * import { latentVerbs } from 'omai-engine/decomposition'
 * latentVerbs({ mean: [0], components: [[1]], noiseVariance: [1] }).nFeaturesIn // => 1
 * ```
 */
export function latentVerbs(
  p: LatentGaussianParams,
  chain?: (x: TensorLike) => PredictChain<LatentAnswers, LatentPredictChannels>,
): LatentVerbs {
  let made: Chain<LatentAnswers, LatentPredictChannels> | undefined
  const run =
    chain ??
    ((x: TensorLike) => {
      made ??= latentChain(p)
      return made(x, steps())
    })
  return {
    transform: (x) => run(x).answers.transformed(),
    scoreSamples: (x) => run(x).answers.logDensity(),
    score: (data) => {
      const v = toFlat(run(data.x).answers.logDensity())
      return v.reduce((a, b) => a + b, 0) / v.length
    },
    nFeaturesIn: p.mean.length,
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Probabilistic PCA

/** Hyperparameters of {@link probabilisticPca}. */
export interface ProbabilisticPcaHyper {
  /** Components (`null`: min(n, d) - 1). */
  readonly nComponents: number | null
}

/**
 * Probabilistic PCA (Tipping and Bishop 1999) on the iterative base, in closed form from the SVD: loadings
 * sqrt(ev - sigma^2) along the principal axes and isotropic noise sigma^2, the mean of the discarded variances;
 * transform gives the posterior factor means.
 *
 * @index estimator Probabilistic PCA with a noise variance.
 * @example
 * ```ts
 * import { probabilisticPca } from 'omai-engine/decomposition'
 * const x = [[-2, 0.1, 0], [-1, -0.1, 0.1], [1, 0.1, -0.1], [2, -0.1, 0]]
 * probabilisticPca.with({ nComponents: 1 }).fit({ x }).params.components.length // => 1
 * ```
 */
export const probabilisticPca: ObservableTransformer<
  ProbabilisticPcaHyper,
  PcaState,
  LatentGaussianParams,
  LatentVerbs,
  PcaFitChannels,
  LatentPredictChannels,
  LatentAnswers
> = observable<
  ProbabilisticPcaHyper,
  PcaState,
  LatentGaussianParams,
  LatentVerbs,
  never,
  LatentAnswers,
  PcaFitChannels,
  LatentPredictChannels
>({
  name: 'decomposition/probabilistic-pca',
  kind: 'transformer',
  defaults: { nComponents: null },
  // With `nComponents: null` (min(n, d) - 1, the default) the count is not a knob of the space.
  hyperSpace: (h) =>
    dict(h.nComponents === null ? {} : { nComponents: int(1, 50, { default: h.nComponents, label: 'components' }) }),
  algorithm: (data, h) => {
    const m = matrixView(data.x, 'probabilisticPca', { minSamples: 2 })
    return pcaSvdAlgorithm(data.x, h.nComponents ?? Math.max(1, Math.min(m.n, m.d) - 1))
  },
  maxSteps: () => 1,
  params: (s) => {
    const s2 = s.noiseVariance
    return {
      mean: s.mean,
      components: s.components.map((w, c) =>
        w.map((v) => v * Math.sqrt(Math.max(0, (s.explainedVariance[c] ?? 0) - s2))),
      ),
      noiseVariance: s.mean.map(() => s2),
    }
  },
  channels: { fit: PCA_FIT, predict: LATENT_PREDICT },
  chain: latentChain,
  verbs: (p, _h, chain) => latentVerbs(p, chain),
})

// ---------------------------------------------------------------------------------------------------------------
// Factor analysis

/** The state of factor analysis's iterations. */
export interface FactorAnalysisState {
  readonly psi: number[]
  readonly components: number[][]
  /** The log likelihood of the last step (a very negative number before the first). */
  readonly logLikelihood: number
  /** The change of the log likelihood (a large number before the first step). */
  readonly change: number
}

/** What {@link factorAnalysisAlgorithm} writes. */
export interface FactorAnalysisChannels {
  readonly logLikelihood: RealSteps
  readonly change: RealSteps
  readonly components: TensorSteps<'float64'>
}

/**
 * The channels of {@link factorAnalysisAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { factorAnalysisChannels } from 'omai-engine/decomposition'
 * Object.keys(factorAnalysisChannels) // => ['logLikelihood', 'change', 'components']
 * ```
 */
export const factorAnalysisChannels: ChannelTable<FactorAnalysisChannels> = {
  logLikelihood: stepChannels.real('the log likelihood of the data', 'higher'),
  change: stepChannels.real('the gain in log likelihood of this step', 'lower'),
  components: stepChannels.float64('the factor loadings', 'k', 'd'),
}

/**
 * Factor analysis by sklearn's SVD-based maximum likelihood iteration (Barber 2012, 21.2.2) as a traced {@link Algorithm}:
 * each step takes the SVD of the noise-scaled data, sets the loadings from its leading singular values and updates the
 * noise variances, observing the log likelihood and the loadings.
 *
 * @param x - Points `[n, d]`.
 * @param k - The number of factors.
 * @param tol - The log-likelihood change that stops the iteration (default 1e-2, as sklearn).
 * @returns The algorithm.
 * @example
 * ```ts
 * import { factorAnalysisAlgorithm } from 'omai-engine/decomposition'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[-2, -1.8, 0.3], [-1, -1.1, -0.2], [1, 0.9, 0.1], [2, 2.2, -0.3], [0, 0.1, 0.2]]
 * runAlgorithm(factorAnalysisAlgorithm(x, 1), { maxSteps: 50 }).state.components.length // => 1
 * ```
 */
export function factorAnalysisAlgorithm(
  x: TensorLike,
  k: number,
  tol = 1e-2,
): Algorithm<FactorAnalysisState, keyof FactorAnalysisChannels> {
  const m = matrixView(x, 'factorAnalysis', { minSamples: 2 })
  const { n, d } = m
  if (!(Number.isInteger(k) && k >= 1 && k <= d))
    throw new OmaiError('value', `factorAnalysis: nComponents must be in 1..${d}`)
  const xc = centred(m, columnMeans(m))
  const variance = Array.from({ length: d }, (_, j) => {
    let s = 0
    for (let i = 0; i < n; i++) s += (xc[i * d + j] ?? 0) ** 2
    return s / n
  })
  const small = 1e-12
  const llconst = d * Math.log(2 * Math.PI) + k
  return {
    name: 'factor-analysis',
    config: { k, tol },
    schema: channels({
      metrics: {
        logLikelihood: {
          description: factorAnalysisChannels.logLikelihood.description,
          direction: 'higher',
          quantity: 'objective',
        },
        change: { description: factorAnalysisChannels.change.description, direction: 'lower', quantity: 'change' },
      },
      tensors: {
        components: { role: 'state', description: factorAnalysisChannels.components.description, shape: ['k', 'd'] },
      },
    }),
    init: () => ({
      psi: new Array<number>(d).fill(1),
      components: [],
      logLikelihood: -Number.MAX_VALUE,
      change: Number.MAX_VALUE,
    }),
    step: (s) => {
      const sqrtPsi = s.psi.map((v) => Math.sqrt(v) + small)
      const scaled = new Float64Array(n * d)
      for (let i = 0; i < n; i++)
        for (let j = 0; j < d; j++) scaled[i * d + j] = (xc[i * d + j] ?? 0) / ((sqrtPsi[j] ?? 1) * Math.sqrt(n))
      const { s: sv, vt } = thinSvd(scaled, n, d)
      const unexplained = sv.slice(k).reduce((a, v) => a + v * v, 0)
      const s2 = sv.slice(0, k).map((v) => v * v)
      const components = s2.map((v, c) =>
        (vt[c] ?? []).map((u, j) => Math.sqrt(Math.max(v - 1, 0)) * u * (sqrtPsi[j] ?? 1)),
      )
      const ll =
        (-n / 2) *
        (llconst + s2.reduce((a, v) => a + Math.log(v), 0) + unexplained + s.psi.reduce((a, v) => a + Math.log(v), 0))
      // As sklearn: on convergence the noise variances are not updated after the last loadings.
      const change = s.logLikelihood === -Number.MAX_VALUE ? Number.MAX_VALUE : ll - s.logLikelihood
      const psi =
        change < tol
          ? s.psi
          : variance.map((v, j) => Math.max(v - components.reduce((a, w) => a + (w[j] ?? 0) ** 2, 0), small))
      return { psi, components, logLikelihood: ll, change }
    },
    done: (s) => divergedIfNotFinite(s.logLikelihood) ?? (s.change < tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('the log likelihood gained less than the tolerance', s.change, tol)
        : undefined,
    observe: (s): ObservationOf<FactorAnalysisChannels> => ({
      metrics: {
        ...(s.components.length === 0 ? {} : { logLikelihood: s.logLikelihood }),
        ...(s.change === Number.MAX_VALUE ? {} : { change: s.change }),
      },
      tensors: { components: { role: 'state', value: s.components.flat(), shape: [s.components.length, d] } },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as FactorAnalysisState,
  }
}

/** Hyperparameters of {@link factorAnalysis}. */
export interface FactorAnalysisHyper {
  readonly nComponents: number
  readonly tol: number
  readonly maxIter: number
  /**
   * Rotate the loadings for interpretability: none, the orthogonal varimax or quartimax, or the oblique promax, oblimin
   * or geomin, after which the factors correlate (`params.factorCorrelation`).
   */
  readonly rotation: 'none' | 'varimax' | 'quartimax' | ObliqueMethod
}

/**
 * Factor analysis (sklearn.decomposition.FactorAnalysis) on the iterative base: a linear-Gaussian latent model with
 * per-feature noise, one maximum-likelihood iteration per step, optionally rotated: by varimax or quartimax, or
 * obliquely by promax, oblimin or geomin (factors that correlate; watch the rotation itself with
 * {@link obliqueRotationAlgorithm}).
 *
 * @index estimator Factor analysis by EM.
 * @example
 * ```ts
 * import { factorAnalysis } from 'omai-engine/decomposition'
 * const x = [[-2, -1.8, 0.3], [-1, -1.1, -0.2], [1, 0.9, 0.1], [2, 2.2, -0.3], [0, 0.1, 0.2]]
 * factorAnalysis.with({ nComponents: 1 }).fit({ x }).params.components.length // => 1
 * ```
 */
export const factorAnalysis: ObservableTransformer<
  FactorAnalysisHyper,
  FactorAnalysisState,
  LatentGaussianParams,
  LatentVerbs,
  FactorAnalysisFitChannels,
  LatentPredictChannels,
  LatentAnswers
> = observable<
  FactorAnalysisHyper,
  FactorAnalysisState,
  LatentGaussianParams,
  LatentVerbs,
  never,
  LatentAnswers,
  FactorAnalysisFitChannels,
  LatentPredictChannels
>({
  name: 'decomposition/factor-analysis',
  kind: 'transformer',
  defaults: { nComponents: 2, tol: 1e-2, maxIter: 1000, rotation: 'none' },
  hyperSpace: (h) =>
    dict({
      nComponents: int(1, 50, { default: h.nComponents, label: 'factors' }),
      rotation: choice(['none', 'varimax', 'quartimax', 'promax', 'oblimin', 'geomin'] as const, {
        default: h.rotation,
        label: 'rotation',
      }),
    }),
  algorithm: (data, h) => factorAnalysisAlgorithm(data.x, h.nComponents, h.tol),
  maxSteps: (h) => h.maxIter,
  params: (s, data, h) => {
    const m = matrixView(data.x, 'factorAnalysis', { minSamples: 2 })
    const k = s.components.length
    // A rotation of one factor turns nothing.
    if (h.rotation === 'none' || k < 2) return { mean: columnMeans(m), components: s.components, noiseVariance: s.psi }
    const loadings = s.components[0]?.map((_, j) => s.components.map((w) => w[j] ?? 0)) ?? []
    const oblique =
      h.rotation === 'varimax' || h.rotation === 'quartimax' ? undefined : obliqueRotation(loadings, h.rotation)
    const rotated = oblique?.pattern ?? rotateLoadings(loadings, h.rotation as 'varimax' | 'quartimax')
    const components = Array.from({ length: k }, (_, c) => rotated.map((row) => row[c] ?? 0))
    return {
      mean: columnMeans(m),
      components,
      noiseVariance: s.psi,
      ...(oblique === undefined ? {} : { factorCorrelation: oblique.factorCorrelation }),
    }
  },
  channels: { fit: FACTOR_ANALYSIS_FIT, predict: LATENT_PREDICT },
  chain: latentChain,
  verbs: (p, _h, chain) => latentVerbs(p, chain),
})
