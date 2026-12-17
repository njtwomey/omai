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
import {
  add,
  eye,
  fromStorage,
  item,
  mean,
  mul,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toArray,
  toFlat,
  unstack,
} from '../tensor/index.ts'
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
// Rotations

/**
 * The criterion an orthogonal rotation of loadings maximises: for varimax the variance of the squared loadings within
 * each factor, summed over factors; for quartimax the variance within each feature, summed over features.
 *
 * @param loadings - Loadings `[d, k]` (features by factors).
 * @param method - 'varimax' or 'quartimax'.
 * @returns The criterion (larger is simpler structure).
 * @index function Criterion an orthogonal rotation of factor loadings maximises.
 * @example
 * ```ts
 * import { rotationCriterion } from 'omai-engine/decomposition'
 * rotationCriterion([[0.8, 0], [0.8, 0], [0, 0.8], [0, 0.8]]) // => 0.2048
 * ```
 */
export function rotationCriterion(
  loadings: readonly (readonly number[])[],
  method: 'varimax' | 'quartimax' = 'varimax',
): number {
  const squares = square(tensor(loadings.map((r) => [...r])))
  const axis = method === 'varimax' ? 0 : 1
  return item(sum(mean(square(sub(squares, mean(squares, axis, true))), axis)))
}

// Kaiser's sweeps: each pair of factors is turned by the angle that maximises the criterion, found in closed form, so
// the criterion never falls and a minimum is left at once.
function pairwiseRotation(
  loadings: readonly (readonly number[])[],
  method: 'varimax' | 'quartimax',
  tol: number,
  maxIter: number,
): RotationRun {
  const d = loadings.length
  const k = loadings[0]?.length ?? 0
  const columns = unstack(tensor(loadings.map((r) => [...r])), 1) as Tensor[]
  // The identity turned by the same angles is the rotation matrix.
  const turns = unstack(eye(k), 1) as Tensor[]
  const centre = method === 'varimax' ? 1 / d : 0
  let iterations = 0
  const turn = (set: Tensor[], j: number, l: number, angle: number): void => {
    const x = set[j] as Tensor
    const y = set[l] as Tensor
    set[j] = add(mul(Math.cos(angle), x), mul(Math.sin(angle), y)) as Tensor
    set[l] = sub(mul(Math.cos(angle), y), mul(Math.sin(angle), x)) as Tensor
  }
  for (let sweep = 0; sweep < maxIter; sweep++) {
    iterations++
    let widest = 0
    for (let j = 0; j < columns.length; j++)
      for (let l = j + 1; l < columns.length; l++) {
        const x = columns[j] as Tensor
        const y = columns[l] as Tensor
        const u = sub(square(x), square(y))
        const v = mul(2, mul(x, y))
        const a = item(sum(u))
        const b = item(sum(v))
        const top = 2 * item(sum(mul(u, v))) - 2 * a * b * centre
        const bottom = item(sum(sub(square(u), square(v)))) - (a * a - b * b) * centre
        const angle = Math.atan2(top, bottom) / 4
        widest = Math.max(widest, Math.abs(angle))
        turn(columns, j, l, angle)
        turn(turns, j, l, angle)
      }
    if (widest < tol) break
  }
  return {
    loadings: toArray(stack(columns, 1)) as number[][],
    rotation: toArray(stack(turns, 1)) as number[][],
    iterations,
  }
}

interface RotationRun {
  readonly loadings: number[][]
  readonly rotation: number[][]
  readonly iterations: number
}

/** How {@link rotateLoadings} rotates. */
export interface RotateOptions {
  /** `'svd'` (default, sklearn's) or `'pairwise'` (Kaiser's sweeps). */
  readonly algorithm?: 'svd' | 'pairwise'
  /** The stopping tolerance (1e-6, or 1e-10 radians for `'pairwise'`). */
  readonly tol?: number
  /** The iteration or sweep cap (default 100). */
  readonly maxIter?: number
  /**
   * Kaiser normalisation: rotate the rows scaled to unit length (their communalities removed), then scale them back,
   * as R's `varimax(normalize = TRUE)` (default false).
   */
  readonly normalise?: boolean
}

/** A rotation with what produced it. */
export interface RotationDetails {
  /** The rotated loadings `[d, k]`: the input times `rotation`. */
  readonly loadings: number[][]
  /** The orthogonal matrix `[k, k]`. */
  readonly rotation: number[][]
  /** {@link rotationCriterion} of the rotated loadings. */
  readonly criterion: number
  /** Iterations (`'svd'`) or sweeps (`'pairwise'`) run. */
  readonly iterations: number
}

/**
 * An orthogonal rotation of loadings: varimax (Kaiser 1958) maximises the variance of the squared loadings per factor,
 * quartimax per feature. `'svd'` (default) is sklearn's `_ortho_rotation` from the identity, which leaves loadings at
 * a stationary point of the criterion (a two-block structure turned by exactly 45°) unchanged; `'pairwise'` is Kaiser's
 * sweeps over pairs of factors, which does not.
 *
 * @param loadings - Loadings `[d, k]` (features by factors).
 * @param method - 'varimax' or 'quartimax'.
 * @param options - The algorithm, tolerance, iteration cap, Kaiser normalisation, and `returnDetails` for the
 *   rotation matrix, criterion and iteration count as well.
 * @returns The rotated loadings `[d, k]`, or {@link RotationDetails} with `returnDetails: true`.
 * @example
 * ```ts
 * import { rotateLoadings, rotationCriterion } from 'omai-engine/decomposition'
 * const turned = [[0.6, -0.6], [0.6, -0.6], [0.6, 0.6], [0.6, 0.6]]
 * rotationCriterion(rotateLoadings(turned, 'varimax', { algorithm: 'pairwise' })) // => 0.2592
 * rotateLoadings(turned, 'varimax', { algorithm: 'pairwise', returnDetails: true }).rotation.length // => 2
 * ```
 */
export function rotateLoadings(
  loadings: readonly (readonly number[])[],
  method: 'varimax' | 'quartimax' | undefined,
  options: RotateOptions & { readonly returnDetails: true },
): RotationDetails
export function rotateLoadings(
  loadings: readonly (readonly number[])[],
  method?: 'varimax' | 'quartimax',
  options?: RotateOptions & { readonly returnDetails?: false },
): number[][]
export function rotateLoadings(
  loadings: readonly (readonly number[])[],
  method: 'varimax' | 'quartimax' = 'varimax',
  options: RotateOptions & { readonly returnDetails?: boolean } = {},
): number[][] | RotationDetails {
  const lengths = loadings.map((r) => (options.normalise === true ? Math.hypot(...r) || 1 : 1))
  const scaled = loadings.map((r, i) => r.map((v) => v / (lengths[i] ?? 1)))
  const run =
    options.algorithm === 'pairwise'
      ? pairwiseRotation(scaled, method, options.tol ?? 1e-10, options.maxIter ?? 100)
      : svdRotation(scaled, method, options.tol ?? 1e-6, options.maxIter ?? 100)
  const rotated = run.loadings.map((r, i) => r.map((v) => v * (lengths[i] ?? 1)))
  if (options.returnDetails !== true) return rotated
  const { rotation, iterations } = run
  return { loadings: rotated, rotation, criterion: rotationCriterion(rotated, method), iterations }
}

// sklearn's `_ortho_rotation`: the rotation is the orthogonal factor of the criterion's gradient, from the identity.
function svdRotation(
  loadings: readonly (readonly number[])[],
  method: 'varimax' | 'quartimax',
  tol: number,
  maxIter: number,
): RotationRun {
  const d = loadings.length
  const k = loadings[0]?.length ?? 0
  const a = loadings.map((r) => [...r])
  let r: number[][] = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => (i === j ? 1 : 0)))
  const mul = (x: number[][], y: number[][]): number[][] =>
    x.map((row) => (y[0] ?? []).map((_, j) => row.reduce((s, v, l) => s + v * (y[l]?.[j] ?? 0), 0)))
  let variance = 0
  let iterations = 0
  for (let it = 0; it < maxIter; it++) {
    iterations++
    const rot = mul(a, r)
    const colSq = Array.from({ length: k }, (_, j) => rot.reduce((s, row) => s + (row[j] ?? 0) ** 2, 0) / d)
    const target = rot.map((row) => row.map((v, j) => v ** 3 - (method === 'varimax' ? v * (colSq[j] ?? 0) : 0)))
    const g = Array.from({ length: k }, (_, i) =>
      Array.from({ length: k }, (_, j) => a.reduce((s, row, l) => s + (row[i] ?? 0) * (target[l]?.[j] ?? 0), 0)),
    )
    const svd = linalg.svd(g)
    const u = toFlat(svd.u)
    const vh = toFlat(svd.vh)
    r = Array.from({ length: k }, (_, i) =>
      Array.from({ length: k }, (_, j) => {
        let s = 0
        for (let l = 0; l < k; l++) s += (u[i * k + l] ?? 0) * (vh[l * k + j] ?? 0)
        return s
      }),
    )
    const next = toFlat(svd.s).reduce((s, v) => s + v, 0)
    if (variance !== 0 && next < variance * (1 + tol)) break
    variance = next
  }
  return { loadings: mul(a, r), rotation: r, iterations }
}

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
